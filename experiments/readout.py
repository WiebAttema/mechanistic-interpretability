"""Linear readouts of arousal and valence for an encoder without an emotion head (experiments.models, READOUTS),
so it can be opened up like the fine-tuned models: e.g. the pretrained wav2vec2-large-robust they start from.

Like the fine-tuned models' heads, a readout reads the mean of one layer's frames; one is fitted for every layer
(layer_0 ... layer_24). Ridge regression on standardised features (its strength chosen by cross-validation; the
weights are then given back for the raw features) on --train-clips random clips
of MSP-Podcast 2.0's Train partition, on the fine-tuned models' scale ((rating - 1) / 6); checked by CCC on
--dev-clips random clips of Development. The models use the last layer's (name) or layer k's (name-l<k>).

    python -m experiments.readout --config config.emodb.yaml --model w2v2-pretrained
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV

from audiointerp.config import load_config
from audiointerp.data import load_audio
from audiointerp.utils import pick_device
from experiments.models import LAYERS, READOUTS, emotion_encoder, readout_path

RATINGS = {"arousal": "EmoAct", "valence": "EmoVal"}


def ccc(x, y):
    """Concordance correlation coefficient."""
    return 2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def main(args):
    cfg = load_config(args.config)
    root = Path(cfg["paths"]["msppodcast"])
    labels = pd.read_csv(root / "Labels" / "labels_consensus.csv", index_col="FileName")
    encoder, _ = emotion_encoder(args.model, pick_device(), cfg)
    rng = np.random.default_rng(0)

    def pooled(partition, n):
        """Every layer's mean frame, (layers, clips, dim), and the two ratings of n random clips of a partition."""
        names = rng.choice(labels.index[labels["Split_Set"] == partition], n, replace=False)
        x = []
        for name in names:
            acts = encoder(load_audio(root / "Audios" / name, cfg["max_duration_sec"]["msppodcast"]))
            x.append(torch.stack([acts[f"layer_{k}"].mean(dim=0) for k in range(LAYERS + 1)]).numpy())
        return np.stack(x, axis=1), (labels.loc[names, list(RATINGS.values())].to_numpy(float) - 1) / 6

    (x_train, y_train), (x_dev, y_dev) = pooled("Train", args.train_clips), pooled("Development", args.dev_clips)
    layers = {}
    print(f"{args.model}: CCC of a linear readout of each layer's mean frame\n{'layer':>6}{'ridge':>8}"
          + "".join(f"{split + ' ' + r:>20}" for split in ("Train", "Development") for r in RATINGS))
    for k in range(LAYERS + 1):
        mean, sd = x_train[k].mean(axis=0), x_train[k].std(axis=0) + 1e-8
        ridge = RidgeCV(alphas=np.logspace(-2, 6, 17)).fit((x_train[k] - mean) / sd, y_train)
        weight = ridge.coef_ / sd  # the same readout on the raw features
        bias = ridge.intercept_ - weight @ mean
        scores = {split: {r: float(ccc((x @ weight.T + bias)[:, j], y[:, j])) for j, r in enumerate(RATINGS)}
                  for split, (x, y) in {"Train": (x_train[k], y_train), "Development": (x_dev[k], y_dev)}.items()}
        layers[k] = {"linear": {"weight": torch.tensor(weight, dtype=torch.float32),
                                "bias": torch.tensor(bias, dtype=torch.float32)},
                     "alpha": float(ridge.alpha_), "ccc": scores}
        print(f"{k:>6}{ridge.alpha_:>8.3g}" + "".join(f"{c:>20.3f}" for s in scores.values() for c in s.values()))

    out = readout_path(cfg, args.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"outputs": tuple(RATINGS), "layers": layers}, out)
    print(f"Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Linear readouts of arousal and valence, one per layer")
    parser.add_argument("--model", default="w2v2-pretrained", choices=READOUTS)
    parser.add_argument("--train-clips", type=int, default=8000)
    parser.add_argument("--dev-clips", type=int, default=2000)
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
