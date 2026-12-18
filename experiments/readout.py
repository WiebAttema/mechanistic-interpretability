"""A linear readout of arousal and valence for the pretrained wav2vec2-large-robust (no fine-tuning), so the
starting point of the MSP-Podcast 2.0 models can be opened up like them (experiments.models, PRETRAINED).

Like the fine-tuned models' heads, it reads the mean of the last layer's frames. Ridge regression (its
strength chosen by cross-validation) on --train-clips random clips of MSP-Podcast 2.0's Train partition, on
the fine-tuned models' scale ((rating - 1) / 6); checked by CCC on --dev-clips random clips of Development.

    python -m experiments.readout --config config.emodb.yaml
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV

from audiointerp.config import load_config
from audiointerp.data import load_audio
from audiointerp.encoders import load_encoder
from audiointerp.utils import pick_device
from experiments.models import MODELS, PRETRAINED, readout_path

RATINGS = {"arousal": "EmoAct", "valence": "EmoVal"}


def ccc(x, y):
    """Concordance correlation coefficient."""
    return 2 * np.cov(x, y, bias=True)[0, 1] / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def main(args):
    cfg = load_config(args.config)
    root = Path(cfg["paths"]["msppodcast"])
    labels = pd.read_csv(root / "Labels" / "labels_consensus.csv", index_col="FileName")
    cache = str(cfg["paths"]["hf_cache"]) if cfg["paths"]["hf_cache"] else None
    encoder = load_encoder({"hf_id": MODELS[PRETRAINED], "family": "wav2vec2"}, pick_device(), cache_dir=cache)
    last = f"layer_{encoder.model.config.num_hidden_layers}"
    rng = np.random.default_rng(0)

    def pooled(partition, n):
        """The mean last-layer frame and the two ratings of n random clips of a partition."""
        names = rng.choice(labels.index[labels["Split_Set"] == partition], n, replace=False)
        x = np.stack([encoder(load_audio(root / "Audios" / name, cfg["max_duration_sec"]["msppodcast"]))[last]
                      .mean(dim=0).numpy() for name in names])
        return x, (labels.loc[names, list(RATINGS.values())].to_numpy(float) - 1) / 6

    train, dev = pooled("Train", args.train_clips), pooled("Development", args.dev_clips)
    ridge = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(*train)
    scores = {split: {rating: float(ccc(ridge.predict(x)[:, j], y[:, j])) for j, rating in enumerate(RATINGS)}
              for split, (x, y) in {"Train": train, "Development": dev}.items()}
    print(f"{PRETRAINED}, mean of {last}: ridge strength {ridge.alpha_:g}; CCC " + "; ".join(
        f"{split} " + ", ".join(f"{r} {c:.3f}" for r, c in s.items()) for split, s in scores.items()))

    out = readout_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"outputs": tuple(RATINGS), "weight": torch.tensor(ridge.coef_, dtype=torch.float32),
                "bias": torch.tensor(ridge.intercept_, dtype=torch.float32), "alpha": float(ridge.alpha_),
                "ccc": scores}, out)
    print(f"Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A linear readout of arousal and valence for the pretrained model")
    parser.add_argument("--train-clips", type=int, default=8000)
    parser.add_argument("--dev-clips", type=int, default=2000)
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
