"""Do the pitch units of the cnn frame SAE fire without pitch? The unvoiced frames (F0 = 0) are
split by loudness into pauses and unvoiced speech such as /s/. On AIBO the loudness of the
unvoiced frames has one pause hump (0.04-0.08 sone) and then falls off smoothly into the speech
range, so the middle is left out. Frames close to a voiced frame are left out too: their cnn
frames still hear part of the vowel.

Needs the tuning curves of the units (sae/tuning_curves.py) to pick the top 20 and to give
their firing share on voiced frames.

    python -m audiointerp.sae.unvoiced --dataset aibo --model wav2vec2-base
"""
import argparse

import torch
import torch.nn.functional as F

from audiointerp.config import load_config
from audiointerp.data import DATASETS, subset_suffix
from audiointerp.sae.model import sae_dir
from audiointerp.sae.tuning_curves import aligned_units

LOUDNESS = "Loudness_sma3"


def frame_groups(egemaps, voiced, names, quiet=0.08, loud=0.2, gap=4):
    """Pause frames (below quiet sone) and unvoiced speech frames (above loud sone), both
    (frames,), over all clips; only unvoiced frames more than gap frames from any voiced frame.
    eGeMAPS steps 10 ms with 20 ms windows and a cnn frame hears 12.5 ms on each side, so from
    4 steps on no audio of the voiced window gets in."""
    pause, speech = [], []
    for e, v in zip(egemaps, voiced):
        near = F.max_pool1d(v[None, None].float(), 2 * gap + 1, stride=1, padding=gap)[0, 0] > 0
        loudness = e[:, names.index(LOUDNESS)]
        pause.append(~near & (loudness < quiet))
        speech.append(~near & (loudness > loud))
    return torch.cat(pause), torch.cat(speech)


def main(args):
    cfg = load_config(args.config)
    curves = torch.load(sae_dir(cfg, args.dataset)
                        / f"tuning_curves_{args.model}_{args.layer}_s{args.sparsity}{subset_suffix(args.subset)}.pt",
                        weights_only=True)
    top = curves["ratio"].argsort(descending=True)[:20].tolist()
    names, units, egemaps, voiced = aligned_units(cfg, args.dataset, args.model, args.layer, args.sparsity,
                                                  subset=args.subset)
    pause, speech = frame_groups(egemaps, voiced, names)
    fires = torch.cat([u[:, top] for u in units]) > 0
    print(f"{int(pause.sum())} pause frames (below 0.08 sone), {int(speech.sum())} unvoiced speech frames "
          "(above 0.2 sone), none within 4 frames (40 ms) of a voiced frame")
    print("share of frames a unit fires on; voiced: in its quietest and its busiest F0 bin")
    print(f"{'unit':>5} {'kind':>6} {'voiced off':>10} {'voiced on':>9} {'pause':>6} {'unvoiced speech':>15}")
    for i, u in enumerate(top):
        rate = curves["rate"][:, u]
        peak = int(curves["means"][:, u].argmax())
        kind = "high" if peak >= len(rate) - 2 else "low" if peak <= 1 else "middle"
        print(f"{u:>5} {kind:>6} {rate.min():10.0%} {rate.max():9.0%} {fires[pause, i].float().mean():6.0%} "
              f"{fires[speech, i].float().mean():15.0%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Do the pitch units fire on unvoiced frames?")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", default="cnn")
    parser.add_argument("--sparsity", type=int, default=99)
    parser.add_argument("--subset", type=int, default=0, help="Analysis subset of clips (data.analysis_clips).")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
