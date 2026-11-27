"""Do the pitch units of the cnn frame SAE fire without pitch? The unvoiced frames (F0 = 0) are
split by loudness into pauses (quiet) and unvoiced speech such as /s/ (louder).

    python -m audiointerp.sae.unvoiced --dataset aibo
"""
import argparse

import torch

from audiointerp.config import load_config
from audiointerp.data import DATASETS
from audiointerp.egemaps import egemaps_frames_dir
from audiointerp.frame_correlation import F0

LOUDNESS = "Loudness_sma3"


def loudness_and_voiced(cfg, dataset):
    """Loudness (sone) and whether a frame is voiced, both (frames,), over every clip with
    per-frame eGeMAPS, the frames in the same order as load_aligned."""
    loudness, voiced = [], []
    for path in sorted(egemaps_frames_dir(cfg, dataset).glob("*.pt")):
        eg = torch.load(path, weights_only=True)
        values = eg["values"][:-1]  # openSMILE's last frame is longer, load_aligned drops it too
        loudness.append(values[:, eg["names"].index(LOUDNESS)])
        voiced.append(values[:, eg["names"].index(F0)] > 0)
    return torch.cat(loudness), torch.cat(voiced)


def print_histogram(loudness, voiced, n_bins=25, width=40):
    """Counts of unvoiced and voiced frames per bin of log loudness (equal steps in dB, so quiet
    pauses and louder speech land in separate humps), with a bar for the unvoiced ones."""
    x = loudness.clamp(min=1e-3).log10()
    edges = torch.linspace(float(x.min()), float(x.max()), n_bins + 1)
    bin_of = torch.bucketize(x, edges[1:-1])
    unvoiced_n = torch.bincount(bin_of[~voiced], minlength=n_bins)
    voiced_n = torch.bincount(bin_of[voiced], minlength=n_bins)
    print(f"{'from sone':>9} {'unvoiced':>8} {'voiced':>7}")
    for lo, u, v in zip(edges, unvoiced_n, voiced_n):
        print(f"{10 ** lo:9.3f} {int(u):8d} {int(v):7d}  " + "#" * round(width * int(u) / int(unvoiced_n.max())))


def main(args):
    cfg = load_config(args.config)
    loudness, voiced = loudness_and_voiced(cfg, args.dataset)
    print(f"{len(voiced)} frames, {int(voiced.sum())} voiced, {int((~voiced).sum())} unvoiced")
    print_histogram(loudness, voiced)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Do the pitch units fire on unvoiced frames?")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
