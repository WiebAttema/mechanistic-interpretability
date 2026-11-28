"""Pitch units at work in single recordings: for a few clips whose pitch crosses the units'
switch points, the spectrogram with the pitch track on it, the pitch track with the switch
points, and four pitch units over time. Needs the per-frame activations and eGeMAPS, the audio
and the frame SAE (so the cluster), and the units' tuning curves (sae/tuning_curves.py).

    python -m audiointerp.sae.pitch_timeline --dataset aibo --model wav2vec2-base
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoConfig

from audiointerp.activations import load_frames
from audiointerp.config import load_config
from audiointerp.data import DATASETS, SAMPLING_RATE, load_audio, load_index
from audiointerp.egemaps import egemaps_frames_dir
from audiointerp.frame_correlation import F0, align, conv_layout, frame_centres, sae_transforms
from audiointerp.plotting import model_color, save
from audiointerp.sae.model import sae_dir
from audiointerp.sae.pitch_figure import on_ranges

UNITS = (3529, 3521, 3698, 355)  # low, middle, broad high, sharp high


def to_hz(semitones):
    """eGeMAPS F0 in semitones above 27.5 Hz to Hz; unvoiced frames (0) stay 0."""
    return torch.where(semitones > 0, 27.5 * 2 ** (semitones / 12), torch.zeros_like(semitones))


def pick_clips(cfg, dataset, low, high, n):
    """The n clips with the most voiced frames both below low and above high Hz (the smaller of
    the two counts), so their pitch crosses the switch points in between."""
    scores = {}
    for path in egemaps_frames_dir(cfg, dataset).glob("*.pt"):
        eg = torch.load(path, weights_only=True)
        hz = to_hz(eg["values"][:-1, eg["names"].index(F0)])
        scores[path.stem] = min(int(((hz > 0) & (hz < low)).sum()), int((hz > high).sum()))
    return sorted(scores, key=scores.get, reverse=True)[:n]


def describe(ranges, lowest, highest):
    """A unit's on range in words, e.g. "on above 370 Hz"."""
    (a, b), = ranges[:1] or [(lowest, highest)]
    if a == lowest:
        return f"on below {b:.0f} Hz"
    if b == highest:
        return f"on above {a:.0f} Hz"
    return f"on {a:.0f} to {b:.0f} Hz"


def plot_timeline(signal, times, f0, units, ranges, scales, hz, clip_id, model, path):
    """Top: spectrogram up to 2 kHz with the pitch track. Middle: the pitch track with every
    inner switch point of the units. Below: one row per unit, its activation over time, each
    on a scale up to its highest tuning curve value (or higher if it goes higher here)."""
    color, voiced = model_color(model), f0 > 0
    fig, axes = plt.subplots(2 + len(UNITS), 1, figsize=(9, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1.6] + [0.75] * len(UNITS)})
    *_, im = axes[0].specgram(signal, NFFT=1024, Fs=SAMPLING_RATE, noverlap=1024 - 160, cmap="Greys")
    top = im.get_array().max()
    im.set_clim(top - 60, top)  # 60 dB of range below the loudest point
    axes[0].plot(times[voiced], f0[voiced], ".", color=color, markersize=2)
    axes[0].set_ylim(0, 2000)
    axes[0].set_ylabel("frequency (Hz)")
    axes[0].set_title(f"clip {clip_id}: spectrogram, pitch, and four pitch units", fontsize=10)
    axes[1].plot(times[voiced], f0[voiced], ".", color=color, markersize=3)
    edges = sorted((e, u) for u, rs in zip(UNITS, ranges) for r in rs for e in r if hz[0] < e < hz[-1])
    for i, (edge, u) in enumerate(edges):
        nudge = 5 if i and edge - edges[i - 1][0] < 20 else 0  # keep close labels apart
        axes[1].axhline(edge, color="#52514e", linewidth=0.7, linestyle="--")
        axes[1].annotate(str(u), (1.0, edge), xycoords=("axes fraction", "data"), xytext=(3, nudge),
                         textcoords="offset points", va="center", fontsize=7, color="#52514e")
    axes[1].set_ylabel("pitch (Hz)")
    for ax, u, rs, scale, col in zip(axes[2:], UNITS, ranges, scales, units.T):
        ax.fill_between(times, col, step="mid", color=color, linewidth=0)
        ax.set_ylim(0, max(col.max(), scale) * 1.1)
        ax.set_yticks([])
        ax.set_ylabel(f"unit {u}\n{describe(rs, hz[0], hz[-1])}", rotation=0, ha="right", va="center", fontsize=8)
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("time (s)")
    save(fig, path)


def main(args):
    cfg = load_config(args.config)
    folder = sae_dir(cfg, args.dataset)
    curves = torch.load(folder / f"tuning_curves_{args.model}_{args.layer}_s{args.sparsity}.pt", weights_only=True)
    hz_t = 27.5 * 2 ** (curves["centres"] / 12)
    hz = hz_t.tolist()
    ranges = [on_ranges(curves["means"][:, u], hz_t) for u in UNITS]
    edges = sorted(e for rs in ranges for r in rs for e in r if hz[0] < e < hz[-1])
    clips = args.clips or pick_clips(cfg, args.dataset, edges[0], edges[-1], args.n)
    hf_cache = cfg["paths"]["hf_cache"]
    step, seen = conv_layout(AutoConfig.from_pretrained(cfg["models"][args.model]["hf_id"],
                                                        cache_dir=str(hf_cache) if hf_cache else None))[args.layer]
    encode = sae_transforms(cfg, args.dataset, args.model, [args.layer], args.sparsity)[args.layer]
    paths = {clip.id: clip.path for clip in load_index(args.dataset, cfg)}
    for clip_id in clips:
        eg = torch.load(egemaps_frames_dir(cfg, args.dataset) / f"{clip_id}.pt", weights_only=True)
        start, end, values = eg["start"][:-1], eg["end"][:-1], eg["values"][:-1]  # as in load_aligned
        a = encode(load_frames(cfg, args.dataset, args.model, clip_id)["activations"][args.layer].float())
        units, _ = align(a, frame_centres(len(a), step, seen), start, end)
        signal = load_audio(paths[clip_id], cfg["max_duration_sec"][args.dataset])
        plot_timeline(signal, ((start + end) / 2).numpy(), to_hz(values[:, eg["names"].index(F0)]).numpy(),
                      units[:, list(UNITS)].numpy(), ranges, [float(curves["means"][:, u].max()) for u in UNITS],
                      hz, clip_id, args.model, folder / f"pitch_timeline_{clip_id}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pitch units over time in single recordings.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", default="cnn")
    parser.add_argument("--sparsity", type=int, default=99)
    parser.add_argument("--clips", nargs="+", help="Clip ids to plot; default: the n clips whose pitch crosses the most.")
    parser.add_argument("--n", type=int, default=3, help="How many clips to pick when --clips is not given.")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
