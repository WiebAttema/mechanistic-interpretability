"""Summary figures of the pitch units, from saved results, so they run locally:
- why pitch: how many units the section 8 readout needs per descriptor, SAE units vs channels;
- the SAE units and the cnn channels that depend most on pitch (η²), side by side as heatmaps;
- a zoom on three example units (low, middle, high pitch) and one channel for comparison;
- the pitch range in which each of the top 20 units is on;
- pitch dependence by rank: a lot in a few units vs a little in many channels.
Needs the tuning curves of sae/tuning_curves.py (run once without and once with --channels) and,
for the first figure, the result of sae/disentangle_frames.py.

    python -m audiointerp.sae.pitch_figure --dataset aibo --model wav2vec2-base
"""
import argparse

import matplotlib.pyplot as plt
import torch

from audiointerp.config import load_config
from audiointerp.data import DATASETS
from audiointerp.plotting import model_color, save, style_axes
from audiointerp.sae.model import sae_dir

CHANNEL_COLOR = "#eb6834"  # second categorical slot; no model uses it
TWIN_COLOR = "#1baf7a"  # third categorical slot
TWINS = ((3698, 513), (355, 3770))  # seed 0 and seed 1 units with nearly the same tuning curve (notes section 9, step 9)
ZOOM_UNITS = {3529: "low pitch switch", 3521: "middle window", 355: "high pitch switch"}
ZOOM_CHANNEL = 192  # the rising channel with the most pitch dependence
DESCRIPTORS = {"Loudness_sma3": "loudness", "alphaRatio_sma3": "alpha ratio", "hammarbergIndex_sma3": "Hammarberg index",
               "mfcc1_sma3": "MFCC 1", "F0semitoneFrom27.5Hz_sma3nz": "pitch (F0)"}


def on_ranges(curve, hz):
    """Where a tuning curve is at least half of its maximum: a list of (from, to) in Hz, read with
    a straight line between the bin medians. A range that reaches the lowest or highest bin
    ends at that bin's median, the edge of what the data shows."""
    c, hz = (curve / curve.abs().max()).tolist(), hz.tolist()
    ranges, start = [], hz[0] if c[0] >= 0.5 else None
    for i in range(len(c) - 1):
        a, b = c[i] - 0.5, c[i + 1] - 0.5
        if (a < 0) != (b < 0):
            cross = hz[i] + a / (a - b) * (hz[i + 1] - hz[i])
            if start is None:
                start = cross
            else:
                ranges.append((start, cross))
                start = None
    if start is not None:
        ranges.append((start, hz[-1]))
    return ranges


def sorted_by_pitch(curves, hz, n):
    """The tuning curves of the top n by η², (n, bins), each scaled to run from 0 to 1, sorted by
    the pitch they prefer (the curve's centre of mass in Hz); and their ids in that order."""
    top = curves["ratio"].argsort(descending=True)[:n]
    m = curves["means"][:, top].T
    low, high = m.min(dim=1, keepdim=True).values, m.max(dim=1, keepdim=True).values
    m = (m - low) / (high - low)
    order = ((m * hz).sum(dim=1) / m.sum(dim=1)).argsort()
    return m[order], top[order]


def plot_effective(scores, names, rows, model, path):
    """Per descriptor, how many units the section 8 readout spreads its weight over (effective
    number), for the cnn channels and for the SAE units, with the readout's R²."""
    effective, r2 = rows.index("effective"), rows.index("r2")
    y = torch.arange(len(DESCRIPTORS)).float()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for offset, kind, label, color in ((-0.2, "channels", "512 cnn channels", CHANNEL_COLOR),
                                       (0.2, "units", "4,096 SAE units", model_color(model))):
        values = [float(scores["cnn"][kind][effective, names.index(d)]) for d in DESCRIPTORS]
        fits = [float(scores["cnn"][kind][r2, names.index(d)]) for d in DESCRIPTORS]
        ax.barh(y + offset, values, height=0.38, color=color, label=label)
        for yi, v, f in zip(y + offset, values, fits):
            ax.annotate(f"{v:.0f}  (R² {f:.2f})", (v, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(y, list(DESCRIPTORS.values()))
    ax.invert_yaxis()
    ax.set_xlim(0, 500)
    ax.set_xlabel("number of units the readout needs (effective number)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_axes(ax, grid="x")
    save(fig, path)


def plot_units_vs_channels(units, channels, path, n=20):
    """Two heatmaps, the top n units and the top n channels by η²: one row per unit, its mean
    activation per F0 bin scaled to its own range, rows sorted by preferred pitch."""
    hz = 27.5 * 2 ** (units["centres"] / 12)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, curves, kind in zip(axes, (units, channels), ("SAE unit", "cnn channel")):
        m, ids = sorted_by_pitch(curves, hz, n)
        im = ax.imshow(m, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(hz)), [f"{h:.0f}" for h in hz], fontsize=7)
        ax.set_yticks(range(n), ids.tolist(), fontsize=7)
        ax.set_xlabel("F0 bin (median Hz)")
        ax.set_ylabel(kind)
        ax.set_title(f"{n} {kind}s with the most pitch dependence", fontsize=10)
    fig.colorbar(im, ax=axes[1], label="mean activation, scaled to its own range")
    save(fig, path)


def plot_zoom(units, channels, model, path):
    """One panel per example unit and the example channel: its mean activation per F0 bin, not
    scaled, with the share of frames on which it is above 0 written at every point."""
    hz = 27.5 * 2 ** (units["centres"] / 12)
    examples = [(units, u, f"unit {u}: {name}") for u, name in ZOOM_UNITS.items()]
    examples.append((channels, ZOOM_CHANNEL, f"channel {ZOOM_CHANNEL}: for comparison"))
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6), sharex=True)
    for ax, (curves, i, title) in zip(axes.flat, examples):
        mean, rate = curves["means"][:, i], curves["rate"][:, i]
        ax.axhline(0, color="black", linewidth=0.8)
        ax.plot(hz, mean, color=model_color(model), marker="o", markersize=4)
        for h, m, r in zip(hz.tolist(), mean.tolist(), rate.tolist()):
            ax.annotate(f"{r:.0%}", (h, m), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7,
                        color="#52514e")
        ax.set_title(title, fontsize=10)
        ax.margins(y=0.15)
        style_axes(ax, grid="both")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean activation")
    fig.supxlabel("F0 (Hz), median of each pitch group\nnumbers: share of frames on which it is above 0", fontsize=9)
    save(fig, path)


def plot_ranges(units, model, path, n=20):
    """One row per top n unit, in the heatmap's order: a bar over the pitch range in which the
    unit is on (at least half of its maximum)."""
    hz = 27.5 * 2 ** (units["centres"] / 12)
    _, ids = sorted_by_pitch(units, hz, n)
    fig, ax = plt.subplots(figsize=(7, 5))
    for row, u in enumerate(ids.tolist()):
        for a, b in on_ranges(units["means"][:, u], hz):
            ax.plot([a, b], [row, row], color=model_color(model), linewidth=7, solid_capstyle="butt")
    for h, text in ((hz[0], "lowest group"), (hz[-1], "highest group")):
        ax.axvline(h, color="#52514e", linewidth=0.8, linestyle=":")
        ax.annotate(text, (h, -0.8), ha="center", fontsize=7, color="#52514e")
    ax.set_yticks(range(n), ids.tolist(), fontsize=7)
    ax.set_ylim(n - 0.5, -1.4)
    ax.set_xlim(180, 420)
    ax.set_xlabel("F0 (Hz)")
    ax.set_ylabel("SAE unit")
    ax.set_title(f"Where each of the {n} pitch units is on (above half of its maximum)", fontsize=10)
    style_axes(ax, grid="x")
    save(fig, path)


def plot_spread(units, channels, model, path, n=200, line=0.1):
    """η² of the top n units and of the top n channels, by rank, with how many of each pass line."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for curves, label, color in ((units, "SAE units", model_color(model)), (channels, "cnn channels", CHANNEL_COLOR)):
        ratio = curves["ratio"].sort(descending=True).values[:n]
        ax.plot(range(1, n + 1), ratio, color=color, linewidth=2,
                label=f"{label}: {int((curves['ratio'] > line).sum())} above {line}")
    ax.axhline(line, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlim(0, n)
    ax.set_ylim(0, None)
    ax.set_xlabel("rank, most pitch dependent first")
    ax.set_ylabel("pitch dependence (η²)")
    ax.legend(frameon=False, fontsize=9)
    style_axes(ax)
    save(fig, path)


def plot_robustness(seed0, seed1, channels, random_units, random_channels, model, path, n=200):
    """Left: the twin units of two SAEs trained from different random starts, as the share of
    frames they are on per F0 bin. Right: η² by rank of the SAE units and the channels, for the
    trained CNN and for the same CNN with untrained random weights."""
    hz = 27.5 * 2 ** (seed0["centres"] / 12)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (u0, u1), color in zip(TWINS, (model_color(model), TWIN_COLOR)):
        axes[0].plot(hz, 100 * seed0["rate"][:, u0], color=color, marker="o", markersize=4, label=f"unit {u0}, first SAE")
        axes[0].plot(hz, 100 * seed1["rate"][:, u1], color=color, marker="s", markersize=4, linestyle="--",
                     label=f"unit {u1}, second SAE")
    axes[0].set_xlabel("F0 (Hz), bin median")
    axes[0].set_ylabel("share of frames it is on (%)")
    axes[0].set_title("Two SAEs from different random starts find the same detectors", fontsize=10)
    for curves, label, color, style in ((seed0, "SAE units, trained CNN", model_color(model), "-"),
                                        (channels, "channels, trained CNN", CHANNEL_COLOR, "-"),
                                        (random_units, "SAE units, untrained CNN", model_color(model), "--"),
                                        (random_channels, "channels, untrained CNN", CHANNEL_COLOR, "--")):
        axes[1].plot(range(1, n + 1), curves["ratio"].sort(descending=True).values[:n], color=color, linestyle=style,
                     linewidth=2, label=label)
    axes[1].set_xlim(0, n)
    axes[1].set_ylim(0, None)
    axes[1].set_xlabel("rank, most pitch dependent first")
    axes[1].set_ylabel("pitch dependence (η²)")
    axes[1].set_title("An untrained CNN has almost no pitch to find", fontsize=10)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        style_axes(ax, grid="both")
    save(fig, path)


def main(args):
    cfg = load_config(args.config)
    folder = sae_dir(cfg, args.dataset)
    tag = f"{args.model}_{args.layer}_s{args.sparsity}"
    units = torch.load(folder / f"tuning_curves_{tag}.pt", weights_only=True)
    channels = torch.load(folder / f"tuning_curves_{args.model}_{args.layer}_channels.pt", weights_only=True)
    disentangle = folder / f"disentangle_frames_{args.model}_s{args.sparsity}.pt"
    if disentangle.exists():
        d = torch.load(disentangle, weights_only=False)
        plot_effective(d["scores"], d["names"], d["rows"], args.model, folder / f"pitch_why_{tag}.png")
    plot_units_vs_channels(units, channels, folder / f"pitch_units_vs_channels_{tag}.png")
    plot_zoom(units, channels, args.model, folder / f"pitch_units_zoom_{tag}.png")
    plot_ranges(units, args.model, folder / f"pitch_ranges_{tag}.png")
    plot_spread(units, channels, args.model, folder / f"pitch_spread_{tag}.png")
    seed1 = folder / f"tuning_curves_{tag}_seed1.pt"
    random = f"tuning_curves_{args.model}-random_{args.layer}"
    if seed1.exists() and (folder / f"{random}_s{args.sparsity}.pt").exists():
        plot_robustness(units, torch.load(seed1, weights_only=True), channels,
                        torch.load(folder / f"{random}_s{args.sparsity}.pt", weights_only=True),
                        torch.load(folder / f"{random}_channels.pt", weights_only=True), args.model,
                        folder / f"pitch_robustness_{tag}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summary figures of the pitch units of a frame SAE.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", default="cnn")
    parser.add_argument("--sparsity", type=int, default=99)
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
