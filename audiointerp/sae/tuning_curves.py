"""Tuning curves of frame SAE units against pitch: on voiced frames, the mean activation of
every unit in each F0 bin, with F0 pooled over clips (a cnn frame sees 25 ms, so it cannot
know a speaker's usual pitch). The correlation ratio (R² of the bin means) counts any shape,
r² only a straight line: a ramp has both high, a bump only the correlation ratio.

    python -m audiointerp.sae.tuning_curves --dataset aibo --model wav2vec2-base
"""
import argparse
import sys

import matplotlib.pyplot as plt
import torch
from transformers import AutoConfig

from audiointerp.config import load_config
from audiointerp.data import DATASETS
from audiointerp.frame_correlation import F0, conv_layout, load_aligned, sae_transforms
from audiointerp.plotting import FALLBACK_COLOR, model_color, save, style_axes
from audiointerp.sae.model import sae_dir


def voiced_units_and_f0(cfg, dataset, model, layer, sparsity):
    """SAE units, (voiced frames, units), and F0 in semitones, (voiced frames,), of every clip
    with per-frame eGeMAPS; a frame is the mean over an eGeMAPS window, as in frame_correlation."""
    hf_cache = cfg["paths"]["hf_cache"]
    layout = conv_layout(AutoConfig.from_pretrained(cfg["models"][model]["hf_id"],
                                                    cache_dir=str(hf_cache) if hf_cache else None))
    transforms = sae_transforms(cfg, dataset, model, [layer], sparsity)
    if not transforms:
        sys.exit(f"No {layer} frame SAE for {model} at sparsity {sparsity}; run audiointerp.sae.train_frames first.")
    names, units, egemaps, voiced = load_aligned(cfg, dataset, model, {layer: layout[layer]}, transforms)
    f0 = names.index(F0)
    return (torch.cat([u[v] for u, v in zip(units[layer], voiced)]),
            torch.cat([e[v, f0] for e, v in zip(egemaps, voiced)]))


def tuning_curves(units, f0, n_bins=10):
    """Per F0 bin, (n_bins, units): every unit's mean activation and the share of frames it
    fires on; the median F0 of every bin in semitones, (n_bins,); and per unit the correlation
    ratio and r², both (units,). The bins hold equal numbers of frames, so every bin mean is
    equally reliable."""
    edges = torch.quantile(f0, torch.linspace(0, 1, n_bins + 1))
    centres = torch.quantile(f0, (torch.arange(n_bins) + 0.5) / n_bins)
    bin_of = torch.bucketize(f0, edges[1:-1])  # which bin each frame falls in, 0 to n_bins - 1
    count = torch.bincount(bin_of, minlength=n_bins)[:, None]
    means = torch.zeros(n_bins, units.shape[1]).index_add_(0, bin_of, units) / count
    rate = torch.zeros(n_bins, units.shape[1]).index_add_(0, bin_of, (units > 0).float()) / count
    centred = units - units.mean(dim=0)
    total = centred.pow(2).sum(dim=0).clamp(min=1e-12)  # dead units: 0 / tiny = 0
    ratio = (count * (means - units.mean(dim=0)).pow(2)).sum(dim=0) / total
    f = f0 - f0.mean()
    r2 = (f @ centred).pow(2) / (total * f.pow(2).sum())
    return means, rate, centres, ratio, r2


def plot_tuning(means, rate, centres, ratio, r2, top, model, path):
    """One panel for each of the first 20 units in top: its mean activation and the share of
    frames it fires on per F0 bin, each scaled to its own maximum, against the bin's median F0."""
    hz = 27.5 * 2 ** (centres / 12)
    fig, axes = plt.subplots(4, 5, figsize=(12, 9), sharex=True, sharey=True)
    for ax, u in zip(axes.flat, top):
        ax.plot(hz, means[:, u] / means[:, u].max(), color=model_color(model), marker="o", markersize=3,
                label="mean activation")
        ax.plot(hz, rate[:, u] / rate[:, u].max(), color=FALLBACK_COLOR, linestyle="--", label="share of frames it fires on")
        ax.set_title(f"unit {u}\nη² {ratio[u]:.2f}, r²/η² {r2[u] / ratio[u]:.1f}, fires ≤ {rate[:, u].max():.0%}", fontsize=8)
        style_axes(ax, grid="both")
    for ax in axes[-1]:
        ax.set_xlabel("F0 (Hz), bin median")
    for ax in axes[:, 0]:
        ax.set_ylabel("scaled to own maximum")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(f"{model}: cnn SAE units with the most pitch dependence (η²), voiced frames", x=0.02, ha="left")
    save(fig, path)


def main(args):
    cfg = load_config(args.config)
    units, f0 = voiced_units_and_f0(cfg, args.dataset, args.model, args.layer, args.sparsity)
    means, rate, centres, ratio, r2 = tuning_curves(units, f0)
    top = ratio.argsort(descending=True)[:20].tolist()
    print(f"{args.model} {args.layer}: {len(f0)} voiced frames, {int((units > 0).any(dim=0).sum())} live units; "
          f"a unit that ignores pitch gets η² of about {(len(centres) - 1) / (len(f0) - 1):.4f} by chance")
    print("bin medians (Hz): " + " ".join(f"{hz:.0f}" for hz in 27.5 * 2 ** (centres / 12)))
    print(f"{'unit':>5} {'η²':>5} {'r²':>5} {'r²/η²':>6} {'peak bin':>8} {'fires ≤':>7}  bump")
    for u in top:
        peak = int(means[:, u].argmax())
        bump = r2[u] / ratio[u] < 0.5 and 0 < peak < len(centres) - 1  # fixed in hypotheses.md before running
        print(f"{u:>5} {ratio[u]:5.2f} {r2[u]:5.2f} {r2[u] / ratio[u]:6.2f} {peak:>8} {rate[:, u].max():7.0%}  "
              + ("yes" if bump else ""))
    out = sae_dir(cfg, args.dataset) / f"tuning_curves_{args.model}_{args.layer}_s{args.sparsity}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"means": means, "rate": rate, "centres": centres, "ratio": ratio, "r2": r2}, out)
    print(f"Saved → {out}")
    plot_tuning(means, rate, centres, ratio, r2, top, args.model, out.with_suffix(".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tuning curves of frame SAE units against F0.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", default="cnn")
    parser.add_argument("--sparsity", type=int, default=99)
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
