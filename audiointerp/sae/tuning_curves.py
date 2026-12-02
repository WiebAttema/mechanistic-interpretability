"""Tuning curves of frame SAE units against pitch: on voiced frames, the mean activation of
every unit in each F0 bin, with F0 pooled over clips (a cnn frame sees 25 ms, so it cannot
know a speaker's usual pitch). The correlation ratio (R² of the bin means) counts any shape,
r² only a straight line: a ramp has both high, a bump only the correlation ratio. With
--channels, the layer's own channels go through the same analysis as a reference.

    python -m audiointerp.sae.tuning_curves --dataset aibo --model wav2vec2-base
    python -m audiointerp.sae.tuning_curves --dataset aibo --model wav2vec2-base --channels
"""
import argparse
import sys

import matplotlib.pyplot as plt
import torch
from transformers import AutoConfig

from audiointerp.config import load_config
from audiointerp.data import DATASETS, subset_suffix
from audiointerp.frame_correlation import F0, layer_layout, load_aligned, sae_transforms
from audiointerp.plotting import FALLBACK_COLOR, model_color, save, style_axes
from audiointerp.sae.model import sae_dir


def aligned_units(cfg, dataset, model, layer, sparsity, seed=0, subset=0):
    """For every clip of the analysis subset: SAE units (frames, units), a frame being the mean
    over an eGeMAPS window as in frame_correlation; the descriptors; and which frames are voiced.
    Also the descriptor names. With sparsity None: the layer's own channels."""
    hf_cache = cfg["paths"]["hf_cache"]
    layout = layer_layout(AutoConfig.from_pretrained(cfg["models"][model]["hf_id"],
                                                    cache_dir=str(hf_cache) if hf_cache else None))
    transforms = None
    if sparsity is not None:
        transforms = sae_transforms(cfg, dataset, model, [layer], sparsity, seed)
        if not transforms:
            sys.exit(f"No {layer} frame SAE for {model} at sparsity {sparsity}, seed {seed}; "
                     "run audiointerp.sae.train_frames first.")
    names, units, egemaps, voiced = load_aligned(cfg, dataset, model, {layer: layout[layer]}, transforms, subset)
    return names, units[layer], egemaps, voiced


def voiced_units_and_f0(cfg, dataset, model, layer, sparsity, seed=0, subset=0):
    """SAE units, (voiced frames, units), and F0 in semitones and the clip each frame comes from,
    both (voiced frames,), of every clip of the analysis subset."""
    names, units, egemaps, voiced = aligned_units(cfg, dataset, model, layer, sparsity, seed, subset)
    f0 = names.index(F0)
    return (torch.cat([u[v] for u, v in zip(units, voiced)]),
            torch.cat([e[v, f0] for e, v in zip(egemaps, voiced)]),
            torch.cat([torch.full((int(v.sum()),), i) for i, v in enumerate(voiced)]))


def pitch_bins(f0, n_bins=10):
    """Which F0 bin every frame falls in, (frames,), and the median F0 of every bin in semitones,
    (n_bins,). The bins hold equal numbers of frames, so every bin mean is equally reliable."""
    edges = torch.quantile(f0, torch.linspace(0, 1, n_bins + 1))
    centres = torch.quantile(f0, (torch.arange(n_bins) + 0.5) / n_bins)
    return torch.bucketize(f0, edges[1:-1]), centres


def tuning_curves(units, f0, bin_of):
    """Per F0 bin, (bins, units): every unit's mean activation and the share of frames it fires
    on; and per unit the correlation ratio and r², both (units,)."""
    count = torch.bincount(bin_of)[:, None]
    means = torch.zeros(len(count), units.shape[1]).index_add_(0, bin_of, units) / count
    rate = torch.zeros(len(count), units.shape[1]).index_add_(0, bin_of, (units > 0).float()) / count
    centred = units - units.mean(dim=0)
    total = centred.pow(2).sum(dim=0).clamp(min=1e-12)  # dead units: 0 / tiny = 0
    ratio = (count * (means - units.mean(dim=0)).pow(2)).sum(dim=0) / total
    f = f0 - f0.mean()
    r2 = (f @ centred).pow(2) / (total * f.pow(2).sum())
    return means, rate, ratio, r2


def expected_activation(units, f0, bin_of, clip):
    """What every unit would do at every frame if it were a pure pitch detector, (frames, units):
    its tuning curve read at the frame's F0 bin. The curve comes from the other half of the clips,
    so a frame never helps predict itself (that alone gives a pure noise unit a slope near 1)."""
    half = clip % 2 == 0
    expected = torch.empty_like(units)
    for h in (half, ~half):
        expected[h] = tuning_curves(units[~h], f0[~h], bin_of[~h])[0][bin_of[h]]
    return expected


def within_clip(units, expected, clip):
    """Per unit, (units,): the share of its expected variation (its tuning curve read at every
    frame's pitch) that lies within clips rather than between them, and the slope of the unit on
    it within clips: 1 = it follows the pitch of the moment, 0 = it only differs between clips."""
    count = torch.bincount(clip).clamp(min=1)[:, None]

    def centre(x):  # every clip to mean 0
        return x - (torch.zeros(len(count), x.shape[1]).index_add_(0, clip, x) / count)[clip]

    du, dg = centre(units), centre(expected)
    share = dg.pow(2).sum(dim=0) / (expected - expected.mean(dim=0)).pow(2).sum(dim=0).clamp(min=1e-12)
    slope = (du * dg).sum(dim=0) / dg.pow(2).sum(dim=0).clamp(min=1e-12)
    return share, slope


def plot_tuning(means, rate, centres, ratio, r2, top, model, title, kind, path):
    """One panel for each of the first 20 units (or channels) in top: its mean activation and the
    share of frames it fires on (is above 0) per F0 bin, each scaled to its own maximum, against
    the bin's median F0."""
    hz = 27.5 * 2 ** (centres / 12)
    fig, axes = plt.subplots(4, 5, figsize=(12, 9), sharex=True, sharey=True)
    for ax, u in zip(axes.flat, top):
        ax.plot(hz, means[:, u] / means[:, u].abs().max(), color=model_color(model), marker="o", markersize=3,  # channels can be < 0
                label="mean activation")
        ax.plot(hz, rate[:, u] / rate[:, u].max(), color=FALLBACK_COLOR, linestyle="--", label="share of frames it fires on")
        ax.set_title(f"{kind} {u}\nη² {ratio[u]:.2f}, r²/η² {r2[u] / ratio[u]:.1f}, fires ≤ {rate[:, u].max():.0%}", fontsize=8)
        style_axes(ax, grid="both")
    for ax in axes[-1]:
        ax.set_xlabel("F0 (Hz), bin median")
    for ax in axes[:, 0]:
        ax.set_ylabel("scaled to own maximum")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(f"{model}: {title} with the most pitch dependence (η²), voiced frames", x=0.02, ha="left")
    save(fig, path)


def main(args):
    cfg = load_config(args.config)
    seed = f"_seed{args.seed}" if args.seed else ""  # as in the checkpoint name
    kind, title, suffix = (("channel", f"{args.layer} channels", "channels") if args.channels
                           else ("unit", f"{args.layer} SAE units", f"s{args.sparsity}{seed}"))
    units, f0, clip = voiced_units_and_f0(cfg, args.dataset, args.model, args.layer,
                                          None if args.channels else args.sparsity, args.seed, args.subset)
    bin_of, centres = pitch_bins(f0)
    means, rate, ratio, r2 = tuning_curves(units, f0, bin_of)
    share, slope = within_clip(units, expected_activation(units, f0, bin_of, clip), clip)
    top = ratio.argsort(descending=True)[:20].tolist()
    print(f"{args.model} {title}: {len(f0)} voiced frames, {int((units > 0).any(dim=0).sum())} live; "
          f"a {kind} that ignores pitch gets η² of about {(len(centres) - 1) / (len(f0) - 1):.4f} by chance")
    print("bin medians (Hz): " + " ".join(f"{hz:.0f}" for hz in 27.5 * 2 ** (centres / 12)))
    print(f"{kind:>7} {'η²':>5} {'r²':>5} {'r²/η²':>6} {'peak bin':>8} {'fires ≤':>7} {'within':>6} {'slope':>5}  bump")
    for u in top:
        peak = int(means[:, u].argmax())
        bump = r2[u] / ratio[u] < 0.5 and 0 < peak < len(centres) - 1  # fixed in hypotheses.md before running
        print(f"{u:>7} {ratio[u]:5.2f} {r2[u]:5.2f} {r2[u] / ratio[u]:6.2f} {peak:>8} {rate[:, u].max():7.0%} "
              f"{share[u]:6.2f} {slope[u]:5.2f}  " + ("yes" if bump else ""))
    out = sae_dir(cfg, args.dataset) / f"tuning_curves_{args.model}_{args.layer}_{suffix}{subset_suffix(args.subset)}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"means": means, "rate": rate, "centres": centres, "ratio": ratio, "r2": r2,
                "within_share": share, "within_slope": slope}, out)
    print(f"Saved → {out}")
    plot_tuning(means, rate, centres, ratio, r2, top, args.model, title, kind, out.with_suffix(".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tuning curves of frame SAE units against F0.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", default="cnn")
    parser.add_argument("--sparsity", type=int, default=99)
    parser.add_argument("--channels", action="store_true", help="The layer's own channels instead of SAE units, as reference.")
    parser.add_argument("--seed", type=int, default=0, help="Which SAE training seed to load (train_frames --seed).")
    parser.add_argument("--subset", type=int, default=0, help="Analysis subset of clips (data.analysis_clips).")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
