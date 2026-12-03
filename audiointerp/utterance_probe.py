"""How well every layer's mean-pooled vector predicts a clip's eGeMAPS functionals: how high the
pitch of the whole utterance is (mean F0) and how much it varies (pitch range), next to the same
for loudness. frame_correlation standardises every descriptor within each clip, so it only sees
the pitch of the moment relative to the rest of the utterance; this is the other half.

Ridge regression fitted on the training speakers, penalty chosen on the validation speakers,
scored on the test speakers, so the utterance level of children it has never heard has to be
predicted. Clips without voiced frames are left out of the pitch descriptors.

    python -m audiointerp.utterance_probe --dataset aibo --model wav2vec2-base
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from audiointerp.activations import load_pooled
from audiointerp.config import load_config
from audiointerp.data import DATASETS, split_indices
from audiointerp.egemaps import load_egemaps
from audiointerp.frame_correlation import F0
from audiointerp.plotting import FALLBACK_COLOR, save, style_axes

PITCH_COLOR = "#c0392b"
DESCRIPTORS = {  # functional: (label, color, line style)
    "F0semitoneFrom27.5Hz_sma3nz_amean": ("pitch level (mean F0)", PITCH_COLOR, "-"),
    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": ("pitch range (F0 variation)", PITCH_COLOR, ":"),
    "loudness_sma3_amean": ("loudness level", FALLBACK_COLOR, "-"),
    "loudness_sma3_stddevNorm": ("loudness range", FALLBACK_COLOR, ":"),
}
PENALTIES = [0.1, 1, 10, 100, 1000, 10000]


def ridge_r2(X, y, split):
    """Test R² of a ridge from X to y, with the penalty that does best on the validation split."""
    mu, sd = X[split["train"]].mean(dim=0), X[split["train"]].std(dim=0).clamp(min=1e-8)
    X = (X - mu) / sd
    y_mu = y[split["train"]].mean()
    gram, cross = X[split["train"]].T @ X[split["train"]], X[split["train"]].T @ (y[split["train"]] - y_mu)

    def r2(weights, part):
        residual = y[part] - y_mu - X[part] @ weights
        return 1 - residual.pow(2).sum() / (y[part] - y[part].mean()).pow(2).sum()

    fits = [torch.linalg.solve(gram + p * torch.eye(len(gram), dtype=X.dtype), cross) for p in PENALTIES]
    best = max(fits, key=lambda weights: r2(weights, split["val"]))
    return float(r2(best, split["test"]))


def main(args):
    cfg = load_config(args.config)
    pooled = load_pooled(cfg, args.dataset, args.model)
    clip_ids, names, F = load_egemaps(cfg, args.dataset)
    row_of = {clip: i for i, clip in enumerate(clip_ids)}
    rows = [row_of.get(Path(path).stem) for path in pooled["file_paths"]]
    have = torch.tensor([row is not None for row in rows])
    targets = torch.from_numpy(F[[row or 0 for row in rows]][:, [names.index(n) for n in DESCRIPTORS]])
    indices = split_indices(pooled["speakers"], args.dataset)
    layers = pooled["layer_names"]

    r2 = {name: [] for name in DESCRIPTORS}
    for layer in layers:
        X = pooled["pooled"][layer].double()
        for j, name in enumerate(DESCRIPTORS):
            keep = have & ((targets[:, 0] > 0) if name.startswith("F0") else torch.ones_like(have))
            split = {part: torch.tensor([i for i in idx if keep[i]]) for part, idx in indices.items()}
            r2[name].append(ridge_r2(X, targets[:, j], split))
        print(f"{layer:>9} " + " ".join(f"{r2[name][-1]:6.2f}" for name in DESCRIPTORS))

    out = cfg["paths"]["output_dir"] / "utterance_probe" / f"{args.dataset}_{args.model}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"layers": layers, "r2": r2}, out)
    print(f"Saved → {out}")
    within = cfg["paths"]["output_dir"] / "frame_correlation" / f"{args.dataset}_{args.model}.pt"
    plot(layers, r2, torch.load(within, weights_only=False) if within.exists() else None, args.model,
         out.with_suffix(".png"))


def plot(layers, r2, within, model, path):
    """Per layer, test R² of the utterance-level descriptors; dashed, the within-clip R² of
    frame_correlation for F0 and loudness (the moment against the rest of the utterance)."""
    fig, ax = plt.subplots(figsize=(10, 4))
    x = range(len(layers))
    for name, (label, color, style) in DESCRIPTORS.items():
        ax.plot(x, r2[name], color=color, linestyle=style, marker="o", markersize=3, label=f"utterance: {label}")
    if within is not None:
        for name, label, color in ((F0, "pitch of the moment", PITCH_COLOR), ("Loudness_sma3", "loudness of the moment", FALLBACK_COLOR)):
            values = [float(within["r2"][layer][within["names"].index(name)]) if layer in within["r2"] else float("nan")
                      for layer in layers]
            ax.plot(x, values, color=color, linestyle="--", alpha=0.5, label=f"within clip: {label}")
    ax.set_xticks(list(x), layers, rotation=45, fontsize=8)
    ax.set_ylim(min(0, min(min(v) for v in r2.values())), 1)
    ax.set_ylabel("held-out R²")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3)
    ax.set_title(f"{model}: utterance-level pitch and loudness per layer (new speakers)", loc="left", fontsize=10)
    style_axes(ax, grid="y")
    save(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Utterance-level pitch and loudness from every layer's pooled vector.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
