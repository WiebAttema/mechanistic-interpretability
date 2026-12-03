"""Where one residual dimension of wav2vec2-base gets its pitch, and how large it is. layer_0 is
built in three steps from the cnn frames: the projection (LayerNorm, linear 512 -> 768), a
positional convolution over 128 frames whose output is added to it, and a LayerNorm over the sum.
This runs those steps on the stored cnn frames of the analysis clips and reports, for every
step and every transformer layer: how dimension --dim follows F0 and loudness within clips,
which dimension follows F0 best, and how large dimension --dim is against the median dimension
(a ratio far above 1 marks one of the few very large "outlier" dimensions transformers tend to
have). The rebuilt layer_0 is checked against the stored one.

    python -m audiointerp.residual_dim --dataset aibo --model wav2vec2-base --dim 241
"""
import argparse

import matplotlib.pyplot as plt
import torch
from transformers import Wav2Vec2Model

from audiointerp.activations import load_frames
from audiointerp.config import load_config
from audiointerp.data import DATASETS, analysis_clips, subset_suffix
from audiointerp.egemaps import egemaps_frames_dir
from audiointerp.frame_correlation import (F0, align, frame_centres, layer_layout, load_egemaps, per_descriptor,
                                           within_clip_correlation)
from audiointerp.plotting import FALLBACK_COLOR, save, style_axes

LOUDNESS = "Loudness_sma3"
STEPS = ("projection", "positional conv", "sum", "layer_0 rebuilt")


@torch.no_grad()
def layer0_steps(model, cnn):
    """The intermediate results of layer_0 for one clip, each (frames, 768), from its cnn frames."""
    projected = model.feature_projection(cnn[None])[0]
    position = model.encoder.pos_conv_embed(projected)
    summed = projected + position
    return dict(zip(STEPS, (projected[0], position[0], summed[0], model.encoder.layer_norm(summed)[0])))


def main(args):
    cfg = load_config(args.config)
    hf_cache = cfg["paths"]["hf_cache"]
    model = Wav2Vec2Model.from_pretrained(cfg["models"][args.model]["hf_id"],
                                          cache_dir=str(hf_cache) if hf_cache else None).eval()
    assert not model.config.do_stable_layer_norm, "layer_0 is built differently in pre-LN wav2vec2 models"
    step, seen = layer_layout(model.config)["cnn"]
    layers = [f"layer_{k}" for k in range(model.config.num_hidden_layers + 1)]
    stages = list(STEPS) + layers
    aligned = {stage: [] for stage in stages}
    size = {stage: torch.zeros(model.config.hidden_size) for stage in stages}
    count = {stage: 0 for stage in stages}
    egemaps, voiced, mismatch = [], [], 0.0
    for clip in analysis_clips(cfg, args.dataset, args.subset):
        names, values, start, end, is_voiced = load_egemaps(egemaps_frames_dir(cfg, args.dataset) / f"{clip.id}.pt")
        acts = load_frames(cfg, args.dataset, args.model, clip.id)["activations"]
        frames = {**layer0_steps(model, acts["cnn"].float()), **{layer: acts[layer].float() for layer in layers}}
        mismatch = max(mismatch, float((frames["layer_0 rebuilt"] - frames["layer_0"]).abs().max()
                                       / frames["layer_0"].abs().max()))
        centres = frame_centres(len(acts["cnn"]), step, seen)
        for stage, x in frames.items():
            size[stage] += x.abs().sum(dim=0)
            count[stage] += len(x)
            aligned[stage].append(align(x, centres, start, end)[0])
        egemaps.append(values)
        voiced.append(is_voiced)
    print(f"{len(egemaps)} clips; rebuilt layer_0 differs from the stored one by at most "
          f"{mismatch:.1e} of its largest value (float16 storage)")

    f0, loud = names.index(F0), names.index(LOUDNESS)
    rows = {}
    print(f"{'':>16} {'dim ' + str(args.dim) + ': r F0':>13} {'r loudness':>10} {'rank for F0':>11} "
          f"{'best F0 dim':>11} {'its r':>6} {'size / median dim':>17}")
    for stage in stages:
        r = per_descriptor(within_clip_correlation, aligned[stage], egemaps, voiced, names)  # (768, 25)
        mean_size = size[stage] / count[stage]
        best = int(r[:, f0].abs().argmax())
        rank = int((r[:, f0].abs() > r[args.dim, f0].abs()).sum()) + 1
        rows[stage] = {"r_f0": float(r[args.dim, f0]), "r_loudness": float(r[args.dim, loud]), "rank": rank,
                       "best_dim": best, "best_r": float(r[best, f0]),
                       "size_ratio": float(mean_size[args.dim] / mean_size.median())}
        row = rows[stage]
        print(f"{stage:>16} {row['r_f0']:+13.2f} {row['r_loudness']:+10.2f} {rank:>11d} {best:>11d} "
              f"{row['best_r']:+6.2f} {row['size_ratio']:17.1f}")

    out = (cfg["paths"]["output_dir"] / "residual"
           / f"{args.dataset}_{args.model}_dim{args.dim}{subset_suffix(args.subset)}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"dim": args.dim, "stages": stages, "rows": rows, "mismatch": mismatch}, out)
    print(f"Saved → {out}")
    plot(stages, rows, args.dim, args.model, out.with_suffix(".png"))


def plot(stages, rows, dim, model, path):
    """Left: within-clip r of the dimension with F0 and loudness per step and layer, and the r of
    the best F0 dimension there. Right: how large the dimension is against the median dimension."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [2, 1]})
    x = range(len(stages))
    ax = axes[0]
    ax.plot(x, [abs(rows[s]["best_r"]) for s in stages], color="#c0392b", linestyle=":", marker="o", markersize=3,
            label="best F0 dimension (|r|)")
    ax.plot(x, [rows[s]["r_f0"] for s in stages], color="#c0392b", marker="o", label=f"dim {dim}: r with F0")
    ax.plot(x, [rows[s]["r_loudness"] for s in stages], color=FALLBACK_COLOR, marker="o", label=f"dim {dim}: r with loudness")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.axvline(len(STEPS) - 0.5, color=FALLBACK_COLOR, linewidth=0.8, linestyle="--")
    ax.set_ylabel("within-clip r")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    ax.plot(x, [rows[s]["size_ratio"] for s in stages], color="#c0392b", marker="o")
    ax.set_yscale("log")
    ax.set_ylabel(f"mean |value| of dim {dim}\n/ that of the median dimension")
    for ax in axes:
        ax.set_xticks(list(x), stages, rotation=60, fontsize=8, ha="right")
        style_axes(ax, grid="y")
    fig.suptitle(f"{model}: residual dimension {dim} from the projection to layer 12 (left of the dashed line: "
                 "inside layer_0)", x=0.02, ha="left", fontsize=10)
    save(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Where one residual dimension gets its pitch, and how large it is.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dim", type=int, default=241)
    parser.add_argument("--subset", type=int, default=0, help="Analysis subset of clips (data.analysis_clips).")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
