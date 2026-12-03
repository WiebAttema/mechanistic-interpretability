"""Does wav2vec2 use the pitch it carries? Part of the residual stream is replaced by its average
value (over the analysis clips' frames) at --at: layer_0, the input to the first block, or all,
after every layer so that no layer can write it back. Two kinds of runs:
- default: one dimension, --dim, against --controls random dimensions whose spread at the
  replaced layer is among the 50 closest to that of --dim, each replaced on its own;
- --subspace pitch (or loudness, for comparison): everything a linear probe can read F0 (or
  loudness) from. A probe direction is fitted, projected out, and the next one fitted, until a
  held-out probe reads less than R² 0.05 (iterative nullspace projection). It is fitted on the other analysis subset, so it is never
  tested on the clips it was fitted on. Controls: as many directions drawn uniformly at random;
  k of them take out k/768 of the variance on average, about what the pitch subspace takes out
  (both shares are printed). Directions shaped like the data would take out far more and do
  damage for reasons that have nothing to do with pitch.
The model then runs on, and every run is compared with the normal one:
- how well pitch and loudness can still be read from all dimensions of every layer (held-out
  within-clip R², as in frame_correlation), on the analysis clips;
- how far every layer moves (share of its variance, as in sae/splice.py);
- with --emotion, emotion recognition: linear probes trained on the normal pooled vectors of the
  training speakers (pooled.pt), tested on the test speakers' pooled vectors of every run.

    python -m audiointerp.ablate_dim --dataset aibo --model wav2vec2-base --dim 241 --at layer_0 --emotion
    python -m audiointerp.ablate_dim --dataset aibo --model wav2vec2-base --subspace pitch --at layer_0 --emotion
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from audiointerp.activations import load_frames, load_pooled
from audiointerp.config import load_config
from audiointerp.data import DATASETS, analysis_clips, load_audio, split_indices, subset_suffix
from audiointerp.egemaps import egemaps_frames_dir
from audiointerp.encoders import load_encoder
from audiointerp.frame_correlation import F0, align, frame_centres, heldout_r2, layer_layout, load_egemaps, per_descriptor
from audiointerp.plotting import FALLBACK_COLOR, save, style_axes
from audiointerp.probes import LinearProbe, balanced_class_weights, predict, train_probe, uar, zscore_stats
from audiointerp.utils import pick_device

LOUDNESS = "Loudness_sma3"
TARGETS = {"pitch": F0, "loudness": LOUDNESS}


def layer_stats(cfg, dataset, model, clips, layers):
    """Per layer, the mean and standard deviation of every dimension over the clips' frames."""
    total = {layer: 0 for layer in layers}
    sums, squares = {}, {}
    for clip in clips:
        acts = load_frames(cfg, dataset, model, clip.id)["activations"]
        for layer in layers:
            x = acts[layer].double()
            sums[layer] = sums.get(layer, 0) + x.sum(dim=0)
            squares[layer] = squares.get(layer, 0) + x.pow(2).sum(dim=0)
            total[layer] += len(x)
    mean = {layer: (sums[layer] / total[layer]).float() for layer in layers}
    sd = {layer: (squares[layer] / total[layer] - (sums[layer] / total[layer]) ** 2).clamp(min=0).sqrt().float()
          for layer in layers}
    return mean, sd


def descriptor_frames(cfg, dataset, model, layers, clips, step, seen, descriptor):
    """Per layer, the frames of every clip (eGeMAPS windows, centred within the clip; voiced frames
    only for an nz descriptor such as F0) and the descriptor (also centred), as lists of tensors;
    clips with fewer than 3 such frames are skipped."""
    xs, ys = {layer: [] for layer in layers}, []
    for clip in clips:
        names, values, start, end, voiced = load_egemaps(egemaps_frames_dir(cfg, dataset) / f"{clip.id}.pt")
        keep = voiced if descriptor.endswith("nz") else torch.ones_like(voiced)
        if keep.sum() < 3:
            continue
        acts = load_frames(cfg, dataset, model, clip.id)["activations"]
        centres = frame_centres(len(acts["cnn"]), step, seen)
        y = values[keep, names.index(descriptor)].double()
        ys.append(y - y.mean())
        for layer in layers:
            x = align(acts[layer].float(), centres, start, end)[0][keep].double()
            xs[layer].append(x - x.mean(dim=0))
    return xs, ys


def readout_subspace(xs, ys, max_directions=100, stop=0.05, penalty=0.01):
    """Orthonormal directions, (dim, k), in the space of the raw activations: a ridge readout of the
    descriptor is fitted, its direction projected out, and so on, until the held-out R² (folds by clip, as in
    frame_correlation) drops below stop. Also the R² before every step."""
    X, y = torch.cat(xs), torch.cat(ys)
    sd = X.std(dim=0).clamp(min=1e-8)
    Q = torch.zeros(X.shape[1], 0, dtype=X.dtype)
    r2s = []
    for _ in range(max_directions):
        r2s.append(float(heldout_r2([x - (x @ Q) @ Q.T for x in xs], [f[:, None] for f in ys])[0]))
        if r2s[-1] < stop:
            break
        Z = (X - (X @ Q) @ Q.T) / sd
        w = torch.linalg.solve(Z.T @ Z + penalty * len(Z) * torch.eye(len(sd), dtype=X.dtype), Z.T @ y) / sd
        w = w - Q @ (Q.T @ w)
        Q = torch.cat([Q, (w / w.norm())[:, None]], dim=1)
    return Q.float(), r2s


def random_subspace(dim, k, seed):
    """k orthonormal directions drawn uniformly at random."""
    g = torch.randn(dim, k, generator=torch.Generator().manual_seed(seed))
    return torch.linalg.qr(g)[0]


def removed_share(xs, Q):
    """Share of the (within-clip) variance of the frames that lies in the subspace."""
    X = torch.cat(xs).float()
    return float((X @ Q).pow(2).sum() / X.pow(2).sum())


def replace_dims(mean, dims):
    def edit(h, layer):
        h[..., dims] = mean[layer][dims].to(h)
        return h
    return edit


def replace_subspace(mean, bases):
    def edit(h, layer):
        Q, m = bases[layer].to(h), mean[layer].to(h)
        return h - ((h - m) @ Q) @ Q.T
    return edit


def install_hooks(encoder, layers, state):
    """Hooks that apply state["edit"] to every layer in state["at"]. In wav2vec2-base layer_0 is
    the output of the encoder's LayerNorm and layer_k that of block k."""
    model = encoder.model.encoder
    for layer, module in zip(layers, [model.layer_norm] + list(model.layers)):
        def hook(_module, _inputs, output, layer=layer):
            if state["edit"] is None or layer not in state["at"]:
                return output
            h = state["edit"]((output[0] if isinstance(output, tuple) else output).clone(), layer)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        module.register_forward_hook(hook)


def emotion_probes(cfg, dataset, model, probe_layers, device):
    """A linear probe per layer, trained on the normal pooled vectors of the training speakers and
    chosen on the validation speakers; with the z-score statistics and the test split."""
    pooled = load_pooled(cfg, dataset, model)
    split = split_indices(pooled["speakers"], dataset)
    y = pooled["labels"]
    n_classes = len(pooled["label_names"])
    weights = balanced_class_weights(y[split["train"]], n_classes)
    probes = {}
    for layer in probe_layers:
        X = pooled["pooled"][layer].float()
        mu, sd = zscore_stats(X[split["train"]])
        torch.manual_seed(0)
        probe, _ = train_probe(LinearProbe(X.shape[1], n_classes), (X[split["train"]] - mu) / sd, y[split["train"]],
                               (X[split["val"]] - mu) / sd, y[split["val"]], weights, device)
        probes[layer] = (probe, mu, sd)
    return probes, split["test"], y, pooled["file_paths"]


def subspace_runs(cfg, args, layers, at, mean, step, seen):
    """The descriptor's subspace and the random controls per replaced layer, fitted on the other subset."""
    try:
        fit_clips = analysis_clips(cfg, args.dataset, 1 if args.subset == 0 else 0)
    except ValueError:
        fit_clips = analysis_clips(cfg, args.dataset, args.subset)
        print("warning: no other analysis subset; the subspace is fitted on the clips it is tested on")
    xs, ys = descriptor_frames(cfg, args.dataset, args.model, [layer for layer in layers if layer in at],
                               fit_clips, step, seen, TARGETS[args.subspace])
    bases, controls, info = {}, [{} for _ in range(args.controls)], {}
    for layer in xs:
        bases[layer], r2s = readout_subspace(xs[layer], ys, max_directions=args.max_directions)
        k = bases[layer].shape[1]
        for c in range(args.controls):
            controls[c][layer] = random_subspace(bases[layer].shape[0], k, seed=c)
        info[layer] = {"directions": k, "r2": r2s, "removed": removed_share(xs[layer], bases[layer]),
                       "removed_random": float(np.mean([removed_share(xs[layer], q[layer]) for q in controls]))}
        print(f"{layer}: {k} {args.subspace} directions, held-out R² {r2s[0]:.2f} -> {r2s[-1]:.2f}; share of variance "
              f"removed: {args.subspace} {info[layer]['removed']:.3f}, random {info[layer]['removed_random']:.3f}")
    runs = {"normal": None, f"{args.subspace} subspace": replace_subspace(mean, bases),
            **{f"random {c}": replace_subspace(mean, q) for c, q in enumerate(controls)}}
    return runs, info


def dim_runs(args, at, mean, sd):
    where = "layer_0" if args.at == "all" else args.at
    similar = [int(d) for d in (sd[where] - sd[where][args.dim]).abs().argsort() if int(d) != args.dim][:50]
    controls = np.random.RandomState(0).choice(similar, args.controls, replace=False).tolist()
    print(f"dim {args.dim} sd {float(sd[where][args.dim]):.3f}, controls {controls} "
          f"sd {[round(float(sd[where][d]), 3) for d in controls]}")
    runs = {"normal": None, f"dim {args.dim}": replace_dims(mean, [args.dim]),
            **{f"control {d}": replace_dims(mean, [d]) for d in controls}}
    return runs, {"controls": controls}


def main(args):
    cfg = load_config(args.config)
    device = pick_device()
    hf_cache = cfg["paths"]["hf_cache"]
    encoder = load_encoder(cfg["models"][args.model], device, cache_dir=str(hf_cache) if hf_cache else None)
    config = encoder.model.config
    assert not config.do_stable_layer_norm, "the hook points assume a post-LN wav2vec2 such as wav2vec2-base"
    layers = [f"layer_{k}" for k in range(config.num_hidden_layers + 1)]
    step, seen = layer_layout(config)["cnn"]
    clips = analysis_clips(cfg, args.dataset, args.subset)
    mean, sd = layer_stats(cfg, args.dataset, args.model, clips, layers)
    at = set(layers) if args.at == "all" else {args.at}
    print(f"replacing at {args.at}")
    runs, info = subspace_runs(cfg, args, layers, at, mean, step, seen) if args.subspace else dim_runs(args, at, mean, sd)
    state = {"at": at, "edit": None}
    install_hooks(encoder, layers, state)

    # pitch and loudness read-out, and how far each layer moves, on the analysis clips
    egemaps, voiced, windows = [], [], []
    for clip in clips:
        names, values, start, end, is_voiced = load_egemaps(egemaps_frames_dir(cfg, args.dataset) / f"{clip.id}.pt")
        egemaps.append(values)
        voiced.append(is_voiced)
        windows.append((start, end))
    max_duration = cfg["max_duration_sec"][args.dataset]
    results, normal_aligned = {}, None
    for run, edit in runs.items():
        state["edit"] = edit
        aligned = {layer: [] for layer in layers}
        for clip, (start, end) in zip(clips, windows):
            acts = encoder(load_audio(clip.path, max_duration))
            centres = frame_centres(len(acts["cnn"]), step, seen)
            for layer in layers:
                aligned[layer].append(align(acts[layer], centres, start, end)[0])
        r2 = {layer: per_descriptor(heldout_r2, aligned[layer], egemaps, voiced, names) for layer in layers}
        results[run] = {"f0": [float(r2[layer][names.index(F0)]) for layer in layers],
                        "loudness": [float(r2[layer][names.index(LOUDNESS)]) for layer in layers]}
        if normal_aligned is None:
            normal_aligned = aligned
        else:
            results[run]["moved"] = []
            for layer in layers:
                a, b = torch.cat(normal_aligned[layer]), torch.cat(aligned[layer])
                results[run]["moved"].append(float((b - a).pow(2).sum() / (a - a.mean(dim=0)).pow(2).sum()))
        print(f"{run:>14}  F0 R² " + " ".join(f"{v:.2f}" for v in results[run]["f0"]))
        print(f"{'':>14}  loud R² " + " ".join(f"{v:.2f}" for v in results[run]["loudness"]))
        if "moved" in results[run]:
            print(f"{'':>14}  moved " + " ".join(f"{v:.3f}" for v in results[run]["moved"]))

    # emotion recognition on the test speakers
    if args.emotion:
        probes, test, y, paths = emotion_probes(cfg, args.dataset, args.model, args.probe_layers, device)
        for run, edit in runs.items():
            state["edit"] = edit
            pooled = {layer: [] for layer in args.probe_layers}
            for i in test:
                acts = encoder(load_audio(paths[i], max_duration))
                for layer in args.probe_layers:
                    pooled[layer].append(acts[layer].mean(dim=0))
            results[run]["uar"] = {}
            for layer, (probe, mu, sd_) in probes.items():
                X = (torch.stack(pooled[layer]) - mu) / sd_
                results[run]["uar"][layer] = float(uar(y[test].numpy(), predict(probe, X, device)))
            print(f"{run:>14}  test UAR " + " ".join(f"{layer} {v:.3f}" for layer, v in results[run]["uar"].items()))

    what = f"{args.subspace}_subspace" if args.subspace else f"dim{args.dim}"
    if args.subspace and args.max_directions != 100:  # keep the full-size result's name
        what += f"_max{args.max_directions}"
    out = (cfg["paths"]["output_dir"] / "residual"
           / f"ablate_{args.dataset}_{args.model}_{what}_at_{args.at}{subset_suffix(args.subset)}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"what": what, "at": args.at, "info": info, "layers": layers, "results": results}, out)
    print(f"Saved → {out}")
    plot(layers, results, args, what, out.with_suffix(".png"))


def plot(layers, results, args, what, path):
    """F0 and loudness read-out per layer for the normal run, the replaced part (red) and the
    controls (grey); with --emotion a third panel with test UAR per probe layer."""
    panels = ["f0", "loudness"] + (["uar"] if args.emotion else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8))
    x = range(len(layers))
    for ax, key in zip(axes, panels):
        for run, res in results.items():
            color, width, label = (("black", 2, "normal") if run == "normal" else
                                   ("#c0392b", 2, run) if run.startswith(("dim", *TARGETS)) else (FALLBACK_COLOR, 1, None))
            if key == "uar":
                ax.plot(range(len(args.probe_layers)), [res["uar"][l] for l in args.probe_layers], color=color,
                        linewidth=width, marker="o", label=label)
            else:
                ax.plot(x, res[key], color=color, linewidth=width, marker="o", markersize=3, label=label)
        if key == "uar":
            ax.set_xticks(range(len(args.probe_layers)), args.probe_layers)
            ax.set_ylabel("emotion test UAR")
        else:
            ax.set_xticks(list(x), [layer.replace("layer_", "") for layer in layers])
            ax.set_xlabel("layer")
            ax.set_ylabel(f"held-out R² of {'F0' if key == 'f0' else 'loudness'}")
        style_axes(ax, grid="y")
    axes[0].legend(frameon=False, fontsize=8, title="grey: controls", title_fontsize=8)
    removed = f"the {args.subspace} subspace" if args.subspace else f"dimension {args.dim}"
    fig.suptitle(f"{args.model}: {removed} replaced by its mean at {args.at}", x=0.02, ha="left", fontsize=10)
    save(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replace part of the residual stream by its mean and see what changes.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dim", type=int, default=241)
    parser.add_argument("--subspace", choices=TARGETS,
                        help="Replace everything a linear probe reads this descriptor from, instead of one dimension.")
    parser.add_argument("--max-directions", type=int, default=100,
                        help="--subspace: remove at most this many directions, e.g. 31 to match the pitch subspace's size.")
    parser.add_argument("--at", default="layer_0", help="layer_k, or all (after every layer).")
    parser.add_argument("--controls", type=int, default=5, help="How many control dimensions or random subspaces.")
    parser.add_argument("--emotion", action="store_true", help="Also test emotion probes on the test speakers (slow).")
    parser.add_argument("--probe-layers", nargs="+", default=["layer_6", "layer_12"])
    parser.add_argument("--subset", type=int, default=0, help="Analysis subset of clips (data.analysis_clips).")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
