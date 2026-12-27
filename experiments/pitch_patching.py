"""Does a real pitch change in the audio reach the emotion model's outputs through its pitch subspace?

Per test clip, the model runs on the audio resynthesised unchanged (x1) and on a changed version v
(VERSIONS: the melody flattened or doubled, the level 4 semitones down or up). Resynthesis keeps the
timing, so the frames line up one to one. Then the model runs on x1 again with only one part of its
layer_0 frames swapped for v's (activation patching): h1 + (hv - h1) S S^T for a subspace S. The share
of v's change it carries is (patched - x1) / (v - x1), mean over clips with a bootstrap 95% interval.
The parts: the pitch subspace Q of emotion_consumer, everything outside it (the rest of layer_0), the
descriptor subspaces of emotion_consumer and random subspaces, all as large as Q, and the overlap taken out
(without): Q without the span of the descriptor subspaces, each descriptor subspace without Q. Also printed: the
share of the frames' change (squared length) inside each part; a part that carries more of the
outputs' change than of the frames' change is one the model listens to. Needs the emotion_consumer
run with the same --fit-subset and --max-directions.

    python -m experiments.pitch_patching --dataset aibo
    python -m experiments.pitch_patching --dataset aibo --fit-subset 0
    python -m experiments.pitch_patching --dataset msppodcast --config config.emodb.yaml --layer 3 --clips 2500
"""
import argparse
from collections import defaultdict

import numpy as np
import torch

from audiointerp.ablate_dim import random_subspace
from audiointerp.config import load_config
from audiointerp.data import DATASETS, analysis_clips, load_audio, random_clips
from audiointerp.utils import pick_device
from experiments.models import MODEL, MODELS, editable, load_model, run_name
from experiments.praat import resynthesise

VERSIONS = {"x0": (0, 0), "x2": (2, 0), "-4 st": (1, -4), "+4 st": (1, 4)}  # resynthesise's factor, shift
REST = "rest of layer_0"
ONLY = "pitch w/o cues"


def without(A, B):
    """Orthonormal basis of span(A) with span(B) taken out, and how much of A is left (mean squared length)."""
    U, s, _ = torch.linalg.svd(B, full_matrices=False)
    U = U[:, s > 1e-6 * s[0]]
    rest = A - U @ (U.T @ A)
    return torch.linalg.qr(rest).Q, float(rest.pow(2).sum(dim=0).mean())


def swap(hv, project):
    """Edit that swaps the part of the frames that project keeps for the same part of hv."""
    return lambda h: h + project(hv.to(h) - h)


def main(args):
    cfg = load_config(args.config)
    stem = run_name(args.dataset, args.model, args.max_directions, args.fit_subset, args.layer)
    consumer = torch.load(cfg["paths"]["output_dir"] / "experiments" / f"emotion_consumer_{stem}.pt", weights_only=False)
    clips = analysis_clips(cfg, args.dataset, 1 - consumer["fit_subset"])
    if args.clips:  # random clips of the whole dataset instead, the fit clips left out
        clips = random_clips(cfg, args.dataset, args.clips, {c.id for c in analysis_clips(cfg, args.dataset, args.fit_subset)})
    device = pick_device()
    encoder, head = load_model(args.model, device, cfg)
    run = editable(encoder, head, args.layer)
    print(f"edits at layer_{args.layer} (\"layer_0\" below means this layer)")

    Q = consumer["pitch"].to(device)
    inside = lambda S: lambda d: d @ S.to(d) @ S.to(d).T
    parts = {"pitch": inside(Q), REST: lambda d: d - inside(Q)(d),
             **{name: inside(S.to(device)) for name, S in consumer["controls"].items()},
             **{f"random {c}": inside(random_subspace(*Q.shape, seed=c).to(device)) for c in range(args.controls)}}
    cues = {name: S.to(device) for name, S in consumer["controls"].items()}
    Q_only, left = without(Q, torch.cat(list(cues.values()), dim=1))
    parts[ONLY] = inside(Q_only)
    print(f"pitch without the cue subspaces: {left:.2f} of its squared length left")
    for name, S in cues.items():
        S_only, left = without(S, Q)
        parts[f"{name} w/o pitch"] = inside(S_only)
        print(f"{name} without pitch: {left:.2f} left")

    outputs, patched, energy, kept = defaultdict(list), defaultdict(list), defaultdict(list), []
    for i, clip in enumerate(clips):
        signal = load_audio(clip.path, cfg["max_duration_sec"][args.dataset])
        audio = {v: resynthesise(signal, *p) for v, p in {"x1": (1, 0), **VERSIONS}.items()}
        if any(a is None for a in audio.values()):
            continue
        kept.append(i)
        out, h1 = run(audio["x1"])
        outputs["x1"].append(out)
        for v in VERSIONS:
            out, hv = run(audio[v])
            assert hv.shape == h1.shape, f"{clip.id}: {v} has {len(hv)} frames, x1 {len(h1)}"
            outputs[v].append(out)
            d = (hv - h1).to(device)
            for name, project in parts.items():
                patched[v, name].append(run(audio["x1"], swap(hv, project))[0])
                energy[v, name].append(float(project(d).pow(2).sum() / d.pow(2).sum()))

    x1 = torch.stack(outputs["x1"]).numpy()
    change = {v: torch.stack(outputs[v]).numpy() - x1 for v in VERSIONS}  # (clips, outputs)
    carried = {key: torch.stack(p).numpy() - x1 for key, p in patched.items()}
    samples = np.random.default_rng(0).integers(0, len(kept), (1000, len(kept)))
    share, interval = {}, {}
    for (v, name), c in carried.items():
        share[v, name] = c.mean(axis=0) / change[v].mean(axis=0)  # (outputs,)
        boot = c[samples].mean(axis=1) / change[v][samples].mean(axis=1)  # (1000, outputs)
        interval[v, name] = np.percentile(boot, [2.5, 97.5], axis=0)  # (2, outputs)

    spread = consumer["spread"].numpy()
    print(f"fit subset {consumer['fit_subset']}, {len(kept)} of {len(clips)} test clips. The audio change (v against "
          "x1), mean / sd over clips:\n"
          + "\n".join(f"{v:>8}: " + ", ".join(f"{o} {change[v][:, j].mean() / spread[j]:+.2f}"
                                             for j, o in enumerate(head.outputs)) for v in VERSIONS))
    for j, output in enumerate(head.outputs):
        print(f"\nshare of the {output} change carried when only this part of layer_0 is swapped "
              f"[95% interval over clips]\n{'':>22}" + "".join(f"{v:>22}" for v in VERSIONS))
        for name in parts:
            print(f"{name:>22}" + "".join(f"{share[v, name][j]:7.2f} [{interval[v, name][0, j]:5.2f}, "
                                          f"{interval[v, name][1, j]:5.2f}]" for v in VERSIONS))
    print(f"\nshare of the frames' change at layer_0 (squared length) inside each part, mean over clips\n{'':>22}"
          + "".join(f"{v:>10}" for v in VERSIONS))
    for name in parts:
        print(f"{name:>22}" + "".join(f"{np.mean(energy[v, name]):10.3f}" for v in VERSIONS))

    out = cfg["paths"]["output_dir"] / "experiments" / f"pitch_patching_{stem}{f'_clips{args.clips}' if args.clips else ''}.pt"
    torch.save({"fit_subset": consumer["fit_subset"], "versions": list(VERSIONS), "kept": kept, "x1": x1,
                "change": change, "carried": carried, "share": share, "interval": interval, "energy": dict(energy),
                "spread": spread}, out)
    print(f"Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Does a real pitch change pass through the pitch subspace?")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", default=MODEL, choices=MODELS)
    parser.add_argument("--fit-subset", type=int, default=1, choices=(0, 1),
                        help="Which emotion_consumer run (its subspaces were fitted on this subset).")
    parser.add_argument("--max-directions", type=int, default=100,
                        help="Which emotion_consumer run (its --max-directions).")
    parser.add_argument("--controls", type=int, default=5, help="Random subspaces of the same size.")
    parser.add_argument("--layer", type=int, default=0,
                        help="Edit the frames going into this transformer block (layer_<k>), not layer_0.")
    parser.add_argument("--clips", type=int,
                        help="Test on this many random clips of the whole dataset (not the fit clips), not the other subset.")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
