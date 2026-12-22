"""Does the emotion model use the pitch it carries?

At the input of the model's transformer (layer_0) the frames are changed, one run at a time, and the
model's own outputs (arousal, dominance, valence) are compared with the normal run.

The pitch subspace Q holds every direction a linear probe reads F0 from: a ridge probe is fitted on
the frames, its direction projected out, and the next one fitted, until a held-out probe reads less
than R² 0.05 or --max-directions is reached (audiointerp.ablate_dim.readout_subspace). With m the
mean frame, a frame's coordinates in Q are c = (h - m) Q. Two edits:
- replaced: every frame gets the average coordinates (h - c Q^T);
- melody scaled: the movement within the clip (c minus its mean over the clip) multiplied by each
  of FACTORS (x0 flattens it, x2 doubles it), the clip keeps its level.
Controls: random subspaces of the same size, and subspaces of other descriptors (CONTROLS), fitted
the same way with exactly as many directions as Q, whose movement is scaled the same way.

Q is fitted on analysis subset --fit-subset and tested on the other one. Activations are computed
on the fly from the audio; F0 and the other descriptors come from the per-frame eGeMAPS
(audiointerp.egemaps --frames). The run stores its subspaces for the other experiments.

    python -m experiments.emotion_consumer --dataset aibo
    python -m experiments.emotion_consumer --dataset aibo --fit-subset 0
    python -m experiments.emotion_consumer --dataset aibo --model wavlm-large-odyssey
"""
import argparse

import numpy as np
import torch

from audiointerp.ablate_dim import random_subspace, readout_subspace, removed_share
from audiointerp.config import load_config
from audiointerp.data import DATASETS, analysis_clips, load_audio
from audiointerp.egemaps import egemaps_frames_dir
from audiointerp.frame_correlation import F0, align, frame_centres, load_egemaps
from audiointerp.utils import pick_device
from experiments.models import MODEL, MODELS, editable, frame_layout, load_model, run_name

FACTORS = (0, 0.5, 1, 1.5, 2)
CONTROLS = {"loudness": "Loudness_sma3", "HNR": "HNRdBACF_sma3nz", "alpha ratio": "alphaRatio_sma3",
            "F1": "F1frequency_sma3nz"}


def fit_frames(frames, egemaps, voiced, names, descriptor):
    """Within-clip centred frames and descriptor values (voiced frames only for an nz descriptor)."""
    xs, ys = [], []
    for x, e, v in zip(frames, egemaps, voiced):
        keep = v if descriptor.endswith("nz") else torch.ones_like(v)
        if keep.sum() >= 3:
            x, y = x[keep].double(), e[keep, names.index(descriptor)].double()
            xs.append(x - x.mean(dim=0))
            ys.append(y - y.mean())
    return xs, ys


def replace(Q, m):
    """Edit that gives every frame the average coordinates in the subspace Q."""
    return lambda h: h - (h - m.to(h)) @ Q.to(h) @ Q.to(h).T


def scale_movement(Q, m, factor):
    """Edit that multiplies the movement within the clip in the subspace Q by factor."""
    def edit(h):  # (1, frames, dim)
        c = (h - m.to(h)) @ Q.to(h)
        return h + (factor - 1) * (c - c.mean(dim=-2, keepdim=True)) @ Q.to(h).T
    return edit


def movement_run(factor, what):
    """Name of the run with the movement in subspace what multiplied by factor."""
    return "normal" if factor == 1 else f"flatten {what}" if factor == 0 else f"movement x{factor:g} {what}"


def main(args):
    cfg = load_config(args.config)
    encoder, head = load_model(args.model, pick_device(), cfg)
    run = editable(encoder, head, args.layer)
    print(f"edits at layer_{args.layer}")
    step, seen = frame_layout(encoder)
    max_duration = cfg["max_duration_sec"][args.dataset]

    def normal_run(clips):
        """The outputs, (clips, outputs), the layer_0 frames averaged in the eGeMAPS windows, the
        descriptors and the voiced frames."""
        outputs, frames, egemaps, voiced = [], [], [], []
        for clip in clips:
            names, values, start, end, is_voiced = load_egemaps(egemaps_frames_dir(cfg, args.dataset) / f"{clip.id}.pt")
            out, h = run(load_audio(clip.path, max_duration))
            outputs.append(out)
            frames.append(align(h, frame_centres(len(h), step, seen), start, end)[0])
            egemaps.append(values)
            voiced.append(is_voiced)
        return torch.stack(outputs), frames, egemaps, voiced, names

    # the pitch subspace and the control subspaces, fitted on the fit clips
    _, frames, egemaps, voiced, names = normal_run(analysis_clips(cfg, args.dataset, args.fit_subset))
    xs, ys = fit_frames(frames, egemaps, voiced, names, F0)
    pitch, r2 = readout_subspace(xs, ys, max_directions=args.max_directions)
    k = pitch.shape[1]
    randoms = {f"random {c}": random_subspace(pitch.shape[0], k, seed=c) for c in range(args.controls)}
    print(f"fit on subset {args.fit_subset}: pitch subspace {k} directions, held-out F0 R² {r2[0]:.2f} -> {r2[-1]:.2f}, "
          f"{removed_share(xs, pitch):.3f} of the variance; random "
          f"{np.mean([removed_share(xs, q) for q in randoms.values()]):.3f}")
    controls = {}
    for name, descriptor in CONTROLS.items():
        controls[name], r2_control = readout_subspace(*fit_frames(frames, egemaps, voiced, names, descriptor),
                                                      max_directions=k, stop=-np.inf)
        print(f"{name} subspace, {k} directions: held-out R² {r2_control[0]:.2f} -> {r2_control[-1]:.2f}, overlap "
              f"with pitch (mean squared cosine) {float((pitch.T @ controls[name]).pow(2).sum()) / k:.3f} "
              f"(random {k / pitch.shape[0]:.3f})")

    # every edit on the test clips
    test_clips = analysis_clips(cfg, args.dataset, 1 - args.fit_subset)
    normal, frames, *_ = normal_run(test_clips)
    mean = torch.cat(frames).mean(dim=0)
    signals = [load_audio(clip.path, max_duration) for clip in test_clips]
    subspaces = {"pitch": pitch, **controls, **randoms}
    edits = {f"global {what}": replace(Q, mean) for what, Q in subspaces.items() if what not in CONTROLS}
    edits.update({movement_run(f, what): scale_movement(Q, mean, f) for f in FACTORS if f != 1
                  for what, Q in subspaces.items()})
    results = {"normal": {"outputs": normal}}
    for name, edit in edits.items():
        outputs = torch.stack([run(signal, edit)[0] for signal in signals])
        results[name] = {"outputs": outputs, "change": (outputs - normal).abs().mean(dim=0)}

    spread = normal.std(dim=0)
    print(f"\n{len(test_clips)} test clips (subset {1 - args.fit_subset}); sd of the outputs over clips: "
          + ", ".join(f"{name} {float(s):.3f}" for name, s in zip(head.outputs, spread)))
    print("subspace replaced by the average, mean |change| / sd: "
          + "; ".join(f"{what} " + ", ".join(f"{float(c):.2f}" for c in results[f"global {what}"]["change"] / spread)
                      for what in ("pitch", *randoms)))
    change = lambda name, j: float((results[name]["outputs"][:, j] - normal[:, j]).mean() / spread[j])
    for j, output in enumerate(head.outputs):
        print(f"\nmovement within the clip multiplied, mean change of {output} / sd\n{'':>14}"
              + "".join(f"{f'x{f:g}':>8}" for f in FACTORS))
        for what in subspaces:
            print(f"{what:>14}" + "".join(f"{change(movement_run(f, what), j):+8.3f}" for f in FACTORS))

    stem = run_name(args.dataset, args.model, args.max_directions, args.fit_subset, args.layer)
    out = cfg["paths"]["output_dir"] / "experiments" / f"emotion_consumer_{stem}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model, "outputs": head.outputs, "fit_subset": args.fit_subset, "layer": args.layer, "pitch": pitch,
                "r2_fit": r2, "controls": controls, "mean": mean, "factors": FACTORS, "results": results,
                "spread": spread}, out)
    print(f"Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Does the emotion model use the pitch it carries?")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", default=MODEL, choices=MODELS)
    parser.add_argument("--controls", type=int, default=5, help="How many random subspaces.")
    parser.add_argument("--max-directions", type=int, default=100,
                        help="At most this many pitch directions; the other subspaces get as many as pitch ends up with.")
    parser.add_argument("--fit-subset", type=int, default=1, choices=(0, 1),
                        help="Analysis subset the subspaces are fitted on; tested on the other one.")
    parser.add_argument("--layer", type=int, default=0,
                        help="Edit the frames going into this transformer block (layer_<k>), not layer_0.")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
