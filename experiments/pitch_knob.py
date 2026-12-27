"""A pitch knob inside the emotion model: does one common move of the layer_0 frames do what a pitch
shift of the audio does?

The knob: on the fit clips, the change of the voiced frames (Praat's voicing at each frame's centre)
between the audio shifted -4 and +4 semitones, averaged over frames and clips, divided by 8 (so per
semitone), kept inside the pitch subspace Q of emotion_consumer. Next to it the same move kept whole
(all of layer_0), and random directions as long as the knob. On the test clips the model runs on the
audio resynthesised unchanged (x1) with s times a direction added to its voiced layer_0 frames,
against the audio shifted by s semitones: the share of the audio shift's change the push
reproduces, (pushed - x1) / (shifted - x1), mean over clips with a bootstrap 95% interval. Needs the
emotion_consumer run with the same --fit-subset and --max-directions. With --knob-from, the directions
of another dataset's run are tested on this dataset's clips instead (no emotion_consumer run needed).

    python -m experiments.pitch_knob --dataset aibo
    python -m experiments.pitch_knob --dataset emodb --config config.emodb.yaml --fit-subset 0
    python -m experiments.pitch_knob --dataset msppodcast --config config.emodb.yaml --knob-from aibo
"""
import argparse
from collections import defaultdict

import numpy as np
import torch

from audiointerp.config import load_config
from audiointerp.data import DATASETS, analysis_clips, load_audio, random_clips
from audiointerp.frame_correlation import frame_centres
from audiointerp.utils import pick_device
from experiments.models import MODEL, MODELS, editable, frame_layout, load_model, run_name
from experiments.praat import resynthesise, voicing

SHIFTS = (-4, -2, 2, 4)
RANDOMS = 3
KNOB = "knob (inside the pitch subspace)"


def main(args):
    cfg = load_config(args.config)
    results = cfg["paths"]["output_dir"] / "experiments"
    stem = run_name(args.dataset, args.model, args.max_directions, args.fit_subset, args.layer)
    device = pick_device()
    encoder, head = load_model(args.model, device, cfg)
    run = editable(encoder, head, args.layer)
    print(f"edits at layer_{args.layer} (\"layer_0\" below means this layer)")
    step, seen = frame_layout(encoder)

    def shifted(clip):
        """The clip resynthesised with every shift (0 included), or None if Praat finds too little voice."""
        signal = load_audio(clip.path, cfg["max_duration_sec"][args.dataset])
        audio = {s: resynthesise(signal, 1, s) for s in (0, *SHIFTS)}
        return None if any(a is None for a in audio.values()) else audio

    if args.knob_from:  # the directions of another dataset's run, tested here
        source = run_name(args.knob_from, args.model, args.max_directions, args.fit_subset, args.layer)
        directions = torch.load(results / f"pitch_knob_{source}.pt", weights_only=False)["directions"]
        stem += f"_knob_{args.knob_from}"
        print(f"directions from pitch_knob_{source}.pt")
    else:
        consumer = torch.load(results / f"emotion_consumer_{stem}.pt", weights_only=False)
        total, count = 0, 0
        for clip in analysis_clips(cfg, args.dataset, args.fit_subset):
            if (audio := shifted(clip)) is None:
                continue
            low, high = run(audio[-4])[1].double(), run(audio[4])[1].double()
            voiced = voicing(audio[0], frame_centres(len(low), step, seen)).double()
            total = total + (voiced * (high - low)).sum(dim=0)
            count += voiced.sum()
        move = (total / count / 8).float()  # mean move of the voiced frames per semitone, (dim,)
        Q = consumer["pitch"]
        knob = move @ Q @ Q.T
        generator = torch.Generator().manual_seed(0)
        randoms = [torch.randn(len(knob), generator=generator) for _ in range(RANDOMS)]
        directions = {KNOB: knob, "knob (whole layer_0)": move,
                      **{f"random {r}": d / d.norm() * knob.norm() for r, d in enumerate(randoms)}}
        print(f"knob: {float(knob.norm()):.3f} per semitone inside the pitch subspace ({Q.shape[1]} directions), "
              f"{float(knob.norm() ** 2 / move.norm() ** 2):.2f} of the whole move's squared length")

    clips = analysis_clips(cfg, args.dataset, 1 - args.fit_subset)
    if args.clips:  # random clips of the whole dataset instead, the fit clips left out
        clips = random_clips(cfg, args.dataset, args.clips, {c.id for c in analysis_clips(cfg, args.dataset, args.fit_subset)})
        stem += f"_clips{args.clips}"
    outputs, kept = defaultdict(list), []
    for i, clip in enumerate(clips):
        if (audio := shifted(clip)) is None:
            continue
        kept.append(i)
        out, h1 = run(audio[0])
        outputs["x1"].append(out)
        voiced = voicing(audio[0], frame_centres(len(h1), step, seen)).to(device)
        for s in SHIFTS:
            outputs["audio", s].append(run(audio[s])[0])
            for name, d in directions.items():
                push = voiced * s * d.to(device)
                outputs[name, s].append(run(audio[0], lambda h, p=push: h + p.to(h))[0])

    x1 = torch.stack(outputs.pop("x1")).numpy()
    change = {key: torch.stack(o).numpy() - x1 for key, o in outputs.items()}  # (clips, outputs)
    samples = np.random.default_rng(0).integers(0, len(kept), (1000, len(kept)))
    share, interval = {}, {}
    for (name, s), c in change.items():
        if name != "audio":
            a = change["audio", s]
            share[name, s] = c.mean(axis=0) / a.mean(axis=0)
            interval[name, s] = np.percentile(c[samples].mean(axis=1) / a[samples].mean(axis=1), [2.5, 97.5], axis=0)
    # sd over clips of the outputs; without an emotion_consumer run here, of the resynthesised audio's
    spread = x1.std(axis=0) if args.knob_from else consumer["spread"].numpy()
    print(f"fit subset {args.fit_subset}, {len(kept)} of {len(clips)} test clips. The audio shift, mean change / "
          "sd over clips: " + "; ".join(f"{s:+d} st " + ", ".join(
              f"{o} {change['audio', s][:, j].mean() / spread[j]:+.2f}" for j, o in enumerate(head.outputs)) for s in SHIFTS))
    for j, output in enumerate(head.outputs):
        print(f"\nshare of the audio shift's {output} change reproduced by the push [95% interval over clips]\n{'':>32}"
              + "".join(f"{f'{s:+d} st':>22}" for s in SHIFTS))
        for name in directions:
            print(f"{name:>32}" + "".join(f"{share[name, s][j]:7.2f} [{interval[name, s][0, j]:5.2f}, "
                                          f"{interval[name, s][1, j]:5.2f}]" for s in SHIFTS))

    out = results / f"pitch_knob_{stem}.pt"
    torch.save({"fit_subset": args.fit_subset, "kept": kept, "x1": x1, "change": change, "share": share,
                "interval": interval, "directions": directions, "spread": spread}, out)
    print(f"Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A pitch knob inside the emotion model")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", default=MODEL, choices=MODELS)
    parser.add_argument("--max-directions", type=int, default=100,
                        help="Which emotion_consumer run (its --max-directions).")
    parser.add_argument("--fit-subset", type=int, default=1, help="Which emotion_consumer run (its --fit-subset).")
    parser.add_argument("--knob-from", choices=DATASETS,
                        help="Test the directions of this dataset's pitch_knob run instead of fitting them here.")
    parser.add_argument("--layer", type=int, default=0,
                        help="Edit the frames going into this transformer block (layer_<k>), not layer_0.")
    parser.add_argument("--clips", type=int,
                        help="Test on this many random clips of the whole dataset (not the fit clips), not the other subset.")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
