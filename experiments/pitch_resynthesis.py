"""Does the emotion model's arousal follow real pitch changes in the audio, as it follows the pitch subspace?

Every test clip of the emotion_consumer run is resynthesised by Praat with its F0 contour changed,
and the model runs on every version:
- melody: every F0 point moved towards or away from the clip's mean F0 (in semitones) by each of
  FACTORS, as the movement in the pitch subspace was scaled (x0 = monotone at the clip's own mean,
  x2 = doubled);
- level: the whole contour shifted by SHIFTS semitones.
The reference is the clip resynthesised unchanged (x1), so whatever the resynthesis itself does
cancels out. Praat measures every version's F0 (mean and sd within the clip) to check that it is
what it should be. Needs the emotion_consumer run of the same model (fitted on subset 1).

    python -m experiments.pitch_resynthesis --dataset aibo
"""
import argparse

import numpy as np
import torch

from audiointerp.config import load_config
from audiointerp.data import DATASETS, analysis_clips, load_audio
from audiointerp.utils import pick_device
from experiments.emotion_consumer import FACTORS, movement_run
from experiments.models import MODEL, MODELS, load_model, run_name
from experiments.praat import f0_semitones, resynthesise

SHIFTS = (-4, -2, 0, 2, 4)


def main(args):
    cfg = load_config(args.config)
    stem = run_name(args.dataset, args.model, args.max_directions)
    consumer = torch.load(cfg["paths"]["output_dir"] / "experiments" / f"emotion_consumer_{stem}.pt", weights_only=False)
    clips = analysis_clips(cfg, args.dataset, 1 - consumer["fit_subset"])
    hf_cache = cfg["paths"]["hf_cache"]
    encoder, head = load_model(args.model, pick_device(), str(hf_cache) if hf_cache else None)

    versions = {"original": None, **{f"x{f:g}": (f, 0) for f in FACTORS}, **{f"{s:+d} st": (1, s) for s in SHIFTS if s}}
    outputs, f0, kept = {v: [] for v in versions}, {v: [] for v in versions}, []
    for i, clip in enumerate(clips):
        signal = load_audio(clip.path, cfg["max_duration_sec"][args.dataset])
        audio = {v: signal if p is None else resynthesise(signal, *p) for v, p in versions.items()}
        if any(a is None for a in audio.values()):
            continue
        kept.append(i)
        for v, a in audio.items():
            with torch.no_grad():
                outputs[v].append(head(encoder(a)))
            semitones = f0_semitones(a)
            f0[v].append([semitones.mean(), semitones.std()] if len(semitones) else [np.nan, np.nan])
    outputs = {v: torch.stack(o) for v, o in outputs.items()}
    f0 = {v: np.array(s) for v, s in f0.items()}  # (clips, 2): mean and sd within the clip, semitones

    # what the model does with the same factors applied to the pitch subspace inside, on the same clips
    internal = {f"x{f:g}": consumer["results"][movement_run(f, "pitch")]["outputs"][kept] for f in FACTORS}
    spread = consumer["spread"]
    change = lambda source, v, j: float((source[v][:, j] - source["x1"][:, j]).mean() / spread[j])
    print(f"{len(kept)} of {len(clips)} test clips (the others have too little voice for Praat). The resynthesis "
          "itself (x1 against the original), mean change / sd: "
          + ", ".join(f"{name} {-change(outputs, 'original', j):+.2f}" for j, name in enumerate(head.outputs)))
    melody = [f"x{f:g}" for f in FACTORS]
    level = [f"{s:+d} st" if s else "x1" for s in SHIFTS]
    print(f"\n{'melody':>24}" + "".join(f"{v:>9}" for v in melody))
    print(f"{'F0 sd (ratio to x1)':>24}" + "".join(f"{np.nanmean(f0[v][:, 1] / f0['x1'][:, 1]):9.2f}" for v in melody))
    for j, name in enumerate(head.outputs):
        print(f"{'audio ' + name + ' / sd':>24}" + "".join(f"{change(outputs, v, j):+9.3f}" for v in melody))
        print(f"{'inside ' + name + ' / sd':>24}" + "".join(f"{change(internal, v, j):+9.3f}" for v in melody))
    print(f"\n{'level':>24}" + "".join(f"{v:>9}" for v in level))
    print(f"{'F0 mean shift (st)':>24}" + "".join(f"{np.nanmean(f0[v][:, 0] - f0['x1'][:, 0]):+9.2f}" for v in level))
    for j, name in enumerate(head.outputs):
        print(f"{'audio ' + name + ' / sd':>24}" + "".join(f"{change(outputs, v, j):+9.3f}" for v in level))

    out = cfg["paths"]["output_dir"] / "experiments" / f"pitch_resynthesis_{stem}.pt"
    torch.save({"versions": list(versions), "outputs": outputs, "f0": f0, "kept": kept, "internal": internal,
                "spread": spread}, out)
    print(f"Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Does the emotion model follow real pitch changes?")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", default=MODEL, choices=MODELS)
    parser.add_argument("--max-directions", type=int, default=100,
                        help="Which emotion_consumer run (its --max-directions; fitted on subset 1).")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
