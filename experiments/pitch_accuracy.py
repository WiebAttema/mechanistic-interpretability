"""How much of the models' accuracy goes through the pitch directions?

Every clip of MSP-Podcast's MSP_TEST partitions (audiointerp.data.msp_labels; another with --partition, e.g.
Test2 or Development: other speakers), except the clips the pitch subspace Q was fitted on, runs through the model normally and with Q edited at the input of
block --layer, the two edits of emotion_consumer:
- pitch removed: every frame gets the average coordinates in Q (level and melody gone);
- melody flattened: the movement within the clip in Q set to 0 (the clip keeps its level).
Controls: --controls random subspaces of as many directions, edited the same way.

Q and the mean frame come from the emotion_consumer run of the same model, layer and fit subset.
Each output is compared with the listeners' mean rating of the same name on the models' scale
((rating - 1) / 6, as in experiments.readout): CCC over all clips, female and male speakers. The 95%
intervals resample speakers; the drop in CCC is paired (the same resample for normal and edited).

    python -m experiments.pitch_accuracy --config config.emodb.yaml --model w2v2-arousal-s2 --layer 3
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from audiointerp.ablate_dim import random_subspace
from audiointerp.config import load_config
from audiointerp.data import analysis_clips, load_audio, msp_labels
from audiointerp.utils import pick_device
from experiments.emotion_consumer import replace, scale_movement
from experiments.models import MODEL, MODELS, editable, load_model, run_name
from experiments.readout import ccc

DATASET = "msppodcast"
RATINGS = {"arousal": "EmoAct", "valence": "EmoVal", "dominance": "EmoDom"}
GROUPS = ("all", "female", "male")


def speaker_bootstrap(speakers, n, seed=0):
    """n resamples of the clips, each made of speakers drawn with replacement."""
    names, index = np.unique(speakers, return_inverse=True)
    clips = [np.flatnonzero(index == s) for s in range(len(names))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([clips[s] for s in rng.integers(len(names), size=len(names))]) for _ in range(n)]


def main(args):
    cfg = load_config(args.config)
    encoder, head = load_model(args.model, pick_device(), cfg)
    run = editable(encoder, head, args.layer)
    stem = run_name(DATASET, args.model, fit_subset=args.fit_subset, layer=args.layer)
    consumer = torch.load(cfg["paths"]["output_dir"] / "experiments" / f"emotion_consumer_{stem}.pt", weights_only=False)
    pitch, mean = consumer["pitch"], consumer["mean"]
    k = pitch.shape[1]
    subspaces = {"pitch": pitch, **{f"random {c}": random_subspace(pitch.shape[0], k, seed=c) for c in range(args.controls)}}
    edits = {"normal": None}
    for what, Q in subspaces.items():
        edits[f"{what} removed"] = replace(Q, mean)
        edits[f"{what} melody flattened"] = scale_movement(Q, mean, 0)

    labels = msp_labels(cfg["paths"]["msppodcast"], (args.partition,))
    fitted = {clip.id for clip in analysis_clips(cfg, DATASET, args.fit_subset)}
    labels = labels[[Path(name).stem not in fitted for name in labels.index]]
    if args.max_clips:
        labels = labels.sample(n=min(args.max_clips, len(labels)), random_state=0)
    print(f"edits at layer_{args.layer}; pitch subspace {k} directions; {args.partition}: {len(labels)} clips "
          f"({len(fitted)} fit clips left out), {labels['SpkrID'].nunique()} speakers")

    root, max_duration = Path(cfg["paths"]["msppodcast"]), cfg["max_duration_sec"][DATASET]
    outputs = {name: [] for name in edits}
    start = time.time()
    for i, name in enumerate(labels.index):
        signal = load_audio(root / "Audios" / name, max_duration)
        for edit_name, edit in edits.items():
            outputs[edit_name].append(run(signal, edit)[0])
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1} clips, {(time.time() - start) / 60:.0f} min", flush=True)
    outputs = {name: torch.stack(o).numpy() for name, o in outputs.items()}

    gender = labels["Gender"].str.lower().to_numpy()
    groups = {"all": np.ones(len(labels), bool), **{g: gender == g for g in GROUPS[1:]}}
    resamples = speaker_bootstrap(labels["SpkrID"].to_numpy(), args.resamples)
    results = {}
    for j, output in enumerate(head.outputs):
        rating = (labels[RATINGS[output]].to_numpy(float) - 1) / 6
        normal = outputs["normal"][:, j]
        print(f"\n{output}: CCC with the listeners' rating [95% interval over speakers], and the drop from normal")
        print(f"{'':>24}" + "".join(f"{g:>34}" for g in GROUPS))
        for edit_name in edits:
            y = outputs[edit_name][:, j]
            row = ""
            for g, keep in groups.items():
                value, drop = ccc(y[keep], rating[keep]), ccc(normal[keep], rating[keep]) - ccc(y[keep], rating[keep])
                boot = np.array([(ccc(y[r], rating[r]), ccc(normal[r], rating[r]) - ccc(y[r], rating[r]))
                                 for r in (r[keep[r]] for r in resamples)])
                (low, d_low), (high, d_high) = np.percentile(boot, [2.5, 97.5], axis=0)
                results[(output, edit_name, g)] = {"ccc": value, "interval": (low, high), "drop": drop,
                                                   "drop_interval": (d_low, d_high)}
                cell = f"{value:.3f} [{low:.3f}, {high:.3f}]" + ("" if edit_name == "normal" else f" {-drop:+.3f}")
                row += f"{cell:>34}"
            print(f"{edit_name:>24}{row}")

    out = cfg["paths"]["output_dir"] / "experiments" / f"pitch_accuracy_{stem}{'' if args.partition == 'Test1' else '_' + args.partition}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model, "outputs_names": head.outputs, "layer": args.layer, "fit_subset": args.fit_subset,
                "clips": list(labels.index), "speakers": labels["SpkrID"].tolist(), "gender": gender.tolist(),
                "ratings": labels[[RATINGS[o] for o in head.outputs]].to_numpy(float), "outputs": outputs,
                "results": results}, out)
    print(f"Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="How much of the models' accuracy goes through the pitch directions?")
    parser.add_argument("--model", default=MODEL, choices=MODELS)
    parser.add_argument("--layer", type=int, default=0, help="Edit the frames going into this transformer block.")
    parser.add_argument("--fit-subset", type=int, default=1, choices=(0, 1),
                        help="The emotion_consumer run whose pitch subspace is used; its fit clips are left out.")
    parser.add_argument("--controls", type=int, default=3, help="How many random subspaces.")
    parser.add_argument("--resamples", type=int, default=1000, help="Speaker resamples for the intervals.")
    parser.add_argument("--partition", default="Test1", help="MSP-Podcast partition: Test1, Test2 or Development.")
    parser.add_argument("--max-clips", type=int, help="At most this many random clips (for a quick check).")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
