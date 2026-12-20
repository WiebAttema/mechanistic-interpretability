"""The pitch knob as a fix for the voice bias.

voice_bias found that giving every CREMA-D actor the same voice pitch in the audio (Praat) changes
what the model gives men and higher voices. Here the audio stays as recorded and the knob of
pitch_knob, fitted on another dataset, moves each actor's (--dataset: CREMA-D or MSP-Podcast speaker's)
pitch inside the model instead: every clip of an actor gets the actor's shift (voice_bias's 'same pitch within sex' or
'same pitch for all', in semitones) times the knob added to its voiced layer_0 frames. For each knob
and target: the same actor-level regression on listeners, sex and voice pitch as voice_bias, and the
paired change from the original audio, next to the paired change the audio shift gave (from
voice_bias_<dataset>.pt, or voice_bias_<dataset>_<bias tag>.pt). --model picks the model; its knobs come from its own
pitch_knob runs (--knobs msppodcast: the one fitted on MSP-Podcast itself).

    python -m experiments.pitch_fix --config config.emodb.yaml
    python -m experiments.pitch_fix --config config.emodb.yaml --model wavlm-large-odyssey
    python -m experiments.pitch_fix --config config.emodb.yaml --dataset msppodcast --per-actor 30
"""
import argparse

import torch

from audiointerp.config import load_config
from audiointerp.data import load_audio
from audiointerp.frame_correlation import frame_centres
from audiointerp.utils import pick_device
from experiments.models import MODEL, MODELS, editable, frame_layout, load_model, run_name
from experiments.pitch_knob import KNOB
from experiments.praat import voicing
from experiments.voice_bias import actor_table, paired_change, per_actor_means, regress

KNOBS = ("aibo", "emodb")
TARGETS = ("same pitch within sex", "same pitch for all")


def main(args):
    cfg = load_config(args.config)
    results = cfg["paths"]["output_dir"] / "experiments"
    device = pick_device()
    clips, df, male, voice, pitch, shifts = actor_table(cfg, args.dataset, args.actors, args.per_actor)
    audio = results / f"voice_bias_{args.dataset}{'_' + args.bias_tag if args.bias_tag else ''}.pt"
    bias = torch.load(audio, weights_only=False) if audio.exists() else None
    # the clips voice_bias kept (Praat found enough voice in every version), so both runs compare the same clips
    done = set(bias["clips"]["id"]) if bias is not None and "id" in bias["clips"] else None
    use = [clip.speaker in voice and (done is None or clip.id in done) for clip in clips]
    knobs ={k: torch.load(results / f"pitch_knob_{run_name(k, args.model, fit_subset=args.fit_subset)}.pt",
                           weights_only=False)["directions"][KNOB] for k in args.knobs}
    print(f"{len(clips)} clips, {len(voice)} actors; knob length per semitone: "
          + ", ".join(f"{k} {float(d.norm()):.2f}" for k, d in knobs.items()))

    encoder, head = load_model(args.model, device, cfg)
    run = editable(encoder, head)
    step, seen = frame_layout(encoder)
    versions = [(k, t) for k in knobs for t in TARGETS]
    outputs = {v: [] for v in ["original", *versions]}
    for clip, u in zip(clips, use):
        if not u:  # no natural voice pitch, or left out by voice_bias
            continue
        signal = load_audio(clip.path)
        out, h = run(signal)
        outputs["original"].append(out)
        voiced = voicing(signal, frame_centres(len(h), step, seen))
        for k, t in versions:
            push = (voiced * float(shifts[t][clip.speaker]) * knobs[k]).to(device)
            outputs[k, t].append(run(signal, lambda x, p=push: x + p.to(x))[0])
    arousal = {v: torch.stack(o)[:, 0].numpy() for v, o in outputs.items()}
    df = df[use].reset_index(drop=True)

    print(f"\n{args.model + ' arousal':>40}{'men':>16}{'per st of voice':>18}{'per sd of human':>18}"
          f"{'change: men':>18}{'per st':>18}   (change from the original, paired)")
    fits, changes = {}, {}
    for v, a in arousal.items():
        per_actor = per_actor_means(df.assign(model=a), ["human", "model"]).join(male).join(pitch)
        b, h = regress(per_actor["model"].to_numpy(), per_actor[["human", "male", "pitch"]].to_numpy())
        fits[v] = (b, h)
        line = f"{v if v == 'original' else 'knob ' + ', '.join(v):>40}{f'{b[1]:+.2f} ± {h[1]:.2f}':>16}" \
               f"{f'{b[2]:+.3f} ± {h[2]:.3f}':>18}{f'{b[0]:+.2f} ± {h[0]:.2f}':>18}"
        if v != "original":
            changes[v] = paired_change(df, a, arousal["original"], male, pitch)
            cb, ch = changes[v]
            line += f"{f'{cb[0]:+.2f} ± {ch[0]:.2f}':>18}{f'{cb[1]:+.3f} ± {ch[1]:.3f}':>18}"
        print(line)

    # the same clips and model, unless one run was a quick test
    if bias is not None and len(bias["clips"]) == len(df) and args.model in bias["outputs"]["original"]:
        before = bias["outputs"]["resynthesised"][args.model][:, 0]
        for t in TARGETS:
            changes["audio", t] = paired_change(bias["clips"], bias["outputs"][t][args.model][:, 0], before, male, pitch)
            cb, ch = changes["audio", t]
            print(f"{'audio (Praat), ' + t:>40}{'':>52}{f'{cb[0]:+.2f} ± {ch[0]:.2f}':>18}{f'{cb[1]:+.3f} ± {ch[1]:.3f}':>18}")

    path = results / f"pitch_fix_{run_name(args.dataset, args.model, fit_subset=args.fit_subset)}.pt"
    torch.save({"clips": df, "arousal": arousal, "shifts": shifts, "fits": fits, "changes": changes}, path)
    print(f"Saved → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The pitch knob as a fix for the voice bias")
    parser.add_argument("--dataset", default="cremad", choices=("cremad", "msppodcast"))
    parser.add_argument("--model", default=MODEL, choices=MODELS)
    parser.add_argument("--knobs", nargs="+", default=list(KNOBS), help="The datasets the knobs were fitted on.")
    parser.add_argument("--bias-tag", help="The voice_bias run to compare with (its --tag).")
    parser.add_argument("--fit-subset", type=int, default=1, help="Which pitch_knob run (its --fit-subset).")
    parser.add_argument("--actors", type=int, help="Only the first this many actors (for a quick test).")
    parser.add_argument("--per-actor", type=int, help="At most this many clips per actor (as in voice_bias).")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
