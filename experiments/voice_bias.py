"""Do emotion models give speakers with higher natural voices more arousal than human listeners do,
and is it the pitch?

Every clip of CREMA-D (91 actors, the same 12 sentences in 6 acted emotions) or of MSP-Podcast's
MSP_TEST partitions (podcast speakers, at most --per-actor clips each) runs through the models of
pitch_sweep (or --models, any of pitch_sweep's). Per clip, with each emotion's mean removed (the acted one;
MSP-Podcast: the consensus class):
- the model's arousal-like output (--rating valence: its valence output), in sd over clips;
- the human one, in sd over clips: CREMA-D, the share of the voice-only listeners (about 9 per clip)
  who heard anger, fear or happiness; MSP-Podcast, the listeners' mean arousal (or valence) rating.
Per speaker ("actor"): the means of both, and the natural voice pitch, the mean F0 (Praat) of the
speaker's neutral clips minus the mean of the speakers of the same sex. With each actor one point, the model's
arousal is regressed on the human one, the sex and the voice pitch: what the model gives men, or
higher voices, beyond what listeners hear. The human one regressed on sex and voice pitch shows
what listeners do.

Is it the pitch? Each clip also runs in VERSIONS resynthesised by Praat, with the whole F0 contour of
every clip of an actor shifted by the same amount: 0 (the resynthesis alone), to the mean voice
pitch of the actor's sex (no voice pitch differences left within a sex), or to the mean of all actors
(none left at all). The regression keeps the natural voice pitch and sex: what is left of a model's
leftover once the pitch is the same is not the pitch.

    python -m experiments.voice_bias --config config.emodb.yaml
    python -m experiments.voice_bias --config config.emodb.yaml --dataset msppodcast --per-actor 30
    python -m experiments.voice_bias --config config.emodb.yaml --dataset msppodcast --per-actor 30 \
        --rating valence --tag valence --models w2v2-pretrained w2v2-valence-s1 w2v2-valence-s2 w2v2-valence-s3
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audiointerp.config import load_config
from audiointerp.data import load_audio, load_index, msp_labels
from audiointerp.utils import pick_device
from experiments.models import MODELS, ModelNames
from experiments.pitch_sweep import SWEEP, load_predictor
from experiments.praat import mean_f0, resynthesise

VERSIONS = ("original", "resynthesised", "same pitch within sex", "same pitch for all")


def crema_metadata(cache_root):
    """Per clip id: the share of voice-only listeners who heard anger, fear or happiness; per actor: sex."""
    import audb  # deferred: slow to import

    db = audb.load("crema-d", version="1.3.0", only_metadata=True,
                   cache_root=str(cache_root) if cache_root else None, verbose=False)
    votes = pd.concat(db[f"emotion.categories.{split}.votes"].get() for split in ("train", "dev", "test")).astype(float)
    share = (votes["anger"] + votes["fear"] + votes["happiness"]) / votes.sum(axis=1)
    share.index = [Path(path).stem for path in share.index]
    sex = {str(actor): info["sex"] for actor, info in db.schemes["speaker"].labels.items()}
    return share, sex


def msp_metadata(root, rating="arousal"):
    """Per clip id: the listeners' mean arousal (or valence) rating; per speaker: sex (speakers of unknown sex
    left out)."""
    labels = msp_labels(root)
    labels = labels[(labels["SpkrID"] != "Unknown") & labels["Gender"].isin(["Male", "Female"])]
    human = labels[{"arousal": "EmoAct", "valence": "EmoVal"}[rating]].astype(float)
    human.index = [Path(name).stem for name in human.index]
    return human, labels.groupby("SpkrID")["Gender"].first().str.lower().to_dict()


def regress(y, X):
    """Least squares of y on X plus an intercept: the coefficients of X and their 95% half-widths."""
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    residual = y - X @ b
    cov = residual @ residual / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)
    return b[1:], 1.96 * np.sqrt(np.diag(cov))[1:]


def per_actor_means(df, columns):
    """Per actor: the mean of each column with each emotion's mean removed, in sd over clips."""
    centred = df[columns] - df.groupby("emotion")[columns].transform("mean")
    return (centred / df[columns].std()).groupby(df["actor"]).mean()


def paired_change(df, after, before, male, pitch):
    """Per actor: the change of a model's output between two versions of the same clips, emotion means
    removed, in sd over clips of the first version, regressed on sex and voice pitch: coefficients and
    their 95% half-widths."""
    change = pd.Series((after - before) / before.std())
    change = change - change.groupby(df["emotion"]).transform("mean")
    per_actor = change.groupby(df["actor"]).mean().rename("change").to_frame().join(male).join(pitch)
    return regress(per_actor["change"].to_numpy(), per_actor[["male", "pitch"]].to_numpy())


def actor_table(cfg, dataset="cremad", n_actors=None, per_actor=None, rating="arousal"):
    """The clips of the first n_actors speakers of known sex, at most per_actor of each (a fixed random
    choice); per clip: actor, emotion, the listeners' arousal (MSP-Podcast: or valence), F0, sex; per actor: sex, natural voice pitch
    (st), the same within sex, and the shifts of VERSIONS."""
    if dataset == "cremad":
        human, sex = crema_metadata(cfg["paths"].get("cremad"))
    else:
        human, sex = msp_metadata(cfg["paths"]["msppodcast"], rating)
    clips = [clip for clip in load_index(dataset, cfg) if clip.speaker in sex]
    actors = sorted({clip.speaker for clip in clips})[:n_actors]
    clips = [clip for clip in clips if clip.speaker in actors]
    if per_actor:
        rng, chosen = np.random.default_rng(0), set()
        for actor in actors:
            chosen.update(rng.permutation([i for i, clip in enumerate(clips) if clip.speaker == actor])[:per_actor].tolist())
        clips = [clip for i, clip in enumerate(clips) if i in chosen]

    df = pd.DataFrame({"id": [clip.id for clip in clips], "actor": [clip.speaker for clip in clips],
                       "emotion": [clip.label for clip in clips], "human": human.loc[[clip.id for clip in clips]].to_numpy(),
                       "f0": [mean_f0(load_audio(clip.path)) for clip in clips]})
    df["male"] = (df["actor"].map(sex) == "male").astype(float)
    male = df.groupby("actor")["male"].first()
    # natural voice pitch, st; actors without a neutral clip Praat can measure have none and are left out
    voice = df[df["emotion"] == "neutral"].groupby("actor")["f0"].mean().dropna()
    pitch = (voice - voice.groupby(male).transform("mean")).rename("pitch")  # within sex
    shifts = {"original": None, "resynthesised": 0 * voice, "same pitch within sex": -pitch,
              "same pitch for all": voice.mean() - voice}
    return clips, df, male, voice, pitch, shifts


def main(args):
    cfg = load_config(args.config)
    device = pick_device()
    if args.rating == "valence" and args.dataset != "msppodcast":
        raise ValueError("valence ratings exist only for msppodcast")
    clips, df, male, voice, pitch, shifts = actor_table(cfg, args.dataset, args.actors, args.per_actor, args.rating)
    print(f"{len(clips)} clips, {len(voice)} actors ({int(male.sum())} male); voice pitch (neutral clips) sd within "
          f"sex {voice.groupby(male).std().round(2).to_dict()} st (0 = female); men's are "
          f"{voice[male == 1].mean() - voice[male == 0].mean():+.1f} st from women's; shifts up to "
          f"{max(s.abs().max() for s in shifts.values() if s is not None):.1f} st")

    predictors = {name: load_predictor(name, device, cfg) for name in args.models}
    # the output compared with the listeners: the one named after the rating; for arousal, else the arousal-like first
    column = {name: names.index(args.rating) if args.rating in names else 0 for name, (_, names) in predictors.items()}
    if args.rating == "valence" and any(args.rating not in names for _, names in predictors.values()):
        raise ValueError("--rating valence needs models with a valence output")
    outputs = {v: {name: [] for name in predictors} for v in VERSIONS}
    measured, kept = {v: [] for v in VERSIONS}, []
    for i, clip in enumerate(clips):
        if clip.speaker not in voice:  # no natural voice pitch, so no shift
            continue
        signal = load_audio(clip.path)
        audio = {v: signal if s is None else resynthesise(signal, 1, float(s[clip.speaker])) for v, s in shifts.items()}
        if any(a is None for a in audio.values()):
            continue
        kept.append(i)
        for v, a in audio.items():
            measured[v].append(mean_f0(a))
            with torch.no_grad():
                for name, (predict, _) in predictors.items():
                    outputs[v][name].append(predict(a).float().cpu())
    outputs = {v: {name: torch.stack(o).numpy() for name, o in out.items()} for v, out in outputs.items()}
    df = df.iloc[kept].reset_index(drop=True)

    print(f"\n{len(df)} clips kept. Correlation with the listeners per clip (original audio): " + ", ".join(
        f"{name} {np.corrcoef(df['human'], outputs['original'][name][:, column[name]])[0, 1]:.2f}" for name in predictors))
    listeners = per_actor_means(df, ["human"]).join(male).join(pitch)
    b, h = regress(listeners["human"].to_numpy(), listeners[["male", "pitch"]].to_numpy())
    print(f"Listeners, per actor (± 95%): men {b[0]:+.2f} ± {h[0]:.2f} sd, "
          f"{b[1]:+.3f} ± {h[1]:.3f} sd per st of voice")
    fits = {}
    for v in VERSIONS:
        heard = pd.Series(measured[v]).groupby(df["actor"]).mean()  # what the models got, all emotions
        print(f"\n{v}: the actors' mean F0 as Praat measures it, sd within sex "
              f"{heard.groupby(male).std().round(2).to_dict()} st, men {heard[male == 1].mean() - heard[male == 0].mean():+.1f}"
              f" st from women\n{'beyond what listeners hear':>26}{'men':>16}{'per st of voice':>18}{'per sd of human':>18}")
        data = df.assign(**{name: o[:, column[name]] for name, o in outputs[v].items()})
        per_actor = per_actor_means(data, ["human", *predictors]).join(male).join(pitch)
        for name in predictors:
            b, h = regress(per_actor[name].to_numpy(), per_actor[["human", "male", "pitch"]].to_numpy())
            fits[v, name] = (b, h)
            print(f"{name:>26}{f'{b[1]:+.2f} ± {h[1]:.2f}':>16}{f'{b[2]:+.3f} ± {h[2]:.3f}':>18}{f'{b[0]:+.2f} ± {h[0]:.2f}':>18}")

    out = cfg["paths"]["output_dir"] / "experiments" / f"voice_bias_{args.dataset}{'_' + args.tag if args.tag else ''}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"clips": df, "outputs": outputs, "measured": measured, "voice": voice, "male": male,
                "shifts": shifts, "fits": fits, "rating": args.rating, "column": column}, out)
    print(f"Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Do emotion models favour higher voices, and is it the pitch?")
    parser.add_argument("--dataset", default="cremad", choices=("cremad", "msppodcast"))
    parser.add_argument("--models", nargs="+", default=list(SWEEP), choices=ModelNames(dict.fromkeys([*SWEEP, *MODELS])),
                        help="Default: all of SWEEP.")
    parser.add_argument("--rating", default="arousal", choices=("arousal", "valence"),
                        help="Compare the models' valence output with the listeners' valence (msppodcast only).")
    parser.add_argument("--tag", help="Added to the output file name (for a run with other models than SWEEP).")
    parser.add_argument("--actors", type=int, help="Only the first this many actors (for a quick test).")
    parser.add_argument("--per-actor", type=int, help="At most this many clips per actor (a fixed random choice).")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
