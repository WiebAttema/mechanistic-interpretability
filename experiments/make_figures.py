"""The figures of the story, in its order, from the saved results, into experiments/figures/.

Arousal changes are in sd of the model's arousal across clips: 1 is as much as arousal normally
differs between two clips. The wav2vec2-base figures come from audiointerp (frame_correlation,
residual_dim, ablate_dim), the rest from the experiments; every figure uses the default runs
(subspaces and knobs fitted on analysis subset 1, tested on subset 0).

    python -m experiments.make_figures
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from audiointerp.config import load_config
from audiointerp.data import load_audio, load_index
from audiointerp.frame_correlation import F0
from audiointerp.plotting import save, style_axes
from experiments.emotion_consumer import FACTORS, movement_run
from experiments.praat import praat_pitch, resynthesise
from experiments.voice_bias import per_actor_means, regress

FIGURES = Path(__file__).parent / "figures"
PITCH, LOUDNESS, TILT, RANDOM, REST = "#D55E00", "#0072B2", "#009E73", "#999999", "#333333"
LOWER, HIGHER = "#0072B2", "#D55E00"  # a version with less pitch (flat, lower) or more (doubled, higher)
WOMEN, MEN = "#E69F00", "#0072B2"
MODELS = {"wav2vec2-large-emotion": ("audEERING (wav2vec2-large)", "MSP-Podcast", "#E69F00", "-"),
          "wavlm-large-odyssey": ("Odyssey (WavLM-large)", "MSP-Podcast", "#CC79A7", "-"),
          "wav2vec2-base-superb-er": ("SUPERB wav2vec2-base", "IEMOCAP", "#56B4E9", "--"),
          "hubert-large-superb-er": ("SUPERB HuBERT-large", "IEMOCAP", "#009E73", "--")}  # name, trained on, line
SHORT = {"wav2vec2-large-emotion": "audEERING", "wavlm-large-odyssey": "Odyssey",
         "wav2vec2-base-superb-er": "SUPERB\nwav2vec2", "hubert-large-superb-er": "SUPERB\nHuBERT"}
AROUSAL = "change in arousal\n(sd of arousal across clips)"
SEMITONES = (-4, -2, 0, 2, 4)
EXAMPLE = "13b10Nc"  # EMoDB, a woman, neutral: clear voicing, a lively melody and no pitch tracking jumps

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "legend.fontsize": 8.5, "legend.frameon": False})


def load(path):
    return torch.load(path, weights_only=False, map_location="cpu")


def title(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontsize=11)


def zero_line(ax, y=0, **kwargs):
    ax.axhline(y, color="black", linewidth=0.8, **kwargs)


def layer_ticks(ax):
    ax.set_xticks(range(13), ["input"] + [str(k) for k in range(1, 13)])
    ax.set_xlabel("transformer layer")


def pitch_in_every_layer(fc):
    """How well a linear probe on all 768 dimensions reads pitch, at the CNN output and every layer."""
    layers = ["cnn"] + [f"layer_{k}" for k in range(13)]
    r2 = [float(fc["r2"][layer][fc["names"].index(F0)]) for layer in layers]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(range(len(layers)), r2, color=PITCH, linewidth=2, marker="o")
    ax.set_xticks(range(len(layers)), ["CNN", "input"] + [str(k) for k in range(1, 13)])
    ax.set_xlabel("layer (CNN output, transformer input, then transformer layers 1 to 12)")
    ax.set_ylabel("pitch read by a linear probe\n(R² on held-out clips)")
    ax.set_ylim(0, 1)
    style_axes(ax)
    title(fig, "wav2vec2-base on AIBO: pitch can be read out of every layer")
    save(fig, FIGURES / "01_pitch_in_every_layer.png")


def dimension_241(fc, dim):
    """Left: every dimension's within-clip correlation with pitch at the transformer input. Right:
    dimension 241's correlation at every step, filled where it is the highest of all 768."""
    r = fc["r"]["A"]["layer_0"][:, fc["names"].index(F0)].numpy()
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4), gridspec_kw={"width_ratios": [1, 1.15]})
    a.scatter(range(len(r)), r, s=5, color=RANDOM)
    a.scatter([241], [r[241]], s=40, color=PITCH, zorder=3)
    a.annotate("dimension 241", (241, r[241]), xytext=(12, 4), textcoords="offset points", color=PITCH)
    zero_line(a)
    a.set_xlabel("dimension of the transformer input (0 to 767)")
    a.set_ylabel("correlation with pitch\n(within clips)")
    a.set_title("every dimension at the transformer input", loc="left")
    style_axes(a)
    stages = ["projection", "positional conv", "layer_0", *[f"layer_{k}" for k in range(1, 13)]]
    rows = dim["rows"]
    values = [rows[s]["r_f0"] for s in stages]
    best = [rows[s]["best_dim"] == dim["dim"] for s in stages]
    b.plot(range(len(stages)), values, color=PITCH, linewidth=2)
    b.scatter(range(len(stages)), values, s=40, zorder=3, edgecolors=PITCH, linewidths=1.5,
              facecolors=[PITCH if x else "white" for x in best])
    b.set_xticks(range(len(stages)), ["proj.", "pos.\nconv", "input", *[str(k) for k in range(1, 13)]], fontsize=9)
    b.set_xlabel("projection, positional convolution, transformer input, layers 1 to 12")
    b.set_ylim(0, 0.8)
    b.set_ylabel("correlation with pitch\n(within clips)")
    b.set_title("dimension 241 at every step (filled: highest of all 768)", loc="left")
    style_axes(b)
    title(fig, "wav2vec2-base on AIBO: one dimension follows pitch best")
    save(fig, FIGURES / "02_dimension_241.png")


def removal(ablation, removed, controls, name, heading):
    """Pitch and loudness read by a linear probe at every layer, and emotion recognised by linear
    probes, when a part of the transformer input is set to its average (the normal run in black)."""
    results = ablation["results"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1.3, 1.3, 0.7]})
    style = lambda run: (("black", 2, "normal") if run == "normal" else (PITCH, 2, removed)
                         if not run.startswith(("control", "random")) else (RANDOM, 1, None))
    for ax, key, what in zip(axes, ("f0", "loudness"), ("pitch", "loudness")):
        for run, res in results.items():
            color, width, label = style(run)
            ax.plot(range(13), res[key], color=color, linewidth=width, marker="o", markersize=3, label=label)
        layer_ticks(ax)
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"{what} read by a linear probe\n(R² on held-out clips)")
        style_axes(ax)
    axes[0].plot([], [], color=RANDOM, linewidth=1, label=controls)
    axes[0].legend(loc="lower left")
    ax = axes[2]
    for i, layer in enumerate(("layer_6", "layer_12")):
        for run, res in results.items():
            color, width, _ = style(run)
            offset = -0.2 if run == "normal" else 0 if color == PITCH else 0.2
            ax.scatter(i + offset, res["uar"][layer], color=color, s=36 if width == 2 else 18, zorder=3)
    ax.set_xticks([0, 1], ["layer 6", "layer 12"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0.38, 0.47)
    ax.set_xlabel("probe on the mean of")
    ax.set_ylabel("emotion recognised by a linear probe\n(UAR on test speakers, 5 classes)")
    style_axes(ax)
    title(fig, heading)
    save(fig, FIGURES / name)


def pitch_subspace_large(base, consumer):
    """Left: pitch read at the transformer input while pitch directions are removed one by one.
    Right: arousal change when the pitch subspace (or a random one) is set to its average."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.4, 1]})
    k_base, k = base["info"]["layer_0"]["directions"], consumer["pitch"].shape[1]
    for r2, color, label in ((base["info"]["layer_0"]["r2"], "black", f"wav2vec2-base (stops after {k_base})"),
                             (consumer["r2_fit"], PITCH, f"audEERING wav2vec2-large (stops at the cap of {k})")):
        a.plot(range(len(r2)), r2, color=color, linewidth=2, label=label)
    zero_line(a, 0.05, linestyle=":")
    a.text(101, 0.06, "stop: R² below 0.05", ha="right", fontsize=8)
    a.set_ylim(0, 0.8)
    a.set_title("fitting the subspace (R² on held-out folds of the fit clips)", loc="left")
    a.set_xlabel("pitch directions removed")
    a.set_ylabel("pitch read by a linear probe\n(R² on held-out clips)")
    a.legend(loc="upper right")
    style_axes(a)
    spread = consumer["spread"][0]
    results = consumer["results"]
    randoms = [float(results[run]["change"][0] / spread) for run in results if run.startswith("global random")]
    b.bar(0, float(results["global pitch"]["change"][0] / spread), 0.6, color=PITCH)
    b.bar(1, np.mean(randoms), 0.6, color=RANDOM)
    b.scatter(np.ones(len(randoms)) + np.linspace(-0.12, 0.12, len(randoms)), randoms, color="black", s=10, zorder=3)
    b.set_xticks([0, 1], [f"pitch subspace\n({k} directions)", f"random subspaces\n({k} directions, {len(randoms)} draws)"])
    b.set_ylabel("change in arousal per clip, up or down\n(sd of arousal across clips)")
    b.set_title("set to its average at the transformer input", loc="left")
    style_axes(b)
    title(fig, "audEERING wav2vec2-large on AIBO: the pitch subspace, and what removing it does to arousal")
    save(fig, FIGURES / "05_pitch_subspace_large.png")


def movement_scaled(consumer):
    """Arousal change when the movement within the clip inside a subspace is multiplied."""
    results, spread, factors = consumer["results"], consumer["spread"][0], consumer["factors"]
    normal = results["normal"]["outputs"][:, 0]
    change = lambda what: [float((results[movement_run(f, what)]["outputs"][:, 0] - normal).mean() / spread)
                           for f in factors]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for what, color, label in (("pitch", PITCH, "pitch"), ("loudness", LOUDNESS, "loudness"),
                               ("alpha ratio", TILT, "spectral tilt (alpha ratio)")):
        ax.plot(factors, change(what), color=color, linewidth=2, marker="o", label=f"{label} subspace")
    randoms = sorted({r.split(" ", 1)[1] for r in results if r.startswith("flatten random")})
    for i, what in enumerate(randoms):
        ax.plot(factors, change(what), color=RANDOM, linewidth=1, label="random subspaces" if i == 0 else None)
    zero_line(ax)
    ax.set_xticks(factors, ["0\n(flat)", "0.5", "1\n(normal)", "1.5", "2\n(doubled)"])
    ax.set_xlabel("movement within the clip, inside the subspace, multiplied by")
    ax.set_ylabel(AROUSAL)
    ax.legend(loc="upper left")
    style_axes(ax)
    title(fig, f"audEERING wav2vec2-large on AIBO: movement scaled inside a subspace "
               f"({consumer['pitch'].shape[1]} directions each)")
    save(fig, FIGURES / "06_movement_scaled_inside.png")


def praat_versions(cfg):
    """One EMoDB clip's pitch contour as Praat resynthesises it: melody scaled, level shifted."""
    clip = next(c for c in load_index("emodb", cfg) if c.id == EXAMPLE)
    signal = load_audio(clip.path)

    def contour(factor, shift):
        p = praat_pitch(resynthesise(signal, factor, shift))
        hz = p.selected_array["frequency"]
        return p.xs(), np.where(hz > 0, hz, np.nan)
    panels = {"melody: rises and falls scaled around the clip's own average":
              ((0, 0, "melody flat (x0)", LOWER), (2, 0, "melody doubled (x2)", HIGHER)),
              "level: the whole contour moved up or down":
              ((1, -4, "level 4 semitones lower", LOWER), (1, 4, "level 4 semitones higher", HIGHER))}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (heading, versions) in zip(axes, panels.items()):
        ax.plot(*contour(1, 0), color="black", linewidth=2, label="unchanged (resynthesised)")
        for factor, shift, label, color in versions:
            ax.plot(*contour(factor, shift), color=color, linewidth=2, label=label)
        ax.set_yscale("log")
        ax.set_ylim(70, 650)
        ax.set_yticks([75, 100, 150, 200, 300, 400, 600], ["75", "100", "150", "200", "300", "400", "600"])
        ax.minorticks_off()
        ax.set_xlabel("time (s)")
        ax.set_title(heading, loc="left")
        ax.legend(loc="upper right")
        style_axes(ax)
    axes[0].set_ylabel("pitch (Hz)")
    title(fig, f"What Praat changes: one EMoDB sentence ({EXAMPLE}, a woman, neutral)")
    save(fig, FIGURES / "07_praat_versions.png")


def praat_arousal(resynthesis):
    """Arousal change when the melody (left) or the level (right) of the audio is changed, next to
    the same melody factors applied inside the pitch subspace."""
    outputs, internal, spread = resynthesis["outputs"], resynthesis["internal"], resynthesis["spread"][0]
    change = lambda source, v: float((source[v][:, 0] - source["x1"][:, 0]).mean() / spread)
    factors = list(FACTORS)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    a.plot(factors, [change(outputs, f"x{f:g}") for f in factors], color=PITCH, linewidth=2, marker="o",
           label="changed in the audio (Praat)")
    a.plot(factors, [change(internal, f"x{f:g}") for f in factors], color=PITCH, linewidth=2, marker="o",
           linestyle="--", label="changed inside the pitch subspace")
    a.set_xticks(factors, ["0\n(flat)", "0.5", "1\n(unchanged)", "1.5", "2\n(doubled)"])
    a.set_xlabel("melody multiplied by")
    a.set_ylabel(AROUSAL)
    a.set_title("melody", loc="left")
    a.legend(loc="upper left")
    b.plot(SEMITONES, [change(outputs, f"{s:+d} st" if s else "x1") for s in SEMITONES], color=PITCH, linewidth=2,
           marker="o", label="changed in the audio (Praat)")
    b.set_xticks(SEMITONES, [f"{s:+d}" if s else "0" for s in SEMITONES])
    b.set_xlabel("level shifted (semitones)")
    b.set_title("level", loc="left")
    for ax in (a, b):
        zero_line(ax)
        style_axes(ax)
    title(fig, "audEERING wav2vec2-large on AIBO: arousal when the pitch of the audio is changed")
    save(fig, FIGURES / "08_praat_arousal.png")


def swap_test(patching, sizes):
    """Share of the audio change's effect on arousal that swapping only one part of the transformer
    input reproduces, per model (bars: 95% interval over clips; random: the range of 5 draws)."""
    versions = ["x0", "x2", "-4 st", "+4 st"]
    parts = (("pitch", PITCH, "pitch subspace"), ("rest of layer_0", REST, "everything outside the pitch subspace"),
             ("loudness", LOUDNESS, "loudness subspace"), ("alpha ratio", TILT, "spectral tilt subspace"),
             ("random", RANDOM, "random subspaces"))
    fig, axes = plt.subplots(1, len(patching), figsize=(6.5 * len(patching), 4.2), sharey=True)
    x = np.arange(len(versions))
    width = 0.85 / len(parts)
    for ax, (model, p) in zip(axes, patching.items()):
        for i, (name, color, label) in enumerate(parts):
            if name == "random":
                values = np.array([[p["share"][v, f"random {c}"][0] for c in range(5)] for v in versions])
                mean, low, high = values.mean(axis=1), values.min(axis=1), values.max(axis=1)
            else:
                mean = np.array([p["share"][v, name][0] for v in versions])
                low, high = np.array([p["interval"][v, name][:, 0] for v in versions]).T
            ax.bar(x + (i - (len(parts) - 1) / 2) * width, mean, width, color=color, label=label,
                   yerr=np.clip([mean - low, high - mean], 0, None), ecolor="#555555", capsize=2,
                   error_kw={"linewidth": 1})
        zero_line(ax)
        zero_line(ax, 1, linestyle=":")
        ax.set_xticks(x, ["melody flat\n(x0)", "melody doubled\n(x2)", "level\n4 st lower", "level\n4 st higher"])
        ax.set_title(f"{MODELS[model][0]}, {sizes[model]} directions per subspace", loc="left")
        style_axes(ax)
    axes[0].set_ylabel("share of the arousal change\nthat the swap reproduces (1 = all of it)")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    title(fig, "AIBO: the transformer input of the unchanged clip, with one part swapped in from the changed clip")
    save(fig, FIGURES / "09_swap_test.png")


def pitch_sweep(sweeps):
    """Every model's arousal against a pitch shift of the whole clip, per dataset."""
    fig, axes = plt.subplots(1, len(sweeps), figsize=(5 * len(sweeps), 4), sharey=True)
    for ax, (dataset, sweep) in zip(axes, sweeps.items()):
        shifts = list(sweep["shifts"])
        for name, r in sweep["results"].items():
            label, data, color, style = MODELS[name]
            ax.plot(shifts, r["change"].mean(axis=0) / r["sd"], color=color, linestyle=style, linewidth=2, marker="o",
                    markersize=4, label=f"{label}, trained on {data}")
        zero_line(ax)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xticks(shifts, [f"{s:+d}" if s else "0" for s in shifts])
        ax.set_xlabel("pitch of the whole clip shifted (semitones)")
        ax.set_title(f"{dataset} ({len(sweep['ids'])} clips)", loc="left")
        style_axes(ax)
    axes[0].set_ylabel(AROUSAL)
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    title(fig, "Four emotion models, voice pitch shifted by Praat (IEMOCAP models: arousal = P(angry) + P(happy))")
    save(fig, FIGURES / "10_pitch_sweep.png")


def knob(knobs):
    """Arousal change when the audio is shifted against when the knob (or a random direction as
    long) is pushed by as many semitones, on the clips the knob was not fitted on."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, ((model, dataset), k) in zip(axes.flat, knobs.items()):
        spread = k["spread"][0]
        curve = lambda name: [0 if s == 0 else k["change"][name, s][:, 0].mean() / spread for s in SEMITONES]
        ax.plot(SEMITONES, curve("audio"), color="black", linewidth=2, marker="o", label="pitch shifted in the audio")
        ax.plot(SEMITONES, curve("knob (inside the pitch subspace)"), color=PITCH, linewidth=2, marker="o",
                label="knob pushed inside the model")
        randoms = sorted({name for name, _ in k["change"] if name.startswith("random")})
        for i, name in enumerate(randoms):
            ax.plot(SEMITONES, curve(name), color=RANDOM, linewidth=1, label="random direction, as long" if i == 0 else None)
        zero_line(ax)
        ax.set_xticks(SEMITONES, [f"{s:+d}" if s else "0" for s in SEMITONES])
        ax.set_title(f"{MODELS[model][0]} on {dataset}", loc="left")
        style_axes(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel(AROUSAL)
    for ax in axes[1]:
        ax.set_xlabel("semitones (audio shifted, or knob setting)")
    axes[0, 0].legend(loc="upper left")
    title(fig, "The knob: one fixed move of the voiced frames at the transformer input, kept inside the pitch subspace")
    save(fig, FIGURES / "11_knob.png")


def actors(bias):
    """The actors' table: per actor sex and natural voice pitch (relative to the own sex), and the
    clips with the listeners' ratings."""
    voice, male = bias["voice"], bias["male"]
    pitch = (voice - voice.groupby(male).transform("mean")).rename("pitch")
    return bias["clips"], male, voice, pitch


def voices(bias):
    """Every CREMA-D actor's natural voice pitch: the mean F0 of their neutral clips."""
    _, male, voice, _ = actors(bias)
    hz = 2 ** (voice / 12)
    fig, ax = plt.subplots(figsize=(8, 3))
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(hz))
    for row, (sex, color, label) in enumerate(((0, WOMEN, "women"), (1, MEN, "men"))):
        keep = (male == sex).to_numpy()
        ax.scatter(hz[keep], row + jitter[keep], color=color, s=22, alpha=0.8)
        ax.plot([2 ** (voice[keep].mean() / 12)] * 2, [row - 0.3, row + 0.3], color="black", linewidth=2)
        ax.text(hz.max() * 1.03, row, f"{label}: {keep.sum()} actors, spread (sd) {voice[keep].std():.1f} semitones",
                va="center", fontsize=8.5)
    gap = voice[male == 0].mean() - voice[male == 1].mean()
    ax.set_xscale("log")
    ax.set_xticks([100, 125, 150, 200, 250, 300], ["100", "125", "150", "200", "250", "300"])
    ax.minorticks_off()
    ax.set_xlim(hz.min() * 0.95, hz.max() * 1.9)
    ax.set_yticks([0, 1], ["women", "men"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("natural voice pitch (Hz, mean of the actor's neutral clips; black: mean of the group)")
    style_axes(ax, grid="x")
    title(fig, f"CREMA-D: men's voices are {gap:.1f} semitones lower than women's on average")
    save(fig, FIGURES / "12_voice_pitch_cremad.png")


def bias_scatter(bias, models):
    """Per actor: the model's arousal beyond what listeners heard, against the voice pitch relative to
    the own sex, with the regression's two parallel lines (women, men)."""
    df, male, _, pitch = actors(bias)
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.2), sharey=True)
    for ax, name in zip(axes, models):
        per_actor = per_actor_means(df.assign(model=bias["outputs"]["original"][name][:, 0]),
                                    ["human", "model"]).join(male).join(pitch)
        X = per_actor[["human", "male", "pitch"]].to_numpy()
        y = per_actor["model"].to_numpy()
        b, h = regress(y, X)
        beyond = y - b[0] * X[:, 0]  # arousal minus the part that follows the listeners
        intercept = (beyond - X[:, 1:] @ b[1:]).mean()
        line = np.linspace(pitch.min(), pitch.max(), 2)
        for sex, color, label in ((0, WOMEN, "women"), (1, MEN, "men")):
            keep = X[:, 1] == sex
            ax.scatter(X[keep, 2], beyond[keep], color=color, s=22, alpha=0.8, label=label)
            ax.plot(line, intercept + b[1] * sex + b[2] * line, color=color, linewidth=2)
        ax.text(0.02, 0.97, f"men vs women: {b[1]:+.2f} sd (95%: {b[1] - h[1]:+.2f} to {b[1] + h[1]:+.2f})\n"
                            f"per semitone: {b[2]:+.3f} sd (95%: {b[2] - h[2]:+.3f} to {b[2] + h[2]:+.3f})",
                transform=ax.transAxes, va="top", fontsize=8.5, bbox={"facecolor": "white", "edgecolor": "none"},
                zorder=4)
        zero_line(ax)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("voice pitch relative to the own sex (semitones)")
        ax.set_title(MODELS[name][0], loc="left")
        style_axes(ax)
    axes[0].set_ylabel("arousal beyond what listeners heard\n(per actor, sd of arousal across clips)")
    axes[-1].legend(loc="lower right")
    title(fig, "CREMA-D, one dot per actor: model arousal = a + b · listeners + c · man + d · voice pitch")
    save(fig, FIGURES / "13_voice_bias_per_actor.png")


def coefficient_panels(fig_size, groups, series, path, heading):
    """Two panels, c (men vs women) and d (per semitone), with one point and its 95% interval per
    group and series: series maps a label to (color, marker, filled, {group: (coefficients, half-widths)})."""
    fig, axes = plt.subplots(1, 2, figsize=fig_size)
    width = 0.7 / len(series)
    for ax, k, panel, unit in ((axes[0], 0, "c: men compared with women", "difference in arousal (sd)"),
                               (axes[1], 1, "d: per semitone higher voice, within the own sex",
                                "arousal per semitone (sd)")):
        zero_line(ax)
        for i, (label, (color, marker, filled, fits)) in enumerate(series.items()):
            x = np.arange(len(groups)) + (i - (len(series) - 1) / 2) * width
            b = [fits[g][0][k] for g in groups]
            h = [fits[g][1][k] for g in groups]
            ax.errorbar(x, b, yerr=h, fmt=marker, color=color, markerfacecolor=color if filled else "white",
                        markersize=7, capsize=3, label=label)
        ax.set_xticks(range(len(groups)), [SHORT[g] for g in groups])
        ax.set_title(panel, loc="left")
        ax.set_ylabel(unit)
        style_axes(ax)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    title(fig, heading)
    save(fig, FIGURES / path)


def men_and_pitch(fit):
    """c and d with their 95% half-widths, from a regression on listeners, man and voice pitch."""
    b, h = fit
    return b[1:], h[1:]


def bias_coefficients(bias):
    """c and d of every model, on the original audio and with every actor at the same pitch."""
    models = list(MODELS)
    fits = lambda version: {name: men_and_pitch(bias["fits"][version, name]) for name in models}
    coefficient_panels((12, 4), models, {"original audio": (RANDOM, "o", True, fits("original")),
                                         "every actor at the same pitch (Praat)": ("black", "o", False,
                                                                                   fits("same pitch for all"))},
                       "14_voice_bias_coefficients.png",
                       "CREMA-D: what each model gives men and higher voices, beyond what listeners heard (95% intervals)")


def knob_fix(bias, fixes):
    """c and d of both MSP-Podcast models: original audio, same pitch in the audio, and the same
    shift done by the knob inside the model (fitted on AIBO or on EMoDB, never on CREMA-D)."""
    models = list(fixes)
    audio = lambda version: {name: men_and_pitch(bias["fits"][version, name]) for name in models}
    knob = lambda dataset: {name: men_and_pitch(fixes[name]["fits"][dataset, "same pitch for all"]) for name in models}
    coefficient_panels((11, 4), models, {"original audio": (RANDOM, "o", True, audio("original")),
                                         "same pitch in the audio (Praat)": ("black", "o", False,
                                                                             audio("same pitch for all")),
                                         "same pitch by the knob fitted on AIBO": (PITCH, "s", True, knob("aibo")),
                                         "same pitch by the knob fitted on EMoDB": (PITCH, "s", False, knob("emodb"))},
                       "15_knob_fix.png", "CREMA-D: every actor moved to the same pitch, in the audio or by the knob "
                                          "inside the model")


def main(args):
    cfg = load_config(args.config)
    root = cfg["paths"]["output_dir"]
    results = root / "experiments"
    pitch_in_every_layer(load(root / "frame_correlation" / "aibo_wav2vec2-base.pt"))
    dimension_241(load(root / "frame_correlation" / "aibo_wav2vec2-base.pt"),
                  load(root / "residual" / "aibo_wav2vec2-base_dim241.pt"))
    removal(load(root / "residual" / "ablate_aibo_wav2vec2-base_dim241_at_layer_0.pt"),
            "dimension 241 set to its average", "5 other dimensions of similar size, one at a time",
            "03_remove_dimension_241.png", "wav2vec2-base on AIBO: dimension 241 removed at the transformer input")
    base = load(root / "residual" / "ablate_aibo_wav2vec2-base_pitch_subspace_at_layer_0.pt")
    k = base["info"]["layer_0"]["directions"]
    removal(base, f"pitch subspace ({k} directions) set to its average", f"{k} random directions, 5 draws",
            "04_remove_pitch_subspace_base.png", "wav2vec2-base on AIBO: the pitch subspace removed at the transformer input")
    consumer = load(results / "emotion_consumer_aibo.pt")
    pitch_subspace_large(base, consumer)
    movement_scaled(consumer)
    praat_versions(cfg)
    praat_arousal(load(results / "pitch_resynthesis_aibo.pt"))
    models = (("wav2vec2-large-emotion", ""), ("wavlm-large-odyssey", "_wavlm-large-odyssey"))
    swap_test({model: load(results / f"pitch_patching_aibo{suffix}.pt") for model, suffix in models},
              {model: load(results / f"emotion_consumer_aibo{suffix}.pt")["pitch"].shape[1] for model, suffix in models})
    pitch_sweep({name: load(results / f"pitch_sweep_{dataset}.pt")
                 for name, dataset in (("AIBO", "aibo"), ("EMoDB", "emodb"), ("CREMA-D", "cremad"))})
    knob({(model, name): load(results / f"pitch_knob_{dataset}{suffix}.pt")
          for model, suffix in models for name, dataset in (("AIBO", "aibo"), ("EMoDB", "emodb"))})
    bias = load(results / "voice_bias_cremad.pt")
    voices(bias)
    bias_scatter(bias, ["wav2vec2-large-emotion", "wavlm-large-odyssey"])
    bias_coefficients(bias)
    knob_fix(bias, {"wav2vec2-large-emotion": load(results / "pitch_fix_cremad.pt"),
                    "wavlm-large-odyssey": load(results / "pitch_fix_cremad_wavlm-large-odyssey.pt")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The figures of the story")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
