"""The figures of the story, in its order, from the saved results, into experiments/figures/, and all
of them in figures.pdf, one per page.

Arousal changes are in sd of the model's arousal across clips: 1 is as much as arousal normally
differs between two clips. The wav2vec2-base figures come from audiointerp (frame_correlation,
sae.tuning_curves, residual_dim, ablate_dim), the rest from the experiments; every figure uses the default runs
(subspaces and knobs fitted on analysis subset 1, tested on subset 0).

    python -m experiments.make_figures
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from audiointerp.config import load_config
from audiointerp.data import load_audio, load_index
from audiointerp.frame_correlation import F0
from audiointerp.plotting import save, style_axes
from experiments.emotion_consumer import FACTORS, movement_run
from experiments.praat import praat_pitch, resynthesise
from experiments.voice_bias import paired_change, per_actor_means, regress

FIGURES = Path(__file__).parent / "figures"
PITCH, LOUDNESS, TILT, RANDOM, REST = "#D55E00", "#0072B2", "#009E73", "#999999", "#333333"
LOWER, HIGHER = "#0072B2", "#D55E00"  # a version with less pitch (flat, lower) or more (doubled, higher)
WOMEN, MEN = "#E69F00", "#0072B2"
DASHED = (0, (4, 2.5))  # long dashes with clear gaps, so a legend shows them
MODELS = {"wav2vec2-large-emotion": ("audEERING (wav2vec2-large)", "MSP-Podcast", "#E69F00", "-"),
          "wavlm-large-odyssey": ("Odyssey (WavLM-large)", "MSP-Podcast", "#CC79A7", "-"),
          "wav2vec2-base-superb-er": ("SUPERB wav2vec2-base", "IEMOCAP", "#56B4E9", DASHED),
          "hubert-large-superb-er": ("SUPERB HuBERT-large", "IEMOCAP", "#009E73", DASHED)}  # name, trained on, line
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


def pitch_in_every_layer(fc, tuning):
    """Left: how well a linear probe on all dimensions reads pitch, at the CNN output and every layer.
    Right: how many units of the layer's frame SAE follow pitch (correlation ratio above 0.1)."""
    layers = ["cnn"] + [f"layer_{k}" for k in range(13)]
    r2 = [float(fc["r2"][layer][fc["names"].index(F0)]) for layer in layers]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1.7, 1]})
    a.plot(range(len(layers)), r2, color=PITCH, linewidth=2, marker="o")
    a.set_xticks(range(len(layers)), ["CNN", "input"] + [str(k) for k in range(1, 13)])
    a.set_xlabel("layer (CNN output, transformer input, then transformer layers 1 to 12)")
    a.set_ylabel("pitch read by a linear probe\n(R² on held-out clips)")
    a.set_ylim(0, 1)
    a.set_title("all dimensions together", loc="left")
    style_axes(a)
    counts = [int((ratio > 0.1).sum()) for ratio in tuning.values()]
    bars = b.bar(range(len(counts)), counts, 0.6, color=PITCH)
    b.bar_label(bars, padding=2)
    b.set_ylim(0, max(counts) * 1.2)
    b.set_xticks(range(len(counts)), ["CNN" if layer == "cnn" else layer.replace("_", " ") for layer in tuning])
    b.set_ylabel("SAE units that follow pitch\n(pitch explains over 10%\nof the unit's activity)")
    b.set_title("single units of an SAE (4096 per layer)", loc="left")
    style_axes(b)
    title(fig, "wav2vec2-base on AIBO: pitch can be read out of every layer, but the SAE's pitch units fade by layer 6")
    best = ", ".join(f"{float(ratio.max()) * 100:.0f}%" for ratio in tuning.values())
    fig.supxlabel("At the CNN and layer 1 the pitch units act as switches: each switches on or off at its own pitch, "
                  "together covering about 200 to 400 Hz.\nAt layers 6 and 11 only a few weak ones are left (pitch "
                  f"explains at most {best} of a unit's activity, left to right), while all dimensions together\n"
                  "still carry pitch: the information stays, its form changes.",
                  x=0.01, ha="left", fontsize=9)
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
    a.set_ylabel("Pearson correlation with pitch\n(within clips)")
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
    b.set_ylabel("Pearson correlation with pitch\n(within clips)")
    b.set_title("dimension 241 at every step (filled: highest of all 768)", loc="left")
    style_axes(b)
    title(fig, "wav2vec2-base on AIBO: one dimension follows pitch best")
    fig.supxlabel("Correlation: Pearson, between one dimension and F0 (eGeMAPS, voiced frames only), after standardising "
                  "every clip on its own (mean 0, sd 1)\nand pooling the frames of 250 AIBO clips. So only the rises "
                  "and falls within a clip count, not whether one child speaks higher than another.",
                  x=0.01, ha="left", fontsize=9)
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
    a.set_title("fitting the subspace, on the clips that chose the directions", loc="left")
    a.set_xlabel("pitch directions removed")
    a.set_ylabel("pitch read by a linear probe\n(R² on the fit clips)")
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
    fig.supxlabel("Why 100: we also let the removal run up to 400 directions. On AIBO it stops by itself after about "
                  "130, on EMoDB it runs to 400.\nPast about 100, the extra pitch directions carry no more of the "
                  "arousal change than the same number of random directions (in the swap test), so we keep 100.",
                  x=0.01, ha="left", fontsize=9)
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
    a.plot(factors, [change(internal, f"x{f:g}") for f in factors], color=PITCH, linewidth=2, marker="s",
           markerfacecolor="white", linestyle=DASHED, label="changed inside the pitch subspace")
    a.set_xticks(factors, ["0\n(flat)", "0.5", "1\n(unchanged)", "1.5", "2\n(doubled)"])
    a.set_xlabel("melody multiplied by")
    a.set_ylabel(AROUSAL)
    a.set_title("melody", loc="left")
    a.legend(loc="upper left", handlelength=5)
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
    input reproduces, per model (bars: 95% interval over clips; random: the range of 5 draws), with
    each part's fair share: how much of the frames' change lies in it."""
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
                fair = np.array([np.mean([p["energy"][v, f"random {c}"] for c in range(5)]) for v in versions])
            else:
                mean = np.array([p["share"][v, name][0] for v in versions])
                low, high = np.array([p["interval"][v, name][:, 0] for v in versions]).T
                fair = np.array([np.mean(p["energy"][v, name]) for v in versions])
            centres = x + (i - (len(parts) - 1) / 2) * width
            ax.bar(centres, mean, width, color=color, label=label,
                   yerr=np.clip([mean - low, high - mean], 0, None), ecolor="#555555", capsize=2,
                   error_kw={"linewidth": 1})
            ax.hlines(fair, centres - width / 2, centres + width / 2, color="black", linewidth=2.5, zorder=3)
        zero_line(ax)
        zero_line(ax, 1, linestyle=":")
        ax.set_xticks(x, ["melody flat\n(x0)", "melody doubled\n(x2)", "level\n4 st lower", "level\n4 st higher"])
        ax.set_title(f"{MODELS[model][0]}, {sizes[model]} directions per subspace", loc="left")
        style_axes(ax)
    axes[0].set_ylabel("share of the arousal change\nthat the swap reproduces (1 = all of it)")
    handles, labels = axes[-1].get_legend_handles_labels()
    tick = Line2D([], [], color="black", linewidth=2.5)
    axes[-1].legend(handles + [tick], labels + ["its fair share: how much of the frames'\nchange "
                                               "(transformer input) lies in that part"],
                    loc="upper left", bbox_to_anchor=(1.01, 1))
    title(fig, "AIBO: the transformer input of the unchanged clip, with one part swapped in from the changed clip")
    clips = len(next(iter(patching.values()))["kept"])
    fig.supxlabel("A bar above its black tick carries more of the arousal change than of the frames' change. "
                  f"The subspaces were found on one set of AIBO clips;\nthe swap test runs on {clips} other AIBO clips, "
                  "not used to find them.", x=0.01, ha="left", fontsize=9)
    save(fig, FIGURES / "09_swap_test.png")


def knob_fitting():
    """How the knob is fitted, drawn in two dimensions: the frames of one clip shifted down and up
    4 semitones, one arrow per voiced frame, the average arrow, and its part inside the pitch subspace."""
    direction = lambda degrees: np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])
    along = np.linspace(-0.85, 0.85, 7)  # frames spread across the move, so their arrows do not cross
    low = along[:, None] * direction(130) + np.array([0.05, -0.1, 0.1, -0.05, 0.0, 0.1, -0.1])[:, None] * direction(40)
    arrows = np.array([length * direction(angle) for angle, length in  # +4 st frame minus -4 st frame
                       zip((33, 46, 38, 50, 35, 43, 31), (1.0, 0.9, 1.1, 0.95, 1.05, 0.85, 1.0))])
    mean = arrows.mean(axis=0)
    subspace = direction(5)
    knob = (mean @ subspace) * subspace
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    for ax in axes:
        ax.axis("off")

    ax = axes[0]
    t = np.linspace(0, 1, 300)
    melody = 0.35 * np.sin(2 * np.pi * 1.2 * t + 0.6) + 0.15 * np.sin(2 * np.pi * 3.1 * t)
    voiced = ~((t > 0.42) & (t < 0.52))
    for offset, color, label in ((-0.6, LOWER, "4 st lower"), (0.6, HIGHER, "4 st higher")):
        ax.plot(t, np.where(voiced, melody + offset, np.nan), color=color, linewidth=2.5)
        ax.text(1.04, melody[-1] + offset, label, va="center", fontsize=9)
    ax.annotate("", xy=(-0.06, 1.3), xytext=(-0.06, -1.3), arrowprops={"arrowstyle": "->", "color": REST})
    ax.annotate("", xy=(1, -1.35), xytext=(-0.06, -1.35), arrowprops={"arrowstyle": "->", "color": REST})
    ax.text(-0.1, 0, "pitch", rotation=90, ha="right", va="center", fontsize=9)
    ax.text(0.47, -1.45, "time", ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.25, 1.35)
    ax.set_ylim(-1.7, 1.4)
    ax.set_title("1  Praat shifts one clip\n4 semitones down and up", loc="left")

    ax = axes[1]
    for a, b in zip(low, low + arrows):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": RANDOM, "shrinkA": 4, "shrinkB": 4})
    ax.scatter(*low.T, color=LOWER, s=30, zorder=3)
    ax.scatter(*(low + arrows).T, color=HIGHER, s=30, zorder=3)
    ax.text(0.65, -0.75, "frames,\n4 st lower", va="top", fontsize=9)
    ax.text(0.6, 1.3, "the same frames,\n4 st higher", va="bottom", fontsize=9)
    ax.set_title("2  Both go through the model: at the\ntransformer input, one arrow per voiced frame", loc="left")

    ax = axes[2]
    for a in arrows:
        ax.annotate("", xy=a, xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": RANDOM})
    ax.annotate("", xy=mean, xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "color": "black", "linewidth": 2.5})
    ax.text(*(mean + [0.08, -0.12]), "average arrow", va="top", fontsize=9)
    ax.set_title("3  Average the arrows of all clips used\nfor the pitch subspace, ÷ 8 = per semitone", loc="left")

    ax = axes[3]
    ax.plot(*np.array([-0.35 * subspace, 1.5 * subspace]).T, color=PITCH, linewidth=14, alpha=0.18,
            solid_capstyle="butt")
    ax.text(*(1.5 * subspace + [0, -0.12]), "pitch subspace", ha="right", va="top", fontsize=9)
    ax.annotate("", xy=mean, xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "color": "black", "linewidth": 2.5})
    ax.plot(*np.array([mean, knob]).T, color="black", linewidth=1, linestyle=":")
    ax.annotate("", xy=knob, xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "color": PITCH, "linewidth": 3})
    ax.text(*(knob / 2 + [0, -0.12]), "the knob", color="black", ha="center", va="top", fontsize=10, weight="bold")
    ax.text(*((mean + knob) / 2 + [0.06, 0]), "dropped", va="center", fontsize=9)
    ax.set_title("4  Keep only the part that lies\ninside the pitch subspace", loc="left")

    for ax in axes[1:]:
        ax.set_aspect("equal")
    axes[1].set_xlim(-1.0, 1.8)
    axes[1].set_ylim(-1.0, 1.8)
    for ax in axes[2:]:
        ax.set_xlim(-0.4, 1.7)
        ax.set_ylim(-0.65, 1.45)
    title(fig, "How the knob is fitted: one fixed move at the transformer input for one semitone higher pitch")
    fig.supxlabel("Drawn in 2 dimensions: really every frame is 1024 numbers and the pitch subspace has 100 directions. "
                  "Using the knob: add s times it to every voiced frame of an\nunchanged clip, and the model should "
                  "react as if the audio were s semitones higher. The next figure tests this on other clips.",
                  x=0.01, ha="left", fontsize=9)
    save(fig, FIGURES / "10_knob_fitting.png")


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
    clips = {dataset: len(k["kept"]) for (_, dataset), k in knobs.items()}
    fig.supxlabel("The knob and the pitch subspace were fitted on one set of clips; these curves are on other clips, "
                  "not used to fit them (" + ", ".join(f"{n} {dataset}" for dataset, n in clips.items()) + ").",
                  x=0.01, ha="left", fontsize=9)
    save(fig, FIGURES / "11_knob.png")


def slope(result):
    """A model's arousal change per semitone of pitch shift, in sd across clips: the mean of the
    slopes fitted per clip over all shifts."""
    return float(result["slopes"].mean() / result["sd"])


def pitch_sweep(sweeps):
    """Every model's arousal against a pitch shift of the whole clip, per dataset, with each line's
    slope per semitone."""
    fig, axes = plt.subplots(1, len(sweeps), figsize=(5 * len(sweeps), 4), sharey=True)
    for ax, (dataset, sweep) in zip(axes, sweeps.items()):
        shifts = list(sweep["shifts"])
        lines = []
        for name, r in sweep["results"].items():
            label, data, color, style = MODELS[name]
            lines += ax.plot(shifts, r["change"].mean(axis=0) / r["sd"], color=color, linestyle=style, linewidth=2,
                             marker="o", markersize=4, label=f"{label}, trained on {data}")
        slopes = ax.legend(lines, [f"{slope(r):+.3f}" for r in sweep["results"].values()], loc="lower right",
                           title="slope per semitone", handlelength=5)
        ax.add_artist(slopes)
        zero_line(ax)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xticks(shifts, [f"{s:+d}" if s else "0" for s in shifts])
        ax.set_xlabel("pitch of the whole clip shifted (semitones)")
        ax.set_title(f"{dataset} ({len(sweep['ids'])} clips)", loc="left")
        style_axes(ax)
    axes[0].set_ylabel(AROUSAL)
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), handlelength=5)
    title(fig, "Four emotion models, voice pitch shifted by Praat (IEMOCAP models: arousal = P(angry) + P(happy))")
    save(fig, FIGURES / "12_pitch_sweep.png")


def actors(bias):
    """The actors' table: per actor sex and natural voice pitch (relative to the own sex), and the
    clips with the listeners' ratings."""
    voice, male = bias["voice"], bias["male"]
    pitch = (voice - voice.groupby(male).transform("mean")).rename("pitch")
    return bias["clips"], male, voice, pitch


def voices(bias, sweep):
    """Every CREMA-D actor's natural voice pitch (the mean F0 of their neutral clips), and what the
    MSP-Podcast models' pitch slopes on CREMA-D (from the pitch sweep) predict when every actor gets the same pitch."""
    _, male, voice, _ = actors(bias)
    hz = 2 ** (voice / 12)
    fig, ax = plt.subplots(figsize=(11.5, 3.4))
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(hz))
    means, labels = [], []
    for row, (sex, color, label) in enumerate(((0, WOMEN, "women"), (1, MEN, "men"))):
        keep = (male == sex).to_numpy()
        means.append(2 ** (voice[keep].mean() / 12))
        ax.scatter(hz[keep], row + jitter[keep], color=color, s=22, alpha=0.8)
        ax.plot([means[-1]] * 2, [row - 0.3, row + 0.3], color="black", linewidth=2)
        labels.append(f"{label}\n{keep.sum()} actors\nsd {voice[keep].std():.1f} st")
    gap = voice[male == 0].mean() - voice[male == 1].mean()
    ax.annotate("", xy=(means[0], 0.5), xytext=(means[1], 0.5), arrowprops={"arrowstyle": "<->", "linewidth": 1.2})
    ax.text(np.sqrt(means[0] * means[1]), 0.56, f"{gap:.1f} semitones", ha="center", va="bottom")
    predictions = "\n".join(f"{MODELS[name][0].split(' (')[0]}: {slope(sweep['results'][name]):+.3f} × {gap:.1f} = "
                            f"{slope(sweep['results'][name]) * gap:+.2f} sd"
                            for name in ("wav2vec2-large-emotion", "wavlm-large-odyssey"))
    ax.text(1.03, 0.5, "Prediction: with the same pitch for everyone,\nmen move up "
                       f"{gap:.1f} st relative to women, so\ntheir arousal should rise relative to women's\n"
                       "by the slope on CREMA-D (pitch sweep) × gap:\n\n" + predictions,
            transform=ax.transAxes, va="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks([100, 125, 150, 200, 250, 300], ["100", "125", "150", "200", "250", "300"])
    ax.minorticks_off()
    ax.set_xlim(hz.min() * 0.95, hz.max() * 1.08)
    ax.set_yticks([0, 1], labels)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("natural voice pitch (Hz, mean of the actor's neutral clips; black: mean of the group)")
    style_axes(ax, grid="x")
    title(fig, f"CREMA-D: men's voices are {gap:.1f} semitones lower than women's on average")
    save(fig, FIGURES / "13_voice_pitch_cremad.png")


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
    save(fig, FIGURES / "14_voice_bias_per_actor.png")


def coefficient_panels(axes, groups, series):
    """c (men vs women) and d (per semitone) in two panels, with one point and its 95% interval per
    group and series: series maps a label to (color, marker, filled, {group: (coefficients, half-widths)})."""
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


def men_and_pitch(fit):
    """c and d with their 95% half-widths, from a regression on listeners, man and voice pitch."""
    b, h = fit
    return b[1:], h[1:]


def prediction(ax, bias, sweep, models):
    """Per model: the rise of men's arousal relative to women's when every actor gets the same pitch,
    as its pitch slope on CREMA-D predicts (slope times the men's shift relative to women)
    against the measured one (the same clips before and after, per actor, with a 95% interval)."""
    clips, male, voice, pitch = actors(bias)
    gap = voice[male == 0].mean() - voice[male == 1].mean()
    lim = (-0.15, 0.37)
    ax.plot(lim, lim, color=RANDOM, linestyle="--", linewidth=1)
    ax.text(0.1, 0.125, "prediction = result", ha="center", va="bottom", rotation=45, rotation_mode="anchor",
            color=REST, fontsize=8.5)
    place = {"hubert-large-superb-er": (0.01, -0.04, "left", "top")}  # its neighbour sits to the right
    for name in models:
        predicted = slope(sweep["results"][name]) * gap
        b, h = paired_change(clips, bias["outputs"]["same pitch for all"][name][:, 0],
                             bias["outputs"]["resynthesised"][name][:, 0], male, pitch)
        ax.errorbar(predicted, b[0], yerr=h[0], fmt="o", color=MODELS[name][2], markersize=7, capsize=3)
        dx, dy, ha, va = place.get(name, (0.015, 0, "left", "center"))
        ax.text(predicted + dx, b[0] + dy, SHORT[name].replace("\n", " "), ha=ha, va=va, fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=4)
    zero_line(ax)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"predicted: slope on CREMA-D × {gap:.1f} st (sd)")
    ax.set_ylabel("measured (sd, 95% interval)")
    ax.set_title("change for men when every actor\ngets the same pitch: predicted vs measured", loc="left")
    style_axes(ax, grid="both")


def bias_coefficients(bias, sweep):
    """c and d of every model, on the original audio and with every actor at the same pitch, and the
    change for men next to what each model's pitch slope predicts."""
    models = list(MODELS)
    fits = lambda version: {name: men_and_pitch(bias["fits"][version, name]) for name in models}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    coefficient_panels(axes, models, {"original audio": (RANDOM, "o", True, fits("original")),
                                      "every actor at the same pitch (Praat)": ("black", "o", False,
                                                                                fits("same pitch for all"))})
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
    prediction(axes[2], bias, sweep, models)
    title(fig, "CREMA-D: what each model gives men and higher voices, beyond what listeners heard (95% intervals)")
    save(fig, FIGURES / "15_voice_bias_coefficients.png")


def knob_fix(bias, fixes):
    """c and d of both MSP-Podcast models: original audio, same pitch in the audio, and the same
    shift done by the knob inside the model (fitted on AIBO or on EMoDB, never on CREMA-D)."""
    models = list(fixes)
    audio = lambda version: {name: men_and_pitch(bias["fits"][version, name]) for name in models}
    knob = lambda dataset: {name: men_and_pitch(fixes[name]["fits"][dataset, "same pitch for all"]) for name in models}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    coefficient_panels(axes, models, {"original audio": (RANDOM, "o", True, audio("original")),
                                      "same pitch in the audio (Praat)": ("black", "o", False,
                                                                          audio("same pitch for all")),
                                      "same pitch by the knob fitted on AIBO": (PITCH, "s", True, knob("aibo")),
                                      "same pitch by the knob fitted on EMoDB": (PITCH, "s", False, knob("emodb"))})
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    title(fig, "CREMA-D: every actor moved to the same pitch, in the audio or by the knob inside the model")
    save(fig, FIGURES / "16_knob_fix.png")


def pdf():
    """Every figure on its own A4 landscape page, in story order, scaled to fit the page and centred."""
    path = FIGURES / "figures.pdf"
    with PdfPages(path) as pages:
        for figure in sorted(FIGURES.glob("[0-9][0-9]_*.png")):
            image = plt.imread(figure)
            fig = plt.figure(figsize=(11.69, 8.27))
            ax = fig.add_axes((0.04, 0.05, 0.92, 0.9))  # imshow keeps the shape, so a wide figure fits the width
            ax.imshow(image, interpolation="none")
            ax.axis("off")
            pages.savefig(fig)
            plt.close(fig)
    print(f"Saved → {path}")


def main(args):
    cfg = load_config(args.config)
    root = cfg["paths"]["output_dir"]
    results = root / "experiments"
    pitch_in_every_layer(load(root / "frame_correlation" / "aibo_wav2vec2-base.pt"),
                         {layer: load(root / "sae" / "aibo" / f"tuning_curves_wav2vec2-base_{layer}_s99.pt")["ratio"]
                          for layer in ("cnn", "layer_1", "layer_6", "layer_11")})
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
    sweeps = {name: load(results / f"pitch_sweep_{dataset}.pt")
              for name, dataset in (("AIBO", "aibo"), ("EMoDB", "emodb"), ("CREMA-D", "cremad"))}
    knob_fitting()
    knob({(model, name): load(results / f"pitch_knob_{dataset}{suffix}.pt")
          for model, suffix in models for name, dataset in (("AIBO", "aibo"), ("EMoDB", "emodb"))})
    pitch_sweep(sweeps)
    bias = load(results / "voice_bias_cremad.pt")
    voices(bias, sweeps["CREMA-D"])
    bias_scatter(bias, ["wav2vec2-large-emotion", "wavlm-large-odyssey"])
    bias_coefficients(bias, sweeps["CREMA-D"])
    knob_fix(bias, {"wav2vec2-large-emotion": load(results / "pitch_fix_cremad.pt"),
                    "wavlm-large-odyssey": load(results / "pitch_fix_cremad_wavlm-large-odyssey.pt")})
    pdf()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The figures of the story")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
