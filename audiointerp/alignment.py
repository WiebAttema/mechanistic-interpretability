"""Are eGeMAPS frames and model frames paired at the right moment?

--synthetic: two made-up vowels in which one thing changes at exactly 1.5 s: the pitch jumps
from 200 to 380 Hz, or the vowel starts after silence. openSMILE and the model both run on them,
and for every descriptor and every top pitch unit we read off when it crosses halfway from its
level before the change to its level after it, on the time axis the analyses use: the centre of
openSMILE's reported window, and the centre of a model frame. A crossing at +0 ms means the
track sits where the analyses think it sits.

Default, on the real per-frame clips: a lag scan. Every descriptor is shifted against the frames
of one layer by -4 to +4 eGeMAPS rows (10 ms each) and the held-out R² of all channels is
measured at every shift, once with openSMILE's reported times (raw) and once with the 60 ms
descriptors moved as all analyses now do (corrected). Where the pairing is right, a descriptor
is predicted best at shift 0.

--figure: one summary figure from the saved lag scan, for explaining the fix: the timeline of
one eGeMAPS row and the cnn frames, R² against shift, and R² before and after the correction.

    python -m audiointerp.alignment --synthetic --dataset aibo --model wav2vec2-base
    python -m audiointerp.alignment --dataset aibo --model wav2vec2-base
    python -m audiointerp.alignment --figure --dataset aibo --model wav2vec2-base
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import lfilter
from transformers import AutoConfig

from audiointerp.config import load_config
from audiointerp.data import DATASETS, SAMPLING_RATE, subset_suffix
from audiointerp.encoders import load_encoder
from audiointerp.data import SAMPLING_RATE as SR
from audiointerp.frame_correlation import (F0, WIDE, WIDE_DELAY, frame_centres, heldout_r2, layer_layout,
                                           load_aligned, per_descriptor, sae_transforms)
from audiointerp.plotting import FALLBACK_COLOR, model_color, save, style_axes
from audiointerp.sae.model import sae_dir
from audiointerp.utils import pick_device

CHANGE = 1.5     # seconds: when the synthetic signals change
DURATION = 3.0
BEFORE, AFTER = (0.8, 1.3), (1.7, 2.2)  # where the levels before and after the change are read
LOUDNESS = "Loudness_sma3"


def vowel(f0, amplitude):
    """A child-like /a/: harmonics of f0 (Hz, one value per sample) up to 7 kHz, each 6 dB per
    octave weaker, through three formant resonators (1000, 1600, 3200 Hz); amplitude per sample."""
    phase = 2 * np.pi * np.cumsum(f0) / SAMPLING_RATE
    source = sum(np.sin(k * phase) / k * (k * f0 < 7000) for k in range(1, 40))
    for freq, bandwidth in ((1000, 100), (1600, 120), (3200, 200)):
        r = np.exp(-np.pi * bandwidth / SAMPLING_RATE)
        source = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * freq / SAMPLING_RATE), r * r], source)
    noise = 1e-4 * np.random.RandomState(0).randn(len(source))  # no digital silence
    return (0.5 * amplitude * source / np.abs(source).max() + noise).astype(np.float32)


def synthetic_signals():
    t = np.arange(int(DURATION * SAMPLING_RATE)) / SAMPLING_RATE
    return {"pitch jump 200 to 380 Hz": vowel(np.where(t < CHANGE, 200.0, 380.0), np.ones_like(t)),
            "vowel onset after silence": vowel(np.full_like(t, 250.0), (t >= CHANGE).astype(float))}


def crossing(times, values):
    """When a track crosses halfway from its level before the change to its level after it, in
    seconds (linear between the two samples around the crossing); None if the change is not the
    main thing happening around 1.5 s."""
    level = lambda span: np.median(values[(times > span[0]) & (times < span[1])])
    a, b = level(BEFORE), level(AFTER)
    near = (times > BEFORE[1]) & (times < AFTER[0])
    t, v = times[near], values[near]
    if abs(b - a) < 0.5 * np.ptp(v):
        return None
    side = np.sign(v - (a + b) / 2)
    flips = np.flatnonzero(side[:-1] != side[1:])
    if not len(flips):
        return None
    i = flips[0]
    return float(t[i] + ((a + b) / 2 - v[i]) * (t[i + 1] - t[i]) / (v[i + 1] - v[i]))


def scaled(values):
    """A track from about its lowest (0) to about its highest value (1), for plotting."""
    lo, hi = np.percentile(values, 1), np.percentile(values, 99)
    return (values - lo) / max(hi - lo, 1e-9)


def main_synthetic(args, cfg):
    import opensmile

    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.LowLevelDescriptors)
    hf_cache = cfg["paths"]["hf_cache"]
    encoder = load_encoder(cfg["models"][args.model], pick_device(), cache_dir=str(hf_cache) if hf_cache else None)
    step, seen = layer_layout(AutoConfig.from_pretrained(cfg["models"][args.model]["hf_id"],
                                                         cache_dir=str(hf_cache) if hf_cache else None))["cnn"]
    encode = sae_transforms(cfg, args.dataset, args.model, ["cnn"], args.sparsity)["cnn"]
    curves = torch.load(sae_dir(cfg, args.dataset) / f"tuning_curves_{args.model}_cnn_s{args.sparsity}.pt",
                        weights_only=True)
    units = curves["ratio"].argsort(descending=True)[:args.units].tolist()

    results, panels = {}, {}
    for name, signal in synthetic_signals().items():
        eg = smile.process_signal(signal, SAMPLING_RATE)
        start = eg.index.get_level_values("start").total_seconds().to_numpy()
        end = eg.index.get_level_values("end").total_seconds().to_numpy()
        centre = (start + (end - start).min() / 2)[:-1]  # every reported window is 20 ms but the last
        values = eg.to_numpy()[:-1]
        cnn = encoder(signal)["cnn"]
        times = frame_centres(len(cnn), step, seen).numpy()
        codes = encode(cnn).numpy()
        rows = {}
        for i, descriptor in enumerate(eg.columns):
            raw = crossing(centre, values[:, i])
            if raw is not None:
                moved = raw + (WIDE_DELAY * 0.01 if descriptor in WIDE else 0.0)
                rows[descriptor] = (raw - CHANGE, moved - CHANGE)
        unit_rows = {u: crossing(times, codes[:, u]) for u in units}
        rows.update({f"unit {u}": (c - CHANGE, c - CHANGE) for u, c in unit_rows.items() if c is not None})
        results[name] = rows
        panels[name] = (signal, centre, values, list(eg.columns), times, codes, unit_rows)
        print(f"\n{name}: crossing minus {CHANGE} s, in ms (reported time | corrected time)")
        for key, (raw, moved) in rows.items():
            print(f"  {key[:28]:>28} {1000 * raw:7.1f} | {1000 * moved:7.1f}" + ("   (60 ms window)" if key in WIDE else ""))

    out = cfg["paths"]["output_dir"] / "alignment" / f"synthetic_{args.model}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"results": results, "units": units, "change": CHANGE}, out)
    print(f"Saved → {out}")
    plot_synthetic(panels, args.model, out.with_suffix(".png"))


def plot_synthetic(panels, model, path):
    """Per signal (column): spectrogram; loudness and F0 at the centres of the reported windows,
    F0 also at its corrected time; the pitch units at the centres of the cnn frames."""
    fig, axes = plt.subplots(3, len(panels), figsize=(11, 7.5), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1, 1]})
    for col, (name, (signal, centre, values, names, times, codes, unit_rows)) in enumerate(panels.items()):
        ax = axes[0, col]
        ax.specgram(signal, NFFT=512, Fs=SAMPLING_RATE, noverlap=512 - 32, cmap="Greys")
        ax.set_ylim(0, 4000)
        ax.set_title(name, fontsize=10)
        ax = axes[1, col]
        f0, loud = values[:, names.index(F0)], values[:, names.index(LOUDNESS)]
        ax.plot(centre, scaled(loud), color=FALLBACK_COLOR, marker="o", markersize=3, label="loudness (20 ms window)")
        ax.plot(centre, scaled(f0), color="#c0392b", marker="o", markersize=3, label="F0, reported time (60 ms window)")
        ax.plot(centre + WIDE_DELAY * 0.01, scaled(f0), color="#c0392b", linestyle="--", marker="o", markersize=3,
                markerfacecolor="none", label="F0, corrected time (+20 ms)")
        ax = axes[2, col]
        for u, c in unit_rows.items():
            if c is not None:
                ax.plot(times, scaled(codes[:, u]), marker="o", markersize=3, label=f"unit {u}")
        for ax in axes[:, col]:
            ax.axvline(CHANGE, color="black", linewidth=0.8, linestyle=":")
            style_axes(ax, grid="x")
        axes[2, col].set_xlabel("time (s); dotted line: the change")
    axes[0, 0].set_ylabel("Hz")
    axes[1, 0].set_ylabel("eGeMAPS, scaled")
    axes[2, 0].set_ylabel(f"{model} cnn SAE\npitch units, scaled")
    axes[1, -1].legend(frameon=False, fontsize=7, loc="lower right")
    axes[2, 0].legend(frameon=False, fontsize=7, loc="center left")
    axes[2, -1].legend(frameon=False, fontsize=7, loc="center left")
    axes[0, 0].set_xlim(CHANGE - 0.12, CHANGE + 0.12)
    save(fig, path)


def lag_scan(cfg, dataset, model, layer, subset, lags, correct):
    """Held-out R² of every descriptor from all channels of the layer, (lags, descriptors), with
    activation row t paired with descriptor row t + lag."""
    hf_cache = cfg["paths"]["hf_cache"]
    layout = layer_layout(AutoConfig.from_pretrained(cfg["models"][model]["hf_id"],
                                                     cache_dir=str(hf_cache) if hf_cache else None))
    names, aligned, egemaps, voiced = load_aligned(cfg, dataset, model, {layer: layout[layer]},
                                                   subset=subset, correct=correct)
    scores = []
    for lag in lags:
        cut = lambda x, first: x[max(0, first): len(x) - max(0, -first)]  # drop rows without a partner
        xs = [cut(a, -lag) for a in aligned[layer]]
        es = [cut(e, lag) for e in egemaps]
        vs = [cut(v, lag) for v in voiced]
        scores.append(per_descriptor(heldout_r2, xs, es, vs, names))
    return names, torch.stack(scores)


def main_lag_scan(args, cfg):
    lags = list(range(-args.max_lag, args.max_lag + 1))
    scans = {version: lag_scan(cfg, args.dataset, args.model, args.layer, args.subset, lags, version == "corrected")
             for version in ("raw", "corrected")}
    names = scans["raw"][0]
    print(f"{args.model} {args.layer}: best shift per descriptor in ms (descriptor later than the frame = +), "
          "and R² at shift 0 and at the best shift")
    print(f"{'':>28} {'raw':>16} {'corrected':>16}")
    for i, name in enumerate(names):
        cells = []
        for version in ("raw", "corrected"):
            r2 = scans[version][1][:, i]
            best = int(r2.argmax())
            cells.append(f"{10 * lags[best]:+4d} {r2[lags.index(0)]:5.2f} {r2[best]:5.2f}")
        print(f"  {name[:26]:>26} {cells[0]:>16} {cells[1]:>16}" + ("  (60 ms window)" if name in WIDE else ""))
    out = (cfg["paths"]["output_dir"] / "alignment"
           / f"lag_scan_{args.dataset}_{args.model}_{args.layer}{subset_suffix(args.subset)}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"names": names, "lags_ms": [10 * lag for lag in lags],
                "r2": {version: scan[1] for version, scan in scans.items()}}, out)
    print(f"Saved → {out}")
    plot_lag_scan(names, lags, {version: scan[1] for version, scan in scans.items()}, args.dataset, args.model,
                  args.layer, out.with_suffix(".png"))


def plot_lag_scan(names, lags, r2, dataset, model, layer, path):
    """R² against shift, each descriptor scaled to its own best, raw and corrected side by side."""
    shown = [LOUDNESS, "alphaRatio_sma3", "mfcc1_sma3", "F1frequency_sma3nz",
             F0, "HNRdBACF_sma3nz", "logRelF0-H1-H2_sma3nz"]
    ms = [10 * lag for lag in lags]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (version, scores) in zip(axes, r2.items()):
        for name in shown:
            i = names.index(name)
            wide = name in WIDE
            ax.plot(ms, scores[:, i] / scores[:, i].max(), marker="o", markersize=3,
                    color=model_color(model) if not wide else "#c0392b", alpha=1.0 if name in (LOUDNESS, F0) else 0.45,
                    linestyle="--" if wide else "-", label=name.replace("_sma3nz", "").replace("_sma3", ""))
        ax.axvline(0, color="black", linewidth=0.8, linestyle=":")
        ax.set_title(f"{version} eGeMAPS times", fontsize=10)
        ax.set_xlabel("shift of the descriptor against the frames (ms)")
        style_axes(ax, grid="both")
    axes[0].set_ylabel(f"held-out R² from all {layer} channels,\nscaled to its own best")
    axes[1].legend(frameon=False, fontsize=7, title="dashed: 60 ms window", title_fontsize=7)
    fig.suptitle(f"{model} on {dataset}: where each descriptor is predicted best", x=0.02, ha="left")
    save(fig, path)


PITCH_COLOR, NOW_COLOR = "#c0392b", "#1f8a5b"


def draw_timeline(ax, row, step_ms, seen_ms, cnn_color):
    """One eGeMAPS row (reported 20 ms window), the 60 ms window its F0 is measured on, the row
    its F0 is moved to, and the cnn frames, with the frame paired before (red, dashed) and now (green)."""
    t0, t1 = 10 * row - 25, 10 * row + 75
    lanes = {f"row {row} (reported)": 4.2, "F0 window": 3.0, f"row {row + 2} (F0 now)": 1.9, "cnn frames": 0.6}
    box = lambda a, b, y, h, **kw: ax.add_patch(plt.Rectangle((a, y), b - a, h, **kw))
    box(10 * row, 10 * row + 20, 4.0, 0.45, facecolor=FALLBACK_COLOR, alpha=0.35, edgecolor=FALLBACK_COLOR)
    box(10 * row, 10 * row + 60, 2.7, 0.8, facecolor="none", edgecolor=PITCH_COLOR, linewidth=1)
    u = np.linspace(0, 1, 200)
    ax.plot(10 * row + 60 * u, 2.72 + 0.72 * np.exp(-0.5 * ((u - 0.5) / 0.2) ** 2), color=PITCH_COLOR, linewidth=2)
    box(10 * row + 20, 10 * row + 40, 1.7, 0.45, facecolor=NOW_COLOR, alpha=0.2, edgecolor=NOW_COLOR, linestyle="--")
    before, now = row // 2, (row + 2) // 2
    for t in range(max(0, int(t0 // step_ms)), int(t1 // step_ms) + 1):
        a, y = t * step_ms, (0.1 if t % 2 == 0 else 0.75)
        style = (dict(edgecolor=PITCH_COLOR, linestyle="--", linewidth=2) if t == before else
                 dict(edgecolor=NOW_COLOR, linewidth=2.5) if t == now else dict(edgecolor=cnn_color, linewidth=1))
        box(a, a + seen_ms, y, 0.5, facecolor=cnn_color, alpha=0.18 if t not in (before, now) else 0.3, **style)
        ax.plot(a + seen_ms / 2, y + 0.25, "o", color=cnn_color, markersize=3)
        label = {before: f"frame {t}: paired before", now: f"frame {t}: paired now"}.get(t, f"frame {t}")
        ax.text(max(a, t0) + 1, y + 0.56 if t % 2 else y - 0.02, label, fontsize=7, va="bottom" if t % 2 else "top",
                color=PITCH_COLOR if t == before else NOW_COLOR if t == now else "black")
    centre = 10 * row + 30
    ax.axvline(centre, color=PITCH_COLOR, linestyle=":", linewidth=1.2)
    ax.text(centre + 1, 4.75, f"middle of the F0 window, {centre} ms", fontsize=8, color=PITCH_COLOR)
    ax.set_yticks(list(lanes.values()), list(lanes))
    ax.set_xlim(t0, t1)
    ax.set_ylim(-0.2, 5.0)
    ax.set_xlabel("time (ms)")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main_figure(args, cfg):
    hf_cache = cfg["paths"]["hf_cache"]
    step, seen = layer_layout(AutoConfig.from_pretrained(cfg["models"][args.model]["hf_id"],
                                                         cache_dir=str(hf_cache) if hf_cache else None))["cnn"]
    scan = torch.load(cfg["paths"]["output_dir"] / "alignment" / f"lag_scan_{args.dataset}_{args.model}_cnn.pt",
                      weights_only=False)
    names, lags, r2 = scan["names"], scan["lags_ms"], scan["r2"]
    zero = lags.index(0)
    fig = plt.figure(figsize=(11, 7.5))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.45, wspace=0.28)
    ax = fig.add_subplot(grid[0, :])
    draw_timeline(ax, 10, 1000 * step / SR, 1000 * seen / SR, model_color(args.model))
    ax.set_title("a  How eGeMAPS row 10 is paired with the cnn frames", loc="left", fontsize=10)

    ax = fig.add_subplot(grid[1, 0])
    i = names.index(F0)
    ax.plot(lags, r2["raw"][:, i], color=PITCH_COLOR, linestyle="--", marker="o", markersize=3, label="F0, before")
    ax.plot(lags, r2["corrected"][:, i], color=PITCH_COLOR, marker="o", markersize=3, label="F0, after the fix")
    ax.plot(lags, r2["corrected"][:, names.index(LOUDNESS)], color=FALLBACK_COLOR, marker="o", markersize=3,
            label="loudness (20 ms window, not moved)")
    ax.axvline(0, color="black", linewidth=0.6, linestyle=":")
    ax.set_xlabel("shift of the descriptor against the cnn frames (ms)")
    ax.set_ylabel("held-out R² from all cnn channels")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center")
    ax.set_title("b  Where each descriptor is predicted best", loc="left", fontsize=10)
    style_axes(ax, grid="both")

    ax = fig.add_subplot(grid[1, 1])
    shown = [(F0, "F0"), ("HNRdBACF_sma3nz", "HNR"), ("logRelF0-H1-A3_sma3nz", "H1-A3"),
             ("F2amplitudeLogRelF0_sma3nz", "F2 ampl."), (LOUDNESS, "loudness")]
    x = np.arange(len(shown))
    before = [float(r2["raw"][zero, names.index(n)]) for n, _ in shown]
    after = [float(r2["corrected"][zero, names.index(n)]) for n, _ in shown]
    ax.bar(x - 0.2, before, 0.4, color=FALLBACK_COLOR, label="before")
    ax.bar(x + 0.2, after, 0.4, color=[PITCH_COLOR if n in WIDE else FALLBACK_COLOR for n, _ in shown],
           label="after the fix")
    for k, (b, a) in enumerate(zip(before, after)):
        ax.text(k + 0.2, a + 0.02, f"{a:.2f}", ha="center", fontsize=7.5)
        ax.text(k - 0.2, b + 0.02, f"{b:.2f}", ha="center", fontsize=7.5, color=FALLBACK_COLOR)
    ax.set_xticks(x, [label for _, label in shown], fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("held-out R² at shift 0")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title("c  R² before and after (red: moved 60 ms descriptors)", loc="left", fontsize=10)
    style_axes(ax, grid="y")
    fig.suptitle(f"{args.model} on {args.dataset}: pitch descriptors were paired 20 ms too early", x=0.02,
                 ha="left", fontsize=11)
    save(fig, cfg["paths"]["output_dir"] / "alignment" / f"alignment_fix_{args.dataset}_{args.model}.png")


def main(args):
    cfg = load_config(args.config)
    if args.figure:
        main_figure(args, cfg)
    elif args.synthetic:
        main_synthetic(args, cfg)
    else:
        main_lag_scan(args, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the time alignment of eGeMAPS and model frames.")
    parser.add_argument("--dataset", required=True, choices=DATASETS,
                        help="Real clips for the lag scan; with --synthetic, whose SAE and tuning curves to use.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--synthetic", action="store_true", help="Run on two synthetic vowels instead.")
    parser.add_argument("--figure", action="store_true", help="Summary figure from the saved lag scan.")
    parser.add_argument("--layer", default="cnn", help="Lag scan: whose channels predict the descriptors.")
    parser.add_argument("--max-lag", type=int, default=4, help="Lag scan: largest shift in eGeMAPS rows (10 ms).")
    parser.add_argument("--subset", type=int, default=0, help="Lag scan: analysis subset of clips.")
    parser.add_argument("--sparsity", type=int, default=99, help="--synthetic: which cnn SAE.")
    parser.add_argument("--units", type=int, default=8, help="--synthetic: how many top pitch units to follow.")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
