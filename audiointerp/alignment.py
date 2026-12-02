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

    python -m audiointerp.alignment --synthetic --dataset aibo --model wav2vec2-base
    python -m audiointerp.alignment --dataset aibo --model wav2vec2-base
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


def main(args):
    cfg = load_config(args.config)
    if args.synthetic:
        main_synthetic(args, cfg)
    else:
        main_lag_scan(args, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the time alignment of eGeMAPS and model frames.")
    parser.add_argument("--dataset", required=True, choices=DATASETS,
                        help="Real clips for the lag scan; with --synthetic, whose SAE and tuning curves to use.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--synthetic", action="store_true", help="Run on two synthetic vowels instead.")
    parser.add_argument("--layer", default="cnn", help="Lag scan: whose channels predict the descriptors.")
    parser.add_argument("--max-lag", type=int, default=4, help="Lag scan: largest shift in eGeMAPS rows (10 ms).")
    parser.add_argument("--subset", type=int, default=0, help="Lag scan: analysis subset of clips.")
    parser.add_argument("--sparsity", type=int, default=99, help="--synthetic: which cnn SAE.")
    parser.add_argument("--units", type=int, default=8, help="--synthetic: how many top pitch units to follow.")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
