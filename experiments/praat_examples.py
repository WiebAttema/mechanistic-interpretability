"""What Praat's pitch changes do to the audio: for a few clips (one per class), the original and every version
the experiments use (resynthesised unchanged, melody flattened or doubled, level 4 semitones down or up) as wav
files to listen to, and one figure per clip: each version's spectrogram with Praat's F0 on top, and the
long-term average spectrum of every version (a pitch change that leaves the formants alone moves the
harmonics but not the envelope). Printed per version: mean and sd of F0, and how far its long-term spectrum
is from the unchanged resynthesis (mean absolute difference, dB, 0 to 5 kHz).

    python -m experiments.praat_examples --dataset emodb
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram

from audiointerp.config import load_config
from audiointerp.data import DATASETS, SAMPLING_RATE, analysis_clips, load_audio
from experiments.praat import f0_semitones, praat_pitch, resynthesise

VERSIONS = {"original": None, "x1": (1, 0), "x0": (0, 0), "x2": (2, 0), "-4 st": (1, -4), "+4 st": (1, 4)}
TOP = 5000  # Hz shown


def log_spectrogram(signal):
    f, t, power = spectrogram(signal, SAMPLING_RATE, nperseg=512, noverlap=384)
    keep = f <= TOP
    return f[keep], t, 10 * np.log10(power[keep] + 1e-10)


def main(args):
    cfg = load_config(args.config)
    out = cfg["paths"]["output_dir"] / "experiments" / "praat_examples" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    clips, seen = [], set()
    for clip in analysis_clips(cfg, args.dataset, 0):
        if clip.label not in seen:
            seen.add(clip.label)
            clips.append(clip)
    for clip in clips[: args.clips]:
        signal = load_audio(clip.path, cfg["max_duration_sec"][args.dataset])
        audio = {v: signal if p is None else resynthesise(signal, *p) for v, p in VERSIONS.items()}
        if any(a is None for a in audio.values()):
            print(f"{clip.id}: too little voice for Praat, skipped")
            continue
        fig, axes = plt.subplots(len(VERSIONS) + 1, 1, figsize=(9, 2.1 * (len(VERSIONS) + 1)))
        ltas = {}
        for ax, (v, a) in zip(axes, audio.items()):
            wavfile.write(out / f"{clip.id}_{v.replace(' ', '')}.wav", SAMPLING_RATE, a.astype(np.float32))
            f, t, db = log_spectrogram(a)
            ltas[v] = db.mean(axis=1)
            ax.pcolormesh(t, f, db, shading="auto", cmap="magma", vmin=db.max() - 80, vmax=db.max())
            pitch = praat_pitch(a)
            hz = pitch.selected_array["frequency"]
            ax.plot(pitch.xs(), np.where(hz > 0, hz, np.nan), color="cyan", lw=1.5)
            ax.set_ylim(0, TOP)
            ax.set_ylabel("Hz")
            ax.set_title(v, loc="left", fontsize=9)
        for v, curve in ltas.items():
            axes[-1].plot(f, curve, lw=1, label=v)
        axes[-1].set_xlabel("Hz")
        axes[-1].set_ylabel("dB")
        axes[-1].set_title("long-term average spectrum", loc="left", fontsize=9)
        axes[-1].legend(fontsize=7, ncol=3)
        fig.suptitle(f"{args.dataset} {clip.id} ({clip.label})", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"{clip.id}.png", dpi=110)
        plt.close(fig)
        print(f"\n{clip.id} ({clip.label})")
        for v, a in audio.items():
            st = f0_semitones(a)
            print(f"{v:>9}: F0 mean {st.mean():6.1f} st, sd {st.std():4.1f} st; long-term spectrum vs x1 "
                  f"{np.abs(ltas[v] - ltas['x1']).mean():4.1f} dB")
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Listen to and look at Praat's pitch changes.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--clips", type=int, default=4, help="How many clips (one per class).")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
