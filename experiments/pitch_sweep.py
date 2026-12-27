"""Do emotion models read a speaker's voice pitch as arousal?

Every clip of both analysis subsets (or --clips random clips of the dataset) is resynthesised by Praat with its whole F0 contour shifted by
each of SHIFTS semitones (formants and timing untouched), and every model in SWEEP runs on every
version. The reference is the clip resynthesised unshifted (0 st), so the resynthesis itself cancels
out. Per model, the arousal-like output (arousal, or P(angry) + P(happy) for the 4-class models) is
compared in units of its sd over the original clips, and its slope per semitone is fitted per clip.

Models: audeering's and 3loi's Odyssey 2024 baseline (WavLM-large) are both trained on MSP-Podcast
for arousal, dominance and valence; the SUPERB ones on IEMOCAP's 4 classes (wav2vec2-base frozen,
HuBERT-large frozen). Any model of experiments.models also runs (--models); its first output takes
the arousal-like place, so for the MSP-Podcast 2.0 valence models it is valence.

    python -m experiments.pitch_sweep --dataset aibo
    python -m experiments.pitch_sweep --dataset emodb --config config.emodb.yaml
    python -m experiments.pitch_sweep --dataset cremad --config config.emodb.yaml
    python -m experiments.pitch_sweep --dataset msppodcast --config config.emodb.yaml --tag valence \
        --models w2v2-valence-s1 w2v2-valence-s2 w2v2-valence-s3
"""
import argparse

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from audiointerp.config import load_config
from audiointerp.data import DATASETS, SAMPLING_RATE, analysis_clips, load_audio, random_clips
from audiointerp.utils import pick_device
from experiments.models import MODELS, ModelNames, load_model
from experiments.praat import mean_f0, resynthesise

SHIFTS = (-8, -6, -4, -2, 0, 2, 4, 6, 8)
SWEEP = ("wav2vec2-large-emotion",  # audeering, MSP-Podcast
         "wavlm-large-odyssey",  # 3loi, MSP-Podcast
         "wav2vec2-base-superb-er",  # IEMOCAP, 4 classes
         "hubert-large-superb-er")  # IEMOCAP, 4 classes


def load_predictor(name, device, cfg):
    """A function from a clip's samples to the model's outputs, arousal-like first, and their names."""
    cache = str(cfg["paths"]["hf_cache"]) if cfg["paths"]["hf_cache"] else None
    if name in MODELS and name != "wavlm-large-odyssey":  # audeering's, the MSP-Podcast 2.0 ones, the readout
        encoder, head = load_model(name, device, cfg)
        return lambda signal: head(encoder(signal)), head.outputs
    if name == "wavlm-large-odyssey":
        model = AutoModelForAudioClassification.from_pretrained(MODELS[name], trust_remote_code=True,
                                                                cache_dir=cache).to(device).eval()
        mean, std = model.config.mean, model.config.std

        def predict(signal):
            x = torch.tensor((signal - mean) / (std + 1e-6), dtype=torch.float32, device=device)[None]
            return model(x, torch.ones_like(x))[0]
        return predict, ("arousal", "dominance", "valence")
    hf_id = f"superb/{name}"
    extractor = AutoFeatureExtractor.from_pretrained(hf_id, cache_dir=cache)
    model = AutoModelForAudioClassification.from_pretrained(hf_id, cache_dir=cache).to(device).eval()

    def predict(signal):
        x = extractor(signal, sampling_rate=SAMPLING_RATE, return_tensors="pt").input_values.to(device)
        p = model(x).logits[0].softmax(dim=0)  # neu, hap, ang, sad
        return torch.cat([p[2:3] + p[1:2], p])
    return predict, ("ang+hap", "neutral", "happy", "angry", "sad")


def main(args):
    cfg = load_config(args.config)
    device = pick_device()
    predictors = {name: load_predictor(name, device, cfg) for name in args.models}
    clips = analysis_clips(cfg, args.dataset, 0) + analysis_clips(cfg, args.dataset, 1)
    if args.clips:
        clips = random_clips(cfg, args.dataset, args.clips)

    versions = ["original"] + [f"{s:+d} st" for s in SHIFTS]
    outputs = {name: [] for name in predictors}  # per model: (clips, versions, outputs)
    f0, kept = [], []
    for clip in clips:
        signal = load_audio(clip.path, cfg["max_duration_sec"].get(args.dataset))
        audio = [signal] + [resynthesise(signal, 1, s) for s in SHIFTS]
        if any(a is None for a in audio):
            continue
        kept.append(clip)
        f0.append([mean_f0(a) for a in audio])
        with torch.no_grad():
            for name, (predict, _) in predictors.items():
                outputs[name].append(torch.stack([predict(a) for a in audio]).float().cpu())
    outputs = {name: torch.stack(o).numpy() for name, o in outputs.items()}
    f0 = np.array(f0)  # (clips, versions)
    measured = np.nanmean(f0[:, 1:] - f0[:, [1 + SHIFTS.index(0)]], axis=0)
    print(f"{len(kept)} of {len(clips)} clips (the others have too little voice for Praat). Shift as measured by "
          "Praat: " + ", ".join(f"{s:+d} -> {m:+.1f}" for s, m in zip(SHIFTS, measured)))

    results = {}
    x = np.array(SHIFTS, dtype=float)
    print(f"\n{'arousal-like output':>36}{'sd':>8}{'per st (sd)':>28}  mean change per shift (sd)")
    for name, out in outputs.items():
        a = out[:, :, 0]  # arousal-like
        sd = a[:, 0].std()
        change = a[:, 1:] - a[:, [1 + SHIFTS.index(0)]]  # (clips, SHIFTS)
        slopes = change @ (x - x.mean()) / ((x - x.mean()) ** 2).sum()  # per clip
        slope, half = slopes.mean(), 1.96 * slopes.std() / np.sqrt(len(slopes))
        results[name] = {"outputs": predictors[name][1], "sd": sd, "change": change, "slopes": slopes}
        print(f"{name + ' ' + predictors[name][1][0]:>36}{sd:8.3f}"
              f"{f'{slope / sd:+.3f} [{(slope - half) / sd:+.3f}, {(slope + half) / sd:+.3f}]':>28}  "
              + " ".join(f"{c:+.2f}" for c in change.mean(axis=0) / sd))

    out = cfg["paths"]["output_dir"] / "experiments" / f"pitch_sweep_{args.dataset}{'_' + args.tag if args.tag else ''}{f'_clips{args.clips}' if args.clips else ''}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"shifts": SHIFTS, "versions": versions, "outputs": outputs, "f0": f0,
                "labels": np.array([clip.label for clip in kept]), "speakers": [clip.speaker for clip in kept],
                "ids": [clip.id for clip in kept], "results": results}, out)
    print(f"Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Do emotion models read voice pitch as arousal?")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--models", nargs="+", default=list(SWEEP), choices=ModelNames(dict.fromkeys([*SWEEP, *MODELS])),
                        help="Default: all of SWEEP; any model of experiments.models also works.")
    parser.add_argument("--tag", help="Added to the output file name (for a run with other models than SWEEP).")
    parser.add_argument("--clips", type=int, help="This many random clips of the whole dataset, not the analysis subsets.")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
