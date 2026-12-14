"""Praat (via parselmouth): F0 of a clip, and the clip resynthesised with its F0 contour changed."""
import numpy as np
import parselmouth
import torch
from parselmouth.praat import call

from audiointerp.data import SAMPLING_RATE

PITCH_RANGE = (75, 600)  # Hz, Praat's defaults


def resynthesise(signal, factor=1, shift=0):
    """The clip with its F0 contour scaled around its mean by factor (0 = monotone, 2 = doubled
    melody) and shifted by shift semitones; formants and timing untouched. None if Praat finds
    fewer than 3 pitch points."""
    sound = parselmouth.Sound(signal, sampling_frequency=SAMPLING_RATE)
    manipulation = call(sound, "To Manipulation", 0.01, *PITCH_RANGE)
    tier = call(manipulation, "Extract pitch tier")
    n = call(tier, "Get number of points")
    if n < 3:
        return None
    log_mean = float(np.mean([np.log(call(tier, "Get value at index", i)) for i in range(1, n + 1)]))
    call(tier, "Formula...", f"exp({log_mean!r} + {factor} * (ln(self) - {log_mean!r})) * 2^({shift}/12)")
    call([tier, manipulation], "Replace pitch tier")
    return call(manipulation, "Get resynthesis (overlap-add)").values[0].astype(np.float32)


def praat_pitch(signal):
    return parselmouth.Sound(signal, sampling_frequency=SAMPLING_RATE).to_pitch(pitch_floor=PITCH_RANGE[0],
                                                                                pitch_ceiling=PITCH_RANGE[1])


def f0_semitones(signal):
    """F0 of the voiced frames, in semitones above 1 Hz; empty if there are fewer than 3."""
    hz = praat_pitch(signal).selected_array["frequency"]
    return 12 * np.log2(hz[hz > 0]) if (hz > 0).sum() >= 3 else np.array([])


def mean_f0(signal):
    """Mean F0 over the voiced frames, in semitones above 1 Hz (nan if too few)."""
    f0 = f0_semitones(signal)
    return float(f0.mean()) if len(f0) else np.nan


def voicing(signal, centres):
    """(frames, 1): 1 where Praat finds a pitch at the frame's centre (in seconds), else 0."""
    p = praat_pitch(signal)
    return torch.tensor([float(not np.isnan(p.get_value_at_time(float(t)))) for t in centres])[:, None]
