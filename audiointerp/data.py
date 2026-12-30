"""FAU AIBO, EMoDB, CREMA-D and MSP-Podcast: clip index, audio loading and speaker-independent splits."""
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import audiofile
import numpy as np

SAMPLING_RATE = 16000
DATASETS = ("aibo", "emodb", "cremad", "msppodcast")

# IS2009 Emotion Challenge 5-class codes.
AIBO_LABELS = {"A": "anger", "E": "emphatic", "N": "neutral", "P": "positive", "R": "rest"}

# MSP-Podcast consensus classes.
MSP_EMOTIONS = {"A": "anger", "C": "contempt", "D": "disgust", "F": "fear", "H": "happiness", "N": "neutral",
                "O": "other", "S": "sadness", "U": "surprise", "X": "no agreement"}
# The MSP-Podcast partitions used, minus every clip that was outside a test set in a release an
# MSP-Podcast model was trained on (audeering: v1.7, Odyssey: v1.11): clips neither model has seen.
MSP_TEST = ("Test1",)
MSP_TRAINED_ON = ("v1.7", "v1.11")

# AIBO follows the INTERSPEECH 2009 protocol: Ohm school for training with two speakers
# held out for validation, Mont school for test. EMoDB speakers are the first two
# characters of the file name.
SPEAKER_SPLITS = {
    "aibo": {"val": {"Ohm_31", "Ohm_32"}, "test": {f"Mont_{i:02d}" for i in range(1, 26)}},
    "emodb": {"val": {"09", "10"}, "test": {"03", "08"}},
}


@dataclass(frozen=True)
class Clip:
    path: str
    label: str
    speaker: str

    @property
    def id(self):
        return Path(self.path).stem


def load_index(dataset, cfg):
    """Every labelled clip of a dataset, in a fixed order."""
    if dataset == "aibo":
        return _aibo_index(cfg["paths"]["aibo"])
    if dataset == "emodb":
        return _emodb_index(cfg["paths"]["emodb"])
    if dataset == "cremad":
        return _cremad_index(cfg["paths"].get("cremad"))
    if dataset == "msppodcast":
        return _msppodcast_index(cfg["paths"].get("msppodcast"))
    raise ValueError(f"Unknown dataset {dataset!r}; options: {DATASETS}")


def _aibo_index(root):
    """Each line of the label file is "<chunk> <label code> <confidence>". The confidence
    is ignored: every chunk is used with its majority label."""
    labels_file = Path(root) / "labels" / "IS2009EmotionChallenge" / "chunk_labels_5cl_corpus.txt"
    if not labels_file.exists():
        raise FileNotFoundError(f"AIBO label file not found: {labels_file} (set paths.aibo in the config)")
    clips = []
    for line in labels_file.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        chunk, code = parts[0], parts[1]
        speaker = "_".join(chunk.split("_")[:2])  # "Mont_01_000_00" -> "Mont_01"
        clips.append(Clip(str(Path(root) / "wav" / f"{chunk}.wav"), AIBO_LABELS[code], speaker))
    return clips


def _emodb_index(cache_root):
    import audb  # deferred: slow to import and only needed for EMoDB

    db = audb.load("emodb", version="2.0.0", sampling_rate=SAMPLING_RATE, mixdown=True,
                   format="wav", cache_root=str(cache_root) if cache_root else None, verbose=False)
    emotions = db["emotion"].get()["emotion"]
    return [Clip(path, emotion, Path(path).name[:2]) for path, emotion in emotions.items()]


def _cremad_index(cache_root):
    """CREMA-D: 91 actors, each clip labelled with the emotion the actor was asked to present
    (no speaker split defined, so use it with frames.split: all). Clips with audio issues are left out."""
    import audb  # deferred: slow to import

    db = audb.load("crema-d", version="1.3.0", sampling_rate=SAMPLING_RATE, mixdown=True,
                   format="wav", cache_root=str(cache_root) if cache_root else None, verbose=False)
    files = db["files"].get()
    clips = []
    for split in ("train", "dev", "test"):
        for path, emotion in db[f"emotion.categories.desired.{split}"].get()["emotion"].items():
            if not files.loc[path, "corrupted"]:
                clips.append(Clip(path, emotion, str(files.loc[path, "speaker"])))
    return clips


def msp_labels(root, partitions=MSP_TEST):
    """MSP-Podcast's consensus labels of the clips of partitions (default MSP_TEST) no MSP-Podcast model was trained on, indexed by
    file name: EmoClass, EmoAct (the listeners' mean arousal, 1 to 7), EmoVal, EmoDom, SpkrID, Gender.
    About 1% of the audio is in the release twice under two names (whole episodes under two podcast
    numbers, each copy with its own labels); kept, as agreed with the supervisor (17 Dec 2026)."""
    import pandas as pd

    if root is None:
        raise FileNotFoundError("set paths.msppodcast in the config")
    labels = pd.read_csv(Path(root) / "Labels" / "labels_consensus.csv", index_col="FileName", dtype={"SpkrID": str})
    seen = set()  # lines are "<partition>; <file name>"
    for version in MSP_TRAINED_ON:
        partitions = Path(root) / "Previous_releases_information" / "previous_releases_info" / version / "Partitions.txt"
        for line in partitions.read_text().splitlines():
            partition, _, name = line.partition(";")
            if not partition.strip().startswith("Test"):
                seen.add(name.strip())
    return labels[labels["Split_Set"].isin(partitions) & ~labels.index.isin(seen)]


def _msppodcast_index(root):
    """MSP-Podcast: the clips of MSP_TEST with their consensus class (no speaker split defined here, so use
    it with frames.split: all)."""
    return [Clip(str(Path(root) / "Audios" / name), MSP_EMOTIONS[row.EmoClass], row.SpkrID)
            for name, row in msp_labels(root).iterrows()]


def label_names(clips):
    """Sorted class names; a clip's label index is its position in this list."""
    return sorted({clip.label for clip in clips})


def load_audio(path, max_duration_sec=None):
    """Mono 16 kHz float32 signal, truncated to max_duration_sec. Other sampling rates are resampled
    (about 0.2% of MSP-Podcast is at 44.1 kHz)."""
    signal, sr = audiofile.read(path, always_2d=False)
    if signal.ndim != 1:
        raise ValueError(f"{path}: expected mono audio, got shape {signal.shape}")
    if max_duration_sec is not None:
        signal = signal[: int(max_duration_sec * sr)]
    if sr != SAMPLING_RATE:
        from scipy.signal import resample_poly  # deferred: only needed for the few files at another rate
        g = gcd(sr, SAMPLING_RATE)
        signal = resample_poly(signal, SAMPLING_RATE // g, sr // g)
    return signal.astype(np.float32)


def split_indices(speakers, dataset):
    """Speaker-independent {"train", "val", "test"} -> clip indices."""
    split = SPEAKER_SPLITS[dataset]
    indices = {"train": [], "val": [], "test": []}
    for i, speaker in enumerate(speakers):
        if speaker in split["test"]:
            indices["test"].append(i)
        elif speaker in split["val"]:
            indices["val"].append(i)
        else:
            indices["train"].append(i)
    return indices


def frame_subset(clips, labels, dataset, frames_cfg):
    """{clip index: its place in its class's random order} for up to frames_cfg["per_class"]
    random clips per class from one split. The order depends only on the seed, so raising
    per_class keeps the clips already chosen and adds new ones after them."""
    if frames_cfg["split"] == "all":
        pool = list(range(len(clips)))
    else:
        pool = split_indices([clip.speaker for clip in clips], dataset)[frames_cfg["split"]]
    rng = np.random.RandomState(frames_cfg["seed"])
    chosen = {}
    for label in labels:
        candidates = [i for i in pool if clips[i].label == label]
        order = rng.permutation(candidates)[: frames_cfg["per_class"]]
        chosen.update({int(i): place for place, i in enumerate(order)})
    return chosen


def analysis_clips(cfg, dataset, subset=0):
    """The per-frame clips of one analysis subset: places subset * subset_size up to
    (subset + 1) * subset_size of every class's order. Subset 0 is the original set; the
    others are controls on clips no earlier analysis has seen."""
    clips = load_index(dataset, cfg)
    size = cfg["frames"]["subset_size"]
    chosen = frame_subset(clips, label_names(clips), dataset, cfg["frames"])
    picked = sorted((clips[i] for i, place in chosen.items() if place // size == subset), key=lambda c: c.id)
    if not picked:
        raise ValueError(f"Subset {subset} is empty: raise frames.per_class "
                         f"(now {cfg['frames']['per_class']}) and extract again.")
    return picked


def random_clips(cfg, dataset, n, exclude=()):
    """n clips of the whole dataset drawn at random (fixed seed: in their natural class mix, unlike the analysis
    subsets), leaving out the clip ids in exclude."""
    clips = [clip for clip in load_index(dataset, cfg) if clip.id not in set(exclude)]
    picked = np.random.RandomState(0).permutation(len(clips))[:n]
    return sorted((clips[i] for i in picked), key=lambda c: c.id)


def subset_suffix(subset):
    """File name suffix of an analysis subset; subset 0 keeps the original names."""
    return f"_subset{subset}" if subset else ""
