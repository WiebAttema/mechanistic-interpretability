"""Emotion models trained on MSP-Podcast, opened up at layer_0.

The two public ones predict arousal, dominance and valence together. The MSP-Podcast 2.0 ones (FINE_TUNED)
are three encoders (ENCODERS: wav2vec2-large-robust, the same after fine-tuning for speech recognition, and
Whisper-medium's encoder) fine-tuned for arousal alone or valence alone, 3 seeds each, on Release 2.0's
Train partition (by Ali Ozan Memetoglu; README.md in SER_MODELS). Their weights are for use within the
chair only: they stay on the NAS and never go into this repository. READOUTS are encoders without an
emotion head, read by a linear readout of arousal and valence (experiments.readout): each encoder's
starting point without emotion fine-tuning, wav2vec2-large-robust with random weights, and the encoder of
w2v2-arousal-s1 (its head replaced by a readout). A readout reads the mean of the last layer's frames,
or with the suffix -l<k> of layer k (e.g. w2v2-pretrained-l12).

Each is split into an encoder with the interface of audiointerp.encoders (cnn, layer_0 ... layer_N) and
its own head: head(acts) gives the model's outputs, named in head.outputs. layer_0 is the output of
the dropout after the positional convolution, in wav2vec2 and WavLM alike, and in Whisper the input of its
first layer (after the positional embedding), so an edit of layer_0 works the same in all of them (editable).
"""
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForAudioClassification

from audiointerp.encoders import WhisperEncoder, _Encoder, load_encoder, real_frames
from audiointerp.frame_correlation import layer_layout

SER_MODELS = Path("/nas/student/WiebAttema/ser_models")
# kind -> Hugging Face id, family (audiointerp.encoders), learning rate of the fine-tuned models; all 24 layers
ENCODERS = {"w2v2": ("facebook/wav2vec2-large-robust", "wav2vec2", "lr3e-05"),
            "w2v2asr": ("facebook/wav2vec2-large-robust-ft-libri-960h", "wav2vec2", "lr0.0001"),
            "whisper": ("openai/whisper-medium", "whisper", "lr1e-06")}
# name -> folder in SER_MODELS, e.g. w2v2-arousal-s1 -> w2v2_aro_lr3e-05_s1
FINE_TUNED = {f"{kind}-{rating}-s{seed}": f"{kind}_{rating[:3]}_{lr}_s{seed}" for kind, (_, _, lr) in ENCODERS.items()
              for rating in ("arousal", "valence") for seed in (1, 2, 3)}
# name -> the encoder it reads: a kind (as released, no emotion fine-tuning) or one of FINE_TUNED
READOUTS = {"w2v2-pretrained": "w2v2", "w2v2asr-pretrained": "w2v2asr", "whisper-pretrained": "whisper",
            "w2v2-random": "w2v2",  # random weights (seed 0)
            "w2v2-arousal-s1-linear": "w2v2-arousal-s1"}
PRETRAINED = "w2v2-pretrained"
LAYERS = 24


def readout_layer(name):
    """One of READOUTS and the layer its -l<k> suffix names (None: the last), or (name, None)."""
    base, _, k = name.rpartition("-l")
    return (base, int(k)) if base in READOUTS and k.isdigit() and int(k) <= LAYERS else (name, None)


class ModelNames(dict):
    """Model names (for argparse choices): a readout's name with -l<k> is one too, without being listed."""

    def __contains__(self, name):
        return super().__contains__(readout_layer(name)[0])

    def __getitem__(self, name):
        return super().__getitem__(readout_layer(name)[0])


MODELS = ModelNames({"wav2vec2-large-emotion": "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",  # 12 layers
                     "wavlm-large-odyssey": "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes",  # 24 layers
                     **{name: ENCODERS[name.split("-")[0]][0] for name in [*FINE_TUNED, *READOUTS]}})  # weights from SER_MODELS
MODEL = "wav2vec2-large-emotion"  # the default


class Head(torch.nn.Module):
    """audeering's regression head on the mean of the last layer's frames; dropout is left out
    (inference only). The MSP-Podcast 2.0 models have the same head with one output."""

    def __init__(self, hidden, layers, outputs=("arousal", "dominance", "valence")):
        super().__init__()
        self.outputs = outputs
        self.last = f"layer_{layers}"
        self.dense = torch.nn.Linear(hidden, hidden)
        self.out_proj = torch.nn.Linear(hidden, len(outputs))

    def forward(self, acts):
        return self.out_proj(torch.tanh(self.dense(acts[self.last].mean(dim=0))))


class Readout(torch.nn.Module):
    """A linear readout of the mean of one layer's frames (experiments.readout)."""

    def __init__(self, hidden, layer, outputs):
        super().__init__()
        self.outputs = outputs
        self.last = f"layer_{layer}"
        self.linear = torch.nn.Linear(hidden, len(outputs))

    def forward(self, acts):
        return self.linear(acts[self.last].mean(dim=0))


def readout_path(cfg, name=PRETRAINED):
    """The readouts of one of READOUTS, every layer's."""
    return cfg["paths"]["output_dir"] / "experiments" / f"readout_{name}.pt"


def emotion_encoder(name, device, cfg):
    """The encoder of one of FINE_TUNED or READOUTS (fine-tuned weights loaded), and the fine-tuned
    checkpoint's state (None if there is none)."""
    cache_dir = str(cfg["paths"]["hf_cache"]) if cfg["paths"]["hf_cache"] else None
    hf_id, family, _ = ENCODERS[name.split("-")[0]]
    encoder = load_encoder({"hf_id": hf_id, "family": family, "random_init": name == "w2v2-random"},
                           device, cache_dir=cache_dir)
    folder = FINE_TUNED.get(name) or FINE_TUNED.get(READOUTS.get(name))
    if folder is None:
        return encoder, None
    # one file: the encoder's weights (enc.*) and the head's (head.*)
    state = torch.load(SER_MODELS / folder / "epoch5.pt", map_location="cpu", weights_only=True)
    encoder.model.load_state_dict({key.removeprefix("enc."): v for key, v in state.items() if key.startswith("enc.")})
    return encoder, state


class OdysseyEncoder(_Encoder):
    """The WavLM-large of 3loi's Odyssey model. As in the model itself, the waveform is scaled by
    fixed statistics of its training data, not per clip."""

    def __init__(self, model, device):
        super().__init__()
        self.device, self.mean, self.std = device, model.config.mean, model.config.std
        self.model = model.ssl_model.to(device)
        self._capture(self.model.feature_extractor.conv_layers[-1], "cnn")
        self.layer_names = ["cnn"] + [f"layer_{k}" for k in range(self.model.config.num_hidden_layers + 1)]

    @torch.no_grad()
    def __call__(self, signal):
        x = torch.tensor((signal - self.mean) / (self.std + 1e-6), dtype=torch.float32, device=self.device)[None]
        out = self.model(x, attention_mask=torch.ones_like(x), output_hidden_states=True)
        acts = self._activations(out.hidden_states)
        return {name: acts[name].float().cpu() for name in self.layer_names}


class OdysseyHead(torch.nn.Module):
    """3loi's Odyssey head: attentive statistics pooling (an attention-weighted mean and sd over the
    last layer's frames), then one hidden layer; dropout is off (inference only)."""
    outputs = ("arousal", "dominance", "valence")

    def __init__(self, model):
        super().__init__()
        self.last = f"layer_{model.ssl_model.config.num_hidden_layers}"
        self.pool, self.regression = model.pool_model, model.ser_model

    def forward(self, acts):
        x = acts[self.last]
        mask = torch.ones(1, 320 * len(x))  # the pooling counts 320 samples per frame: this keeps every frame
        return self.regression(self.pool(x[None], mask))[0]


def load_model(name, device, cfg):
    """The encoder and the head of one of MODELS. The Odyssey model's code comes from its Hub repo
    (trust_remote_code); a readout's head is the one saved by experiments.readout."""
    cache_dir = str(cfg["paths"]["hf_cache"]) if cfg["paths"]["hf_cache"] else None
    if name == "wavlm-large-odyssey":
        model = AutoModelForAudioClassification.from_pretrained(MODELS[name], trust_remote_code=True,
                                                                cache_dir=cache_dir).eval()
        return OdysseyEncoder(model, device), OdysseyHead(model).eval()
    base, layer = readout_layer(name)
    if base in FINE_TUNED or base in READOUTS:
        encoder, state = emotion_encoder(base, device, cfg)
        hidden = encoder.model.config.hidden_size
        if base in FINE_TUNED:
            head = Head(hidden, LAYERS, outputs=(base.split("-")[1],))
            head.load_state_dict({key.removeprefix("head."): v for key, v in state.items() if key.startswith("head.")})
            return encoder, head.eval()
        saved = torch.load(readout_path(cfg, base), map_location="cpu", weights_only=True)
        layer = LAYERS if layer is None else layer
        head = Readout(hidden, layer, saved["outputs"])
        head.linear.load_state_dict(saved["layers"][layer]["linear"])
        return encoder, head.eval()
    encoder = load_encoder({"hf_id": MODELS[name], "family": "wav2vec2"}, device, cache_dir=cache_dir)
    config = encoder.model.config
    with safe_open(hf_hub_download(MODELS[name], "model.safetensors", cache_dir=cache_dir), "pt") as f:
        state = {key.removeprefix("classifier."): f.get_tensor(key) for key in f.keys() if key.startswith("classifier.")}
    head = Head(config.hidden_size, config.num_hidden_layers)
    head.load_state_dict(state)
    return encoder, head.eval()


def frame_layout(encoder):
    """(step, seen) of the layer_0 frames, in samples, for frame_centres. Whisper's frame k is centred
    at 320 k samples (centred mel frames, padded convs), so its seen is 0."""
    return (320, 0) if isinstance(encoder, WhisperEncoder) else layer_layout(encoder.model.config)["cnn"]


def editable(encoder, head, layer=0):
    """run(signal, edit=None) gives the model's outputs and its frames at layer_<layer>, (frames, dim), with
    edit(h) applied to those frames on their way into transformer block <layer> (layer_0: into the
    transformer). The frames it gives are those before the edit (Whisper, and every layer above 0) or after
    it (layer_0 of the others); the experiments take them from runs without an edit."""
    state = {"edit": None, "frames": None}
    whisper = isinstance(encoder, WhisperEncoder)
    if whisper or layer > 0:
        # Whisper's dropout here is no module, and every clip is padded to 30 s: the edit goes into the
        # block's input, on the clip's own frames only (state["frames"]; None = all of them)
        def pre_hook(_module, args):
            if state["edit"] is None:
                return None
            h, n = args[0], state["frames"]
            edited = state["edit"](h) if n is None else torch.cat([state["edit"](h[:, :n]), h[:, n:]], dim=1)
            return (edited, *args[1:])
        blocks = encoder.model.layers if whisper else encoder.model.encoder.layers
        blocks[layer].register_forward_pre_hook(pre_hook)
    else:
        def hook(_module, _inputs, output):
            return output if state["edit"] is None else state["edit"](output)
        encoder.model.encoder.dropout.register_forward_hook(hook)

    def run(signal, edit=None):
        state["edit"] = edit
        if isinstance(encoder, WhisperEncoder):
            positions = encoder.model.config.max_source_positions  # 1500 frames in the 30 s window
            state["frames"] = real_frames(positions, len(signal), positions * 320)
        acts = encoder(signal)
        with torch.no_grad():
            return head(acts), acts[f"layer_{layer}"]
    return run


def run_name(dataset, model=MODEL, max_directions=100, fit_subset=1, layer=0):
    """File name stem the experiments share; the defaults leave their part out."""
    return (dataset + ("" if model == MODEL else f"_{model}") + ("" if max_directions == 100 else f"_max{max_directions}")
            + ("" if layer == 0 else f"_layer{layer}") + ("" if fit_subset == 1 else f"_fit{fit_subset}"))
