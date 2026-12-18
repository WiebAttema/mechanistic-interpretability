"""Emotion models trained on MSP-Podcast, opened up at layer_0.

The two public ones predict arousal, dominance and valence together. The MSP-Podcast 2.0 ones (FINE_TUNED)
are wav2vec2-large-robust fine-tuned for arousal alone or valence alone, 3 seeds each, on Release 2.0's
Train partition (by Ali Ozan Memetoglu; README.md in SER_MODELS). Their weights are for use within the
chair only: they stay on the NAS and never go into this repository. PRETRAINED is their starting point
without fine-tuning; a linear readout of arousal and valence (experiments.readout) stands in for a head.

Each is split into an encoder with the interface of audiointerp.encoders (cnn, layer_0 ... layer_N) and
its own head: head(acts) gives the model's outputs, named in head.outputs. layer_0 is the output of
the dropout after the positional convolution, in wav2vec2 and WavLM alike, so an edit of layer_0
works the same in all of them (editable).
"""
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForAudioClassification

from audiointerp.encoders import _Encoder, load_encoder

SER_MODELS = Path("/nas/student/WiebAttema/ser_models")
# name -> folder in SER_MODELS, e.g. w2v2-arousal-s1 -> w2v2_aro_lr3e-05_s1
FINE_TUNED = {f"w2v2-{rating}-s{seed}": f"w2v2_{rating[:3]}_lr3e-05_s{seed}"
              for rating in ("arousal", "valence") for seed in (1, 2, 3)}
# the same wav2vec2-large-robust without fine-tuning, read by a linear readout (experiments.readout)
PRETRAINED = "w2v2-pretrained"
MODELS = {"wav2vec2-large-emotion": "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",  # 12 layers
          "wavlm-large-odyssey": "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes",  # 24 layers
          **{name: "facebook/wav2vec2-large-robust" for name in FINE_TUNED},  # 24 layers, weights from SER_MODELS
          PRETRAINED: "facebook/wav2vec2-large-robust"}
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
    """A linear readout of the mean of the last layer's frames (experiments.readout)."""

    def __init__(self, hidden, layers, outputs):
        super().__init__()
        self.outputs = outputs
        self.last = f"layer_{layers}"
        self.linear = torch.nn.Linear(hidden, len(outputs))

    def forward(self, acts):
        return self.linear(acts[self.last].mean(dim=0))


def readout_path(cfg):
    return cfg["paths"]["output_dir"] / "experiments" / f"readout_{PRETRAINED}.pt"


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
    (trust_remote_code); PRETRAINED's head is the readout saved by experiments.readout."""
    cache_dir = str(cfg["paths"]["hf_cache"]) if cfg["paths"]["hf_cache"] else None
    if name == "wavlm-large-odyssey":
        model = AutoModelForAudioClassification.from_pretrained(MODELS[name], trust_remote_code=True,
                                                                cache_dir=cache_dir).eval()
        return OdysseyEncoder(model, device), OdysseyHead(model).eval()
    encoder = load_encoder({"hf_id": MODELS[name], "family": "wav2vec2"}, device, cache_dir=cache_dir)
    config = encoder.model.config
    if name in FINE_TUNED:  # one file: the encoder's weights (enc.*) and the head's (head.*)
        state = torch.load(SER_MODELS / FINE_TUNED[name] / "epoch5.pt", map_location="cpu", weights_only=True)
        part = lambda prefix: {key.removeprefix(prefix): v for key, v in state.items() if key.startswith(prefix)}
        encoder.model.load_state_dict(part("enc."))
        head = Head(config.hidden_size, config.num_hidden_layers, outputs=(name.split("-")[1],))
        head.load_state_dict(part("head."))
        return encoder, head.eval()
    if name == PRETRAINED:
        saved = torch.load(readout_path(cfg), map_location="cpu", weights_only=True)
        head = Readout(config.hidden_size, config.num_hidden_layers, saved["outputs"])
        head.linear.load_state_dict({"weight": saved["weight"], "bias": saved["bias"]})
        return encoder, head.eval()
    with safe_open(hf_hub_download(MODELS[name], "model.safetensors", cache_dir=cache_dir), "pt") as f:
        state = {key.removeprefix("classifier."): f.get_tensor(key) for key in f.keys() if key.startswith("classifier.")}
    head = Head(config.hidden_size, config.num_hidden_layers)
    head.load_state_dict(state)
    return encoder, head.eval()


def editable(encoder, head):
    """run(signal, edit=None) gives the model's outputs and its layer_0 frames, (frames, dim), with
    edit(h) applied to the layer_0 frames on their way into the transformer."""
    state = {"edit": None}

    def hook(_module, _inputs, output):
        return output if state["edit"] is None else state["edit"](output)
    encoder.model.encoder.dropout.register_forward_hook(hook)

    def run(signal, edit=None):
        state["edit"] = edit
        acts = encoder(signal)
        with torch.no_grad():
            return head(acts), acts["layer_0"]
    return run


def run_name(dataset, model=MODEL, max_directions=100, fit_subset=1):
    """File name stem the experiments share; the defaults leave their part out."""
    return (dataset + ("" if model == MODEL else f"_{model}") + ("" if max_directions == 100 else f"_max{max_directions}")
            + ("" if fit_subset == 1 else f"_fit{fit_subset}"))
