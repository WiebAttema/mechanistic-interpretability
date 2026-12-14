"""The two emotion models trained on MSP-Podcast for arousal, dominance and valence, opened up at layer_0.

Each is split into an encoder with the interface of audiointerp.encoders (cnn, layer_0 ... layer_N) and
its own head: head(acts) gives the model's outputs, named in head.outputs. layer_0 is the output of
the dropout after the positional convolution, in wav2vec2 and WavLM alike, so an edit of layer_0
works the same in both (editable).
"""
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForAudioClassification

from audiointerp.encoders import _Encoder, load_encoder

MODELS = {"wav2vec2-large-emotion": "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",  # 12 layers
          "wavlm-large-odyssey": "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"}  # 24 layers
MODEL = "wav2vec2-large-emotion"  # the default


class Head(torch.nn.Module):
    """audeering's regression head on the mean of the last layer's frames; dropout is left out
    (inference only)."""
    outputs = ("arousal", "dominance", "valence")

    def __init__(self, hidden, layers):
        super().__init__()
        self.last = f"layer_{layers}"
        self.dense = torch.nn.Linear(hidden, hidden)
        self.out_proj = torch.nn.Linear(hidden, len(self.outputs))

    def forward(self, acts):
        return self.out_proj(torch.tanh(self.dense(acts[self.last].mean(dim=0))))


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


def load_model(name, device, cache_dir):
    """The encoder and the head of one of MODELS. The Odyssey model's code comes from its Hub repo
    (trust_remote_code)."""
    if name == "wavlm-large-odyssey":
        model = AutoModelForAudioClassification.from_pretrained(MODELS[name], trust_remote_code=True,
                                                                cache_dir=cache_dir).eval()
        return OdysseyEncoder(model, device), OdysseyHead(model).eval()
    encoder = load_encoder({"hf_id": MODELS[name], "family": "wav2vec2"}, device, cache_dir=cache_dir)
    config = encoder.model.config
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
