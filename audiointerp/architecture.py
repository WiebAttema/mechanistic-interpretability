"""The encoders side by side: what each front end does to the audio, where its norms and
activation functions sit, and how much audio one frame of every front-end layer sees. Built
from each model's own config and module tree; only configs are downloaded, no weights.

The figure puts the receptive field of every front-end layer next to how well pitch and
loudness can be read from that layer (frame_correlation.py output, if there is one).

    python -m audiointerp.architecture
"""
import argparse

import matplotlib.pyplot as plt
import torch
from transformers import AutoConfig, AutoFeatureExtractor, Wav2Vec2Model, WhisperModel

from audiointerp.config import load_config
from audiointerp.data import SAMPLING_RATE
from audiointerp.frame_correlation import F0, frame_layout
from audiointerp.plotting import model_color, save, style_axes

MODELS = ["wav2vec2-base", "wav2vec2-large-robust", "wav2vec2-large-emotion", "whisper-small"]
LOUDNESS = "Loudness_sma3"


def norm_in_words(module):
    if isinstance(module, torch.nn.GroupNorm) and module.num_groups == module.num_channels:
        return "GroupNorm: every channel to mean 0, sd 1 over the whole clip"
    if isinstance(module, torch.nn.LayerNorm):
        return "LayerNorm: every frame to mean 0, sd 1 over its channels"
    return "no norm"


def wav2vec2_front_end(config, feature_extractor):
    """Lines describing the front end, and (name, step, seen) in samples per conv layer."""
    with torch.device("meta"):  # the module tree without allocating weights
        model = Wav2Vec2Model(config)
    blocks = model.feature_extractor.conv_layers
    names = [f"conv_{i}" for i in range(len(blocks) - 1)] + ["cnn"]
    lines = ["input: the raw waveform" + (", normalised per clip to mean 0, sd 1" if feature_extractor.do_normalize
                                          else ", not normalised")]
    for name, block in zip(names, blocks):
        conv = block.conv
        lines.append(f"{name}: conv {conv.in_channels}->{conv.out_channels}, kernel {conv.kernel_size[0]}, "
                     f"stride {conv.stride[0]}, {'bias' if conv.bias is not None else 'no bias'}, no padding; "
                     f"{norm_in_words(getattr(block, 'layer_norm', None))}; {config.feat_extract_activation.upper()}")
    projection = model.feature_projection.projection
    lines.append(f"projection: LayerNorm over the {projection.in_features} channels, "
                 f"then linear {projection.in_features}->{projection.out_features}")
    lines.append(f"positional conv: kernel {config.num_conv_pos_embeddings} frames, "
                 f"{config.num_conv_pos_embedding_groups} groups, GELU, added to the frames")
    placement = ("before attention and before the feed-forward block (pre-LN), one more at the end"
                 if config.do_stable_layer_norm else "after attention and after the feed-forward block (post-LN), "
                 "one more right after the positional conv")
    lines.append(f"transformer: {config.num_hidden_layers} layers x {config.hidden_size}, "
                 f"{config.hidden_act.upper()} in the feed-forward block, LayerNorm {placement}")
    layout = frame_layout(config.conv_kernel, config.conv_stride)
    return lines, [(name, step, seen) for name, (step, seen) in zip(names, layout)]


def whisper_front_end(config, feature_extractor):
    """Same for Whisper; its convs run on log-mel frames (padding 1, so they stay centred)."""
    with torch.device("meta"):
        encoder = WhisperModel(config).get_encoder()
    hop, window = feature_extractor.hop_length, feature_extractor.n_fft
    lines = [f"input: log-mel spectrogram, {config.num_mel_bins} bands, {1000 * window / SAMPLING_RATE:.0f} ms "
             f"windows every {1000 * hop / SAMPLING_RATE:.0f} ms, padded to 30 s; no normalisation of the level"]
    convs = [encoder.conv1, encoder.conv2]
    for name, conv in zip(["conv_0", "cnn"], convs):
        lines.append(f"{name}: conv {conv.in_channels}->{conv.out_channels}, kernel {conv.kernel_size[0]}, "
                     f"stride {conv.stride[0]}, padding {conv.padding[0]}; no norm; {config.activation_function.upper()}")
    lines.append("positions: fixed sinusoids added to the frames")
    lines.append(f"transformer: {config.encoder_layers} layers x {config.d_model}, "
                 f"{config.activation_function.upper()} in the feed-forward block, LayerNorm before attention and "
                 "before the feed-forward block (pre-LN), one more at the end")
    # in mel frames first, then in samples: a frame that sees n mel frames sees window + (n - 1) * hop samples
    layout = frame_layout([conv.kernel_size[0] for conv in convs], [conv.stride[0] for conv in convs])
    return lines, [("mel", hop, window)] + [(name, step * hop, window + (seen - 1) * hop)
                                             for name, (step, seen) in zip(["conv_0", "cnn"], layout)]


def plot(fields, r2, path):
    """Left: how much audio one frame of every front-end layer sees, and how far apart frames
    are. Right: held-out R² of F0 and loudness from all channels of every wav2vec2-base layer."""
    fig, axes = plt.subplots(1, 2 if r2 else 1, figsize=(11 if r2 else 6, 4), squeeze=False)
    ax = axes[0, 0]
    ax.axhspan(1000 / 400, 1000 / 200, color="#f3d9d6", label="one pitch period, 200-400 Hz voice")
    for family, rows in fields.items():
        x = range(len(rows))
        color = model_color(family.split()[0] + ("-base" if family.startswith("wav2vec2") else ""))
        ax.plot(x, [1000 * seen / SAMPLING_RATE for _, _, seen in rows], color=color, marker="o",
                label=f"{family}: audio one frame sees")
        ax.plot(x, [1000 * step / SAMPLING_RATE for _, step, _ in rows], color=color, marker="o",
                linestyle="--", markerfacecolor="none", label=f"{family}: step between frames")
        for i, (name, _, seen) in enumerate(rows):
            ax.annotate(name, (i, 1000 * seen / SAMPLING_RATE), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=7, color=color)
    ax.set_yscale("log")
    ax.set_xlabel("front-end layer (in order)")
    ax.set_ylabel("ms")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style_axes(ax, grid="y")
    if r2:
        ax = axes[0, 1]
        layers, values = r2
        for name, label, color in ((F0, "F0 (voiced frames)", "#c0392b"), (LOUDNESS, "loudness", "#898781")):
            ax.plot(layers, values[name], marker="o", color=color, label=label)
        ax.set_ylim(0, 1)
        ax.set_ylabel("held-out R² from all channels")
        ax.set_xlabel("wav2vec2-base layer")
        ax.tick_params(axis="x", rotation=45)
        ax.legend(frameon=False, fontsize=8)
        style_axes(ax, grid="y")
    save(fig, path)


def main(args):
    cfg = load_config(args.config)
    hf_cache = cfg["paths"]["hf_cache"]
    cache = str(hf_cache) if hf_cache else None
    fields = {}
    for model in MODELS:
        hf_id = cfg["models"][model]["hf_id"]
        config = AutoConfig.from_pretrained(hf_id, cache_dir=cache)
        feature_extractor = AutoFeatureExtractor.from_pretrained(hf_id, cache_dir=cache)
        if cfg["models"][model]["family"] == "whisper":
            lines, rows = whisper_front_end(config, feature_extractor)
            fields["whisper-small"] = rows
        else:
            lines, rows = wav2vec2_front_end(config, feature_extractor)
            fields.setdefault("wav2vec2 (all three)", rows)
        print(f"\n{model} ({hf_id})")
        for line in lines:
            print(f"  {line}")
        print("  receptive field per front-end layer (step between frames / audio one frame sees, ms): "
              + ", ".join(f"{name} {1000 * step / SAMPLING_RATE:g}/{1000 * seen / SAMPLING_RATE:g}"
                          for name, step, seen in rows))

    r2 = None
    path = cfg["paths"]["output_dir"] / "frame_correlation" / f"{args.dataset}_wav2vec2-base.pt"
    if path.exists():
        d = torch.load(path, weights_only=False)
        front = [layer for layer in d["layers"] if not layer.startswith("layer_")]
        r2 = (front, {name: [float(d["r2"][layer][d["names"].index(name)]) for layer in front] for name in (F0, LOUDNESS)})
    plot(fields, r2, cfg["paths"]["output_dir"] / "figures" / "architecture_receptive_field.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Front ends of the encoders side by side.")
    parser.add_argument("--dataset", default="aibo", help="Whose frame_correlation R² to show next to it.")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
