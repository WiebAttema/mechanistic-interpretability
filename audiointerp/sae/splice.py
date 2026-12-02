"""Does the transformer still work on the SAE's version of the cnn output? Every clip of the
analysis subset runs through wav2vec2 four times: normally, with the cnn output replaced by the
SAE's reconstruction, with the cnn output plus noise exactly as large as the SAE's error (random
direction, per frame, in the SAE's standardised space), and with the cnn output replaced by its
average frame (everything removed). Per transformer layer: the share of the layer's variance by
which each run differs from the normal one. If the SAE keeps what the model uses, the SAE run
stays close, closer than the same amount of random noise, and far from the average-frame run.

    python -m audiointerp.sae.splice --dataset aibo --model wav2vec2-base
"""
import argparse

import matplotlib.pyplot as plt
import torch

from audiointerp.config import load_config
from audiointerp.data import DATASETS, analysis_clips, load_audio, subset_suffix
from audiointerp.encoders import load_encoder
from audiointerp.plotting import FALLBACK_COLOR, model_color, save, style_axes
from audiointerp.sae.model import checkpoint_path, load_checkpoint, sae_dir
from audiointerp.utils import pick_device

RUNS = ("sae", "noise", "average")


def replacements(sae, mu, sd, generator):
    """{run: function (T, 512) cnn frames -> (T, 512) frames fed on instead}."""
    def sae_run(x):
        z = (x - mu) / sd
        return sae(z)[0] * sd + mu

    def noise_run(x):
        z = (x - mu) / sd
        error = (z - sae(z)[0]).norm(dim=1, keepdim=True)
        direction = torch.randn(z.shape, generator=generator).to(z.device)
        return (z + direction / direction.norm(dim=1, keepdim=True) * error) * sd + mu

    return {"sae": sae_run, "noise": noise_run, "average": lambda x: mu.expand_as(x)}


def main(args):
    cfg = load_config(args.config)
    device = pick_device()
    hf_cache = cfg["paths"]["hf_cache"]
    encoder = load_encoder(cfg["models"][args.model], device, cache_dir=str(hf_cache) if hf_cache else None)
    sae, ckpt = load_checkpoint(checkpoint_path(cfg, args.dataset, args.model, "cnn_frames", args.sparsity))
    sae = sae.to(device).eval()
    mu, sd = ckpt["mu"].to(device), ckpt["sd"].to(device)
    runs = replacements(sae, mu, sd, torch.Generator().manual_seed(0))

    # the encoder's own hook on the last conv block sees the real output first; this one swaps it
    active = {"run": None}

    def swap(_module, _inputs, output):
        if active["run"] is None:
            return output
        with torch.no_grad():
            return runs[active["run"]](output[0].T.float()).T[None].to(output.dtype)
    encoder.model.feature_extractor.conv_layers[-1].register_forward_hook(swap)

    layers = [name for name in encoder.layer_names if name.startswith("layer_")]
    differ = {run: torch.zeros(len(layers), dtype=torch.float64) for run in RUNS}
    total, square, count = (torch.zeros(len(layers), dtype=torch.float64) for _ in range(3))
    sums = [None] * len(layers)
    clips = analysis_clips(cfg, args.dataset, args.subset)[: args.limit]
    for n, clip in enumerate(clips):
        signal = load_audio(clip.path, cfg["max_duration_sec"][args.dataset])
        active["run"] = None
        normal = encoder(signal)
        for k, layer in enumerate(layers):
            h = normal[layer].double()
            sums[k] = h.sum(dim=0) if sums[k] is None else sums[k] + h.sum(dim=0)
            square[k] += h.pow(2).sum()
            count[k] += len(h)
        for run in RUNS:
            active["run"] = run
            changed = encoder(signal)
            for k, layer in enumerate(layers):
                differ[run][k] += (changed[layer].double() - normal[layer].double()).pow(2).sum()
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(clips)}")
    variance = square - torch.stack(sums).pow(2).sum(dim=1) / count  # summed over frames, around the mean frame
    share = {run: (d / variance).float() for run, d in differ.items()}

    print(f"{args.model}, {len(clips)} clips: share of each layer's variance by which the run differs from the normal one")
    print(f"{'layer':>9} " + " ".join(f"{run:>8}" for run in RUNS) + f" {'kept':>6}")
    for k, layer in enumerate(layers):
        kept = 1 - share["sae"][k] / share["average"][k]
        print(f"{layer:>9} " + " ".join(f"{share[run][k]:8.3f}" for run in RUNS) + f" {kept:6.2f}")
    out = sae_dir(cfg, args.dataset) / f"splice_{args.model}_cnn_s{args.sparsity}{subset_suffix(args.subset)}.pt"
    torch.save({"layers": layers, "share": share, "n_clips": len(clips)}, out)
    print(f"Saved → {out}")
    plot(layers, share, args.model, out.with_suffix(".png"))


def plot(layers, share, model, path):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    styles = {"sae": (model_color(model), "-", "cnn output replaced by the SAE reconstruction"),
              "noise": (FALLBACK_COLOR, "--", "cnn output plus random noise as large as the SAE error"),
              "average": ("black", ":", "cnn output replaced by its average frame")}
    for run, (color, style, label) in styles.items():
        ax.plot(range(len(layers)), share[run], color=color, linestyle=style, marker="o", markersize=3, label=label)
    ax.set_yscale("log")
    ax.set_xticks(range(len(layers)), [layer.replace("layer_", "") for layer in layers])
    ax.set_xlabel("transformer layer (0 = input to the first block)")
    ax.set_ylabel("difference from the normal run,\nshare of the layer's variance")
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax, grid="y")
    save(fig, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the transformer on the cnn frame SAE's reconstruction.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sparsity", type=int, default=99)
    parser.add_argument("--subset", type=int, default=0, help="Analysis subset of clips (data.analysis_clips).")
    parser.add_argument("--limit", type=int, help="Only the first N clips (smoke test).")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
