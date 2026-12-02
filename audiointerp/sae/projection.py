"""How the cnn frame SAE relates to the projection into the transformer (512 -> 768). The
projection is a LayerNorm over the 512 channels of a frame (subtract their mean, divide by
their spread, then a learned gain per channel) and a linear map to 768 dimensions. A linear map
from 512 to 768 dimensions keeps everything if its rank is 512, so the only things the step can
lose are the two numbers the LayerNorm takes out of every frame: the mean and the spread of its
channels.

Weights (always): the rank of the map, and what every SAE unit's decoder direction becomes:
how much of it the mean removal takes away, and how much the map stretches it compared with
the other units, for the top pitch units (tuning_curves.py), the top loudness units
(frame_correlation.py --sae) and all live units.

Data (needs the per-frame clips, skipped with --weights-only): how well loudness and pitch can
be read from the two numbers the LayerNorm removes, against all raw channels and against the
channels after the LayerNorm.

    python -m audiointerp.sae.projection --dataset aibo --model wav2vec2-base
"""
import argparse

import torch
from transformers import AutoConfig, Wav2Vec2Model

from audiointerp.config import load_config
from audiointerp.data import DATASETS
from audiointerp.frame_correlation import F0, heldout_r2, layer_layout, load_aligned, per_descriptor
from audiointerp.sae.model import checkpoint_path, load_checkpoint, sae_dir

LOUDNESS = "Loudness_sma3"
SHOWN = (LOUDNESS, "alphaRatio_sma3", "mfcc1_sma3", F0, "HNRdBACF_sma3nz")


def unit_groups(cfg, dataset, model, sparsity, live, n=20):
    """{group name: unit indices}: the top n pitch units by correlation ratio, the top n
    loudness units by |within-clip r|, and all live units."""
    groups = {}
    curves = sae_dir(cfg, dataset) / f"tuning_curves_{model}_cnn_s{sparsity}.pt"
    if curves.exists():
        groups["pitch"] = torch.load(curves, weights_only=True)["ratio"].argsort(descending=True)[:n]
    correlations = cfg["paths"]["output_dir"] / "frame_correlation" / f"{dataset}_{model}_sae{sparsity}.pt"
    if correlations.exists():
        d = torch.load(correlations, weights_only=False)
        groups["loudness"] = d["r"]["A"]["cnn"][:, d["names"].index(LOUDNESS)].abs().argsort(descending=True)[:n]
    groups["all live"] = live.nonzero()[:, 0]
    return groups


def weights_part(cfg, args, model):
    sae, ckpt = load_checkpoint(checkpoint_path(cfg, args.dataset, args.model, "cnn_frames", args.sparsity))
    projection = model.feature_projection
    gain, W = projection.layer_norm.weight.detach(), projection.projection.weight.detach()  # (512,), (768, 512)
    M = W * gain  # the linear part of the step: LayerNorm gain, then the map
    singular = torch.linalg.svdvals(M)
    print(f"projection {M.shape[1]} -> {M.shape[0]}: rank {int((singular > singular[0] * 1e-6).sum())} of {M.shape[1]}, "
          f"singular values {singular[0]:.2f} to {singular[-1]:.3f} (stretch ratio {singular[0] / singular[-1]:.0f})")

    # the SAE works on standardised channels: its decoder rows times sd are directions in raw channels
    raw = sae.decoder.detach() * ckpt["sd"]
    centred = raw - raw.mean(dim=1, keepdim=True)  # what the LayerNorm's mean removal leaves
    lost = 1 - centred.pow(2).sum(dim=1) / raw.pow(2).sum(dim=1)
    stretch = (centred @ M.T).norm(dim=1) / centred.norm(dim=1)
    live = torch.load(sae_dir(cfg, args.dataset) / f"tuning_curves_{args.model}_cnn_s{args.sparsity}.pt",
                      weights_only=True)["rate"].amax(dim=0) > 0
    median = stretch[live].median()
    print(f"{'units':>10} {'n':>5} {'share removed by the mean subtraction':>38} {'stretch vs median live unit':>28}")
    rows = {}
    for name, units in unit_groups(cfg, args.dataset, args.model, args.sparsity, live).items():
        rows[name] = (lost[units], stretch[units] / median)
        print(f"{name:>10} {len(units):5d} {lost[units].median():38.3f} {(stretch[units] / median).median():28.2f}")
    return {"singular": singular, "lost": lost, "stretch": stretch / median, "groups": rows}


def data_part(cfg, args, model):
    """Held-out R² per descriptor from the raw cnn channels, from the two numbers the LayerNorm
    removes (mean and spread of the frame's channels), and from the channels after it. A cnn frame
    falls in exactly one eGeMAPS window, so the window means are single frames and the LayerNorm
    can be applied to them directly."""
    layout = layer_layout(model.config)
    names, aligned, egemaps, voiced = load_aligned(cfg, args.dataset, args.model, {"cnn": layout["cnn"]})
    frames = aligned["cnn"]
    removed = [torch.stack([a.mean(dim=1), a.std(dim=1)], dim=1) for a in frames]
    after = [(a - a.mean(dim=1, keepdim=True)) / a.std(dim=1, keepdim=True) for a in frames]
    r2 = {kind: per_descriptor(heldout_r2, xs, egemaps, voiced, names)
          for kind, xs in (("raw channels", frames), ("mean and spread", removed), ("after LayerNorm", after))}
    print(f"\nheld-out R² from: {', '.join(r2)}")
    for name in SHOWN:
        i = names.index(name)
        print(f"  {name[:26]:>26} " + "  ".join(f"{r2[kind][i]:6.2f}" for kind in r2))
    return {"names": names, "r2": r2}


def main(args):
    cfg = load_config(args.config)
    hf_cache = cfg["paths"]["hf_cache"]
    model = Wav2Vec2Model.from_pretrained(cfg["models"][args.model]["hf_id"],
                                          cache_dir=str(hf_cache) if hf_cache else None)
    result = {"weights": weights_part(cfg, args, model)}
    if not args.weights_only:
        result["data"] = data_part(cfg, args, model)
    out = sae_dir(cfg, args.dataset) / f"projection_{args.model}_cnn_s{args.sparsity}.pt"
    torch.save(result, out)
    print(f"Saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The cnn frame SAE against the projection into the transformer.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sparsity", type=int, default=99)
    parser.add_argument("--weights-only", action="store_true", help="Skip the part that needs the per-frame clips.")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
