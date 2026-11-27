"""Which channels feed the pitch units of a frame SAE. Up to its ReLU the encoder is linear, so
a unit's pre-activation tuning curve over F0 is exactly the sum over channels of weight × the
channel's standardised tuning curve. Per unit: how much of that comes from channels with a
negative weight (subtracted), and which channels add the most.

Needs the tuning curves of the units and of the channels (sae/tuning_curves.py, once with
--channels) and the frame SAE checkpoint.

    python -m audiointerp.sae.unit_inputs --dataset aibo --model wav2vec2-base
"""
import argparse

import matplotlib.pyplot as plt
import torch

from audiointerp.config import load_config
from audiointerp.data import DATASETS
from audiointerp.plotting import model_color, save, style_axes
from audiointerp.sae.model import checkpoint_path, load_checkpoint, sae_dir

PRE_COLOR = "#eb6834"  # second categorical slot; no model uses it


def channel_contributions(weights, mu, sd, channel_means):
    """What every channel adds to one unit's pre-activation in every F0 bin, (channels, bins),
    centred over bins: its weight × its standardised bin mean. Summed over channels they give
    the unit's pre-activation tuning curve (the bias only shifts it)."""
    c = weights[:, None] * (channel_means.T - mu[:, None]) / sd[:, None]
    return c - c.mean(dim=1, keepdim=True)


def negative_share(weights, contributions):
    """Share of the pre-activation tuning curve that comes from channels with a negative weight,
    their summed curve projected onto the total; the positive weights give the rest."""
    total = contributions.sum(dim=0)
    return float(contributions[weights < 0].sum(dim=0) @ total / (total @ total))


def pre_activation_curve(weights, bias, mu, sd, channel_means):
    """A unit's mean pre-activation in every F0 bin, (bins,), bias included: below 0 the ReLU
    switches it off (and top-k cuts even higher)."""
    return (channel_means - mu) / sd @ weights + bias


def straightness(curve, centres):
    """R² of a straight line through a tuning curve's bin means against the bins' F0:
    about 1 for a smooth ramp, clearly less for a sharp step or a bump."""
    x, y = centres - centres.mean(), curve - curve.mean()
    return float((x @ y) ** 2 / ((x @ x) * (y @ y)))


def plot_pre_activation(pre, real, centres, units, model, path):
    """One panel per unit (up to 4): its mean pre-activation and its real mean activation per F0
    bin, on the same scale, with the ReLU cut at 0."""
    hz = 27.5 * 2 ** (centres / 12)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    for ax, u, p, r in zip(axes.flat, units, pre, real):
        ax.axhline(0, color="black", linewidth=0.8)
        ax.plot(hz, p, color=PRE_COLOR, linestyle="--", marker="o", markersize=3, label="pre-activation (before ReLU)")
        ax.plot(hz, r, color=model_color(model), marker="o", markersize=3, label="real activation")
        ax.set_title(f"unit {u}, real peak at {hz[r.argmax()]:.0f} Hz", fontsize=9)
        style_axes(ax, grid="both")
    axes.flat[0].annotate("ReLU: off below 0", (hz[0], 0), xytext=(2, -3), textcoords="offset points", va="top", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("F0 (Hz), bin median")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean per F0 bin")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(f"{model}: pitch units before and after the ReLU", x=0.02, ha="left")
    save(fig, path)


def main(args):
    cfg = load_config(args.config)
    sae, ckpt = load_checkpoint(checkpoint_path(cfg, args.dataset, args.model, f"{args.layer}_frames", args.sparsity))
    folder = sae_dir(cfg, args.dataset)
    units = torch.load(folder / f"tuning_curves_{args.model}_{args.layer}_s{args.sparsity}.pt", weights_only=True)
    channels = torch.load(folder / f"tuning_curves_{args.model}_{args.layer}_channels.pt", weights_only=True)
    shares = []
    print(f"{'unit':>5} {'peak bin':>8} {'from negative weights':>21} {'straightness pre / real':>23}   "
          "biggest inputs: channel, sign of weight, lowest → highest bin of the channel's own curve")
    for u in units["ratio"].argsort(descending=True)[:20].tolist():
        w = sae.encoder.weight[u].detach()
        c = channel_contributions(w, ckpt["mu"], ckpt["sd"], channels["means"])
        shares.append(negative_share(w, c))
        pre = pre_activation_curve(w, sae.encoder.bias[u].detach(), ckpt["mu"], ckpt["sd"], channels["means"])
        straight = f"{straightness(pre, units['centres']):.2f} / {straightness(units['means'][:, u], units['centres']):.2f}"
        biggest = (c @ c.sum(dim=0)).argsort(descending=True)[:4].tolist()
        inputs = "  ".join(f"{ch} {'+' if w[ch] > 0 else '-'} {int(channels['means'][:, ch].argmin())}→"
                           f"{int(channels['means'][:, ch].argmax())}" for ch in biggest)
        print(f"{u:>5} {int(units['means'][:, u].argmax()):>8} {shares[-1]:21.2f} {straight:>23}   {inputs}")
    print(f"median share from negative weights: {torch.tensor(shares).median():.2f}")
    if args.plot:
        pre = [pre_activation_curve(sae.encoder.weight[u].detach(), sae.encoder.bias[u].detach(), ckpt["mu"],
                                    ckpt["sd"], channels["means"]) for u in args.plot]
        plot_pre_activation(pre, [units["means"][:, u] for u in args.plot], units["centres"], args.plot, args.model,
                            folder / f"unit_inputs_{args.model}_{args.layer}_s{args.sparsity}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Which channels feed the pitch units of a frame SAE.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", default="cnn")
    parser.add_argument("--sparsity", type=int, default=99)
    parser.add_argument("--plot", nargs="+", type=int, default=[], metavar="UNIT",
                        help="Up to 4 units to plot before and after the ReLU, e.g. 3698 355 3529 3521.")
    parser.add_argument("--config", help="Config file (default: config.yaml).")
    main(parser.parse_args())
