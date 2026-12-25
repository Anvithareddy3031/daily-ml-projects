"""Aggregate results/seed*.json into results/summary.md and draw the plots."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import Net, mean_field_logits
from train import train

ROOT = Path(__file__).parent
RES = ROOT / "results"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#0b0b0b", "#52514e"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#c3c2b7", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})

MAIN = ["softmax", "temp_scaling", "mc_dropout", "ensemble", "mahalanobis", "knn", "sngp"]
ABLATION = ["softmax", "sn_only", "gp_only", "sngp", "sngp_no_meanfield", "sngp_c0.5", "sngp_c3",
            "sngp_ls4", "sngp_ls16", "sngp_layernorm"]
NAMES = {"softmax": "Softmax (1 net)", "temp_scaling": "Temperature scaling", "mc_dropout": "MC dropout",
         "ensemble": "Deep ensemble (5)", "mahalanobis": "Mahalanobis", "knn": "kNN distance", "sngp": "SNGP"}


def load_runs():
    cfg = json.loads((ROOT / "config.json").read_text())
    return [json.loads((RES / f"seed{s}.json").read_text()) for s in cfg["seeds"]]


def values(runs, method, key):
    return np.array([r["methods"][method][key] for r in runs])


def fmt(v, d=3):
    return f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}"


def native(m, key):
    """Mahalanobis and kNN leave the softmax probabilities untouched; their OOD score is the feature distance."""
    if m in ("mahalanobis", "knn") and key.startswith("auroc"):
        return key.replace("_msp", "_feature")
    return key


def table(runs, methods, cols, label=lambda m: NAMES.get(m, m)):
    lines = ["| Method | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for m in methods:
        lines.append(f"| {label(m)} | " + " | ".join(fmt(values(runs, m, native(m, key))) for _, key in cols) + " |")
    return "\n".join(lines)


def summary(runs):
    id_cols = [("Acc", "acc"), ("NLL", "nll"), ("ECE", "ece"), ("AURC", "aurc")]
    ood_cols = [("AUROC MNIST", "auroc_mnist_msp"), ("AUROC noise", "auroc_uniform_msp"),
                ("Shift acc", "shift_acc"), ("Shift NLL", "shift_nll"), ("Shift ECE", "shift_ece")]
    probabilistic = [m for m in MAIN if m not in ("mahalanobis", "knn")]
    parts = [f"Mean ± sample standard deviation over {len(runs)} seeds. OOD score is 1 − max probability, "
             "except Mahalanobis and kNN (feature distance on the plain softmax network).",
             "## In distribution", table(runs, probabilistic, id_cols),
             "## Out of distribution", table(runs, MAIN, ood_cols[:2]),
             "## Shift (average of 3 noise and 3 rotation sets)", table(runs, probabilistic, ood_cols[2:]),
             "## Ablation", table(runs, ABLATION, id_cols[:3] + ood_cols[:2] + ood_cols[3:4], label=lambda m: m)]

    parts.append("## Other OOD scores\n\n| Method : score | AUROC MNIST | AUROC noise |\n|---|---|---|")
    rows = [("ensemble", "mutual_info"),
            ("sngp", "ds"), ("sngp", "gp_var"), ("gp_only", "gp_var")]
    parts[-1] += "".join(f"\n| {m} : {s} | {fmt(values(runs, m, f'auroc_mnist_{s}'))} | "
                         f"{fmt(values(runs, m, f'auroc_uniform_{s}'))} |" for m, s in rows)

    parts.append("## Paired comparison: seeds where SNGP is better\n\n| Against | AUROC MNIST | AUROC noise | NLL | Shift NLL |\n|---|---|---|---|---|")
    for other in ["softmax", "mc_dropout", "ensemble", "sn_only", "gp_only"]:
        cells = []
        for key, sign in [("auroc_mnist_msp", 1), ("auroc_uniform_msp", 1), ("nll", -1), ("shift_nll", -1)]:
            diff = values(runs, "sngp", key) - values(runs, other, key)
            cells.append(f"{int((sign * diff > 0).sum())}/{len(diff)} (mean diff {diff.mean():+.3f})")
        parts[-1] += f"\n| {other} | " + " | ".join(cells) + " |"
    parts.append("## SNGP against kNN distance (seeds where SNGP is better)\n\n| SNGP score | AUROC MNIST | AUROC noise |\n|---|---|---|")
    for score in ["msp", "ds", "gp_var"]:
        cells = []
        for ood in ["mnist", "uniform"]:
            diff = values(runs, "sngp", f"auroc_{ood}_{score}") - values(runs, "knn", f"auroc_{ood}_feature")
            cells.append(f"{int((diff > 0).sum())}/{len(diff)} (mean diff {diff.mean():+.3f})")
        parts[-1] += f"\n| {score} | " + " | ".join(cells) + " |"

    shift_rows = ["softmax", "ensemble", "gp_only", "sngp"]
    parts.append("## Each shift: accuracy / NLL (mean over seeds)\n\n| Shift | " + " | ".join(shift_rows) +
                 " |\n" + "|---" * (len(shift_rows) + 1) + "|")
    for s in runs[0]["methods"]["softmax"]["shift"]:
        cells = [" / ".join(f"{np.mean([r['methods'][m]['shift'][s][k] for r in runs]):.3f}" for k in ["acc", "nll"])
                 for m in shift_rows]
        parts[-1] += f"\n| {s} | " + " | ".join(cells) + " |"

    parts.append("## Feature distance ratio ‖h(a)−h(b)‖ / ‖a−b‖ on test pairs\n\n| Model | 1st pct | median | 99th pct | largest block spectral norm |\n|---|---|---|---|---|")
    for m in runs[0]["diagnostics"]:
        cols = [np.array([r["diagnostics"][m][k] for r in runs])
                for k in ["ratio_p01", "ratio_p50", "ratio_p99", "max_block_sigma"]]
        parts[-1] += f"\n| {m} | " + " | ".join(fmt(c, 2) for c in cols) + " |"

    t = {m: values(runs, m, "train_s") for m in ["softmax", "mc_dropout", "ensemble", "sn_only", "gp_only", "sngp"]}
    parts.append("Training seconds (mean): " + ", ".join(f"{m} {v.mean():.0f}" for m, v in t.items()))
    parts.append("Fitted temperatures: " + ", ".join(
        f"{r['methods']['temp_scaling']['temperature']:.3f}" for r in runs))
    (RES / "summary.md").write_text("\n\n".join(parts) + "\n")


def plot_ood(runs):
    order = MAIN
    labels = {**NAMES, "mahalanobis": "Mahalanobis (features)", "knn": "kNN (features)"}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for ax, ood, title in zip(axes, ["mnist", "uniform"], ["MNIST as OOD", "Uniform noise as OOD"]):
        for i, m in enumerate(order):
            v = values(runs, m, native(m, f"auroc_{ood}_msp"))
            color = ORANGE if m == "sngp" else BLUE
            ax.scatter(v, np.full(len(v), i) + 0.18, s=8, color=color, alpha=0.45, linewidths=0)
            ax.errorbar(v.mean(), i - 0.08, xerr=v.std(ddof=1), fmt="o", color=color, ms=6, lw=2)
            ax.annotate(f"{v.mean():.3f}", (v.mean(), i - 0.08), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("AUROC")
        ax.grid(axis="x", color="#e1e0d9", lw=0.6)
        ax.margins(x=0.1)
    axes[0].set_yticks(range(len(order)), [labels[m] for m in order])
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(RES / "ood_auroc.png", dpi=150)
    plt.close(fig)


def plot_shift(runs):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.4), sharex="col")
    groups = [("noise", [0.1, 0.2, 0.4], "Gaussian noise σ"), ("rot", [15, 30, 45], "Rotation (degrees)")]
    for col, (prefix, levels, xlabel) in enumerate(groups):
        for row, metric in enumerate(["acc", "nll"]):
            ax = axes[row, col]
            for m, color, marker in [("softmax", BLUE, "o"), ("ensemble", AQUA, "s"), ("sngp", ORANGE, "^")]:
                clean = values(runs, m, metric)
                pts = [clean] + [np.array([r["methods"][m]["shift"][f"{prefix}_{lv}"][metric] for r in runs])
                                 for lv in levels]
                ax.errorbar([0] + levels, [p.mean() for p in pts], [p.std(ddof=1) for p in pts],
                            color=color, marker=marker, lw=2, ms=5, label=NAMES[m])
            ax.set_ylabel("Accuracy" if metric == "acc" else "NLL")
            ax.grid(axis="y", color="#e1e0d9", lw=0.6)
            if row:
                ax.set_xlabel(xlabel)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Fashion-MNIST test set under shift (0 = clean)", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "shift.png", dpi=150)
    plt.close(fig)


def plot_confidence():
    conf = json.loads((RES / "confidences_seed0.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8), sharey=True)
    for ax, m in zip(axes, ["softmax", "sngp"]):
        for split, color, label in [("fashion", BLUE, "Fashion-MNIST test"), ("mnist", ORANGE, "MNIST (OOD)")]:
            ax.hist(conf[f"{m}_{split}"], bins=25, range=(0.1, 1.0), color=color, histtype="step", lw=2, label=label)
        ax.set_title(f"{NAMES[m]}, seed 0", fontsize=10)
        ax.set_xlabel("Max class probability")
        ax.set_yscale("log")
    axes[0].set_ylabel("Images (log scale)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(RES / "confidence_hist.png", dpi=150)
    plt.close(fig)


def two_moons(n, gen, noise=0.1):
    y = torch.arange(n) % 2
    t = math.pi * torch.rand(n, generator=gen)
    x = torch.stack([torch.where(y == 0, torch.cos(t), 1 - torch.cos(t)),
                     torch.where(y == 0, torch.sin(t), 0.5 - torch.sin(t))], 1)
    return x - torch.tensor([0.5, 0.25]) + noise * torch.randn(n, 2, generator=gen), y


def plot_toy():
    """Illustration only (one seed, own length scale of 2.0 for 2-D inputs)."""
    cfg = dict(lr=3e-3, weight_decay=1e-4, epochs=30, batch_size=64)
    x, y = two_moons(1000, torch.Generator().manual_seed(0))

    def make(seed, sngp=False):
        torch.manual_seed(seed)
        gp = dict(n_features=1024, length_scale=2.0) if sngp else None
        net = Net(dim_in=2, n_classes=2, width=128, depth=4, sn_bound=0.95 if sngp else None, gp=gp)
        return train(net, x, y, cfg, seed)

    lim = 4.0
    xs = torch.linspace(-lim, lim, 200)
    grid = torch.cartesian_prod(xs, xs)
    plain = [make(s) for s in range(5)]
    sngp = make(0, sngp=True)
    with torch.no_grad():
        probs = [torch.softmax(m(grid), 1) for m in plain]
        phi = sngp.gp.features(sngp.backbone(grid))
        p_sngp = torch.softmax(mean_field_logits(sngp.gp.beta(phi), sngp.gp.variance(phi)), 1)
    panels = [("Softmax (1 net)", probs[0]), ("Deep ensemble (5)", torch.stack(probs).mean(0)), ("SNGP", p_sngp)]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), sharey=True)
    for ax, (title, p) in zip(axes, panels):
        u = (1 - p.max(1).values).reshape(200, 200).t()
        im = ax.imshow(u, origin="lower", extent=(-lim, lim, -lim, lim), cmap="Blues", vmin=0, vmax=0.5)
        ax.scatter(*x[::4].t(), s=3, color=ORANGE)
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8, label="1 − max probability")
    fig.text(0.01, 0.01, "Synthetic two moons (orange = training points); one illustrative run.", fontsize=7, color=MUTED)
    fig.savefig(RES / "toy_moons.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(4)
    runs = load_runs()
    summary(runs)
    plot_ood(runs)
    plot_shift(runs)
    plot_confidence()
    plot_toy()
