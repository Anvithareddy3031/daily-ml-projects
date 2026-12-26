"""Turn results/runs.csv into tables (results/tables.md) and plots."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
OUT = ROOT / "results"
CFG = json.loads((ROOT / "config.json").read_text())
METHODS = CFG["methods"]
LABEL = {"bc": "BC", "topbc": "Top-10% BC", "dqn": "Double DQN", "bcq": "BCQ", "cql": "CQL"}
# colour follows the method in every figure
COLOR = dict(zip(METHODS, ["#2a78d6", "#f47230", "#00a888", "#e3a000", "#e24d8b"]))
DATASETS = list(CFG["data"]["datasets"])


def cell(x, digits=3):
    return f"{x.mean():.{digits}f} ± {x.std(ddof=1):.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def main():
    df = pd.read_csv(OUT / "runs.csv")
    main_df = df[df.variant == "default"]
    get = lambda d, m, col="score": main_df[(main_df.dataset == d) & (main_df.method == m)].sort_values("seed")[col]
    md = []

    for col, title, digits in [("score", "Normalised score (0 = random policy, 1 = optimal)", 3),
                               ("ood_action_rate", "Share of visited states where the chosen action is never in the data", 3),
                               ("overestimate", "Predicted minus true start-state value", 2)]:
        rows = []
        for d in DATASETS:
            row = [d]
            for m in METHODS:
                x = get(d, m, col).dropna()
                row.append(cell(x, digits) if len(x) else "–")
            rows.append(row)
        md.append(f"### {title}\n\n" + table(["dataset"] + [LABEL[m] for m in METHODS], rows))

    cov = main_df.groupby("dataset").sa_coverage.mean()
    md.append("### Mean state-action coverage\n\n" + table(["dataset", "coverage"], [[d, f"{cov[d]:.3f}"] for d in DATASETS]))

    rows = []
    for d in DATASETS:
        for other in ["bc", "topbc", "dqn", "bcq"]:
            a, b = get(d, "cql"), get(d, other)
            if len(b):
                diff = a.values - b.values
                rows.append([d, f"CQL − {LABEL[other]}", f"{diff.mean():+.3f}", f"{(diff > 0).sum()}/{len(diff)}",
                             f"{diff.min():+.3f} to {diff.max():+.3f}"])
    md.append("### Paired differences (same map, data and seed)\n\n" + table(["dataset", "pair", "mean", "wins", "range"], rows))

    abl = CFG["ablation_datasets"]
    variants = [("cql", "default", "CQL (α=1)")] + [("cql", v, f"CQL {v}") for v in CFG["ablations"]]
    variants += [("dqn", "default", "DQN (= CQL α=0)")] + [("dqn", v, f"DQN {v}") for v in CFG["dqn_ablations"]]
    sel = lambda d, m, v, col="score": df[(df.dataset == d) & (df.method == m) & (df.variant == v)][col]
    md.append("### Ablation: normalised score\n\n" + table(["variant"] + abl, [[n] + [cell(sel(d, m, v)) for d in abl] for m, v, n in variants]))
    md.append("### Ablation: predicted minus true value\n\n" + table(["variant"] + abl, [[n] + [cell(sel(d, m, v, "overestimate"), 2) for d in abl] for m, v, n in variants]))
    (OUT / "tables.md").write_text("\n\n".join(md) + "\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})

    # 1. main comparison: seed dots over mean bars
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.16
    for j, m in enumerate(METHODS):
        for i, d in enumerate(DATASETS):
            x = get(d, m)
            if not len(x):
                continue
            pos = i + (j - 2) * width
            ax.bar(pos, x.mean(), width * 0.9, color=COLOR[m], label=LABEL[m] if i == 0 else None)
            ax.plot(np.full(len(x), pos), x, "o", ms=3, color="#333333")
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(range(len(DATASETS)), DATASETS)
    ax.set_ylabel("normalised score")
    ax.set_title("Exact policy score by dataset (bar = mean, dot = one seed)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "scores.png", dpi=130)

    # 2. alpha sweep: score and overestimation, one axis each
    alphas = [("dqn", "default", 0.0)] + [("cql", f"alpha={a}", a) for a in (0.03, 0.1, 0.3)]
    alphas += [("cql", "default", 1.0), ("cql", "alpha=3", 3.0)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    styles = dict(zip(abl, [("#2a78d6", "o"), ("#f47230", "s"), ("#00a888", "^")]))
    for ax, col, title in [(axes[0], "score", "Normalised score"), (axes[1], "overestimate", "Predicted − true value")]:
        for d in abl:
            vals = [sel(d, m, v, col) for m, v, _ in alphas]
            ax.errorbar(range(len(alphas)), [x.mean() for x in vals], [x.std(ddof=1) for x in vals],
                        color=styles[d][0], marker=styles[d][1], lw=2, ms=6, capsize=3, label=d)
        ax.set_xticks(range(len(alphas)), [f"{a:g}" for *_, a in alphas])
        ax.set_xlabel("CQL weight α")
        ax.set_title(title + " (mean ± std)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "alpha_sweep.png", dpi=130)

    # 3. unseen-action rate against score
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for m, marker in zip(METHODS, "os^Dv"):
        x = main_df[main_df.method == m]
        ax.scatter(x.ood_action_rate, x.score, color=COLOR[m], marker=marker, s=36, label=LABEL[m],
                   edgecolors="white", linewidths=0.6)
    ax.set_xlabel("share of visited states with an unseen chosen action")
    ax.set_ylabel("normalised score")
    ax.set_title("Every run: unseen actions vs score")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "unseen_actions.png", dpi=130)


if __name__ == "__main__":
    main()
