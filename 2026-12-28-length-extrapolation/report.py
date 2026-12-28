"""Tables (results/tables.md) and plots from results/results.json."""
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASKS = ["lag", "marker", "copy"]
MAIN = ["none", "learned", "sinusoidal", "rope", "alibi"]
# (ablation, the run it is compared with)
ABL = [("rope_base100", "rope"), ("rope_fixedlen", "rope"), ("alibi_slope_x025", "alibi"),
       ("alibi_slope_x4", "alibi"), ("alibi_fixedlen", "alibi")]
STYLE = {"none": ("#4a3aa7", "o", "-"), "learned": ("#e34948", "s", "-"),
         "sinusoidal": ("#eda100", "^", "-"), "rope": ("#2a78d6", "D", "-"),
         "alibi": ("#008300", "v", "-")}
CHANCE = 1 / 16


def collect(rows, key):
    """(task, variant, scale) -> array of per-seed accuracies, in seed order."""
    out = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["seed"]):
        for scale, v in r[key].items():
            out[r["task"], r["variant"], scale].append(v)
    return {k: np.array(v) for k, v in out.items()}


def cell(a):
    return f"{a.mean():.3f} ± {a.std(ddof=1):.3f}"


def table(res, variants, scales, title):
    head = [f"{t} {s}x" for t in TASKS for s in scales]
    lines = [f"### {title}", "", "| variant | " + " | ".join(head) + " |",
             "|" + "---|" * (len(head) + 1)]
    for v in variants:
        lines.append(f"| {v} | " + " | ".join(cell(res[t, v, s]) for t in TASKS for s in scales) + " |")
    return "\n".join(lines) + "\n"


def main():
    d = json.load(open("results/results.json"))
    scales = [str(s) for s in d["config"]["scales"]]
    acc, ada = collect(d["rows"], "acc"), collect(d["rows"], "acc_adaptive")
    abl_names = [a for a, _ in ABL]
    md = [table(acc, MAIN, scales, "Main comparison (mean ± sample std over seeds)"),
          table(acc, abl_names, scales, "Ablations (retrained)"),
          table(ada, MAIN, ["2", "4"], "With length-adaptive temperature at test time")]
    lines = ["### Paired differences at 4x (same seed, same data)", "",
             "| comparison | task | mean difference | seeds with a gain |", "|---|---|---|---|"]
    pairs = [(a, b, acc, acc) for a, b in ABL]
    pairs += [(v, v, ada, acc) for v in MAIN]
    for a, b, ra, rb in pairs:
        label = f"{a} + adaptive temp − {b}" if ra is ada else f"{a} − {b}"
        for t in TASKS:
            diff = ra[t, a, scales[-1]] - rb[t, b, scales[-1]]
            lines.append(f"| {label} | {t} | {diff.mean():+.3f} | {(diff > 0).sum()}/{len(diff)} |")
    md.append("\n".join(lines) + "\n")
    open("results/tables.md", "w").write("\n".join(md))

    x = np.arange(len(scales))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, t in zip(axes, TASKS):
        for i, v in enumerate(MAIN):
            color, marker, ls = STYLE[v]
            vals = np.stack([acc[t, v, s] for s in scales])
            xs = x + (i - 2) * 0.025          # small offset so overlapping lines stay visible
            ax.errorbar(xs, vals.mean(1), vals.std(1, ddof=1), color=color, marker=marker,
                        ls=ls, lw=2, ms=6, capsize=3, label=v)
        ax.axhline(CHANCE, color="#888", lw=1, ls=":")
        ax.set_title(t)
        ax.set_xticks(x, [f"{s}x" for s in scales])
        ax.set_xlabel("test size / largest training size")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("token accuracy")
    axes[0].set_ylim(0, 1.04)
    axes[-1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig("results/extrapolation.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    names = MAIN + abl_names
    y = np.arange(len(names))
    for ax, t in zip(axes, TASKS):
        base = np.array([acc[t, v, scales[-1]].mean() for v in names])
        ax.barh(y, base, height=0.65, color="#2a78d6", label="as trained")
        sharp = np.array([ada[t, v, scales[-1]].mean() for v in names])
        ax.scatter(sharp, y, color="#e34948", marker="D", zorder=3, label="+ adaptive temperature")
        for i, v in enumerate(names):
            ax.scatter(acc[t, v, scales[-1]], np.full(len(acc[t, v, scales[-1]]), i),
                       color="black", s=8, zorder=4)
        ax.axvline(CHANCE, color="#888", lw=1, ls=":")
        ax.set_title(f"{t}, {scales[-1]}x")
        ax.set_xlim(0, 1.04)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(y, names)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("results/ablation_4x.png", dpi=130)
    print("\n".join(md))


if __name__ == "__main__":
    main()
