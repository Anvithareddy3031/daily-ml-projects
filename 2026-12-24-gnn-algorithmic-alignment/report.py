"""Turn results/*.json into markdown tables and plots."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).parent
RES = ROOT / "results"
TESTS = ["er16", "er32", "er64", "er128", "er256", "grid64", "ring64"]
SIZES = [16, 32, 64, 128, 256]
REFS = {"trunc_bf8": "Bellman-Ford, 8 rounds", "hops_x_meanw": "BFS hops x mean weight",
        "train_mean": "training mean"}


def summary(a):
    """mean ± sd; median and worst seed when a method has blown up."""
    if a.max() > 10:
        return f"diverged (med {np.median(a):.2g}, max {a.max():.2g})"
    return f"{a.mean():.3f} ± {a.std(ddof=1):.3f}"


def main():
    cfg = json.loads((ROOT / "config.json").read_text())
    runs = json.loads((RES / "runs.json").read_text())
    refs = json.loads((RES / "references.json").read_text())
    variants = cfg["variants"]

    def vals(v, test, key):
        return np.array([r["tests"][test][key] for r in runs if r["variant"] == v])

    lines = []
    for key, title in (("oracle", "stopped at the Bellman-Ford convergence step"),
                       ("nminus1", "run for n-1 rounds")):
        lines += [f"\n### Relative MAE, {title} (mean ± sd over {len(cfg['seeds'])} seeds)\n",
                  "| method | " + " | ".join(TESTS) + " |", "|---" * (len(TESTS) + 1) + "|"]
        for v in variants:
            cells = [summary(vals(v, t, key)) for t in TESTS]
            lines.append(f"| {v} | " + " | ".join(cells) + " |")
        if key == "oracle":
            for k, label in REFS.items():
                lines.append(f"| {label} | " + " | ".join(f"{refs[t][k]:.3f}" for t in TESTS) + " |")
    lines += ["\n### Test-set statistics\n", "| set | " + " | ".join(TESTS) + " |",
              "|---" * (len(TESTS) + 1) + "|"]
    for k in ("mean_steps", "mean_dist", "max_dist"):
        lines.append(f"| {k} | " + " | ".join(f"{refs[t][k]:.2f}" for t in TESTS) + " |")
    lines += ["\n### Paired wins of `aligned` (seeds where its oracle-step error is lower)\n",
              "| against | " + " | ".join(TESTS) + " |", "|---" * (len(TESTS) + 1) + "|"]
    for v in variants[1:]:
        lines.append(f"| {v} | " + " | ".join(
            f"{int((vals('aligned', t, 'oracle') < vals(v, t, 'oracle')).sum())}/{len(cfg['seeds'])}"
            for t in TESTS) + " |")
    lines.append("\nParameters: " + ", ".join(
        f"{v} {next(r['params'] for r in runs if r['variant'] == v)}" for v in variants))
    (RES / "tables.md").write_text("\n".join(lines) + "\n")

    colors = dict(zip(variants, plt.cm.tab10.colors))

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for v in variants:
        m = np.array([vals(v, f"er{n}", "oracle") for n in SIZES])
        ax.errorbar(SIZES, m.mean(1), m.std(1, ddof=1), label=v, color=colors[v],
                    marker="o", capsize=3)
    ax.plot(SIZES, [refs[f"er{n}"]["hops_x_meanw"] for n in SIZES], "k--", label="BFS hops x mean w")
    ax.set(xscale="log", yscale="log", xlabel="nodes (trained on 16)", ylabel="relative MAE",
           title="Size generalisation on random graphs")
    ax.set_xticks(SIZES, [str(n) for n in SIZES])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(RES / "size_generalisation.png", dpi=130)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    tests = ["er64", "grid64", "ring64"]
    for i, v in enumerate(variants):
        x = np.arange(len(tests)) + (i - len(variants) / 2) * 0.12
        ax.bar(x, [np.median(vals(v, t, "oracle")) for t in tests], 0.12, color=colors[v], label=v)
        for xi, t in zip(x, tests):
            ax.plot([xi] * len(cfg["seeds"]), vals(v, t, "oracle"), "k.", ms=3)
    ax.set_xticks(np.arange(len(tests)), tests)
    ax.set(yscale="log", ylabel="relative MAE",
           title="64-node graph families (bar = median, dots = seeds)")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(RES / "families.png", dpi=130)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, t in zip(axes, ["er64", "ring64"]):
        for v in variants:
            if v == "fixed_depth":
                continue
            c = np.array([r["tests"][t]["curve"] for r in runs if r["variant"] == v])
            ax.plot(np.arange(1, c.shape[1] + 1), np.median(c, 0), color=colors[v], label=v)
        ax.axvline(refs[t]["mean_steps"], color="grey", ls=":")
        ax.set(yscale="log", xlabel="message-passing rounds", title=t)
    axes[0].set_ylabel("relative MAE (median seed)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "rounds.png", dpi=130)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
