"""Turn results/runs.jsonl into tables (results/summary.md, .json) and plots."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RES = HERE / "results"
CFG = json.loads((HERE / "config.json").read_text())
LABEL = {"iql": "IQL", "vdn": "VDN", "qmix": "QMIX", "ow_vdn": "OW-VDN", "ow_qmix": "OW-QMIX"}
# Colour and marker follow the method in every figure.
STYLE = {"iql": ("#f2a600", "o"), "vdn": ("#257de0", "s"), "qmix": ("#f47230", "^"),
         "ow_vdn": ("#00b894", "D"), "ow_qmix": ("#6a4ce2", "v")}


def final(run, key="return"):
    """Mean over the last `final_evals` greedy evaluations of one run."""
    return float(np.mean([c[key] for c in run["curve"][-CFG["final_evals"]:]]))


def stats(runs):
    r = np.array([final(x) for x in runs])
    return {"mean": r.mean(), "std": r.std(ddof=1), "min": r.min(), "max": r.max(),
            "success": int((r > 3.5).sum()), "n": len(r),
            "captures": np.mean([final(x, "captures") for x in runs]),
            "lone": np.mean([final(x, "lone_catches") for x in runs])}


def cell(s):
    return f"{s['mean']:.2f} ± {s['std']:.2f} ({s['success']}/{s['n']})"


def main():
    runs = [json.loads(line) for line in (RES / "runs.jsonl").read_text().splitlines()]
    refs = json.loads((RES / "references.json").read_text())
    pens, methods = CFG["penalties"], CFG["main_methods"]

    def pick(group, method, p, **override):
        out = [r for r in runs if r["group"] == group and r["method"] == method
               and r["penalty"] == p and all(r["override"][k] == v for k, v in override.items())]
        assert len(out) == len(CFG["seeds"]), (group, method, p, override, len(out))
        return sorted(out, key=lambda r: r["seed"])

    main_stats = {m: {p: stats(pick("main", m, p)) for p in pens} for m in methods}
    md = ["## Main: final greedy return, mean ± sd over 5 seeds (seeds with return > 3.5)", "",
          "| Method | " + " | ".join(f"p={p:g}" for p in pens) + " |",
          "|---" * (len(pens) + 1) + "|"]
    for m in methods:
        md.append(f"| {LABEL[m]} | " + " | ".join(cell(main_stats[m][p]) for p in pens) + " |")
    for k in ("scripted", "random"):
        md.append(f"| {k} | " + " | ".join(f"{refs[str(p)][k]['return']:.2f}" for p in pens) + " |")

    md += ["", "## Lone catches per episode (same runs)", "",
           "| Method | " + " | ".join(f"p={p:g}" for p in pens) + " |", "|---" * (len(pens) + 1) + "|"]
    for m in methods:
        md.append(f"| {LABEL[m]} | " + " | ".join(f"{main_stats[m][p]['lone']:.2f}" for p in pens) + " |")

    ablations = [
        ("Mixer (p=0.5)", [("QMIX full", "main", "qmix", 0.5, {}),
                           ("QMIX, hypernets get no state", "mixer", "qmix_nostate", 0.5, {}),
                           ("QMIX, monotonicity removed", "mixer", "qmix_nonmono", 0.5, {}),
                           ("VDN (fixed sum)", "main", "vdn", 0.5, {})]),
        ("Optimism weight α, OW-VDN (p=1)",
         [("α=1 (= VDN)", "main", "vdn", 1.0, {})]
         + [(f"α={a}", "alpha", "ow_vdn", 1.0, {"alpha": a}) for a in (0.5, 0.3)]
         + [("α=0.1 (default)", "main", "ow_vdn", 1.0, {}),
            ("α=0.03", "alpha", "ow_vdn", 1.0, {"alpha": 0.03})]),
        ("Exploration anneal (80k default vs 200k)",
         [(f"{LABEL[m]}, p={p:g}, {name}", g, m, p, o)
          for m in ("vdn", "qmix") for p in (0.5, 1.0)
          for name, g, o in (("80k", "main", {}), ("200k", "explore", {}))]),
    ]
    abl_out = {}
    for title, rows in ablations:
        md += ["", f"## Ablation: {title}", "",
               "| Variant | return | captures | lone catches | per-seed returns |", "|---" * 5 + "|"]
        for name, g, m, p, o in rows:
            rr = pick(g, m, p, **o)
            s = abl_out[f"{title} | {name}"] = stats(rr)
            seeds = ", ".join(f"{final(r):.1f}" for r in rr)
            md.append(f"| {name} | {cell(s)} | {s['captures']:.2f} | {s['lone']:.2f} | {seeds} |")

    (RES / "summary.md").write_text("\n".join(md) + "\n")
    (RES / "summary.json").write_text(json.dumps(
        {"main": {m: {str(p): s for p, s in d.items()} for m, d in main_stats.items()},
         "ablations": abl_out}, indent=1, default=float))
    print("\n".join(md))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})

    # 1: learning curves, one panel per penalty
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, p in zip(axes.flat, pens):
        for m in methods:
            rr = pick("main", m, p)
            x = np.array([c["step"] for c in rr[0]["curve"]]) / 1000
            y = np.array([[c["return"] for c in r["curve"]] for r in rr])
            color, marker = STYLE[m]
            ax.plot(x, y.mean(0), color=color, marker=marker, markevery=4, ms=4, lw=1.6, label=LABEL[m])
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.12, lw=0)
        ax.axhline(refs[str(p)]["scripted"]["return"], color="#666666", ls="--", lw=1, label="scripted")
        ax.set_title(f"penalty p = {p:g}")
    for ax in axes[1]:
        ax.set_xlabel("environment steps (thousands)")
    for ax in axes[:, 0]:
        ax.set_ylabel("greedy return")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(RES / "learning_curves.png", dpi=130)

    # 2: final return against penalty (dots = seeds)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xs = np.arange(len(pens))
    for k, m in enumerate(methods):
        color, marker = STYLE[m]
        off = (k - 2) * 0.09
        ax.plot(xs + off, [main_stats[m][p]["mean"] for p in pens], color=color, marker=marker,
                lw=1.8, ms=6, label=LABEL[m])
        for i, p in enumerate(pens):
            ax.scatter([xs[i] + off] * len(CFG["seeds"]), [final(r) for r in pick("main", m, p)],
                       s=9, color=color, alpha=0.45, lw=0)
    ax.plot(xs, [refs[str(p)]["scripted"]["return"] for p in pens], color="#666666", ls="--", lw=1,
            label="scripted")
    ax.set_xticks(xs, [f"{p:g}" for p in pens])
    ax.set_xlabel("penalty p for a lone catch")
    ax.set_ylabel("final greedy return (lines: mean, dots: seeds)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    fig.tight_layout()
    fig.savefig(RES / "return_vs_penalty.png", dpi=130)


if __name__ == "__main__":
    main()
