"""Aggregate results/seed*.json into results/summary.md and four figures."""
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from task import ROLES

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.dpi": 130})

cfg = json.load(open("config.json"))
runs = [json.load(open(f)) for f in sorted(glob.glob("results/seed*.json"))]
ks = cfg["eval"]["ks"]
steps = cfg["eval"]["ig_steps"]
S = cfg["eval"]["main_ig_steps"]
LABELS = {"exact": "Exact patching", "greedy": "Greedy joint search", "ig_in_1": "Midpoint gradient (IG, 1 step)",
          f"ig_in_{S}": f"IG on inputs, {S} steps", f"ig_act_{S}": f"IG on activations, {S} steps",
          "atp": "AtP (corrupt gradient)", "atp_clean": "AtP (clean gradient)",
          "atp_endpoints": "AtP (mean of both ends)", "grad_norm": "Gradient norm",
          "delta_norm": "Activation-change norm", "random": "Random"}


def vals(method, key):
    return np.array([r["methods"][method][key] for r in runs], dtype=float)


def fmt(x, digits=3):
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.{digits}f} ± {x.std(ddof=1):.{digits}f}"


def cell(method, key, digits=3):
    v = [r["methods"][method].get(key) for r in runs]
    return "n/a" if v[0] is None else fmt(v, digits)


lines = [f"Seeds: {[r['seed'] for r in runs]}. Mean ± sample std over seeds.\n",
         "| Method | Faithfulness (mean over k) | " + " | ".join(f"k={k}" for k in ks[:3]) +
         " | Pearson | Spearman | MAE | top-10 overlap |", "|" + "---|" * (len(ks[:3]) + 6)]
for m, label in LABELS.items():
    curve = np.array([r["methods"][m]["curve"] for r in runs])
    lines.append(f"| {label} | {cell(m, 'faith')} | " + " | ".join(fmt(curve[:, i], 2) for i in range(3)) +
                 f" | {cell(m, 'pearson')} | {cell(m, 'spearman')} | {cell(m, 'mae', 4)} | {cell(m, 'top10', 2)} |")
lines += ["\nIG step ablation\n", "| Steps | inputs: MAE | inputs: faith | activations: MAE | activations: faith |",
          "|---|---|---|---|---|"]
for s in steps:
    lines.append(f"| {s} | {cell(f'ig_in_{s}', 'mae', 4)} | {cell(f'ig_in_{s}', 'faith')} | "
                 f"{cell(f'ig_act_{s}', 'mae', 4)} | {cell(f'ig_act_{s}', 'faith')} |")

# Error by layer: which nodes does each approximation get wrong?
n_layers, per = cfg["model"]["n_layers"], cfg["model"]["n_heads"] + 1
lines += ["\nSum of node effects per layer (all roles)\n", "| Layer | exact | AtP | IG inputs | IG activations |",
          "|---|---|---|---|---|"]
for l in range(n_layers):
    row = []
    for key in ("exact", "atp", f"ig_in_{S}", f"ig_act_{S}"):
        row.append(fmt([np.array(r["scatter"][key]).reshape(-1, len(ROLES))[l * per:(l + 1) * per].sum()
                        for r in runs]))
    lines.append(f"| {l} | " + " | ".join(row) + " |")
# Share of absolute exact effect by role.
share = np.array([np.abs(r["exact_matrix"]).sum(0) / np.abs(r["exact_matrix"]).sum() for r in runs])
lines += ["\nShare of total |exact effect| by position role\n",
          ", ".join(f"{n}: {share[:, i].mean():.3f}" for i, n in enumerate(ROLES))]
lines += ["\nPer seed\n", "| Seed | train steps | accuracy | clean LD | corrupt LD | exact faith | AtP faith | IG faith | greedy nodes | top node |",
          "|" + "---|" * 10]
for r in runs:
    m = r["methods"]
    lines.append(f"| {r['seed']} | {r['steps']} | {r['acc']:.4f} | {r['ld_clean']:.2f} | {r['ld_corrupt']:.2f} | "
                 f"{m['exact']['faith']:.3f} | {m['atp']['faith']:.3f} | {m[f'ig_in_{S}']['faith']:.3f} | "
                 f"{r['greedy_size']} | {r['top_exact'][0]['node']} ({r['top_exact'][0]['effect']:.2f}) |")
lines += ["\nSeconds per scoring run (mean, 512 prompts, CPU): " +
          ", ".join(f"{LABELS[m]} {vals(m, 'seconds').mean():.2f}" for m in LABELS if m != "random")]
open("results/summary.md", "w").write("\n".join(lines) + "\n")

# Figure 1: held-out recovery with the top-k nodes of each ranking.
order = list(LABELS)[::-1]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.8), sharey=True)
for ax, k in zip(axes, ks[:3]):
    for y, m in enumerate(order):
        x = np.array([r["methods"][m]["curve"][ks.index(k)] for r in runs])
        ax.errorbar(x.mean(), y, xerr=x.std(ddof=1), fmt="o", color=BLUE, ms=5, capsize=2, lw=1.2)
    ax.set_title(f"top {k} node{'s' if k > 1 else ''} patched")
    ax.set_xlim(-0.05, 1.08)
    ax.set_xlabel("logit-difference recovered")
axes[0].set_yticks(range(len(order)), [LABELS[m] for m in order])
fig.tight_layout()
fig.savefig("results/faithfulness.png")

# Figure 2: estimate vs exact effect, all nodes and seeds.
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharex=True, sharey=True)
for ax, key in zip(axes, ("atp", f"ig_in_{S}", f"ig_act_{S}")):
    t = np.array([r["scatter"]["exact"] for r in runs]).reshape(len(runs), -1, len(ROLES))
    e = np.array([r["scatter"][key] for r in runs]).reshape(t.shape)
    lo, hi = min(t.min(), e.min()), max(t.max(), e.max())
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8)
    ax.scatter(t[:, per:], e[:, per:], s=14, color=BLUE, label="layers 1–3", alpha=0.7)
    ax.scatter(t[:, :per], e[:, :per], s=18, color=ORANGE, marker="^", label="layer 0", alpha=0.8)
    ax.set_title(LABELS[key])
    ax.set_xlabel("exact patching effect")
axes[0].set_ylabel("estimated effect")
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig("results/estimates_vs_exact.png")

# Figure 3: IG steps.
fig, ax = plt.subplots(figsize=(5, 3.2))
for prefix, color, label, marker in (("ig_in", BLUE, "IG on inputs", "o"), ("ig_act", ORANGE, "IG on activations", "s")):
    y = np.array([vals(f"{prefix}_{s}", "mae") for s in steps])
    ax.errorbar(steps, y.mean(1), yerr=y.std(1, ddof=1), color=color, marker=marker, lw=2, capsize=2, label=label)
y = vals("atp", "mae")
ax.axhline(y.mean(), color=MUTED, ls="--", lw=1.2)
ax.text(steps[-1], y.mean(), "AtP (corrupt gradient)", ha="right", va="bottom", color=MUTED)
ax.set_xscale("log")
ax.set_xticks(steps, steps)
ax.minorticks_off()
ax.set_ylim(0)
ax.set_xlabel("integration steps (midpoint rule)")
ax.set_ylabel("mean absolute error vs exact")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("results/ig_steps.png")

# Figure 4: why one gradient at the corrupt end fails (first seed, three largest nodes).
sw = runs[0]["alpha_sweep"]
fig, ax = plt.subplots(figsize=(5, 3.2))
for (name, y), color, marker in zip(sw["nodes"].items(), (BLUE, ORANGE, AQUA), "os^"):
    ax.plot(sw["alphas"], y, color=color, lw=2, marker=marker, ms=4, label=name)
ax.set_xlabel("fraction of the way from corrupted to clean activation")
ax.set_ylabel("logit difference recovered")
ax.set_title(f"Seed {runs[0]['seed']}: one node moved at a time")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("results/alpha_sweep.png")
print(open("results/summary.md").read())
