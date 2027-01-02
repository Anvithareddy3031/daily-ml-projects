"""Turn results/raw.json into results/summary.md and the plots."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = json.load(open("results/raw.json"))
ROWS, CFG = D["rows"], D["config"]
NFE = CFG["nfe"]


def cells(kind, d, method):
    r = [x for x in ROWS if x["kind"] == kind and x["d"] == d and x["method"] == method]
    return sorted(r, key=lambda x: x["seed"])


def vals(kind, d, method, key, metric="sw2"):
    return np.array([x["eval"][key][metric] for x in cells(kind, d, method)])


def ms(a, p=3):
    return f"{a.mean():.{p}f} ± {a.std(ddof=1):.{p}f}"


def methods_for(kind, d):
    seen = [x["method"] for x in ROWS if x["kind"] == kind and x["d"] == d]
    return list(dict.fromkeys(seen))


lines = [f"Seeds: {CFG['seeds']}. Mean ± sample standard deviation. Wall time of full run: "
         f"{D['wall_seconds'] / 60:.1f} min ({CFG['workers']} workers).", ""]


def table(title, header, body):
    lines.extend([f"### {title}", "", "| " + " | ".join(header) + " |",
                  "|" + "---|" * len(header)])
    lines.extend("| " + " | ".join(r) + " |" for r in body)
    lines.append("")


groups = [("nuisance", d) for d in CFG["dims"]] + [("dense", max(CFG["dims"]))]
for kind, d in groups:
    ms_ = methods_for(kind, d)
    floor = np.array([x["floor"]["sw2"] for x in cells(kind, d, "exact-field")])
    for solver in ("euler", "heun"):
        keys = [f"{solver}{n}" for n in NFE if solver == "euler" or n % 2 == 0]
        table(f"{kind}, d={d}, {solver}: sliced W2 (sample floor {ms(floor)})",
              ["method"] + [f"NFE {k[len(solver):]}" for k in keys],
              [[m] + [ms(vals(kind, d, m, k)) for k in keys] for m in ms_])
    body = []
    for m in ms_:
        c = cells(kind, d, m)
        cost = ms(np.array([x["pair_cost"] for x in c]), 1) if "pair_cost" in c[0] else "-"
        body.append([m, ms(np.array([x["straightness"] for x in c]), 2), cost])
    table(f"{kind}, d={d}: path straightness (0 = straight) and training pair cost",
          ["method", "straightness", "E‖x1−x0‖²"], body)

for d in CFG["dims"]:
    if d > 2:
        table(f"nuisance, d={d}: signal-plane SW2 and nuisance std (true value 1.0), Euler",
              ["method", "plane NFE 2", "plane NFE 4", "plane NFE 64", "plane Heun 4", "nuis. std NFE 4",
               "nuis. std NFE 64"],
              [[m, ms(vals("nuisance", d, m, "euler2", "sw2_plane")),
                ms(vals("nuisance", d, m, "euler4", "sw2_plane")),
                ms(vals("nuisance", d, m, "euler64", "sw2_plane")),
                ms(vals("nuisance", d, m, "heun4", "sw2_plane")),
                ms(vals("nuisance", d, m, "euler4", "nuisance_std"), 2),
                ms(vals("nuisance", d, m, "euler64", "nuisance_std"), 2)]
               for m in methods_for("nuisance", d)])

# paired comparisons (same seed, same evaluation noise)
body = []
for kind, d in groups:
    for m in methods_for(kind, d):
        if m in ("exact-field", "I-CFM"):
            continue
        row = [f"{kind} d={d}", m]
        for key in ("euler4", "euler64"):
            diff = vals(kind, d, m, key) - vals(kind, d, "I-CFM", key)
            row.append(f"{diff.mean():+.3f} ({int((diff < 0).sum())}/{len(diff)})")
        diff = vals(kind, d, m, "euler4") - vals(kind, d, "I-CFM", "heun4")
        row.append(f"{diff.mean():+.3f} ({int((diff < 0).sum())}/{len(diff)})")
        body.append(row)
table("Paired SW2 differences (negative = better than I-CFM; seeds won)",
      ["cell", "method", "vs I-CFM, Euler 4", "vs I-CFM, Euler 64",
       "Euler 4 vs I-CFM Heun 4"], body)
# added after seeing the full-space results: the same comparison on the signal plane
body = []
for d in CFG["dims"]:
    if d == 2:
        continue
    for m in methods_for("nuisance", d):
        if m in ("exact-field", "I-CFM"):
            continue
        row = [f"d={d}", m]
        for a, metric in (("euler4", "sw2_plane"), ("heun4", "sw2")):
            diff = vals("nuisance", d, m, a, metric) - vals("nuisance", d, "I-CFM", "heun4", metric)
            row.append(f"{diff.mean():+.3f} ({int((diff < 0).sum())}/{len(diff)})")
        body.append(row)
table("Post-hoc paired differences against I-CFM Heun 4",
      ["cell", "method", "signal plane: method Euler 4", "full space: method Heun 4"], body)

body = [[f"d={d}", m, f"{np.mean([c['train_seconds'] for c in cells('nuisance', d, m)]):.0f}"]
        for d in CFG["dims"] for m in methods_for("nuisance", d) if m != "exact-field"]
table("Mean training seconds per model (1 thread, 4 running in parallel; Reflow excludes "
      "teacher training and pair generation)", ["cell", "method", "seconds"], body)
open("results/summary.md", "w").write("\n".join(lines))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 2})
STYLE = {"I-CFM": ("#257de0", "-", "o"), "I-CFM (Heun)": ("#257de0", "--", "s"),
         "OT-256": ("#f47230", "-", "o"), "OT-1024": ("#00b894", "-", "^"),
         "Reflow": ("#6a4ce2", "-", "D"), "exact field": ("#777777", ":", None)}

fig, axes = plt.subplots(1, len(CFG["dims"]), figsize=(11, 3.6), sharey=True)
for ax, d in zip(axes, CFG["dims"]):
    for label, (col, ls, mk) in STYLE.items():
        m = {"I-CFM (Heun)": "I-CFM", "exact field": "exact-field"}.get(label, label)
        solver = "heun" if "Heun" in label else "euler"
        xs = [n for n in NFE if solver == "euler" or n % 2 == 0]
        a = np.array([vals("nuisance", d, m, f"{solver}{n}") for n in xs])
        ax.errorbar(xs, a.mean(1), a.std(1, ddof=1), color=col, ls=ls, marker=mk, ms=4,
                    label=label, capsize=2)
    ax.set(xscale="log", yscale="log", title=f"d = {d}", xlabel="velocity evaluations (NFE)")
    ax.set_xticks(NFE, [str(n) for n in NFE])
    ax.minorticks_off()
axes[0].set_ylabel("sliced W2 to target (log)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig("results/sw2_vs_nfe.png", dpi=130)

batches = [1] + CFG["ot_batches"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
panels = [("SW2, Euler NFE 4", lambda c: c["eval"]["euler4"]["sw2"]),
          ("SW2, Euler NFE 64", lambda c: c["eval"]["euler64"]["sw2"]),
          ("path straightness", lambda c: c["straightness"])]
for ax, (title, f) in zip(axes, panels):
    for d, col in zip(CFG["dims"], ["#86b9f0", "#257de0", "#0d3f7a"]):
        a = np.array([[f(c) for c in cells("nuisance", d, "I-CFM" if b == 1 else f"OT-{b}")]
                      for b in batches])
        ax.errorbar(range(len(batches)), a.mean(1), a.std(1, ddof=1), color=col, marker="o",
                    ms=4, capsize=2, label=f"d = {d}")
    ax.set_title(title)
    ax.set_xticks(range(len(batches)), ["1 (indep.)"] + [str(b) for b in batches[1:]])
    ax.set_xlabel("OT minibatch size")
    ax.set_ylim(bottom=0)
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig("results/ot_batch_ablation.png", dpi=130)
print("\n".join(lines))
