"""Turn results/results.json into results/tables.md and two figures."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results/results.json"))
cfg, res, chosen = R["config"], R["results"], R["chosen_alpha"]
KAPPAS, ALPHAS, IPMS = cfg["data"]["kappas"], cfg["alphas"], cfg["ipms"]
NAMES = {"linear": "linear MMD", "rbf": "RBF MMD", "wass": "Wasserstein"}


def get(name, kappa, key="pehe"):
    rows = sorted((r for r in res if r["name"] == name and r["kappa"] == kappa), key=lambda r: r["seed"])
    return np.array([r[key] for r in rows])


def ms(x):
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.mean():.3f}"


def paired(a, b):
    """a - b per problem: mean, 95% t interval half-width, number of problems where a is lower."""
    d = a - b
    crit = {10: 2.262, 5: 2.776, 3: 4.303}.get(len(d), 1.96)
    half = crit * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return f"{d.mean():+.3f} ± {half:.3f} ({int((d < 0).sum())}/{len(d)})"


def table(title, rows, key="pehe"):
    out = [f"### {title}", "", "| method | " + " | ".join(f"κ={k:g}" for k in KAPPAS) + " |",
           "|---" * (len(KAPPAS) + 1) + "|"]
    out += [f"| {label} | " + " | ".join(ms(get(n, k, key)) for k in KAPPAS) + " |" for label, n in rows]
    return out + [""]


main_rows = [("difference in means", "diff-in-means"), ("ridge T-learner", "ridge-T"),
             ("S-learner", "S-learner"), ("T-learner", "T-learner"), ("DR-learner", "DR-learner"),
             ("TARNet (α=0)", "TARNet")]
main_rows += [(f"CFR {NAMES[i]} (α={chosen[i]:g})", f"CFR-{i}@{chosen[i]}") for i in IPMS]

lines = [f"Mean ± sample sd over {len(cfg['seeds'])} seeds (each seed is a new data-generating process).",
         f"α chosen on development problems (seeds {cfg['dev_seeds']}, κ={cfg['dev_kappa']:g}): {chosen}", ""]

lines += ["### Overlap diagnostics", "", "| κ | share of train units with e(x) outside [0.1, 0.9] | sd of true τ |", "|---|---|---|"]
lines += [f"| {k:g} | {get('TARNet', k, 'frac_extreme').mean():.3f} | {get('TARNet', k, 'tau_sd').mean():.3f} |" for k in KAPPAS]
lines += [""]
lines += table("PEHE (root mean squared CATE error, lower is better)", main_rows)
lines += table("Absolute ATE error", main_rows, "ate")

lines += ["### Paired PEHE difference, CFR minus TARNet (negative = balancing helps; wins)", "",
          "| IPM, α | " + " | ".join(f"κ={k:g}" for k in KAPPAS) + " |", "|---" * (len(KAPPAS) + 1) + "|"]
for i in IPMS:
    for a in ALPHAS:
        lines.append(f"| {NAMES[i]}, {a:g} | " + " | ".join(
            paired(get(f"CFR-{i}@{a}", k), get("TARNet", k)) for k in KAPPAS) + " |")
lines.append("")

lines += ["### Treatment probe AUC on the representation (0.5 = arms indistinguishable)", ""]
lines += table("probe AUC", [("TARNet", "TARNet")] + [
    (f"{NAMES[i]}, α={a:g}", f"CFR-{i}@{a}") for i in IPMS for a in ALPHAS], "probe_auc")[2:]

full = f"CFR-wass@{chosen['wass']}"
lines += [f"### Ablation (Wasserstein, α={chosen['wass']:g} unless stated)", ""]
lines += table("abl", [("full CFR", full), ("no IPM penalty (TARNet)", "TARNet"),
                       ("no representation normalisation", "no-normalisation"),
                       ("no normalisation, α=0", "no-normalisation a=0"),
                       ("no arm reweighting", "no-reweighting"),
                       ("IPW weights, α=0 (no IPM)", "ipw-weights a=0")])[2:]
lines += ["Paired PEHE difference, variant minus full CFR (positive = the removed part helped):", "",
          "| variant | " + " | ".join(f"κ={k:g}" for k in KAPPAS) + " |", "|---" * (len(KAPPAS) + 1) + "|"]
for label, n in [("TARNet", "TARNet"), ("no normalisation", "no-normalisation"),
                 ("no reweighting", "no-reweighting"), ("IPW weights, α=0", "ipw-weights a=0")]:
    lines.append(f"| {label} | " + " | ".join(paired(get(n, k), get(full, k)) for k in KAPPAS) + " |")
lines += ["", "Effect of normalisation on plain TARNet (no-normalisation minus TARNet): " + "; ".join(
    f"κ={k:g}: {paired(get('no-normalisation a=0', k), get('TARNet', k))}" for k in KAPPAS), ""]

# Can alpha be chosen without counterfactuals?
cands = ["TARNet"] + [f"CFR-{i}@{a}" for i in IPMS for a in ALPHAS]
sel = {}
lines += ["### Choosing IPM and α without counterfactuals (16 candidates, per problem)", "",
          "| κ | TARNet | by factual validation loss | by true PEHE (oracle, not available in practice) | val-selected minus TARNet |",
          "|---|---|---|---|---|"]
for k in KAPPAS:
    P = np.stack([get(c, k) for c in cands])
    V = np.stack([get(c, k, "val") for c in cands])
    by_val = P[V.argmin(0), np.arange(P.shape[1])]
    sel[k] = by_val
    lines.append(f"| {k:g} | {ms(get('TARNet', k))} | {ms(by_val)} | {ms(P.min(0))} | {paired(by_val, get('TARNet', k))} |")
lines.append("")
lines += ["### CFR Wasserstein against the other learners at each κ (CFR minus baseline, paired)", "",
          "| baseline | " + " | ".join(f"κ={k:g}" for k in KAPPAS) + " |", "|---" * (len(KAPPAS) + 1) + "|"]
for label, n in main_rows[1:6]:
    lines.append(f"| {label} | " + " | ".join(paired(get(full, k), get(n, k)) for k in KAPPAS) + " |")
open("results/tables.md", "w").write("\n".join(lines) + "\n")

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})
x = np.arange(len(KAPPAS))
fig, ax = plt.subplots(figsize=(7.2, 4.2))
series = [("ridge T-learner", "ridge-T", "#f2a600", "D"), ("S-learner", "S-learner", "#00b894", "^"),
          ("T-learner", "T-learner", "#f47230", "s"), ("DR-learner", "DR-learner", "#ee7fac", "v"),
          ("TARNet", "TARNet", "#008a17", "P"), ("CFR Wasserstein", full, "#257de0", "o")]
for j, (label, n, c, m) in enumerate(series):
    y = [get(n, k).mean() for k in KAPPAS]
    err = [get(n, k).std(ddof=1) / np.sqrt(len(get(n, k))) if len(get(n, k)) > 1 else 0 for k in KAPPAS]
    ax.errorbar(x + (j - 2.5) * 0.04, y, err, label=label, color=c, marker=m, lw=2, ms=6, capsize=2)
ax.set_xticks(x, [f"{k:g}" for k in KAPPAS])
ax.set_xlabel("κ (selection strength; 0 = randomised)")
ax.set_ylabel("PEHE (mean ± standard error)")
ax.set_title("CATE error as overlap worsens")
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
fig.savefig("results/pehe_vs_kappa.png")

fig, axes = plt.subplots(2, 3, figsize=(9, 5.4), sharex=True, sharey="row")
ramp = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
ax_x = np.arange(len(ALPHAS) + 1)
for col, i in enumerate(IPMS):
    names = ["TARNet"] + [f"CFR-{i}@{a}" for a in ALPHAS]
    for k, c, m in zip(KAPPAS, ramp, "o^sD"):
        base = get("TARNet", k)
        axes[0, col].plot(ax_x, [(get(n, k) - base).mean() for n in names], color=c, marker=m, lw=2, label=f"κ={k:g}")
        axes[1, col].plot(ax_x, [get(n, k, "probe_auc").mean() for n in names], color=c, marker=m, lw=2)
    axes[0, col].set_title(NAMES[i])
    axes[1, col].set_xticks(ax_x, ["0"] + [f"{a:g}" for a in ALPHAS])
    axes[1, col].set_xlabel("α")
axes[0, 0].set_ylabel("PEHE minus TARNet")
axes[1, 0].set_ylabel("treatment probe AUC")
axes[0, 0].legend(frameon=False)
fig.tight_layout()
fig.savefig("results/alpha_sweep.png")
print("\n".join(lines))
