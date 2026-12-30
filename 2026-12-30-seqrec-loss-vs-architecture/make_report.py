"""Turn results/results.json into markdown tables (results/tables.md) and two plots."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results/results.json"))
seeds = R["seeds"]
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"

LABELS = {
    "oracle": "Bayes oracle (knows the generator)", "popularity": "Popularity",
    "markov1": "Markov count table, lag 1", "markov_lag12": "Markov count tables, lags 1+2",
    "sasrec_ce": "SASRec, full cross-entropy (CE)", "sasrec_bce1": "SASRec, BCE 1 negative (original)",
    "sasrec_bce16": "SASRec, BCE 16", "sasrec_bce64": "SASRec, BCE 64", "sasrec_bce256": "SASRec, BCE 256",
    "sasrec_gbce64": "SASRec, gBCE 64, t=0.75", "sasrec_gbce64_t1": "SASRec, gBCE 64, t=1",
    "sasrec_ss1": "SASRec, sampled softmax 1", "sasrec_ss64": "SASRec, sampled softmax 64",
    "sasrec_ss256": "SASRec, sampled softmax 256", "sasrec_ss64_nocorr": "SASRec, SS 64 without logQ",
    "gru_ce": "GRU, CE", "gru_bce1": "GRU, BCE 1",
    "ce_1layer": "1 attention block", "ce_noffn": "no feed-forward layer", "ce_nopos": "no positional embedding",
    "ce_untied": "untied output embeddings", "ce_context5": "context 5 instead of 32",
}
MAIN = ["popularity", "markov1", "markov_lag12", "gru_bce1", "sasrec_bce1", "sasrec_bce64", "sasrec_gbce64",
        "sasrec_ss64", "gru_ce", "sasrec_ce", "oracle"]
LOSS = ["sasrec_bce1", "sasrec_bce16", "sasrec_bce64", "sasrec_bce256", "sasrec_gbce64", "sasrec_gbce64_t1",
        "sasrec_ss1", "sasrec_ss64", "sasrec_ss256", "sasrec_ss64_nocorr", "sasrec_ce"]
ARCH = ["sasrec_ce", "ce_1layer", "ce_noffn", "ce_nopos", "ce_untied", "ce_context5", "gru_ce"]


def vals(name, key):
    return np.array([seeds[s][name][key] for s in sorted(seeds)])


def ms(name, key, fmt=".3f"):
    if key not in seeds[sorted(seeds)[0]][name]:
        return "–"
    v = vals(name, key)
    return f"{v.mean():{fmt}} ± {v.std(ddof=1):{fmt}}"


def table(names, ref=None):
    head = "| Method | expected HR@10 | sampled HR@10 | NDCG@10 | KL to truth | Σσ |"
    if ref:
        head += f" paired Δ exp. HR vs {ref} (wins) |"
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for n in names:
        row = f"| {LABELS[n]} | {ms(n, 'ehr')} | {ms(n, 'hr')} | {ms(n, 'ndcg')} | {ms(n, 'kl', '.2f')} | "
        row += f"{ms(n, 'prob_mass', '.2f')} |"
        if ref:
            d = vals(n, "ehr") - vals(ref, "ehr")
            row += " – |" if n == ref else f" {d.mean():+.3f} ± {d.std(ddof=1):.3f} ({(d > 0).sum()}/{len(d)}) |"
        out.append(row)
    return "\n".join(out)


def size_rows():
    sw = R["config"]["size_sweep"]
    n0 = R["config"]["data"]["n_users"]
    rows = []
    for n in sorted(sw["n_users"] + [n0]):
        ss = [str(s) for s in (sw["seeds"])]
        pre = "" if n == n0 else f"size{n}:"
        rows.append((n, {m: np.array([seeds[s][pre + m]["ehr"] for s in ss])
                         for m in ("markov_lag12", "sasrec_ce", "oracle")}))
    return rows


md = ["## Main comparison\n", table(MAIN, "sasrec_ce"), "\n## Loss ablation\n", table(LOSS, "sasrec_ce"),
      "\n## Architecture ablation (all CE)\n", table(ARCH, "sasrec_ce"),
      "\n## Training users (seeds 0-2, expected HR@10)\n",
      "| users | Markov lags 1+2 | SASRec CE | oracle |", "|---|---|---|---|"]
for n, r in size_rows():
    md.append(f"| {n} | " + " | ".join(f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" for v in r.values()) + " |")
L = json.load(open("results/long.json"))["seeds"]
md.append("\n## Longer training: cap 120 epochs instead of 40 (seeds 0-2, expected HR@10)\n")
md.append("| loss | cap 40 | cap 120 | paired Δ vs CE at cap 40 | paired Δ vs CE at cap 120 |\n|---|---|---|---|---|")
for n in ["sasrec_ce", "sasrec_bce1", "sasrec_bce64", "sasrec_gbce64", "sasrec_ss64"]:
    cells = []
    for src in (seeds, L):
        cells.append(np.array([src[s][n]["ehr"] for s in sorted(L)]))
    ce = [np.array([src[s]["sasrec_ce"]["ehr"] for s in sorted(L)]) for src in (seeds, L)]
    md.append(f"| {LABELS[n]} | " + " | ".join(f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" for v in cells) + " | "
              + " | ".join(f"{(v - c).mean():+.4f} ± {(v - c).std(ddof=1):.4f}" for v, c in zip(cells, ce)) + " |")
md.append("\n## Training length\n\n| run | best epoch per seed | runs stopped by the epoch cap |\n|---|---|---|")
for n in LOSS + ARCH[1:] + ["gru_bce1"]:
    md.append(f"| {LABELS[n]} | {[int(x) for x in vals(n, 'best_epoch')]} | {int(vals(n, 'capped').sum())}/{len(seeds)} |")
open("results/tables.md", "w").write("\n".join(md) + "\n")


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


# 1: main comparison and ablations as horizontal bars
fig, axes = plt.subplots(3, 1, figsize=(8, 11), gridspec_kw={"height_ratios": [11, 11, 7]})
for ax, names, title in zip(axes, [MAIN, LOSS, ARCH], ["Main comparison", "Loss ablation (SASRec)",
                                                        "Architecture ablation (cross-entropy)"]):
    y = np.arange(len(names))[::-1]
    mean = [vals(n, "ehr").mean() for n in names]
    sd = [vals(n, "ehr").std(ddof=1) for n in names]
    color = [GRAY if n in ("popularity", "markov1", "markov_lag12", "oracle") else BLUE for n in names]
    ax.barh(y, mean, xerr=sd, color=color, height=0.65, error_kw={"lw": 1})
    for yy, m, s in zip(y, mean, sd):
        ax.text(m + s + 0.008, yy, f"{m:.3f}", va="center", fontsize=8, color="#333")
    ax.set_yticks(y, [LABELS[n] for n in names], fontsize=8)
    ax.set_xlim(0, 0.85)
    ax.set_title(title, fontsize=10, loc="left")
    style(ax)
axes[-1].set_xlabel("expected HR@10, mean ± s.d. over 5 seeds (gray: non-neural references)")
fig.tight_layout()
fig.savefig("results/comparison.png", dpi=130)

# 2: validation curves and training-size sweep
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
for name, color, ls in [("sasrec_ce", BLUE, "-"), ("sasrec_ss64", AQUA, "-"), ("sasrec_bce1", ORANGE, "-")]:
    curves = [dict((c[0], c[2]) for c in seeds[s][name]["curve"]) for s in sorted(seeds)]
    ep = sorted(set.intersection(*[set(c) for c in curves]))  # epochs reached by every seed
    a.plot(ep, [np.mean([c[e] for c in curves]) for e in ep], color=color, ls=ls, lw=2, marker="o", ms=4,
           label=LABELS[name].replace("SASRec, ", ""))
a.set_xlabel("epoch (up to the first early stop)")
a.set_ylabel("validation expected HR@10")
a.set_ylim(0, None)
a.legend(frameon=False, fontsize=8)
rows = size_rows()
n = [r[0] for r in rows]
for key, color, label in [("oracle", GRAY, "Bayes oracle"), ("markov_lag12", ORANGE, "Markov lags 1+2"),
                          ("sasrec_ce", BLUE, "SASRec CE")]:
    b.errorbar(n, [r[1][key].mean() for r in rows], [r[1][key].std(ddof=1) for r in rows], color=color,
               lw=2, marker="o", ms=5, label=label)
b.set_xscale("log")
b.set_xticks(n, [str(x) for x in n])
b.minorticks_off()
b.set_xlabel("training users")
b.set_ylabel("test expected HR@10")
b.set_ylim(0, 0.85)
b.legend(frameon=False, fontsize=8, loc="lower right")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
fig.tight_layout()
fig.savefig("results/curves_and_size.png", dpi=130)
print("\n".join(md))
