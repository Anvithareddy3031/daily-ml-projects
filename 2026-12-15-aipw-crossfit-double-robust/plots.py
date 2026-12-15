"""Make the four figures in results/ from results/results.json and raw_estimates.npz.

Palette: validated reference slots 1-3 (blue, orange, aqua) from the skill's palette,
checked with scripts/validate_palette.js (CVD and normal-vision pass; orange is below 3:1
contrast on white, so every chart has a legend and printed values).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
COL = {"aipw": "#257de0", "gcomp": "#f47230", "ipw": "#00b894"}
LABEL = {"aipw": "AIPW (ours, cross-fitted)", "gcomp": "g-computation (baseline)", "ipw": "Hajek IPW (baseline)"}
TEXT = "#191919"
GRID = "#dddddd"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#888888", "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.titlecolor": TEXT})


def key(name, seed, est):
    # same name transform as run.py
    k = f"{name}|seed{seed}|{est}".replace(" ", "_").replace("=", "-").replace("|", "__")
    return k


def fig_dr_grid(R, cfg):
    names = ["DR out=linear|prop=linear", "DR out=linear|prop=poly2",
             "DR out=poly2|prop=linear", "DR out=poly2|prop=poly2"]
    tags = ["both wrong", "outcome wrong", "propensity wrong", "both right"]
    ests = ["aipw", "gcomp", "ipw"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(names)); w = 0.26
    for ax, metric, title in [(axes[0], "bias_mean", "Bias (estimate - 1.0)"), (axes[1], "rmse_mean", "RMSE vs true ATE")]:
        for i, e in enumerate(ests):
            vals = [R["configs"][n]["estimators"][e][metric] for n in names]
            err = [R["configs"][n]["estimators"][e]["bias_sd" if metric == "bias_mean" else "rmse_sd"] for n in names]
            bars = ax.bar(x + (i - 1) * w, vals, w, yerr=err, color=COL[e], label=LABEL[e],
                          error_kw=dict(ecolor="#444444", lw=0.8, capsize=2))
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + (0.004 if v >= 0 else -0.004),
                        f"{v:.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7, color=TEXT)
        ax.set_xticks(x); ax.set_xticklabels(tags, fontsize=8)
        ax.set_title(title); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(0, color="#444444", lw=0.8)
    axes[1].set_ylim(0, 0.25)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"Double robustness grid (kappa={cfg['kappa_main']}, n=2000, 5 seeds x 200 reps; bars = sd over seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "dr_grid.png", dpi=150)
    plt.close(fig)


def fig_overlap(R, cfg):
    ks = cfg["kappa_overlap_grid"]
    names = [f"overlap k={k}" for k in ks]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for e in ["ipw", "gcomp", "aipw"]:
        y = [R["configs"][n]["estimators"][e]["rmse_mean"] for n in names]
        s = [R["configs"][n]["estimators"][e]["rmse_sd"] for n in names]
        axes[0].errorbar(ks, y, yerr=s, color=COL[e], marker="o", ms=5, lw=1.8, capsize=3, label=LABEL[e])
    axes[0].set_xlabel("overlap parameter kappa (larger = worse overlap)")
    axes[0].set_ylabel("RMSE (mean ± sd over seeds)")
    axes[0].set_title("RMSE vs overlap (both nuisances correct)")
    cov = [R["configs"][n]["aipw_ci_coverage_mean"] for n in names]
    covs = [R["configs"][n]["aipw_ci_coverage_sd"] for n in names]
    axes[1].errorbar(ks, cov, yerr=covs, color=COL["aipw"], marker="o", ms=5, lw=1.8, capsize=3, label="AIPW 95% CI")
    axes[1].axhline(0.95, color="#444444", ls="--", lw=0.9, label="nominal 0.95")
    for k, c in zip(ks, cov):
        axes[1].text(k, c + 0.006, f"{c:.3f}", ha="center", fontsize=8, color=TEXT)
    axes[1].set_ylim(0.9, 1.0)
    axes[1].set_xlabel("overlap parameter kappa"); axes[1].set_ylabel("coverage")
    axes[1].set_title("AIPW 95% CI coverage vs overlap")
    for a in axes:
        a.grid(color=GRID, lw=0.6); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "overlap_sweep.png", dpi=150); plt.close(fig)


def fig_sampling(raw, cfg):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    name = "overlap k=1.5"
    bins = np.linspace(-1.2, 1.2, 61)
    for e in ["ipw", "aipw"]:
        v = np.concatenate([raw[key(name, s, e)] - 1.0 for s in cfg["seeds"]])
        ax.hist(v, bins=bins, histtype="step", lw=1.8, color=COL[e], label=f"{LABEL[e]}: sd {v.std():.3f}")
        ax.hist(v, bins=bins, color=COL[e], alpha=0.15)
    ax.axvline(0, color="#444444", lw=0.8)
    ax.set_xlabel("estimate - true ATE (pooled over 5 seeds x 200 reps)")
    ax.set_ylabel("count")
    ax.set_title("Sampling distributions at kappa=1.5 (poor overlap, both nuisances correct)")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "sampling_distributions.png", dpi=150); plt.close(fig)


def fig_ablations(R, cfg):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    # (a) cross-fitting with GBM nuisances
    cf = ["GBM crossfit=True", "GBM crossfit=False"]
    lab = ["cross-fit", "in-sample"]
    cov = [R["configs"][c]["aipw_ci_coverage_mean"] for c in cf]
    covs = [R["configs"][c]["aipw_ci_coverage_sd"] for c in cf]
    rm = [R["configs"][c]["estimators"]["aipw"]["rmse_mean"] for c in cf]
    b = axes[0].bar(lab, cov, yerr=covs, color=[COL["aipw"], "#bbbbbb"], capsize=3, error_kw=dict(ecolor="#444444", lw=0.8))
    axes[0].axhline(0.95, color="#444444", ls="--", lw=0.9)
    axes[0].set_ylim(0, 1.05)
    for bar, c, r, tc in zip(b, cov, rm, ["white", TEXT]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, c / 2, f"coverage {c:.3f}\nRMSE {r:.3f}",
                     ha="center", va="center", fontsize=8, color=tc)
    axes[0].set_title("(a) GBM nuisances: cross-fitting vs in-sample")
    axes[0].set_ylabel("AIPW 95% CI coverage")
    # (b,c) clipping at kappa=1.5
    cl = [0.0, 0.01, 0.05]
    cn = [f"clip={c} (k=1.5)" for c in cl]
    for e in ["ipw", "aipw"]:
        r = [R["configs"][n]["estimators"][e]["rmse_mean"] for n in cn]
        axes[1].plot(["none", "0.01", "0.05"], r, marker="o", color=COL[e], lw=1.8, label=LABEL[e])
    axes[1].set_yscale("log")
    axes[1].set_title("(b) clipping at kappa=1.5: RMSE (log scale)")
    axes[1].set_xlabel("propensity clip")
    axes[1].set_ylabel("RMSE")
    cv = [R["configs"][n]["aipw_ci_coverage_mean"] for n in cn]
    axes[2].plot(["none", "0.01", "0.05"], cv, marker="o", color=COL["aipw"], lw=1.8, label="AIPW 95% CI")
    axes[2].axhline(0.95, color="#444444", ls="--", lw=0.9, label="nominal 0.95")
    for x, c in zip(["none", "0.01", "0.05"], cv):
        axes[2].text(x, c + 0.006, f"{c:.3f}", ha="center", fontsize=8, color=TEXT)
    axes[2].set_ylim(0.85, 1.0)
    axes[2].set_title("(c) clipping at kappa=1.5: AIPW CI coverage")
    axes[2].set_xlabel("propensity clip")
    axes[2].set_ylabel("coverage")
    for a in axes:
        a.grid(color=GRID, lw=0.6); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False, fontsize=8) if a is not axes[0] else None
    fig.tight_layout(); fig.savefig(RES / "ablations.png", dpi=150); plt.close(fig)


def main():
    cfg = json.loads((HERE / "config.json").read_text())
    R = json.loads((RES / "results.json").read_text())
    raw = np.load(RES / "raw_estimates.npz")
    raw = {k: raw[k] for k in raw.files}
    # reconstruct the same raw key format as run.py for the sampling plot
    rawd = {}
    for s in cfg["seeds"]:
        for e in ["ipw", "aipw"]:
            rawd[key("overlap k=1.5", s, e)] = raw[key("overlap k=1.5", s, e)]
    fig_dr_grid(R, cfg)
    fig_overlap(R, cfg)
    fig_sampling(rawd, cfg)
    fig_ablations(R, cfg)
    print("wrote figures to", RES)


if __name__ == "__main__":
    main()
