"""Tables and figures from results/results.json: python make_report.py"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tpp.data import PROCESSES, oracle_eval
from tpp.hawkes import hawkes_loglik
from tpp.train import run_cell, to_gaps

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#8a8a8a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True})

res = json.load(open("results/results.json"))
cfg, runs = res["config"], res["runs"]
DATA = cfg["datasets"]
LABEL = {
    "poisson": "Poisson (baseline)", "renewal": "Renewal, no history (baseline)",
    "hawkes_mle": "Exp-kernel Hawkes MLE (baseline)", "gru_lnmix": "GRU + LN mixture (method)",
    "last_lnmix": "encoder: last gap only", "window5_lnmix": "encoder: last 5 gaps",
    "attn_lnmix": "encoder: attention, time enc.", "attnpos_lnmix": "encoder: attention, index enc.",
    "gru_const": "decoder: constant hazard", "gru_gompertz": "decoder: Gompertz (RMTPP)",
    "gru_ln1": "decoder: single log-normal", "gru_clock": "input: + clock-drift feature",
    "hawkes_small": "Hawkes MLE, 32 train seqs", "gru_small": "method, 32 train seqs",
}


def vals(d, v, key):
    rs = sorted((r for r in runs if r["dataset"] == d and r["variant"] == v),
                key=lambda r: r["seed"])
    return np.array([r[key] for r in rs])


def table(key, extra=None):
    out = ["| Model | " + " | ".join(DATA) + " |", "|---|" + "---|" * len(DATA)]
    if extra:
        out.append("| *true process (oracle)* | " + " | ".join(
            f"{vals(d, 'gru_lnmix', extra).mean():.4f}" for d in DATA) + " |")
    for v in LABEL:
        out.append(f"| {LABEL[v]} | " + " | ".join(
            f"{vals(d, v, key).mean():.4f} ± {vals(d, v, key).std(ddof=1):.4f}"
            for d in DATA) + " |")
    return "\n".join(out)


paired = ["| Comparison (gap of B minus gap of method; positive = method better) | "
          + " | ".join(DATA) + " |", "|---|" + "---|" * len(DATA)]
for v in ["hawkes_mle", "renewal", "window5_lnmix", "attn_lnmix", "gru_gompertz", "gru_clock"]:
    cells = []
    for d in DATA:
        diff = vals(d, v, "gap") - vals(d, "gru_lnmix", "gap")
        cells.append(f"{diff.mean():+.4f} ({(diff > 0).sum()}/{len(diff)})")
    paired.append(f"| B = {LABEL[v]} | " + " | ".join(cells) + " |")

with open("results/tables.md", "w") as f:
    f.write("## NLL gap to the true process (nats/event, lower is better)\n\n" + table("gap"))
    f.write("\n\n## Time-rescaling KS distance to Exp(1) (lower is better)\n\n"
            + table("ks", "oracle_ks"))
    f.write("\n\n## Test NLL (nats/event)\n\n" + table("nll", "oracle_nll"))
    f.write("\n\n## Paired by seed: mean difference (seeds where method wins)\n\n"
            + "\n".join(paired) + "\n")

# figure 1: gap dot plot (log axis)
order = [v for v in LABEL]
fig, axes = plt.subplots(1, len(DATA), figsize=(11, 4.6), sharey=True)
for ax, d in zip(axes, DATA):
    for y, v in enumerate(order):
        g = vals(d, v, "gap")
        col = BLUE if v == "gru_lnmix" else ORANGE if v.startswith("hawkes") else GREY
        ax.scatter(np.maximum(g, 5e-5), [y] * len(g), s=9, color=col, alpha=0.45, lw=0)
        ax.scatter(max(g.mean(), 5e-5), y, s=34, color=col, edgecolor="white", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(4e-5, 0.7)
    ax.set_title(d)
    ax.set_xlabel("NLL gap (nats/event)")
axes[0].set_yticks(range(len(order)), [LABEL[v] for v in order])
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig("results/gap.png", dpi=130)
plt.close(fig)


# figure 2: true vs learned intensity on one held-out sequence (seed 0)
def neural_intensity(model, times, grid):
    gaps = to_gaps(times[None])
    with torch.no_grad():
        p = model.params(gaps)[0]
        idx = np.searchsorted(times, grid, side="left")        # next event index
        prev = np.concatenate([[0.0], times])[idx]
        tau = torch.tensor(np.maximum(grid - prev, 1e-4), dtype=torch.float32)
        logit, mu, log_s = p[idx].chunk(3, dim=-1)
        q = torch.cat([logit, mu * model.log_std + model.log_mean,
                       log_s + np.log(model.log_std)], dim=-1)
        from tpp.models import lognormal_mixture
        logp, comp = lognormal_mixture(q, tau)
    return torch.exp(logp + comp).numpy()                      # hazard = p / S


def true_intensity(name, times, grid):
    _, oracle, par = PROCESSES[name]
    out = []
    for g in grid:
        hist = times[times < g]
        ll, _ = oracle(np.append(hist, g), **par)
        out.append(np.exp(ll[-1]))
    return np.array(out)


def hawkes_intensity(raw, times, grid):
    mu, a, b = raw
    return np.array([mu + (a * b * np.exp(-b * (g - times[times < g]))).sum() for g in grid])


torch.set_num_threads(4)
fig, axes = plt.subplots(len(DATA), 1, figsize=(10, 8))
for ax, d in zip(axes, DATA):
    _, model, data = run_cell(d, "gru_lnmix", 0, cfg, return_model=True)
    times = data["test"][0]
    lo, hi = times[39], times[59]
    grid = np.linspace(lo, hi, 900)
    mle = next(r for r in runs if r["dataset"] == d and r["variant"] == "hawkes_mle"
               and r["seed"] == 0)["mu_alpha_beta"]
    ax.plot(grid, true_intensity(d, times, grid), color=INK, lw=1.8, label="true")
    ax.plot(grid, neural_intensity(model, times, grid), color=BLUE, lw=1.5, label="GRU + LN mixture")
    ax.plot(grid, hawkes_intensity(mle, times, grid), color=ORANGE, lw=1.5, ls="--",
            label="Hawkes MLE")
    ev = times[(times >= lo) & (times <= hi)]
    ax.plot(ev, np.zeros_like(ev), "|", color=INK, ms=9)
    ax.set_title(d, loc="left")
    ax.set_ylabel("λ(t)")
axes[0].legend(ncol=3, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0))
axes[-1].set_xlabel("time (events 40–60 of one test sequence, seed 0)")
fig.tight_layout()
fig.savefig("results/intensity.png", dpi=110)
plt.close(fig)
print(open("results/tables.md").read())
