"""Post-hoc test, added after seeing the main results: is the harm due to confounders?

Same outcome model and kappa = 4, but treatment selection depends only on the outcome
surface (confounder), only on an outcome-irrelevant direction (instrument), or both.
"""
import json
import multiprocessing as mp

import numpy as np
import torch

import models as M
from data import make_split

MIXES = {"confounder only": (1.0, 0.0), "both (main setup)": (1.0, 1.0), "instrument only": (0.0, 1.0)}
ALPHAS = [0.0, 0.3, 1.0, 3.0]
KAPPA = 4.0


def one(job):
    torch.set_num_threads(1)
    cfg, seed, mix, alpha = job
    train, test = make_split(seed, KAPPA, cfg["data"], MIXES[mix])
    est, info = M.fit_cfr(train, test, cfg["train"], seed, alpha=alpha, ipm="wass")
    return dict(seed=seed, mix=mix, alpha=alpha, pehe=M.pehe(est, test["tau"]), **info)


def main():
    cfg = json.load(open("config.json"))
    jobs = [(cfg, s, m, a) for s in cfg["seeds"] for m in MIXES for a in ALPHAS]
    with mp.get_context("spawn").Pool(4) as pool:
        res = pool.map(one, jobs, chunksize=1)
    json.dump(res, open("results/mechanism.json", "w"))
    lines = [f"### Post-hoc: source of selection bias (κ={KAPPA:g}, Wasserstein CFR)", "",
             "PEHE mean ± sd over seeds; in brackets the paired difference from α=0 (95% t half-width, seeds where α>0 is better).", "",
             "| selection depends on | " + " | ".join(f"α={a:g}" for a in ALPHAS) + " |",
             "|---" * (len(ALPHAS) + 1) + "|"]
    for m in MIXES:
        P = {a: np.array([r["pehe"] for r in res if r["mix"] == m and r["alpha"] == a]) for a in ALPHAS}
        cells = []
        for a in ALPHAS:
            cell = f"{P[a].mean():.3f} ± {P[a].std(ddof=1):.3f}"
            if a:
                d = P[a] - P[0.0]
                cell += f" [{d.mean():+.3f} ± {2.262 * d.std(ddof=1) / np.sqrt(len(d)):.3f}, {(d < 0).sum()}/{len(d)}]"
            cells.append(cell)
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    open("results/mechanism.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
