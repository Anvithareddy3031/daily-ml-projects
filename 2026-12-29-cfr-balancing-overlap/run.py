"""Run every experiment. `python run.py` (add --quick for a smoke test).

Stage 1: choose alpha per IPM on development problems (true PEHE, separate seeds).
Stage 2: all methods, the alpha sweep and the ablations on the evaluation seeds.
"""
import argparse
import json
import multiprocessing as mp
import time

import numpy as np
import torch

import models as M
from data import make_split

ABLATIONS = {"no-normalisation a=0": dict(alpha=0.0, normalise=False),
             "no-normalisation": dict(normalise=False),
             "no-reweighting": dict(weighting="none"),
             "ipw-weights a=0": dict(alpha=0.0, weighting="ipw")}


def one(job):
    torch.set_num_threads(1)
    cfg, seed, kappa, name, method, kw = job
    train, test = make_split(seed, kappa, cfg["data"])
    extra = {}
    if method == "cfr":
        est, extra = M.fit_cfr(train, test, cfg["train"], seed, **kw)
    elif method == "mean":
        est = M.diff_in_means(train, test)
    elif method == "ridge":
        est = M.ridge_t_learner(train, test)
    else:
        est = getattr(M, method)(train, test, cfg["train"], seed)
    q = np.quantile(train["e"], [0.05, 0.95])
    return dict(seed=seed, kappa=kappa, name=name, pehe=M.pehe(est, test["tau"]),
                ate=M.ate_error(est, test["tau"]), tau_sd=float(test["tau"].std()),
                frac_extreme=float(np.mean((train["e"] < 0.1) | (train["e"] > 0.9))),
                e_q05=float(q[0]), e_q95=float(q[1]), **extra)


def run(pool, jobs, label):
    t0, out = time.time(), []
    for i, r in enumerate(pool.imap_unordered(one, jobs), 1):
        out.append(r)
        if i % 50 == 0 or i == len(jobs):
            print(f"{label}: {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    return sorted(out, key=lambda r: (r["kappa"], r["name"], r["seed"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args()
    cfg = json.load(open("config.json"))
    if args.quick:
        cfg["train"]["epochs"] = 3
        cfg["seeds"], cfg["dev_seeds"] = [0], [100]
        cfg["alphas"], cfg["data"]["kappas"] = [1.0], [2.0]
        args.out = "results/quick.json"
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        dev = run(pool, [(cfg, s, cfg["dev_kappa"], f"{i}@{a}", "cfr", dict(alpha=a, ipm=i))
                         for s in cfg["dev_seeds"] for i in cfg["ipms"] for a in cfg["alphas"]], "dev")
        chosen = {i: min(cfg["alphas"], key=lambda a: np.mean(
            [r["pehe"] for r in dev if r["name"] == f"{i}@{a}"])) for i in cfg["ipms"]}
        print("chosen alpha:", chosen, flush=True)
        jobs = []
        for k in cfg["data"]["kappas"]:
            for s in cfg["seeds"]:
                for name, m in [("diff-in-means", "mean"), ("ridge-T", "ridge"), ("S-learner", "s_learner"),
                                ("T-learner", "t_learner"), ("DR-learner", "dr_learner")]:
                    jobs.append((cfg, s, k, name, m, {}))
                jobs.append((cfg, s, k, "TARNet", "cfr", dict(alpha=0.0)))
                for i in cfg["ipms"]:
                    for a in cfg["alphas"]:
                        jobs.append((cfg, s, k, f"CFR-{i}@{a}", "cfr", dict(alpha=a, ipm=i)))
                for name, kw in ABLATIONS.items():
                    kw = {"alpha": chosen["wass"], "ipm": "wass", **kw}
                    jobs.append((cfg, s, k, name, "cfr", kw))
        main_res = run(pool, jobs, "eval")
    json.dump(dict(config=cfg, chosen_alpha=chosen, dev=dev, results=main_res,
                   seconds=time.time() - t0), open(args.out, "w"))
    print(f"total {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
