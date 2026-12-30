"""Run every configuration on every seed and write results/results.json.

    python run.py                # full experiment
    python run.py --pilot        # seed 100 only (development world, never reported)
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import torch

import seqrec

SPECS = {
    # main comparison: loss x architecture
    "sasrec_ce": {"loss": "ce"},
    "sasrec_bce1": {"loss": "bce", "k": 1},
    "sasrec_bce64": {"loss": "bce", "k": 64},
    "sasrec_gbce64": {"loss": "gbce", "k": 64, "t": 0.75},
    "sasrec_ss64": {"loss": "ss", "k": 64},
    "gru_ce": {"loss": "ce", "arch": "gru"},
    "gru_bce1": {"loss": "bce", "k": 1, "arch": "gru"},
    # loss ablation
    "sasrec_bce16": {"loss": "bce", "k": 16},
    "sasrec_bce256": {"loss": "bce", "k": 256},
    "sasrec_gbce64_t1": {"loss": "gbce", "k": 64, "t": 1.0},
    "sasrec_ss1": {"loss": "ss", "k": 1},
    "sasrec_ss256": {"loss": "ss", "k": 256},
    "sasrec_ss64_nocorr": {"loss": "ss", "k": 64, "correct": False},
    # architecture ablation (all full cross-entropy)
    "ce_1layer": {"loss": "ce", "model": {"n_layers": 1}},
    "ce_noffn": {"loss": "ce", "model": {"ffn": False}},
    "ce_nopos": {"loss": "ce", "model": {"positional": False}},
    "ce_untied": {"loss": "ce", "model": {"tied": False}},
    "ce_context5": {"loss": "ce", "model": {"context": 5}},
}
BASELINES = ["popularity", "markov1", "markov_lag12"]


def run_seed_job(job):
    cfg, seed, name = job
    torch.set_num_threads(1)
    prefix = ""
    if name.startswith("size"):  # e.g. size1000:sasrec_ce, a training-set-size sweep
        prefix, name = name.split(":")
        n = int(prefix[4:])
        train = dict(cfg["train"])
        scale = max(1, round(cfg["data"]["n_users"] / n))  # fewer users: same number of updates
        train["max_epochs"] *= scale
        train["eval_every"] *= scale
        cfg = {**cfg, "data": {**cfg["data"], "n_users": n}, "train": train}
        prefix += ":"
    data = seqrec.make_dataset(cfg["data"], seed)
    if name == "non_neural":
        out = {}
        for b in BASELINES:
            s = seqrec.baseline_scores(b, data, "test")
            out[b] = seqrec.ranking_metrics(s, data["splits"]["test"][1], data["truth"]["test"])
        truth = data["truth"]["test"]
        out["oracle"] = seqrec.ranking_metrics(truth, data["splits"]["test"][1], truth)
        return seed, {prefix + k: v for k, v in out.items()}
    res = seqrec.train_model(data, cfg["model"], cfg["train"], SPECS[name], seed)
    return seed, {prefix + name: res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    seeds = [100] if args.pilot else cfg["seeds"]
    names = args.only or ["non_neural", *SPECS]
    jobs = [(cfg, s, n) for n in names for s in seeds]
    if not args.only and not args.pilot:
        sw = cfg["size_sweep"]
        jobs = [(cfg, s, f"size{n}:{m}") for n in sw["n_users"] for m in ("non_neural", "sasrec_ce")
                for s in sw["seeds"]] + jobs  # long jobs first
    results = {str(s): {} for s in seeds}
    start = time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with mp.get_context("spawn").Pool(cfg["workers"]) as pool:
        for i, (seed, out) in enumerate(pool.imap_unordered(run_seed_job, jobs), 1):
            results[str(seed)].update(out)
            for n, r in out.items():
                print(f"[{i}/{len(jobs)} {time.time() - start:6.0f}s] seed {seed} {n:20s} "
                      f"hr {r['hr']:.4f} ehr {r['ehr']:.4f} "
                      + (f"kl {r['kl']:.3f} ep {r['best_epoch']}/{r['last_epoch']} {r['seconds']:.0f}s"
                         if "kl" in r else ""), flush=True)
            json.dump({"config": cfg, "seeds": results, "wall_seconds": time.time() - start},
                      open(args.out, "w"))


if __name__ == "__main__":
    np.seterr(divide="raise", invalid="raise")
    main()
