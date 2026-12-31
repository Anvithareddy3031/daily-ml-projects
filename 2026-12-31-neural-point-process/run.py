"""Run the whole grid: python run.py [--config config.json] [--workers 4]."""
import argparse
import json
import multiprocessing as mp
import os
import time

import torch

from tpp.train import VARIANTS, run_cell


def work(job):
    torch.set_num_threads(1)
    return run_cell(*job)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    jobs = [(d, v, s, cfg) for s in cfg["seeds"] for d in cfg["datasets"]
            for v in VARIANTS]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0, results = time.time(), []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap_unordered(work, jobs):
            results.append(r)
            print(f"[{len(results)}/{len(jobs)} {time.time()-t0:.0f}s] "
                  f"{r['dataset']} {r['variant']} seed={r['seed']} "
                  f"gap={r['gap']:.4f} ks={r['ks']:.4f}", flush=True)
    results.sort(key=lambda r: (r["dataset"], r["variant"], r["seed"]))
    json.dump({"config": cfg, "wall_seconds": time.time() - t0, "runs": results},
              open(args.out, "w"))
    print(f"done in {time.time()-t0:.0f}s")
