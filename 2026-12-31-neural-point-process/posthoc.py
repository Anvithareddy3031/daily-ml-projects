"""Post-hoc check (added after seeing the main results).

With 32 training sequences the best checkpoint was often the first one (step 40),
so rerun that cell with validation every 5 steps. Usage: python posthoc.py
"""
import json
import multiprocessing as mp

import numpy as np
import torch

from tpp.train import run_cell


def work(job):
    torch.set_num_threads(1)
    return run_cell(*job)


if __name__ == "__main__":
    cfg = dict(json.load(open("config.json")), eval_every=5)
    jobs = [(d, "gru_small", s, cfg) for d in cfg["datasets"] for s in cfg["seeds"]]
    with mp.get_context("spawn").Pool(4) as pool:
        runs = pool.map(work, jobs)
    json.dump({"config": cfg, "runs": runs}, open("results/posthoc_small.json", "w"))
    for d in cfg["datasets"]:
        g = np.array([r["gap"] for r in runs if r["dataset"] == d])
        steps = [r["best_step"] for r in runs if r["dataset"] == d]
        print(f"{d}: gap {g.mean():.4f} ± {g.std(ddof=1):.4f}  best steps {steps}")
