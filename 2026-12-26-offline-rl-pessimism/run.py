"""Run the main grid and the CQL ablation. Writes results/runs.csv."""
import csv
import json
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from agents import train
from data import collect
from env import GridWorld

ROOT = Path(__file__).parent
CFG = json.loads((ROOT / "config.json").read_text())


@lru_cache(maxsize=None)
def make_env(seed):
    env = GridWorld(seed, **CFG["env"])
    lo = env.evaluate(np.full((env.n_states, 4), 0.25))
    hi = env.evaluate(env.one_hot_policy(env.optimal_q().argmax(1)))
    return env, lo, hi


@lru_cache(maxsize=None)
def make_data(seed, name):
    d = CFG["data"]["datasets"][name]
    return collect(make_env(seed)[0], d["eps"], d["n"], CFG["data"]["horizon"], 1000 + seed)


def run_one(job):
    name, method, variant, seed = job
    torch.set_num_threads(1)
    env, lo, hi = make_env(seed)
    data = make_data(seed, name)
    cfg = dict(CFG["train"], **CFG["ablations"].get(variant, {}))
    actions, values = train(method, env.features(cfg["features"]), data, cfg, env.gamma, seed)
    J = env.evaluate(env.one_hot_policy(actions))
    seen = np.zeros((env.n_states, 4), bool)
    seen[data["s"], data["a"]] = True
    visited = seen.any(1)
    v = np.flatnonzero(visited & ~env.terminal)
    return {
        "dataset": name, "method": method, "variant": variant, "seed": seed,
        "return": J, "score": (J - lo) / (hi - lo),
        # predicted minus true value on the start states (only for Q-learning methods)
        "overestimate": "" if values is None else float(values[env.starts].mean() - J),
        # share of visited states where the chosen action never appears in the data there
        "ood_action_rate": float((~seen[v, actions[v]]).mean()),
        "sa_coverage": float(seen[env.valid].mean()),
    }


def main():
    seeds = CFG["seeds"]
    jobs = [(d, m, "default", s) for d in CFG["data"]["datasets"] for m in CFG["methods"]
            for s in seeds if not (d == "uniform-sa-20k" and m == "topbc")]  # no episodes there
    jobs += [(d, "cql", v, s) for d in CFG["ablation_datasets"] for v in CFG["ablations"]
             for s in seeds]
    jobs += [(d, "dqn", v, s) for d in CFG["ablation_datasets"] for v in CFG["dqn_ablations"]
             for s in seeds]
    start = time.time()
    with Pool(4) as pool:
        rows = pool.map(run_one, jobs, chunksize=1)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} runs in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
