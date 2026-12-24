"""Run every variant x seed from config.json and write results/*.json."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from graphs import make_batch
from train import (evaluate, graph_kwargs, hop_heuristic, rel_mae, test_sets, train,
                   truncated_bf)

ROOT = Path(__file__).parent


def one(job):
    variant, seed, cfg = job
    torch.set_num_threads(1)
    start = time.time()
    model, loss = train(variant, seed, cfg)
    res = {name: evaluate(model, batch) for name, batch in test_sets(cfg).items()}
    out = {"variant": variant, "seed": seed, "final_loss": loss, "tests": res,
           "params": sum(p.numel() for p in model.parameters()),
           "seconds": round(time.time() - start, 1)}
    print(f"{variant:12s} seed={seed} {out['seconds']:6.1f}s loss={loss:.4f} "
          + " ".join(f"{k}={v['oracle']:.3f}" for k, v in res.items()), flush=True)
    return out


def references(cfg):
    w = (cfg["weights"]["low"] + cfg["weights"]["high"]) / 2
    tc = cfg["train"]
    sample = make_batch(tc["family"], tc["n"], 2000, np.random.default_rng(123), **graph_kwargs(cfg))
    mean_d = float(sample["dist"][sample["is_source"] == 0].mean())
    out = {}
    for name, b in test_sets(cfg).items():
        out[name] = {
            "trunc_bf8": rel_mae(truncated_bf(b, cfg["model"]["fixed_depth"]), b),
            "hops_x_meanw": rel_mae(hop_heuristic(b, w), b),
            "train_mean": rel_mae(torch.full_like(b["dist"], mean_d), b),
            "mean_steps": float(b["steps"].float().mean()),
            "mean_dist": float(b["dist"][b["is_source"] == 0].mean()),
            "max_dist": float(b["dist"].max()),
        }
    return out


def main():
    cfg = json.loads((ROOT / "config.json").read_text())
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    start = time.time()
    jobs = [(v, s, cfg) for s in cfg["seeds"] for v in cfg["variants"]]
    with ProcessPoolExecutor(workers) as pool:
        runs = list(pool.map(one, jobs))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "runs.json").write_text(json.dumps(runs))
    (ROOT / "results" / "references.json").write_text(json.dumps(references(cfg), indent=1))
    print(f"total {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
