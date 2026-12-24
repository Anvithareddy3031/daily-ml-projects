"""Post-hoc failure analysis: is large-graph error about path depth or distance magnitude?

Retrains (deterministically) `aligned` and `no_hints` for every seed, then splits the
ring64 nodes by whether their true distance and shortest-path depth were seen in training.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from graphs import make_batch
from train import graph_kwargs, test_sets, train

ROOT = Path(__file__).parent


def node_depth(batch):
    """First relaxation round at which each node holds its final distance."""
    return (batch["traj"] != batch["dist"]).sum(0)


def training_range(cfg, seed=0):
    """Largest distance and depth over the training stream of one seed."""
    rng = np.random.default_rng([seed, 1])
    tc = cfg["train"]
    max_dist, max_depth = 0.0, 0
    for _ in range(tc["iters"]):
        b = make_batch(tc["family"], tc["n"], tc["batch_graphs"], rng, **graph_kwargs(cfg))
        max_dist = max(max_dist, float(b["dist"].max()))
        max_depth = max(max_depth, int(node_depth(b).max()))
    return max_dist, max_depth


def one(job):
    variant, seed, cfg, dist_cut, depth_cut = job
    torch.set_num_threads(1)
    model, _ = train(variant, seed, cfg)
    b = test_sets(cfg)["ring64"]
    with torch.no_grad():
        out = model(b, b["n"] - 1)[..., 1]
    pred = out[(b["steps"] - 1).clamp(max=len(out) - 1), torch.arange(out.shape[1])]
    depth = node_depth(b)
    cells = {}
    for dn, dm in (("dist_seen", b["dist"] <= dist_cut), ("dist_unseen", b["dist"] > dist_cut)):
        for hn, hm in (("depth_seen", depth <= depth_cut), ("depth_unseen", depth > depth_cut)):
            m = dm & hm & (b["is_source"] == 0)
            err = pred[m] - b["dist"][m]
            cells[f"{dn}/{hn}"] = {"nodes": int(m.sum()),
                                   "mae": float(err.abs().mean()) if m.any() else None,
                                   "bias": float(err.mean()) if m.any() else None}
    return {"variant": variant, "seed": seed, "cells": cells}


def main():
    cfg = json.loads((ROOT / "config.json").read_text())
    dist_cut, depth_cut = training_range(cfg)
    jobs = [(v, s, cfg, dist_cut, depth_cut)
            for v in ("aligned", "no_hints") for s in cfg["seeds"]]
    with ProcessPoolExecutor(4) as pool:
        runs = list(pool.map(one, jobs))
    out = {"train_max_dist": dist_cut, "train_max_depth": depth_cut, "runs": runs}
    (ROOT / "results" / "diagnosis.json").write_text(json.dumps(out, indent=1))
    print("training max distance", round(dist_cut, 3), "max depth", depth_cut)
    for v in ("aligned", "no_hints"):
        for c in runs[0]["cells"]:
            rows = [r["cells"][c] for r in runs if r["variant"] == v]
            if rows[0]["nodes"]:
                mae = [r["mae"] for r in rows]
                print(f"{v:9s} {c:25s} nodes={rows[0]['nodes']:4d} "
                      f"mae={np.mean(mae):.3f}±{np.std(mae, ddof=1):.3f} "
                      f"bias={np.mean([r['bias'] for r in rows]):+.3f}")


if __name__ == "__main__":
    main()
