"""Run every (variant, task, seed) job from config.json and write results/results.json."""
import argparse
import json
import multiprocessing as mp
import platform
import time

import torch

import train as T


def jobs(cfg):
    specs = {**cfg["variants"], **cfg["ablations"]}
    return [(cfg, name, spec, task, seed)
            for seed in cfg["seeds"] for task in T.data.TASKS for name, spec in specs.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="results/results.json")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    todo, rows, t0 = jobs(cfg), [], time.time()
    with mp.get_context("spawn").Pool(cfg["workers"]) as pool:
        for r in pool.imap_unordered(T.run_one, todo):
            rows.append(r)
            print(f"[{len(rows)}/{len(todo)}] {r['task']:6s} {r['variant']:17s} seed={r['seed']} "
                  + " ".join(f"{k}x={v:.3f}" for k, v in sorted(r["acc"].items()))
                  + f" ({r['seconds']:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["task"], r["variant"], r["seed"]))
    meta = {"torch": torch.__version__, "python": platform.python_version(),
            "wall_seconds": time.time() - t0}
    json.dump({"meta": meta, "config": cfg, "rows": rows}, open(args.out, "w"), indent=1)
    print("total wall seconds", round(meta["wall_seconds"]))


if __name__ == "__main__":
    main()
