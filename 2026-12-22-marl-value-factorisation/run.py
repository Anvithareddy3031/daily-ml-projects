"""Run every experiment in config.json; one JSON line per run in results/runs.jsonl."""
import json
import time
from multiprocessing import Pool
from pathlib import Path

import torch

from env import PredatorPrey, random_policy, scripted_policy
from marl import evaluate, train

HERE = Path(__file__).parent


def jobs(cfg):
    out = [("main", m, p, {}) for p in cfg["penalties"] for m in cfg["main_methods"]]
    out += [("mixer", m, 0.5, {}) for m in ("qmix_nostate", "qmix_nonmono")]
    out += [("alpha", "ow_vdn", 1.0, {"alpha": a}) for a in (0.5, 0.3, 0.03)]
    out += [("explore", m, p, {"eps_steps": cfg["env_steps"]})
            for m in ("vdn", "qmix") for p in (0.5, 1.0)]
    return [(g, m, p, o, s, cfg) for g, m, p, o in out for s in cfg["seeds"]]


def one(job):
    group, method, penalty, override, seed, cfg = job
    torch.set_num_threads(1)
    res = train(method, penalty, seed, {**cfg, **override})
    return {"group": group, "override": override, **res}


def main():
    cfg = json.loads((HERE / "config.json").read_text())
    (HERE / "results").mkdir(exist_ok=True)
    t0 = time.time()
    todo = jobs(cfg)
    with Pool(4) as pool, open(HERE / "results" / "runs.jsonl", "w") as f:
        for i, res in enumerate(pool.imap_unordered(one, todo), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if i % 10 == 0:
                print(f"{i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    refs = {}
    for p in cfg["penalties"]:
        refs[str(p)] = {
            "random": evaluate(lambda e, o: random_policy(e), p, cfg),
            "scripted": evaluate(lambda e, o: scripted_policy(e), p, cfg),
        }
    (HERE / "results" / "references.json").write_text(json.dumps(refs, indent=1))
    print(f"done: {len(todo)} runs in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
