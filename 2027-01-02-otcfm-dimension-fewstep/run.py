"""Train every method on every (target, dimension, seed) cell and write results/raw.json."""
import argparse
import json
import os
import time
from multiprocessing import get_context

import torch

from flow.coupling import batch_stream, pair_stream
from flow.data import Mixture
from flow.metrics import sliced_w2
from flow.model import VelocityNet, euler, heun, straightness, train


def evaluate(v, mix, x0, ref, cfg, with_heun=True):
    out = {}
    samplers = [("euler", euler, cfg["nfe"])]
    if with_heun:
        samplers.append(("heun", heun, [n for n in cfg["nfe"] if n % 2 == 0]))
    for name, fn, nfes in samplers:
        for n in nfes:
            x = fn(v, x0, n)
            r = {"sw2": sliced_w2(x, ref, cfg["n_proj"])}
            if mix.kind == "nuisance":
                r["sw2_plane"] = sliced_w2(mix.plane(x), mix.plane(ref), cfg["n_proj"])
                if mix.d > 2:
                    r["nuisance_std"] = float((x @ mix.rot)[:, 2:].std(0).mean())
            out[f"{name}{n}"] = r
    return out


def run_cell(job):
    kind, d, seed, cfg = job
    torch.set_num_threads(1)
    mix = Mixture(d, seed, kind, cfg["n_modes"], cfg["radius"], cfg["mode_std"])
    g = torch.Generator().manual_seed(5000 + seed)
    x0_eval = torch.randn(cfg["n_eval"], d, generator=g)
    ref = mix.sample(cfg["n_eval"], g)
    other = mix.sample(cfg["n_eval"], g)
    rows = []

    def record(method, model_or_v, extra):
        t0 = time.time()
        res = evaluate(model_or_v, mix, x0_eval, ref, cfg)
        row = {"kind": kind, "d": d, "seed": seed, "method": method, "eval": res,
               "straightness": straightness(model_or_v, x0_eval), **extra}
        row["eval_seconds"] = time.time() - t0
        rows.append(row)

    floor = {"sw2": sliced_w2(other, ref, cfg["n_proj"])}
    if kind == "nuisance":
        floor["sw2_plane"] = sliced_w2(mix.plane(other), mix.plane(ref), cfg["n_proj"])
    record("exact-field", mix.exact_velocity, {"floor": floor})

    def fit(method, stream_fn, init=None):
        torch.manual_seed(seed)
        model = VelocityNet(d, cfg["width"], cfg["depth"])
        if init is not None:
            model.load_state_dict(init.state_dict())
        gen = torch.Generator().manual_seed(100 + seed)
        t0 = time.time()
        cost = train(model, stream_fn(gen), cfg["steps"], cfg["lr"], gen)
        model.eval()
        record(method, model, {"pair_cost": cost, "train_seconds": time.time() - t0})
        return model

    def ot(b, cost_map=None):
        return lambda gen: batch_stream(mix, cfg["batch"], b, gen, cost_map)

    base = fit("I-CFM", ot(1))
    if kind == "dense":
        fit("OT-256", ot(256))
    else:
        for b in cfg["ot_batches"]:
            fit(f"OT-{b}", ot(b))
        if d > 2:
            fit("OT-256-planecost", ot(256, mix.plane))
        pg = torch.Generator().manual_seed(200 + seed)
        z = torch.randn(cfg["reflow_pairs"], d, generator=pg)
        y = torch.cat([euler(base, c, cfg["reflow_gen_steps"]) for c in z.split(5000)])
        fit("Reflow", lambda gen: pair_stream(z, y, cfg["batch"], gen), init=base)
    print(f"done {kind} d={d} seed={seed}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--out", default="results/raw.json")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    jobs = [("nuisance", d, s, cfg) for d in cfg["dims"] for s in cfg["seeds"]]
    jobs += [("dense", max(cfg["dims"]), s, cfg) for s in cfg["seeds"]]
    t0 = time.time()
    with get_context("spawn").Pool(cfg["workers"]) as pool:
        rows = [r for cell in pool.map(run_cell, jobs, chunksize=1) for r in cell]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"config": cfg, "wall_seconds": time.time() - t0, "rows": rows},
              open(args.out, "w"))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
