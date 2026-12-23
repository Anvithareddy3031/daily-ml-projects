"""Train one model per seed, score nodes with every method, evaluate. Writes results/."""
import json
import sys
import time

import torch
from scipy.stats import pearsonr, spearmanr

import attribution as A
from task import ROLES, sample
from train import train_model


def methods(cfg):
    e = cfg["eval"]
    out = {"exact": A.exact_patching,
           "atp": lambda c: A.atp(c, "corrupt"),
           "atp_clean": lambda c: A.atp(c, "clean"),
           "atp_midpoint": lambda c: A.atp(c, "midpoint"),
           "atp_endpoints": lambda c: A.atp(c, "endpoints"),
           "delta_norm": A.delta_norm,
           "grad_norm": A.grad_norm}
    for m in e["ig_steps"]:
        out[f"ig_in_{m}"] = lambda c, m=m: A.ig_inputs(c, m)
        out[f"ig_act_{m}"] = lambda c, m=m: A.ig_activations(c, m)
    return out


def evaluate(score, exact, active, held, ks):
    s, t = score[active].numpy(), exact[active].numpy()
    top = lambda x: set(A.top_k(x, active, 10))
    curve = [held.recovery(A.top_k(score, active, k)) for k in ks]
    return {"spearman": float(spearmanr(abs(s), abs(t)).statistic),
            "pearson": float(pearsonr(s, t).statistic),
            "mae": float(abs(s - t).mean()),
            "top10": len(top(score) & top(exact)) / 10,
            "curve": curve, "faith": sum(curve) / len(curve)}


def run_seed(cfg, seed):
    e, t0 = cfg["eval"], time.time()
    net, history = train_model(cfg, seed, log=lambda s: print(s, flush=True))
    train_s = time.time() - t0
    disc = A.Cache(net, sample(e["n_discovery"], cfg["model"], torch.Generator().manual_seed(10000 + seed)))
    held = A.Cache(net, sample(e["n_heldout"], cfg["model"], torch.Generator().manual_seed(20000 + seed)))
    active = A.active_nodes(disc)
    res = {"seed": seed, "steps": history[-1][0], "acc": history[-1][2], "history": history,
           "train_seconds": train_s, "ld_clean": disc.m_clean, "ld_corrupt": disc.m_corrupt,
           "n_active": int(active.sum()), "methods": {}}
    scores = {}
    for name, fn in methods(cfg).items():
        t = time.time()
        scores[name] = fn(disc)
        secs = time.time() - t
        res["methods"][name] = evaluate(scores[name], scores.get("exact", scores[name]), active, held, e["ks"])
        res["methods"][name]["seconds"] = secs
    # Signed metrics are meaningless for unsigned norms.
    for name in ("delta_norm", "grad_norm"):
        res["methods"][name]["pearson"] = res["methods"][name]["mae"] = None
    # Random ranking, averaged over draws.
    g = torch.Generator().manual_seed(seed)
    draws = [evaluate(torch.rand(active.shape, generator=g), scores["exact"], active, held, e["ks"])
             for _ in range(e["random_draws"])]
    res["methods"]["random"] = {k: (sum(d[k] for d in draws) / len(draws)) for k in ("spearman", "top10", "faith")}
    res["methods"]["random"]["curve"] = [sum(c) / len(draws) for c in zip(*(d["curve"] for d in draws))]
    # Greedy joint search on discovery data, scored on held-out data.
    t = time.time()
    chosen, _ = A.greedy(disc, active, e["greedy_k"])
    secs = time.time() - t
    curve = [held.recovery(chosen[:k]) for k in e["ks"]]
    res["methods"]["greedy"] = {"curve": curve, "faith": sum(curve) / len(curve), "seconds": secs}
    names = net.comp_names()
    res["top_exact"] = [{"node": f"{names[c]}@{ROLES[r]}", "effect": float(scores["exact"][c, r]),
                         "atp": float(scores["atp"][c, r]), "ig_in": float(scores[f"ig_in_{e['main_ig_steps']}"][c, r])}
                        for c, r in A.top_k(scores["exact"], active, 12)]
    alphas = [i / 20 for i in range(21)]
    res["alpha_sweep"] = {"alphas": alphas, "nodes": {
        f"{names[c]}@{ROLES[r]}": A.alpha_sweep(disc, c, r, alphas)
        for c, r in A.top_k(scores["exact"], active, 3)}}
    res["greedy_size"] = len(chosen)
    res["scatter"] = {k: scores[k][active].tolist() for k in ("exact", "atp", f"ig_in_{e['main_ig_steps']}", f"ig_act_{e['main_ig_steps']}")}
    res["exact_matrix"] = scores["exact"].tolist()
    res["comp_names"] = names
    res["total_seconds"] = time.time() - t0
    return res


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cfg = json.load(open("config.json"))
    for seed in [int(s) for s in sys.argv[1:]] or cfg["seeds"]:
        res = run_seed(cfg, seed)
        json.dump(res, open(f"results/seed{seed}.json", "w"))
        m = res["methods"]
        print(f"seed {seed}: acc {res['acc']:.3f} steps {res['steps']} " +
              " ".join(f"{k}={m[k]['faith']:.3f}" for k in ("exact", "atp", "ig_in_5", "ig_act_5", "delta_norm", "random", "greedy")) +
              f" [{res['total_seconds']:.0f}s]", flush=True)
