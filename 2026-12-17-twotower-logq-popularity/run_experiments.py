import json, time, sys, numpy as np
from data import make_data, item_counts
from models import train_twotower, train_bpr, popularity_scores
from metrics import evaluate

cfg = json.load(open("config.json"))
out = {}
t0 = time.time()


def ev(name, scores, d, counts, seed):
    for t in ("test_b", "test_u"):
        r = evaluate(scores, d["train_mask"], d[t], counts, cfg["k"])
        out.setdefault(name, {}).setdefault(t, []).append(r)
    print(f"[{time.time()-t0:5.0f}s] seed {seed} {name}: biased R@20={out[name]['test_b'][-1]['recall']:.3f} "
          f"unbiased R@20={out[name]['test_u'][-1]['recall']:.3f}", flush=True)


for seed in cfg["seeds"]:
    d = make_data(cfg, seed); c = item_counts(d["train"], d["n_items"])
    ev("oracle(true affinity)", d["aff"], d, c, seed)
    ev("oracle(true affinity+pop prior)", d["aff"] + cfg["pop_strength"] * d["logq_true"][None], d, c, seed)
    ev("popularity", popularity_scores(c, d["n_users"]), d, c, seed)
    ev("MF-BPR", train_bpr(d, cfg, seed), d, c, seed)
    for lam in cfg["lambdas"]:
        ev(f"twotower lam={lam}", train_twotower(d, c, cfg, seed, lam), d, c, seed)
    # ablations (lam in {0,1}): linear towers, temperature
    for lam in (0.0, 1.0):
        ev(f"abl linear-towers lam={lam}", train_twotower(d, c, cfg, seed, lam, mlp=False), d, c, seed)
        for tau in (0.05, 0.2):
            ev(f"abl tau={tau} lam={lam}", train_twotower(d, c, cfg, seed, lam, tau=tau), d, c, seed)
json.dump(out, open("results_raw.json", "w"), indent=1, default=float)
