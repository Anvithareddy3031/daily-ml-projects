"""Which of the two item-to-item signals does each model use? (seeds 0-2)"""
import json
import multiprocessing as mp

import numpy as np
import torch

import seqrec
from run import SPECS

MODELS = ["sasrec_ce", "ce_untied", "ce_context5", "gru_ce"]


def job(seed_name):
    seed, name = seed_name
    torch.set_num_threads(1)
    cfg = json.load(open("config.json"))
    data = seqrec.make_dataset(cfg["data"], seed)
    if name in SPECS:
        r = seqrec.train_model(data, cfg["model"], cfg["train"], SPECS[name], seed)
    else:
        scores = data["truth"]["test"] if name == "oracle" else seqrec.baseline_scores(name, data, "test")
        r = seqrec.ranking_metrics(scores, data["splits"]["test"][1], data["truth"]["test"])
        r.update(seqrec.successor_recall(scores, data["splits"]["test"][0], data["world"]))
    return seed, name, {k: r[k] for k in ("ehr", "lag1", "lag2")}


if __name__ == "__main__":
    jobs = [(s, n) for n in ["markov1", "markov_lag12", "oracle", *MODELS] for s in range(3)]
    out = {}
    with mp.get_context("spawn").Pool(4) as pool:
        for seed, name, r in pool.imap_unordered(job, jobs):
            out.setdefault(name, {})[str(seed)] = r
    json.dump(out, open("results/diagnose.json", "w"), indent=1, sort_keys=True)
    print("| method | expected HR@10 | lag-1 successor recall@10 | lag-2 successor recall@10 |\n|---|---|---|---|")
    for name in ["markov1", "markov_lag12", *MODELS, "oracle"]:
        v = {k: np.array([out[name][s][k] for s in sorted(out[name])]) for k in ("ehr", "lag1", "lag2")}
        print(f"| {name} | " + " | ".join(f"{a.mean():.3f} ± {a.std(ddof=1):.3f}" for a in v.values()) + " |")
