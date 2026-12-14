import json, sys, time, numpy as np, torch
from gnn import *
torch.set_num_threads(4)
cfg = json.load(open("config.json"))
MODELS = ["MLP", "GCN", "SAGE", "GPR", "GPR-fixedPPR", "GPR-nonneg", "GPR-K2"]
quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
if quick: cfg["seeds"] = [0]; cfg["homophily"] = [0.1, 0.9]
res = {}; gam = {}; t0 = time.time()
for h in cfg["homophily"]:
    for s in cfg["seeds"]:
        X, y, A = make_csbm(cfg["n_nodes"], cfg["n_classes"], cfg["n_feat"], cfg["feat_sep"], cfg["avg_deg"], h, s)
        idx = split(y, cfg["train_frac"], cfg["val_frac"], s)
        emp_h = float((A * (y[:, None] == y[None, :])).sum() / A.sum())
        for m in MODELS:
            torch.manual_seed(s); model = build(m, cfg)
            acc, _ = train_eval(model, X, A, y, idx, cfg)
            res.setdefault(m, {}).setdefault(str(h), []).append(acc)
            if m == "GPR": gam.setdefault(str(h), []).append(model.gamma().detach().tolist())
        res.setdefault("_emp_h", {}).setdefault(str(h), []).append(emp_h)
    print(h, {m: round(float(np.mean(res[m][str(h)])), 3) for m in MODELS}, f"{time.time()-t0:.0f}s", flush=True)
json.dump({"acc": res, "gamma": gam, "cfg": cfg}, open("results_quick.json" if quick else "results.json", "w"))
