"""Follow-up test of a hypothesis from the main run: cosine's tiny final alpha_bar (1e-5) hurts few-step DDIM."""
import json, numpy as np, torch
from ddpm import make_data, train
from metrics import mmd2, sliced_w2
cfg = json.load(open("config.json")); torch.set_num_threads(4); rows = []
for ds in cfg["datasets"]:
    for seed in cfg["seeds"]:
        tr = make_data(ds, cfg["n_train"], np.random.default_rng(1000 + seed))
        te = make_data(ds, cfg["n_test"], np.random.default_rng(99999 + seed))
        model, diff, _ = train(tr, cfg, seed, "cosine_floor", "eps", True)
        for name, fn in [("DDPM T=100", lambda g: diff.sample_ddpm(model, cfg["n_sample"], g))] + \
                [(f"DDIM {s}", (lambda s: lambda g: diff.sample_ddim(model, cfg["n_sample"], s, 0.0, g))(s)) for s in cfg["ddim_steps"]]:
            x = fn(torch.Generator().manual_seed(seed)).numpy()
            rows.append(dict(dataset=ds, seed=seed, method="cosine, alpha_bar floor 0.007 / " + name, mmd=float(mmd2(x, te)), sw2=sliced_w2(x, te)))
        print(ds, seed, flush=True)
json.dump(rows, open("results_extra.json", "w"))
