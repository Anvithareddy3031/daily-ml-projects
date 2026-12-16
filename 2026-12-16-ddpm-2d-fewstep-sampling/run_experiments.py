import json, sys, time
import numpy as np, torch
from ddpm import make_data, train
from metrics import mmd2, sliced_w2
from baselines import gmm_sample, kde_sample

cfg = json.load(open("config.json"))
torch.set_num_threads(4)
VARIANTS = {  # name: (schedule, pred, ema)
    "cosine+eps+EMA (full)": ("cosine", "eps", True),
    "linear schedule": ("linear", "eps", True),
    "x0 prediction": ("cosine", "x0", True),
    "no EMA": ("cosine", "eps", False),
}
rows = []
t0 = time.time()
for ds in cfg["datasets"]:
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(1000 + seed)
        train_x = make_data(ds, cfg["n_train"], rng)
        test_x = make_data(ds, cfg["n_test"], np.random.default_rng(99999 + seed))
        ref2 = make_data(ds, cfg["n_sample"], np.random.default_rng(55555 + seed))
        def rec(method, s):
            rows.append(dict(dataset=ds, seed=seed, method=method, mmd=float(mmd2(s, test_x)), sw2=sliced_w2(s, test_x)))
        rec("oracle (fresh true samples)", ref2)
        rec("GMM (K=16)", gmm_sample(train_x, cfg["n_sample"], cfg["gmm_components"], seed))
        rec("KDE (CV bandwidth)", kde_sample(train_x, cfg["n_sample"], seed)[0])
        for vname, (sch, pred, ema) in VARIANTS.items():
            model, diff, loss = train(train_x, cfg, seed, sch, pred, ema)
            g = torch.Generator().manual_seed(seed)
            rec(f"{vname} / DDPM T={cfg['T']}", diff.sample_ddpm(model, cfg["n_sample"], g).numpy())
            for st in cfg["ddim_steps"]:
                g = torch.Generator().manual_seed(seed)
                rec(f"{vname} / DDIM {st}", diff.sample_ddim(model, cfg["n_sample"], st, 0.0, g).numpy())
            if vname.startswith("cosine+eps+EMA") and seed == 0:
                np.save(f"samples_{ds}.npy", np.stack([train_x[:2000], diff.sample_ddpm(model, 2000, torch.Generator().manual_seed(0)).numpy(),
                        diff.sample_ddim(model, 2000, 5, 0.0, torch.Generator().manual_seed(0)).numpy(),
                        diff.sample_ddim(model, 2000, 25, 0.0, torch.Generator().manual_seed(0)).numpy()]).astype(np.float16))
            print(ds, seed, vname, f"loss={loss:.3f}", f"{time.time()-t0:.0f}s", flush=True)
json.dump(rows, open("results_raw.json", "w"))
