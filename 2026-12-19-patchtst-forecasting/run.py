import json, sys, time, numpy as np, torch, torch.nn.functional as F
from fc import *
cfg = json.load(open('config.json')); torch.set_num_threads(4)
L, H = cfg['L'], cfg['H']; res = {}
for seed in cfg['seeds']:
    x = make_series(seed); a, b, c = split(x); mu_, sd_ = a.mean(), a.std()
    tr, va, te = windows(a, L, H), windows(b, L, H), windows(c, L, H, stride=cfg['test_stride'])
    for name, spec in cfg['models'].items():
        t0 = time.time(); torch.manual_seed(seed)
        if name == 'SeasonalNaive':
            p = seasonal_naive(te[0], H); r = (F.mse_loss(p, te[1]).item(), F.l1_loss(p, te[1]).item())
        else:
            kind = spec['kind']; kw = {k: v for k, v in spec.items() if k not in ('kind', 'epochs', 'lr')}
            m = {'patchtst': PatchTST, 'dlinear': DLinear, 'revlinear': RevLinear}[kind](L, H, **kw)
            r, _, _ = train_eval(m, tr, va, te, spec['epochs'], spec['lr'], seed=seed)
        res.setdefault(name, []).append(r[0]); res.setdefault(name+'_mae', []).append(r[1])
        print(f"seed {seed} {name:22s} mse {r[0]:.4f} mae {r[1]:.4f} ({time.time()-t0:.0f}s)", flush=True)
json.dump(res, open('results_raw.json', 'w'), indent=1)
