"""Training and evaluation of one (dataset, variant, seed) cell."""
import math
import time

import numpy as np
import torch

from .data import make_dataset, oracle_eval
from .hawkes import fit_hawkes, hawkes_loglik
from .models import TPP

# name -> (encoder, decoder, mixtures, clock, small_data)
NEURAL = {
    "gru_lnmix": ("gru", "ln", None, False, False),        # the method
    "renewal": ("none", "ln", None, False, False),         # baseline: no history
    "last_lnmix": ("last", "ln", None, False, False),      # ablation: encoder
    "window5_lnmix": ("window", "ln", None, False, False),
    "attn_lnmix": ("attn", "ln", None, False, False),
    "attnpos_lnmix": ("attnpos", "ln", None, False, False),
    "gru_const": ("gru", "const", 0, False, False),        # ablation: decoder
    "gru_gompertz": ("gru", "gompertz", 0, False, False),
    "gru_ln1": ("gru", "ln", 1, False, False),
    "gru_clock": ("gru", "ln", None, True, False),         # ablation: input
    "gru_small": ("gru", "ln", None, False, True),         # ablation: data size
}
VARIANTS = ["poisson", "hawkes_mle", "hawkes_small"] + list(NEURAL)


def to_gaps(times):
    g = np.diff(times, axis=1, prepend=0.0)
    return torch.tensor(np.maximum(g, 1e-6), dtype=torch.float32)


def ks_exp1(comp):
    """KS distance between rescaled intervals and Exp(1) (time-rescaling theorem)."""
    x = np.sort(np.asarray(comp).ravel())
    cdf = -np.expm1(-x)
    n = len(x)
    return float(max((np.arange(1, n + 1) / n - cdf).max(),
                     (cdf - np.arange(n) / n).max()))


def train_neural(variant, tr, va, cfg, seed):
    enc, dec, mix, clock, _ = NEURAL[variant]
    torch.manual_seed(seed)
    logg = torch.log(tr)
    model = TPP(enc, dec, cfg["hidden"], cfg["mixtures"] if mix is None else mix,
                logg.mean().item(), logg.std().item(), tr.mean().item(), clock=clock)
    lr = cfg["lr_attn"] if enc.startswith("attn") else cfg["lr"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=cfg["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], lr / 20)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_step, curve = math.inf, None, 0, []
    order, pos = torch.randperm(len(tr), generator=gen), 0
    for step in range(1, cfg["steps"] + 1):
        if pos >= len(tr):
            order, pos = torch.randperm(len(tr), generator=gen), 0
        batch = tr[order[pos:pos + cfg["batch"]]]
        pos += cfg["batch"]
        loss = -model(batch)[0].mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        sch.step()
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            with torch.no_grad():
                v = -model(va)[0].mean().item()
            curve.append((step, v))
            if v < best:
                best, best_step = v, step
                best_state = {k: p.clone() for k, p in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_step, curve


def run_cell(dataset, variant, seed, cfg, return_model=False):
    t0 = time.time()
    data = make_dataset(dataset, cfg, seed)
    tr, va, te = (to_gaps(data[k]) for k in ("train", "val", "test"))
    model, extra = None, {}
    if variant.endswith("_small"):
        tr = tr[:cfg["n_small"]]
    if variant == "poisson":
        rate = 1.0 / tr.double().mean().item()
        comp = rate * te.double()
        ll = math.log(rate) - comp
    elif variant.startswith("hawkes"):
        raw = fit_hawkes(tr)
        ll, comp = hawkes_loglik(raw, te.double())
        extra["mu_alpha_beta"] = torch.exp(raw).tolist()
    else:
        model, best_step, curve = train_neural(variant, tr, va, cfg, seed)
        with torch.no_grad():
            ll, comp = model(te)
        extra = {"best_step": best_step, "val_curve": curve,
                 "n_params": sum(p.numel() for p in model.parameters())}
    oll, ocomp = oracle_eval(dataset, data["test"])
    res = {"dataset": dataset, "variant": variant, "seed": seed,
           "nll": float(-ll.mean()), "oracle_nll": float(-oll.mean()),
           "gap": float(oll.mean() - ll.double().numpy().mean()),
           "ks": ks_exp1(comp.numpy()), "oracle_ks": ks_exp1(ocomp),
           "seconds": time.time() - t0, **extra}
    return (res, model, data) if return_model else res
