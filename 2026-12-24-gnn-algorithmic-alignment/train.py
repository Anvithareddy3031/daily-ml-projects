"""Training, evaluation and the non-neural reference methods."""
import numpy as np
import torch
from torch.nn import functional as F

from graphs import INF, make_batch, relax
from model import Reasoner


def graph_kwargs(cfg):
    return dict(low=cfg["weights"]["low"], high=cfg["weights"]["high"],
                mean_degree=cfg["mean_degree"])


def test_sets(cfg):
    """Identical for every method and seed."""
    out = {}
    for i, (name, (fam, n, k)) in enumerate(sorted(cfg["tests"].items())):
        rng = np.random.default_rng([cfg["test_seed"], i])
        out[name] = make_batch(fam, n, k, rng, **graph_kwargs(cfg))
    return out


def loss_fn(model, batch):
    traj = batch["traj"]
    T = len(traj) - 1
    teacher = traj if model.bottleneck else None
    out = model(batch, T, teacher=teacher)
    if model.hints:
        target = traj[1:]
    else:  # supervise only the last output
        out, target = out[-1:], traj[-1:]
    reached = torch.isfinite(target)
    bce = F.binary_cross_entropy_with_logits(out[..., 0], reached.float())
    mae = (out[..., 1][reached] - target[reached]).abs().mean()
    return bce + mae


def train(variant, seed, cfg, iters=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 1])  # same training graphs for every variant
    tc = cfg["train"]
    iters = iters or tc["iters"]
    model = Reasoner(variant, cfg["model"]["dim"], cfg["model"]["fixed_depth"])
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for _ in range(iters):
        batch = make_batch(tc["family"], tc["n"], tc["batch_graphs"], rng, **graph_kwargs(cfg))
        loss = loss_fn(model, batch)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        opt.step()
        sched.step()
    return model, float(loss.detach())


def rel_mae(pred, batch):
    """Sum of absolute errors over sum of true distances, source nodes excluded."""
    mask = batch["is_source"] == 0
    true = batch["dist"][mask]
    return float((pred[mask] - true).abs().sum() / true.sum())


@torch.no_grad()
def evaluate(model, batch):
    """Error when stopped at each graph's Bellman-Ford convergence step and at n-1 rounds.

    A fixed-depth network only has a supervised output at its last layer, so both
    protocols use that layer.
    """
    n_minus_1 = batch["n"] - 1
    out = model(batch, n_minus_1)[..., 1]  # [steps, nodes]
    last = out.shape[0] - 1
    at = (batch["steps"] - 1).clamp(max=last)
    oracle = out[at, torch.arange(out.shape[1])] if model.fixed_depth is None else out[last]
    curve = [round(rel_mae(o, batch), 5) for o in out]
    return {"oracle": rel_mae(oracle, batch), "nminus1": curve[-1], "curve": curve}


def truncated_bf(batch, k):
    """k exact relaxation rounds; unreached nodes get the graph's largest reached value."""
    d = torch.where(batch["is_source"] > 0, 0.0, INF)
    for _ in range(k):
        d = relax(d, batch)
    g = d.view(batch["num_graphs"], batch["n"])
    fill = torch.where(torch.isfinite(g), g, -INF).max(1, keepdim=True).values
    return torch.where(torch.isfinite(g), g, fill).flatten()


def hop_heuristic(batch, mean_w):
    """Breadth-first hop count times the mean edge weight."""
    unit = dict(batch, w=(batch["src"] != batch["dst"]).float())
    d = torch.where(batch["is_source"] > 0, 0.0, INF)
    while not torch.isfinite(d).all():
        d = relax(d, unit)
    return d * mean_w
