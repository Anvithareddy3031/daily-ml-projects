"""Node scoring methods. A node is (component, position role): score[n_comp, n_roles].

Every score estimates (or stands in for) the effect of copying that node's clean
activation into the corrupted run, on the logit difference answer - alternative.
"""
import torch

from task import ROLES

N_ROLES = len(ROLES)


def logit_diff(logits, d):
    r = torch.arange(len(logits))
    return logits[r, d["ans"]] - logits[r, d["alt"]]


class Cache:
    """Clean and corrupted component outputs for one batch."""

    def __init__(self, net, d):
        self.net, self.d = net, d
        with torch.no_grad():
            lc, self.clean = net(d["clean"], keep=True)
            lx, self.corrupt = net(d["corrupt"], keep=True)
        self.m_clean = logit_diff(lc, d).mean().item()
        self.m_corrupt = logit_diff(lx, d).mean().item()

    def recovery(self, nodes):
        """Fraction of the clean-corrupt gap recovered by patching `nodes` [(comp, role)]."""
        masks = {}
        for c, r in nodes:
            mask = self.d["role"] == r
            masks[c] = masks[c] | mask if c in masks else mask
        patch = {c: (mask, self.clean[c]) for c, mask in masks.items()}
        with torch.no_grad():
            val = logit_diff(self.net(self.d["corrupt"], patch=patch), self.d).mean().item()
        return (val - self.m_corrupt) / (self.m_clean - self.m_corrupt)


def by_role(x, role):
    """Sum a [B,T] tensor over positions of each role, average over the batch."""
    onehot = torch.nn.functional.one_hot(role, N_ROLES).to(x.dtype)
    return torch.einsum("bt,btr->r", x, onehot) / len(x)


def exact_patching(cache):
    n = cache.net.n_comp
    return torch.tensor([[cache.recovery([(c, r)]) for r in range(N_ROLES)] for c in range(n)])


def grads_at(cache, emb, patch=None):
    """d(sum of logit diff)/d(component output) for every component."""
    emb = emb.detach().requires_grad_(True)  # makes the graph; parameters are frozen
    logits, outs = cache.net(emb=emb, patch=patch, keep=True)
    return torch.autograd.grad(logit_diff(logits, cache.d).sum(), outs)


def linear_score(cache, grads):
    """First-order effect grad . (clean - corrupt), normalised like exact patching."""
    gap = cache.m_clean - cache.m_corrupt
    return torch.stack([by_role(((cl - co) * g).sum(-1), cache.d["role"])
                        for cl, co, g in zip(cache.clean, cache.corrupt, grads)]) / gap


def embeddings(cache):
    with torch.no_grad():
        return cache.net.embed(cache.d["corrupt"]), cache.net.embed(cache.d["clean"])


def atp(cache, point="corrupt"):
    """Attribution patching with the gradient taken at one chosen point."""
    e0, e1 = embeddings(cache)
    if point == "corrupt":
        return linear_score(cache, grads_at(cache, e0))
    if point == "clean":
        return linear_score(cache, grads_at(cache, e1))
    if point == "midpoint":
        return linear_score(cache, grads_at(cache, (e0 + e1) / 2))
    if point == "endpoints":
        g = [(a + b) / 2 for a, b in zip(grads_at(cache, e0), grads_at(cache, e1))]
        return linear_score(cache, g)
    raise ValueError(point)


def ig_inputs(cache, steps):
    """EAP-IG style: average node gradients along the embedding path (midpoint rule)."""
    e0, e1 = embeddings(cache)
    total = None
    for k in range(steps):
        g = grads_at(cache, e0 + (k + 0.5) / steps * (e1 - e0))
        total = g if total is None else [a + b for a, b in zip(total, g)]
    return linear_score(cache, [g / steps for g in total])


def ig_activations(cache, steps):
    """Layer-wise activation IG: interpolate all outputs of one layer at a time."""
    net = cache.net
    e0, _ = embeddings(cache)
    per = net.n_heads + 1
    everywhere = torch.ones_like(cache.d["role"], dtype=torch.bool)
    grads = [0] * net.n_comp
    for l in range(net.n_layers):
        comps = range(l * per, (l + 1) * per)
        for k in range(steps):
            a = (k + 0.5) / steps
            patch = {c: (everywhere, (cache.corrupt[c] + a * (cache.clean[c] - cache.corrupt[c]))
                         .requires_grad_(True)) for c in comps}
            emb = e0.detach().requires_grad_(True)
            logits, outs = net(emb=emb, patch=patch, keep=True)
            g = torch.autograd.grad(logit_diff(logits, cache.d).sum(), [outs[c] for c in comps])
            for c, gc in zip(comps, g):
                grads[c] = grads[c] + gc / steps
    return linear_score(cache, grads)


def delta_norm(cache):
    return torch.stack([by_role((cl - co).norm(dim=-1), cache.d["role"])
                        for cl, co in zip(cache.clean, cache.corrupt)])


def grad_norm(cache):
    g = grads_at(cache, embeddings(cache)[0])
    return torch.stack([by_role(x.norm(dim=-1), cache.d["role"]) for x in g])


def active_nodes(cache):
    """Nodes whose activation actually differs between the two runs."""
    return delta_norm(cache) > 1e-4


def top_k(score, active, k):
    """The k active nodes with the largest |score|, as [(comp, role)]."""
    s = score.abs().masked_fill(~active, -1.0).flatten()
    idx = s.argsort(descending=True, stable=True)[:min(k, int(active.sum()))]
    return [(int(i) // N_ROLES, int(i) % N_ROLES) for i in idx]


def alpha_sweep(cache, comp, role, alphas):
    """Recovery when a node is moved a fraction alpha of the way from corrupt to clean."""
    mask = cache.d["role"] == role
    out = []
    for a in alphas:
        value = cache.corrupt[comp] + a * (cache.clean[comp] - cache.corrupt[comp])
        with torch.no_grad():
            val = logit_diff(cache.net(cache.d["corrupt"], patch={comp: (mask, value)}), cache.d).mean().item()
        out.append((val - cache.m_corrupt) / (cache.m_clean - cache.m_corrupt))
    return out


def greedy(cache, active, k, stop_at=0.999):
    """Add one node at a time, each the best joint improvement (expensive reference)."""
    chosen = []
    pool = [(int(c), int(r)) for c, r in active.nonzero()]
    curve = []
    for _ in range(min(k, len(pool))):
        vals = [cache.recovery(chosen + [n]) for n in pool]
        best = max(range(len(pool)), key=vals.__getitem__)
        chosen.append(pool.pop(best))
        curve.append(vals[best])
        if vals[best] >= stop_at:  # nothing left to gain; save the forward passes
            break
    return chosen, curve
