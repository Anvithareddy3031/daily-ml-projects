"""Offline agents written from scratch: BC, top-episode BC, double DQN, discrete BCQ, CQL."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from data import top_episodes


def mlp(n_in, hidden, n_out):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_out))


def cql_penalty(q, actions, variant="full"):
    """Conservative regulariser for a batch of Q-values (B, A).

    full:      E[logsumexp_a Q(s,a) - Q(s,a_data)]
    down_only: E[logsumexp_a Q(s,a)]              (no push-up on the data action)
    mean:      E[mean_a Q(s,a) - Q(s,a_data)]     (uniform instead of soft-max push-down)
    """
    data_q = q.gather(1, actions[:, None]).squeeze(1)
    if variant == "full":
        return (torch.logsumexp(q, 1) - data_q).mean()
    if variant == "down_only":
        return torch.logsumexp(q, 1).mean()
    if variant == "mean":
        return (q.mean(1) - data_q).mean()
    raise ValueError(variant)


def support_mask(logits, threshold):
    """BCQ filter: keep actions whose behaviour probability is > threshold * the maximum."""
    p = F.softmax(logits, 1)
    return p / p.max(1, keepdim=True).values > threshold


def masked_argmax(q, mask):
    return q.masked_fill(~mask, -torch.inf).argmax(1)


def train(method, features, data, cfg, gamma, seed):
    """Train one agent. Returns (greedy action per state, predicted value per state or None)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    X = torch.from_numpy(features)
    s, a, s2 = (torch.from_numpy(data[k]) for k in ("s", "a", "s2"))
    r, done = torch.from_numpy(data["r"]), torch.from_numpy(data["done"])
    n_in, hidden = X.shape[1], cfg["hidden"]
    pool = torch.arange(len(s))
    if method == "topbc":
        pool = torch.from_numpy(top_episodes(data, cfg["top_frac"], gamma))

    is_bc = method in ("bc", "topbc")
    uses_policy = is_bc or method == "bcq"
    policy = mlp(n_in, hidden, 4) if uses_policy else None
    q = None if is_bc else mlp(n_in, hidden, 4)
    params = [p for net in (policy, q) if net is not None for p in net.parameters()]
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    if q is not None:
        target = mlp(n_in, hidden, 4)
        target.load_state_dict(q.state_dict())

    for _ in range(cfg["steps"]):
        i = pool[torch.randint(len(pool), (cfg["batch"],), generator=gen)]
        loss = 0.0
        if policy is not None:
            loss = loss + F.cross_entropy(policy(X[s[i]]), a[i])
        if q is not None:
            qs = q(X[s[i]])
            with torch.no_grad():
                q2_target = target(X[s2[i]])
                selector = q(X[s2[i]]) if cfg.get("double_q", True) else q2_target
                if method == "bcq":
                    a2 = masked_argmax(selector, support_mask(policy(X[s2[i]]), cfg["bcq_threshold"]))
                else:
                    a2 = selector.argmax(1)
                y = r[i] + gamma * (1 - done[i]) * q2_target.gather(1, a2[:, None]).squeeze(1)
            td = F.mse_loss(qs.gather(1, a[i, None]).squeeze(1), y)
            loss = loss + td
            if method == "cql":
                loss = loss + cfg["cql_alpha"] * cql_penalty(qs, a[i], cfg.get("cql_variant", "full"))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if q is not None:
            with torch.no_grad():
                for p, pt in zip(q.parameters(), target.parameters()):
                    pt.lerp_(p, cfg["target_tau"])

    with torch.no_grad():
        if is_bc:
            return policy(X).argmax(1).numpy(), None
        qv = q(X)
        if method == "bcq":
            act = masked_argmax(qv, support_mask(policy(X), cfg["bcq_threshold"]))
        else:
            act = qv.argmax(1)
        return act.numpy(), np.asarray(qv.gather(1, act[:, None]).squeeze(1))
