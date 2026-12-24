"""Encode-process-decode message-passing network, written from scratch on torch ops."""
import torch
from torch import nn


def aggregate(msg, dst, num_nodes, mode, score=None):
    """Permutation-invariant pooling of edge messages [E, d] onto destination nodes."""
    idx = dst[:, None].expand(-1, msg.shape[1])
    out = msg.new_zeros(num_nodes, msg.shape[1])
    if mode == "max":
        return out.scatter_reduce(0, idx, msg, "amax", include_self=False)
    if mode == "sum":
        return out.scatter_add(0, idx, msg)
    if mode == "mean":
        return out.scatter_reduce(0, idx, msg, "mean", include_self=False)
    if mode == "attn":
        s = score[:, 0]
        top = s.new_zeros(num_nodes).scatter_reduce(0, dst, s, "amax", include_self=False)
        e = torch.exp(s - top[dst])
        z = s.new_zeros(num_nodes).scatter_add(0, dst, e)
        return out.scatter_add(0, idx, msg * (e / z[dst])[:, None])
    raise ValueError(mode)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class Processor(nn.Module):
    def __init__(self, dim, agg):
        super().__init__()
        self.agg = agg
        self.msg = mlp(2 * dim + 1, dim, dim)
        self.upd = mlp(2 * dim, dim, dim)
        self.att = nn.Linear(dim, 1) if agg == "attn" else None

    def forward(self, h, batch):
        m = self.msg(torch.cat([h[batch["src"]], h[batch["dst"]], batch["w"][:, None]], 1))
        score = self.att(m) if self.att is not None else None
        a = aggregate(m, batch["dst"], h.shape[0], self.agg, score)
        return torch.relu(self.upd(torch.cat([h, a], 1)))


VARIANTS = {
    # name: (aggregator, step supervision, state bottleneck, shared weights)
    "aligned": ("max", True, False, True),
    "agg_mean": ("mean", True, False, True),
    "agg_sum": ("sum", True, False, True),
    "agg_attn": ("attn", True, False, True),
    "no_hints": ("max", False, False, True),
    "bottleneck": ("max", True, True, True),
    "fixed_depth": ("max", False, False, False),
}


class Reasoner(nn.Module):
    def __init__(self, variant, dim=32, fixed_depth=8):
        super().__init__()
        agg, self.hints, self.bottleneck, self.shared = VARIANTS[variant]
        self.fixed_depth = None if self.shared else fixed_depth
        self.encoder = nn.Linear(3 if self.bottleneck else 1, dim)
        self.procs = nn.ModuleList(
            [Processor(dim, agg) for _ in range(1 if self.shared else fixed_depth)])
        self.decoder = nn.Linear(dim, 2)  # (reached logit, distance)

    def forward(self, batch, steps, teacher=None):
        """Run `steps` rounds; returns [steps, num_nodes, 2].

        teacher: ground-truth trajectory used as the bottleneck input during training.
        A network without shared weights always runs exactly its own depth.
        """
        x = batch["is_source"][:, None]
        if self.fixed_depth is not None:
            steps = self.fixed_depth
        outs = []
        if self.bottleneck:
            reached, dist = x, torch.zeros_like(x)  # state before any relaxation
        else:
            h = torch.relu(self.encoder(x))
        for t in range(steps):
            if self.bottleneck:
                h = torch.relu(self.encoder(torch.cat([x, reached, dist], 1)))
            h = self.procs[0 if self.shared else t](h, batch)
            out = self.decoder(h)
            outs.append(out)
            if self.bottleneck:
                if teacher is not None:
                    d = teacher[min(t + 1, len(teacher) - 1)][:, None]
                    reached = torch.isfinite(d).float()
                    dist = torch.where(torch.isfinite(d), d, 0.0)
                else:
                    reached = (out[:, :1] > 0).float()
                    dist = out[:, 1:].clamp(min=0) * reached * (1 - x)
        return torch.stack(outs)
