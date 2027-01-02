"""Velocity network, flow-matching training and ODE samplers."""
import math

import torch
from torch import nn


class VelocityNet(nn.Module):
    def __init__(self, d, width=256, depth=3):
        super().__init__()
        layers, c = [], d + 16
        for _ in range(depth):
            layers += [nn.Linear(c, width), nn.SiLU()]
            c = width
        layers.append(nn.Linear(c, d))
        self.net = nn.Sequential(*layers)
        self.register_buffer("freq", 2 * math.pi * 2.0 ** torch.linspace(-2, 3, 8))

    def forward(self, x, t):
        a = t * self.freq
        return self.net(torch.cat([x, a.sin(), a.cos()], dim=1))


def fm_loss(model, x0, x1, t):
    """Conditional flow matching: regress v(x_t, t) on x1 - x0 along the straight line."""
    xt = (1 - t) * x0 + t * x1
    return ((model(xt, t) - (x1 - x0)) ** 2).mean()


def train(model, stream, steps, lr, gen):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    cost = 0.0
    for _ in range(steps):
        x0, x1 = next(stream)
        t = torch.rand(len(x0), 1, generator=gen)
        loss = fm_loss(model, x0, x1, t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        cost += float(((x1 - x0) ** 2).sum(1).mean())
    return cost / steps


@torch.no_grad()
def euler(v, x, n):
    for i in range(n):
        t = torch.full((len(x), 1), i / n)
        x = x + v(x, t) / n
    return x


@torch.no_grad()
def heun(v, x, nfe):
    """Second-order Heun using nfe velocity evaluations (nfe/2 steps)."""
    assert nfe % 2 == 0
    n = nfe // 2
    for i in range(n):
        t = torch.full((len(x), 1), i / n)
        k1 = v(x, t)
        k2 = v(x + k1 / n, t + 1 / n)
        x = x + (k1 + k2) / (2 * n)
    return x


@torch.no_grad()
def straightness(v, x0, n=64):
    """Mean over the trajectory of ||(x_end - x0) - v(x_t, t)||^2; zero for straight paths."""
    x, vs = x0, []
    for i in range(n):
        vt = v(x, torch.full((len(x), 1), i / n))
        vs.append(vt)
        x = x + vt / n
    disp = x - x0
    return float(torch.stack([((disp - vt) ** 2).sum(1).mean() for vt in vs]).mean())
