"""Gaussian-mixture targets with a closed-form marginal velocity field."""
import numpy as np
import torch


class Mixture:
    """x1 = R * y, where R is a random rotation and y is a mixture of diagonal Gaussians.

    kind="nuisance": K modes on a circle in the first two coordinates of y; the other
        d-2 coordinates are N(0, 1), i.e. identical to the source noise.
    kind="dense": K mode means are random directions in all d coordinates, so every
        coordinate carries signal.
    """

    def __init__(self, d, seed, kind="nuisance", k=8, radius=4.0, std=0.3):
        g = np.random.default_rng(1000 + seed)
        mu = np.zeros((k, d))
        var = np.full(d, std ** 2)
        if kind == "nuisance":
            ang = 2 * np.pi * np.arange(k) / k
            mu[:, 0] = radius * np.cos(ang)
            mu[:, 1] = radius * np.sin(ang)
            var[2:] = 1.0
        elif kind == "dense":
            v = g.standard_normal((k, d))
            mu = radius * v / np.linalg.norm(v, axis=1, keepdims=True)
        else:
            raise ValueError(kind)
        q, _ = np.linalg.qr(g.standard_normal((d, d)))
        self.d, self.k, self.kind = d, k, kind
        self.rot = torch.tensor(q, dtype=torch.float32)
        self.mu = torch.tensor(mu, dtype=torch.float32)
        self.var = torch.tensor(var, dtype=torch.float32)

    def sample(self, n, gen):
        c = torch.randint(self.k, (n,), generator=gen)
        y = self.mu[c] + torch.randn(n, self.d, generator=gen) * self.var.sqrt()
        return y @ self.rot.T

    def plane(self, x):
        """The 2-D signal plane (defined for kind='nuisance')."""
        return (x @ self.rot)[:, :2]

    def exact_velocity(self, x, t):
        """E[x1 - x0 | x_t = x] for independent x0 ~ N(0, I) and x1 ~ mixture."""
        y = x @ self.rot
        c = (1 - t) ** 2 + t ** 2 * self.var          # (n, d): variance of y_t | mode
        diff = y[:, None, :] - t[:, :, None] * self.mu[None]
        logp = -0.5 * (diff ** 2 / c[:, None, :]).sum(-1)
        r = torch.softmax(logp, dim=1)
        gain = (t * self.var - (1 - t)) / c
        v = self.mu[None] + gain[:, None, :] * diff
        return (r[:, :, None] * v).sum(1) @ self.rot.T
