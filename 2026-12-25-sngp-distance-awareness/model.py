"""Spectral-normalised residual MLP with an optional random-feature Gaussian-process head (SNGP).

Spectral normalisation and the Laplace-approximated GP layer are written here rather than
taken from torch.nn.utils or an uncertainty library.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralLinear(nn.Module):
    """Linear layer whose weight is rescaled so that its spectral norm is at most `bound`."""

    def __init__(self, dim_in: int, dim_out: int, bound: float):
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_out)
        self.bound = bound
        self.register_buffer("u", F.normalize(torch.randn(dim_out), dim=0))
        self.register_buffer("v", F.normalize(torch.randn(dim_in), dim=0))
        self.power_iterate(20)

    @torch.no_grad()
    def power_iterate(self, steps: int = 1):
        w = self.linear.weight
        for _ in range(steps):
            self.v.copy_(F.normalize(w.t() @ self.u, dim=0))
            self.u.copy_(F.normalize(w @ self.v, dim=0))

    def weight(self) -> torch.Tensor:
        w = self.linear.weight
        sigma = torch.dot(self.u.clone(), w @ self.v.clone())
        # Only shrink: layers already inside the bound are left untouched.
        return w / torch.clamp(sigma / self.bound, min=1.0)

    def forward(self, x):
        if self.training:
            self.power_iterate(1)
        return F.linear(x, self.weight(), self.linear.bias)


class Backbone(nn.Module):
    """input projection -> `depth` residual blocks h + dropout(relu(W h))."""

    def __init__(self, dim_in, width, depth, sn_bound=None, dropout=0.0):
        super().__init__()
        self.inp = nn.Linear(dim_in, width)
        make = (lambda: SpectralLinear(width, width, sn_bound)) if sn_bound else (lambda: nn.Linear(width, width))
        self.blocks = nn.ModuleList(make() for _ in range(depth))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = h + self.dropout(F.relu(block(h)))
        return h


class RandomFeatureGP(nn.Module):
    """RBF-kernel GP approximated with random Fourier features; Laplace posterior over weights.

    phi(h) = sqrt(2/D) cos(W h / length_scale + b),  logits = phi(h) beta
    precision = ridge * I + sum_i p_i (1 - p_i) phi_i phi_i^T,  p_i = max class probability
    """

    def __init__(self, dim_in, n_classes, n_features, length_scale, ridge=1.0, layer_norm=False):
        super().__init__()
        self.register_buffer("W", torch.randn(n_features, dim_in))
        self.register_buffer("b", 2 * math.pi * torch.rand(n_features))
        self.length_scale = length_scale
        self.ridge = ridge
        self.norm = nn.LayerNorm(dim_in) if layer_norm else nn.Identity()
        self.beta = nn.Linear(n_features, n_classes)
        self.register_buffer("cov", torch.eye(n_features) / ridge)

    def features(self, h):
        h = self.norm(h)
        return math.sqrt(2.0 / len(self.b)) * torch.cos(h @ self.W.t() / self.length_scale + self.b)

    def forward(self, h):
        return self.beta(self.features(h))

    @torch.no_grad()
    def fit_covariance(self, batches):
        """`batches` yields backbone features h. One exact pass after training."""
        d = len(self.b)
        precision = self.ridge * torch.eye(d, dtype=torch.float64)
        for h in batches:
            phi = self.features(h)
            p = torch.softmax(self.beta(phi), 1).max(1).values
            weighted = phi * torch.sqrt(p * (1 - p)).unsqueeze(1)
            precision += (weighted.t() @ weighted).double()
        self.cov.copy_(torch.linalg.inv(precision).float())

    def variance(self, phi):
        return (phi @ self.cov * phi).sum(1)


class Net(nn.Module):
    def __init__(self, dim_in=784, n_classes=10, width=128, depth=4, sn_bound=None, dropout=0.0,
                 gp=None):
        super().__init__()
        self.backbone = Backbone(dim_in, width, depth, sn_bound, dropout)
        self.gp = RandomFeatureGP(width, n_classes, **gp) if gp else None
        self.head = None if gp else nn.Linear(width, n_classes)

    def forward(self, x):
        h = self.backbone(x)
        return self.gp(h) if self.gp is not None else self.head(h)


def mean_field_logits(logits, variance, factor=math.pi / 8):
    """Approximate E[softmax(g)] for g ~ N(logits, variance I) by shrinking the logits."""
    return logits / torch.sqrt(1 + factor * variance).unsqueeze(1)
