"""Quantizers and a small quantizable CNN. LSQ (Esser et al. 2020) implemented from scratch."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def round_ste(x):
    return (x.round() - x).detach() + x


def grad_scale(x, g):
    return (x - x * g).detach() + x * g  # value x, gradient scaled by g


def qrange(bits, signed):
    return (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)


class Quantizer(nn.Module):
    """Uniform quantizer. mode: 'none' | 'fixed' (scale frozen after calibration) | 'lsq' (learned scale).
    per_channel applies to weights (dim 0)."""

    def __init__(self, bits, signed, mode="none", per_channel=False, use_gscale=True, init="lsq"):
        super().__init__()
        self.bits, self.signed, self.mode = bits, signed, mode
        self.per_channel, self.use_gscale, self.init = per_channel, use_gscale, init
        self.qn, self.qp = qrange(bits, signed)
        self.s = nn.Parameter(torch.ones(1), requires_grad=(mode == "lsq"))
        self.register_buffer("initialized", torch.tensor(0))

    def calibrate(self, x, how):
        """Set scale from data. how: 'max' | 'mse' | 'lsq' (2*mean|x|/sqrt(qp)) | 'one'."""
        x = x.detach()
        if how == "max":
            s = (x.abs().amax(tuple(range(1, x.dim())), keepdim=False) if self.per_channel else x.abs().max()) / max(self.qp, 1)
        elif how == "lsq":
            m = x.abs().reshape(x.shape[0], -1).mean(1) if self.per_channel else x.abs().mean()
            s = 2 * m / math.sqrt(self.qp)
        elif how == "one":
            s = torch.ones(x.shape[0] if self.per_channel else 1)
        elif how == "mse":
            if self.per_channel:
                s = torch.stack([self._mse_scale(x[i]) for i in range(x.shape[0])])
            else:
                s = self._mse_scale(x)
        else:
            raise ValueError(how)
        s = s.clamp_min(1e-8).reshape(-1)
        with torch.no_grad():
            self.s.data = s.clone()
            self.initialized.fill_(1)

    def _mse_scale(self, x):
        base = x.abs().max().clamp_min(1e-8) / max(self.qp, 1)
        best, best_e = base, float("inf")
        for f in torch.linspace(0.2, 1.2, 41):
            s = base * f
            e = ((self._q(x, s) - x) ** 2).sum().item()
            if e < best_e:
                best, best_e = s, e
        return best

    def _q(self, x, s):
        return torch.round(torch.clamp(x / s, self.qn, self.qp)) * s

    def forward(self, x):
        if self.mode == "none":
            return x
        if not self.initialized:
            self.calibrate(x, self.init)
        s = self.s
        if self.mode == "lsq" and self.use_gscale:
            g = 1.0 / math.sqrt(x[0].numel() if self.per_channel else x.numel()) / math.sqrt(max(self.qp, 1))
            s = grad_scale(s, g)
        elif self.mode == "fixed":
            s = s.detach()
        if self.per_channel:
            s = s.view(-1, *([1] * (x.dim() - 1)))
        return round_ste(torch.clamp(x / s, self.qn, self.qp)) * s


class QConv(nn.Conv2d):
    def setup(self, bits, mode, per_channel, use_gscale, init, quant_in=True):
        self.wq = Quantizer(bits, True, mode, per_channel, use_gscale, init)
        self.aq = Quantizer(bits, False, mode, False, use_gscale, init if init != "mse" else "max") if quant_in else None
    def forward(self, x):
        if self.aq is not None:
            x = self.aq(x)
        return F.conv2d(x, self.wq(self.weight), self.bias, self.stride, self.padding)


class QLinear(nn.Linear):
    def setup(self, bits, mode, per_channel, use_gscale, init, quant_in=True):
        self.wq = Quantizer(bits, True, mode, per_channel, use_gscale, init)
        self.aq = Quantizer(bits, False, mode, False, use_gscale, init if init != "mse" else "max") if quant_in else None
    def forward(self, x):
        if self.aq is not None:
            x = self.aq(x)
        return F.linear(x, self.wq(self.weight), self.bias)


class Net(nn.Module):
    """8x8 input -> conv16 -> pool -> conv32 -> pool -> fc10. First-layer input stays float (raw pixels)."""

    def __init__(self):
        super().__init__()
        self.c1, self.c2, self.fc = QConv(1, 16, 3, padding=1), QConv(16, 32, 3, padding=1), QLinear(32 * 2 * 2, 10)
        self.layers = [self.c1, self.c2, self.fc]
        for l in self.layers:
            l.setup(8, "none", False, True, "lsq")

    def quantize(self, bits, mode, per_channel=False, use_gscale=True, init="lsq", weights=True, acts=True):
        for i, l in enumerate(self.layers):
            l.setup(bits, mode, per_channel, use_gscale, init, quant_in=(i > 0))
            if not weights:
                l.wq.mode = "none"
            if not acts and l.aq is not None:
                l.aq.mode = "none"

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        return self.fc(x.flatten(1))

    @torch.no_grad()
    def calibrate(self, x, wmode_how, amode_how):
        """Calibrate weight quantizers directly and activation quantizers by a forward pass on x."""
        for l in self.layers:
            if l.wq.mode != "none":
                l.wq.calibrate(l.weight, wmode_how)
        h = x
        for i, l in enumerate(self.layers):
            if i == 2:
                h = h.flatten(1)
            if l.aq is not None and l.aq.mode != "none":
                l.aq.calibrate(h, amode_how)
            h = l(h)
            if i < 2:
                h = F.max_pool2d(F.relu(h), 2)
