"""Neural temporal point processes: history encoder + inter-event-time decoder.

The model factorises p(t_1..t_N) = prod_i p(tau_i | h_{i-1}), tau_i = t_i - t_{i-1}.
Decoders return log p(tau) and Lambda(tau) = -log S(tau) in closed form.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ decoders
def const_hazard(params, tau):
    """lambda(tau) = exp(a)."""
    lam = torch.exp(params[..., 0].clamp(-10, 10))
    comp = lam * tau
    return torch.log(lam) - comp, comp


def gompertz(params, tau):
    """RMTPP hazard lambda(tau) = exp(a + b*tau)."""
    a = params[..., 0].clamp(-10, 10)
    b = params[..., 1].clamp(-5, 5)
    small = b.abs() < 1e-4
    safe_b = torch.where(small, torch.ones_like(b), b)
    integ = torch.where(small, tau * (1 + 0.5 * b * tau),
                        torch.expm1((safe_b * tau).clamp(max=30.0)) / safe_b)
    comp = torch.exp(a) * integ
    return a + b * tau - comp, comp


def lognormal_mixture(params, tau):
    """log tau ~ sum_k w_k N(mu_k, s_k^2). params has size 3K."""
    logit, mu, log_s = params.chunk(3, dim=-1)
    logw = F.log_softmax(logit, dim=-1)
    log_s = log_s.clamp(-5.0, 3.0)
    log_tau = torch.log(tau).unsqueeze(-1)
    z = (log_tau - mu) * torch.exp(-log_s)
    logpdf = torch.logsumexp(
        logw - 0.5 * z * z - log_s - 0.5 * math.log(2 * math.pi), dim=-1)
    logpdf = logpdf - log_tau.squeeze(-1)             # change of variables
    log_surv = torch.logsumexp(logw + torch.special.log_ndtr(-z), dim=-1)
    return logpdf, -log_surv


# ------------------------------------------------------------------ encoders
class CausalBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q, k, v = (a.view(B, T, self.heads, D // self.heads).transpose(1, 2)
                   for a in (q, k, v))
        att = q @ k.transpose(-1, -2) / math.sqrt(D // self.heads)
        mask = torch.ones(T, T, dtype=torch.bool).triu(1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        x = x + self.out((att @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.n2(x))


def time_encoding(t, d):
    """Sinusoidal encoding of continuous event time (periods 0.5 to 500)."""
    periods = torch.logspace(math.log10(0.5), math.log10(500.0), d // 2)
    ang = 2 * math.pi * t.unsqueeze(-1) / periods
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class TPP(nn.Module):
    """encoder in {none, last, window, gru, attn, attnpos}; decoder in {const, gompertz, ln}."""

    def __init__(self, encoder, decoder, hidden, mixtures, log_mean, log_std,
                 mean_gap, clock=False, window=5):
        super().__init__()
        self.encoder, self.decoder, self.clock = encoder, decoder, clock
        self.window = 1 if encoder == "last" else window
        self.log_mean, self.log_std, self.mean_gap = log_mean, log_std, mean_gap
        n_in = 3 + (1 if clock else 0)        # log gap, gap, is-event flag, (drift)
        if encoder == "gru":
            self.rnn = nn.GRU(n_in, hidden, batch_first=True)
        elif encoder in ("attn", "attnpos"):
            self.inp = nn.Linear(n_in, hidden)
            self.blocks = nn.ModuleList([CausalBlock(hidden, 2) for _ in range(2)])
        elif encoder in ("last", "window"):
            self.mlp = nn.Sequential(nn.Linear(n_in * self.window, hidden), nn.Tanh(),
                                     nn.Linear(hidden, hidden), nn.Tanh())
        elif encoder == "none":
            self.ctx = nn.Parameter(torch.zeros(hidden))
        else:
            raise ValueError(encoder)
        n_out = {"const": 1, "gompertz": 2, "ln": 3 * (mixtures or 1)}[decoder]
        self.head = nn.Linear(hidden, n_out)
        with torch.no_grad():
            self.head.weight *= 0.1
            if decoder == "ln":               # spread component means over the data
                k = mixtures
                self.head.bias.zero_()
                if k > 1:
                    self.head.bias[k:2 * k] = torch.linspace(-1.5, 1.5, k)

    def features(self, gaps):
        """Row j describes event j (row 0 is a start token), for j = 0..N-1."""
        B, N = gaps.shape
        z = (torch.log(gaps) - self.log_mean) / self.log_std
        cols = [z, gaps / self.mean_gap, torch.ones_like(gaps)]
        if self.clock:                        # how far the clock runs ahead of the count
            idx = torch.arange(1, N + 1, dtype=gaps.dtype)
            cols.append((gaps.cumsum(1) / self.mean_gap - idx) / 5.0)
        x = torch.stack(cols, dim=-1)[:, :-1]
        return torch.cat([x.new_zeros(B, 1, x.shape[-1]), x], dim=1)

    def context(self, gaps):
        """h[:, i] depends only on gaps[:, :i] (strictly before event i)."""
        B, N = gaps.shape
        if self.encoder == "none":
            return self.ctx.expand(B, N, -1)
        x = self.features(gaps)
        if self.encoder == "gru":
            return self.rnn(x)[0]
        if self.encoder in ("attn", "attnpos"):
            h = self.inp(x)
            start = torch.cat([gaps.new_zeros(B, 1), gaps.cumsum(1)[:, :-1]], dim=1)
            if self.encoder == "attnpos":       # encode the event index, not the time
                start = torch.arange(N, dtype=gaps.dtype).expand(B, N)
            h = h + time_encoding(start, h.shape[-1])
            for blk in self.blocks:
                h = blk(h)
            return h
        pad = x.new_zeros(B, self.window - 1, x.shape[-1])
        w = torch.cat([pad, x], dim=1).unfold(1, self.window, 1)
        return self.mlp(w.reshape(B, N, -1))

    def params(self, gaps):
        return self.head(self.context(gaps))

    def forward(self, gaps):
        """Per-event log-likelihood and compensator, both (B, N)."""
        p = self.params(gaps)
        if self.decoder == "ln":
            # mixture lives on standardised log-gaps; shift back to raw log-gaps
            logit, mu, log_s = p.chunk(3, dim=-1)
            p = torch.cat([logit, mu * self.log_std + self.log_mean,
                           log_s + math.log(self.log_std)], dim=-1)
            return lognormal_mixture(p, gaps)
        fn = const_hazard if self.decoder == "const" else gompertz
        ll, comp = fn(p, gaps / self.mean_gap)        # unit-mean time scale
        return ll - math.log(self.mean_gap), comp
