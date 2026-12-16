"""DDPM / DDIM implemented from scratch on 2-D toy data (PyTorch, CPU)."""
import math
import numpy as np
import torch
import torch.nn as nn


# ---------------- data (own synthetic generators) ----------------
def make_data(name, n, rng):
    if name == "ring8":  # 8 gaussians on a circle
        k = rng.integers(0, 8, n)
        ang = 2 * np.pi * k / 8
        x = np.stack([2 * np.cos(ang), 2 * np.sin(ang)], 1) + 0.12 * rng.standard_normal((n, 2))
    elif name == "spiral":  # two-arm spiral
        t = np.sqrt(rng.uniform(0.05, 1, n)) * 3 * np.pi
        s = rng.integers(0, 2, n) * 2 - 1
        x = np.stack([s * t * np.cos(t), s * t * np.sin(t)], 1) / 4.0 + 0.08 * rng.standard_normal((n, 2))
    elif name == "checker":  # 4x4 checkerboard on [-2,2]^2
        out = []
        while sum(len(o) for o in out) < n:
            p = rng.uniform(-2, 2, (4 * n, 2))
            keep = (np.floor(p[:, 0]).astype(int) + np.floor(p[:, 1]).astype(int)) % 2 == 0
            out.append(p[keep])
        x = np.concatenate(out)[:n]
    else:
        raise ValueError(name)
    return x.astype(np.float32)


# ---------------- noise schedules ----------------
def make_alpha_bar(T, kind):
    if kind == "linear":
        betas = np.linspace(1e-4, 0.1, T)
        ab = np.cumprod(1 - betas)
    elif kind in ("cosine", "cosine_floor"):
        s = 0.008
        f = lambda t: math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
        ab = np.array([f(t) / f(0) for t in range(1, T + 1)])
        ab = np.clip(ab, 0.007 if kind == "cosine_floor" else 1e-5, 0.9999)  # floor = same final SNR as the linear schedule
    else:
        raise ValueError(kind)
    return torch.tensor(ab, dtype=torch.float32)  # alpha_bar_1..T (index 0 -> step 1)


# ---------------- model ----------------
class TimeMLP(nn.Module):
    def __init__(self, hidden=128, temb=32):
        super().__init__()
        self.temb = temb
        self.net = nn.Sequential(
            nn.Linear(2 + temb, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2))

    def embed(self, t):  # t in [0,1]
        half = self.temb // 2
        freqs = torch.exp(torch.linspace(0, math.log(1000), half))
        a = t[:, None] * freqs[None]
        return torch.cat([a.sin(), a.cos()], 1)

    def forward(self, x, t):
        return self.net(torch.cat([x, self.embed(t)], 1))


class Diffusion:
    """pred='eps' (noise) or 'x0' (clean-sample) parameterisation; both convert to eps for sampling."""

    def __init__(self, T=100, schedule="cosine", pred="eps"):
        self.T, self.pred = T, pred
        self.ab = make_alpha_bar(T, schedule)
        # the model sees t/T in [0,1]; ab[i] is alpha_bar at step i+1

    def loss(self, model, x0):
        b = x0.shape[0]
        idx = torch.randint(0, self.T, (b,))
        ab = self.ab[idx][:, None]
        eps = torch.randn_like(x0)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        out = model(xt, (idx + 1).float() / self.T)
        target = eps if self.pred == "eps" else x0
        return ((out - target) ** 2).mean()

    def eps_x0(self, model, xt, i):
        ab = self.ab[i]
        t = torch.full((xt.shape[0],), (i + 1) / self.T)
        out = model(xt, t)
        if self.pred == "eps":
            eps = out
            x0 = (xt - (1 - ab).sqrt() * eps) / ab.sqrt()
        else:
            x0 = out
            eps = (xt - ab.sqrt() * x0) / (1 - ab).sqrt()
        return eps, x0

    @torch.no_grad()
    def sample_ddpm(self, model, n, gen=None):
        """Ancestral sampling over all T steps (posterior variance beta_tilde)."""
        x = torch.randn(n, 2, generator=gen)
        for i in range(self.T - 1, -1, -1):
            ab = self.ab[i]
            ab_prev = self.ab[i - 1] if i > 0 else torch.tensor(1.0)
            eps, x0 = self.eps_x0(model, x, i)
            x0 = x0.clamp(-6, 6)
            alpha_t = ab / ab_prev
            beta_t = 1 - alpha_t
            mean = (ab_prev.sqrt() * beta_t / (1 - ab)) * x0 + (alpha_t.sqrt() * (1 - ab_prev) / (1 - ab)) * x
            var = beta_t * (1 - ab_prev) / (1 - ab)
            x = mean + (var.sqrt() * torch.randn(x.shape, generator=gen) if i > 0 else 0)
        return x

    @torch.no_grad()
    def sample_ddim(self, model, n, steps, eta=0.0, gen=None):
        """DDIM (Song et al. 2021) on a uniform sub-sequence of `steps` timesteps."""
        taus = np.linspace(self.T - 1, 0, steps).round().astype(int)
        x = torch.randn(n, 2, generator=gen)
        for j, i in enumerate(taus):
            ab = self.ab[i]
            ab_prev = self.ab[taus[j + 1]] if j + 1 < len(taus) else torch.tensor(1.0)
            eps, x0 = self.eps_x0(model, x, int(i))
            x0 = x0.clamp(-6, 6)
            eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
            sigma = eta * ((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev)).clamp(min=0).sqrt()
            dir_xt = (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            x = ab_prev.sqrt() * x0 + dir_xt
            if eta > 0 and j + 1 < len(taus):
                x = x + sigma * torch.randn(x.shape, generator=gen)
        return x


def train(data, cfg, seed, schedule="cosine", pred="eps", ema=True):
    torch.manual_seed(seed)
    model = TimeMLP(cfg["hidden"])
    ema_model = TimeMLP(cfg["hidden"])
    ema_model.load_state_dict(model.state_dict())
    diff = Diffusion(cfg["T"], schedule, pred)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["train_steps"])
    X = torch.tensor(data)
    for step in range(cfg["train_steps"]):
        xb = X[torch.randint(0, len(X), (cfg["batch"],))]
        loss = diff.loss(model, xb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for pe, p in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(cfg["ema_decay"]).add_(p, alpha=1 - cfg["ema_decay"])
    final = ema_model if ema else model
    final.eval()
    return final, diff, float(loss.detach())
