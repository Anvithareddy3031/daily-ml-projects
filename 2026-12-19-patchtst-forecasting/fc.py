"""Patch-based Transformer forecaster (PatchTST-style, own attention) vs linear/naive baselines."""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

# ---------------- synthetic data (clearly synthetic) ----------------
def make_series(seed, C=7, T=6000):
    r = np.random.RandomState(seed); t = np.arange(T)
    env = 1 + 0.5*np.sin(2*np.pi*t/700 + r.rand()*6)          # slow amplitude modulation
    shared = r.randn(T).cumsum()*0.05                         # shared random-walk drift
    out = []
    for c in range(C):
        s = 0
        for p, a in [(24, 1.0), (168, 0.6), (12, 0.3)]:
            s = s + a*r.uniform(.5, 1.5)*np.sin(2*np.pi*t/p + r.rand()*6)
        s = s*env                                             # multiplicative seasonality (non-linear in the inputs)
        lvl = np.repeat(r.randn(T//600+1)*2, 600)[:T]         # level shifts every 600 steps (distribution shift)
        e = np.zeros(T)
        for i in range(1, T): e[i] = 0.7*e[i-1] + 0.3*r.randn()
        out.append(s + lvl + shared*r.uniform(.5, 1.5) + e + 0.1*c)
    return np.stack(out, 1).astype(np.float32)               # (T, C)

def split(x, fr=(.6, .2, .2)):
    n = len(x); a, b = int(n*fr[0]), int(n*(fr[0]+fr[1])); return x[:a], x[a:b], x[b:]

def windows(x, L, H, stride=1):
    idx = np.arange(0, len(x)-L-H+1, stride)
    X = np.stack([x[i:i+L] for i in idx]); Y = np.stack([x[i+L:i+L+H] for i in idx])
    return torch.tensor(X).permute(0, 2, 1).reshape(-1, L), torch.tensor(Y).permute(0, 2, 1).reshape(-1, H)  # channel-independent rows

# ---------------- models ----------------
class RevIN(nn.Module):
    """Instance normalisation of each input window; prediction is de-normalised."""
    def forward(self, x):
        self.m = x.mean(-1, keepdim=True); self.s = x.std(-1, keepdim=True)+1e-5; return (x-self.m)/self.s
    def inv(self, y): return y*self.s+self.m

class MHA(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3*d); s.o = nn.Linear(d, d)
    def forward(s, x):
        B, N, D = x.shape; q, k, v = s.qkv(x).view(B, N, 3, s.h, D//s.h).permute(2, 0, 3, 1, 4)
        a = torch.softmax(q@k.transpose(-1, -2)/math.sqrt(D//s.h), -1)   # scaled dot-product attention
        return s.o((a@v).transpose(1, 2).reshape(B, N, D))

class Block(nn.Module):
    def __init__(s, d, h, p):
        super().__init__(); s.a = MHA(d, h); s.n1 = nn.LayerNorm(d); s.n2 = nn.LayerNorm(d)
        s.f = nn.Sequential(nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d)); s.dp = nn.Dropout(p)
    def forward(s, x):
        x = x+s.dp(s.a(s.n1(x))); return x+s.dp(s.f(s.n2(x)))

class PatchTST(nn.Module):
    def __init__(s, L, H, P=16, S=8, d=64, heads=4, layers=2, drop=0.1, revin=True):
        super().__init__(); s.P, s.S, s.revin = P, S, (RevIN() if revin else None)
        s.N = (L-P)//S+1; s.emb = nn.Linear(P, d); s.pos = nn.Parameter(torch.randn(1, s.N, d)*.02)
        s.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)]); s.head = nn.Linear(s.N*d, H)
    def forward(s, x):
        if s.revin: x = s.revin(x)
        p = x.unfold(-1, s.P, s.S)                                # (B, N, P) patches
        z = s.emb(p)+s.pos
        for b in s.blocks: z = b(z)
        y = s.head(z.flatten(1))
        return s.revin.inv(y) if s.revin else y

class DLinear(nn.Module):
    """Moving-average trend/remainder decomposition + two linear maps (Zeng et al. 2023), own implementation."""
    def __init__(s, L, H, k=25, revin=True):
        super().__init__(); s.k = k; s.t = nn.Linear(L, H); s.r = nn.Linear(L, H); s.revin = RevIN() if revin else None
    def forward(s, x):
        if s.revin: x = s.revin(x)
        pad = torch.cat([x[:, :1].repeat(1, (s.k-1)//2), x, x[:, -1:].repeat(1, (s.k-1)//2)], 1)
        tr = F.avg_pool1d(pad[:, None], s.k, 1)[:, 0]
        y = s.t(tr)+s.r(x-tr)
        return s.revin.inv(y) if s.revin else y

class RevLinear(DLinear):
    def __init__(s, L, H): super().__init__(L, H); s.t = s.r = None; s.lin = nn.Linear(L, H)
    def forward(s, x): return s.revin.inv(s.lin(s.revin(x)))

def seasonal_naive(x, H, period=24):
    reps = math.ceil(H/period); return x[:, -period:].repeat(1, reps)[:, :H]

# ---------------- training ----------------
def train_eval(model, tr, va, te, epochs, lr, bs=256, seed=0):
    torch.manual_seed(seed); mu, sd = tr[0].mean(), tr[0].std()   # global scaling by train stats (applied to all)
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs*math.ceil(len(tr[0])/bs))
    best, state = 1e9, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(tr[0]))
        for i in range(0, len(perm), bs):
            j = perm[i:i+bs]; loss = F.mse_loss(model((tr[0][j]-mu)/sd), (tr[1][j]-mu)/sd)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        v = evaluate(model, va, mu, sd)[0]
        if v < best: best, state = v, {k: x.clone() for k, x in model.state_dict().items()}
    model.load_state_dict(state); return evaluate(model, te, mu, sd), mu, sd

@torch.no_grad()
def evaluate(model, d, mu, sd):
    model.eval(); p = torch.cat([model((d[0][i:i+1024]-mu)/sd) for i in range(0, len(d[0]), 1024)])*sd+mu
    return F.mse_loss(p, d[1]).item(), F.l1_loss(p, d[1]).item()
