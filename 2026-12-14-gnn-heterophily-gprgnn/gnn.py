"""Graph models from scratch (dense adjacency) + CSBM generator."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

def make_csbm(n, C, d, sep, avg_deg, h, seed):
    """Contextual SBM. h = expected fraction of edges that are intra-class."""
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.arange(n) % C)
    mu = rng.normal(size=(C, d)); mu *= sep / np.linalg.norm(mu, axis=1, keepdims=True)
    X = mu[y] + rng.normal(size=(n, d))  # unit-variance noise per dim
    same = (y[:, None] == y[None, :])
    n_in = same.sum(1).mean() - 1; n_out = n - 1 - n_in
    p_in = h * avg_deg / n_in; p_out = (1 - h) * avg_deg / n_out
    P = np.where(same, p_in, p_out)
    U = rng.random((n, n)); A = np.triu(U < P, 1); A = (A | A.T).astype(np.float32)
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y), torch.tensor(A)

def split(y, tf, vf, seed):
    g = torch.Generator().manual_seed(seed); n = len(y); p = torch.randperm(n, generator=g)
    a, b = int(tf * n), int((tf + vf) * n)
    return p[:a], p[a:b], p[b:]

def sym_norm(A):  # D^-1/2 (A+I) D^-1/2
    A = A + torch.eye(len(A)); d = A.sum(1).pow(-0.5)
    return d[:, None] * A * d[None, :]

def sym_norm_noloop(A):
    d = A.sum(1).clamp(min=1).pow(-0.5)
    return d[:, None] * A * d[None, :]

class MLP(nn.Module):
    def __init__(s, i, h, o, p):
        super().__init__(); s.l1 = nn.Linear(i, h); s.l2 = nn.Linear(h, o); s.p = p
    def forward(s, X, A):
        X = F.dropout(X, s.p, s.training); X = F.relu(s.l1(X))
        return s.l2(F.dropout(X, s.p, s.training))

class GCN(nn.Module):
    def __init__(s, i, h, o, p):
        super().__init__(); s.l1 = nn.Linear(i, h); s.l2 = nn.Linear(h, o); s.p = p; s.cache = None
    def forward(s, X, A):
        if s.cache is None: s.cache = sym_norm(A)
        An = s.cache
        X = F.dropout(X, s.p, s.training); X = F.relu(An @ s.l1(X))
        return An @ s.l2(F.dropout(X, s.p, s.training))

class SAGE(nn.Module):
    """Separate self / neighbour-mean weights (ego-neighbour separation)."""
    def __init__(s, i, h, o, p):
        super().__init__(); s.s1 = nn.Linear(i, h); s.n1 = nn.Linear(i, h, bias=False)
        s.s2 = nn.Linear(h, o); s.n2 = nn.Linear(h, o, bias=False); s.p = p; s.cache = None
    def forward(s, X, A):
        if s.cache is None: s.cache = A / A.sum(1, keepdim=True).clamp(min=1)
        M = s.cache
        X = F.dropout(X, s.p, s.training); X = F.relu(s.s1(X) + M @ s.n1(X))
        X = F.dropout(X, s.p, s.training)
        return s.s2(X) + M @ s.n2(X)

class GPRGNN(nn.Module):
    """Generalised PageRank GNN: MLP -> sum_k gamma_k A_hat^k Z.
    gamma learnable (init PPR). mode: 'learned' (free sign), 'fixed' (PPR, frozen),
    'nonneg' (gamma=softplus(raw) >= 0, i.e. low-pass only), 'sign_only' not used."""
    def __init__(s, i, h, o, p, K=8, alpha=0.1, mode="learned"):
        super().__init__(); s.l1 = nn.Linear(i, h); s.l2 = nn.Linear(h, o); s.p = p; s.K = K
        s.mode = mode; s.cache = None
        g = np.array([alpha * (1 - alpha) ** k for k in range(K + 1)]); g[-1] = (1 - alpha) ** K
        g = torch.tensor(g, dtype=torch.float32)
        if mode == "nonneg":  # raw param such that softplus(raw)=g
            s.raw = nn.Parameter(torch.log(torch.expm1(g)))
        elif mode == "fixed": s.register_buffer("g", g)
        else: s.raw = nn.Parameter(g.clone())
    def gamma(s):
        if s.mode == "fixed": return s.g
        if s.mode == "nonneg": return F.softplus(s.raw)
        return s.raw
    def forward(s, X, A):
        if s.cache is None: s.cache = sym_norm(A)
        An = s.cache
        X = F.dropout(X, s.p, s.training); Z = F.relu(s.l1(X))
        Z = s.l2(F.dropout(Z, s.p, s.training)); g = s.gamma()
        out = g[0] * Z; cur = Z
        for k in range(1, s.K + 1):
            cur = An @ cur; out = out + g[k] * cur
        return out

def train_eval(model, X, A, y, idx, cfg, lr_gamma=None):
    tr, va, te = idx
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    best, bs, bad = -1, None, 0
    for ep in range(cfg["epochs"]):
        model.train(); opt.zero_grad()
        F.cross_entropy(model(X, A)[tr], y[tr]).backward(); opt.step()
        model.eval()
        with torch.no_grad(): pred = model(X, A).argmax(1)
        v = (pred[va] == y[va]).float().mean().item()
        if v > best:
            best, bad = v, 0; bs = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]: break
    model.load_state_dict(bs); model.eval()
    with torch.no_grad(): pred = model(X, A).argmax(1)
    return (pred[te] == y[te]).float().mean().item(), best

def build(name, cfg):
    i, h, o, p = cfg["n_feat"], cfg["hidden"], cfg["n_classes"], cfg["dropout"]
    if name == "MLP": return MLP(i, h, o, p)
    if name == "GCN": return GCN(i, h, o, p)
    if name == "SAGE": return SAGE(i, h, o, p)
    if name == "GPR": return GPRGNN(i, h, o, p, cfg["K"], cfg["ppr_alpha"], "learned")
    if name == "GPR-fixedPPR": return GPRGNN(i, h, o, p, cfg["K"], cfg["ppr_alpha"], "fixed")
    if name == "GPR-nonneg": return GPRGNN(i, h, o, p, cfg["K"], cfg["ppr_alpha"], "nonneg")
    if name == "GPR-K2": return GPRGNN(i, h, o, p, 2, cfg["ppr_alpha"], "learned")
    raise ValueError(name)
