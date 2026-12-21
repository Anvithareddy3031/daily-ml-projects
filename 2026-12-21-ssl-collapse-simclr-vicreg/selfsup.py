"""Self-supervised learning on 8x8 digits: SimCLR vs Barlow Twins vs VICReg (losses implemented here)."""
import json, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
torch.set_num_threads(4)

def load(cfg, seed):
    d = load_digits(); X = torch.tensor(d.images / 16.0, dtype=torch.float32).unsqueeze(1); y = d.target
    rng = np.random.RandomState(1000 + seed); p = rng.permutation(len(y))
    te, tr = p[:cfg["n_test"]], p[cfg["n_test"]:]
    return X[tr], y[tr], X[te], y[te]

def augment(x, a, use=("shift", "noise", "erase", "scale"), gen=None):
    B = x.shape[0]; s = a["shift"]
    if "shift" in use:
        xp = F.pad(x, (s, s, s, s)); dx = torch.randint(0, 2*s+1, (B,), generator=gen); dy = torch.randint(0, 2*s+1, (B,), generator=gen)
        ar = torch.arange(8)
        rows = (dy[:, None] + ar[None]); cols = (dx[:, None] + ar[None])
        x = xp[torch.arange(B)[:, None, None], 0, rows[:, :, None], cols[:, None, :]].unsqueeze(1)
    if "scale" in use:
        x = x * (1 + a["scale"] * (2*torch.rand(B, 1, 1, 1, generator=gen) - 1))
    if "erase" in use:
        e = a["erase"]; ey = torch.randint(0, 8-e+1, (B,), generator=gen); ex = torch.randint(0, 8-e+1, (B,), generator=gen)
        ar = torch.arange(8); my = (ar[None] >= ey[:, None]) & (ar[None] < ey[:, None]+e); mx = (ar[None] >= ex[:, None]) & (ar[None] < ex[:, None]+e)
        x = x * (~(my[:, :, None] & mx[:, None, :])).unsqueeze(1).float()
    if "noise" in use:
        x = x + a["noise"] * torch.randn(x.shape, generator=gen)
    return x

class Encoder(nn.Module):
    def __init__(s, emb):
        super().__init__()
        s.c = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(256, emb))
    def forward(s, x): return s.c(x)

def projector(emb, proj, depth=2):
    if depth == 0: return nn.Identity()
    return nn.Sequential(nn.Linear(emb, proj), nn.BatchNorm1d(proj), nn.ReLU(), nn.Linear(proj, proj))

# ---------------- losses ----------------
def nt_xent(z1, z2, tau):
    """SimCLR: L = -1/2N sum_i log exp(s_ij/tau)/sum_{k!=i} exp(s_ik/tau), s = cosine."""
    N = z1.shape[0]; z = F.normalize(torch.cat([z1, z2]), dim=1); sim = z @ z.T / tau
    sim = sim.masked_fill(torch.eye(2*N, dtype=torch.bool), float("-inf"))
    tgt = torch.cat([torch.arange(N, 2*N), torch.arange(0, N)])
    return F.cross_entropy(sim, tgt)

def barlow(z1, z2, lam):
    """Barlow Twins: sum_i (1-C_ii)^2 + lam sum_{i!=j} C_ij^2, C = cross-correlation of batch-standardised embeddings."""
    N = z1.shape[0]; a = (z1 - z1.mean(0)) / (z1.std(0) + 1e-5); b = (z2 - z2.mean(0)) / (z2.std(0) + 1e-5)
    C = a.T @ b / N; on = ((1 - torch.diagonal(C))**2).sum(); off = (C**2).sum() - (torch.diagonal(C)**2).sum()
    return on + lam * off

def vicreg(z1, z2, w):
    """VICReg: w_s MSE(z1,z2) + w_v mean_j relu(1-std_j)^2 (both views) + w_c sum_{i!=j} Cov_ij^2 / d."""
    N, d = z1.shape; inv = F.mse_loss(z1, z2)
    def var(z): return F.relu(1 - torch.sqrt(z.var(0) + 1e-4)).mean()
    def cov(z):
        zc = z - z.mean(0); c = zc.T @ zc / (N - 1); return ((c**2).sum() - (torch.diagonal(c)**2).sum()) / d
    return w["sim"]*inv + w["var"]*(var(z1)+var(z2)) + w["cov"]*(cov(z1)+cov(z2))

def eff_rank(Z):
    """Effective rank exp(H(p)) of normalised singular values of centred embeddings (Roy & Vetterli)."""
    s = torch.linalg.svdvals(Z - Z.mean(0)); p = s / s.sum(); p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))

# ---------------- training ----------------
def pretrain(Xu, cfg, seed, method, batch=None, tau=None, proj_depth=2, use=("shift", "noise", "erase", "scale")):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(cfg["emb"]); proj = projector(cfg["emb"], cfg["proj"], proj_depth)
    params = list(enc.parameters()) + list(proj.parameters()); opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    B = batch or cfg["batch"]; tau = tau or cfg["tau"]; n = len(Xu); steps = cfg["epochs"] * (n // B)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    enc.train(); proj.train()
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(n, generator=gen)
        for i in range(n // B):
            x = Xu[perm[i*B:(i+1)*B]]; v1 = augment(x, cfg["aug"], use, gen); v2 = augment(x, cfg["aug"], use, gen)
            z1, z2 = proj(enc(v1)), proj(enc(v2))
            loss = nt_xent(z1, z2, tau) if method == "simclr" else barlow(z1, z2, cfg["barlow_lambda"]) if method == "barlow" else vicreg(z1, z2, cfg["vicreg"])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return enc

@torch.no_grad()
def feats(enc, X):
    enc.eval(); return enc(X)

def probe(Ftr, ytr, Fte, yte, k, seed):
    """Linear probe with k labels (stratified, class-balanced) on standardised frozen features."""
    rng = np.random.RandomState(seed); idx = np.concatenate([rng.permutation(np.where(ytr == c)[0])[:k // 10] for c in range(10)])
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(((Ftr[idx] - mu) / sd).numpy(), ytr[idx])
    return float(clf.score(((Fte - mu) / sd).numpy(), yte))

def supervised(Xtr, ytr, Xte, yte, k, cfg, seed):
    """Baseline: same encoder + linear head trained from scratch on the k labels (with the same augmentations)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed); rng = np.random.RandomState(seed)
    idx = np.concatenate([rng.permutation(np.where(ytr == c)[0])[:k // 10] for c in range(10)])
    X, y = Xtr[idx], torch.tensor(ytr[idx]); enc = Encoder(cfg["emb"]); head = nn.Linear(cfg["emb"], 10)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=cfg["lr"], weight_decay=1e-4)
    for ep in range(cfg["sup_epochs"]):
        enc.train(); p = torch.randperm(len(X), generator=gen)
        for i in range(0, len(X), 32):
            b = p[i:i+32]
            if len(b) < 2: continue
            loss = F.cross_entropy(head(enc(augment(X[b], cfg["aug"], gen=gen))), y[b]); opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    with torch.no_grad(): return float((head(enc(Xte)).argmax(1).numpy() == yte).mean())

def evaluate(enc, Xtr, ytr, Xte, yte, cfg, seed):
    Ftr, Fte = feats(enc, Xtr), feats(enc, Xte)
    r = {f"acc{k}": probe(Ftr, ytr, Fte, yte, k, seed) for k in cfg["label_budgets"]}
    r["eff_rank"] = eff_rank(Fte); return r

def main(cfg_path="config.json", out="results/results.json"):
    cfg = json.load(open(cfg_path)); res = {}; t0 = time.time()
    def add(name, seed, r): res.setdefault(name, {})[str(seed)] = r; print(name, seed, r, f"{time.time()-t0:.0f}s", flush=True)
    for seed in cfg["seeds"]:
        Xtr, ytr, Xte, yte = load(cfg, seed)
        # baselines
        mu, sd = Xtr.flatten(1).mean(0), Xtr.flatten(1).std(0) + 1e-6
        raw = lambda X: (X.flatten(1) - mu) / sd
        r = {f"acc{k}": probe(raw(Xtr), ytr, raw(Xte), yte, k, seed) for k in cfg["label_budgets"]}; r["eff_rank"] = eff_rank(raw(Xte)); add("raw_pixels", seed, r)
        torch.manual_seed(seed); add("random_encoder", seed, evaluate(Encoder(cfg["emb"]), Xtr, ytr, Xte, yte, cfg, seed))
        r = {f"acc{k}": supervised(Xtr, ytr, Xte, yte, k, cfg, seed) for k in cfg["label_budgets"]}; add("supervised_scratch", seed, r)
        # methods
        for m in ["simclr", "barlow", "vicreg"]:
            add(m, seed, evaluate(pretrain(Xtr, cfg, seed, m), Xtr, ytr, Xte, yte, cfg, seed))
        # ablations
        for m in ["simclr", "vicreg", "barlow"]:
            add(f"{m}_batch{cfg['ablate_batches'][0]}", seed, evaluate(pretrain(Xtr, cfg, seed, m, batch=cfg["ablate_batches"][0]), Xtr, ytr, Xte, yte, cfg, seed))
        add("simclr_no_projector", seed, evaluate(pretrain(Xtr, cfg, seed, "simclr", proj_depth=0), Xtr, ytr, Xte, yte, cfg, seed))
        add("vicreg_no_projector", seed, evaluate(pretrain(Xtr, cfg, seed, "vicreg", proj_depth=0), Xtr, ytr, Xte, yte, cfg, seed))
        add("simclr_tau0.5", seed, evaluate(pretrain(Xtr, cfg, seed, "simclr", tau=0.5), Xtr, ytr, Xte, yte, cfg, seed))
        add("simclr_tau0.05", seed, evaluate(pretrain(Xtr, cfg, seed, "simclr", tau=0.05), Xtr, ytr, Xte, yte, cfg, seed))
        add("vicreg_no_var", seed, evaluate(pretrain(Xtr, cfg | {"vicreg": {**cfg["vicreg"], "var": 0.0}}, seed, "vicreg"), Xtr, ytr, Xte, yte, cfg, seed))
        add("vicreg_no_cov", seed, evaluate(pretrain(Xtr, cfg | {"vicreg": {**cfg["vicreg"], "cov": 0.0}}, seed, "vicreg"), Xtr, ytr, Xte, yte, cfg, seed))
        for drop in ["shift", "noise", "erase", "scale"]:
            use = tuple(u for u in ("shift", "noise", "erase", "scale") if u != drop)
            add(f"simclr_no_{drop}", seed, evaluate(pretrain(Xtr, cfg, seed, "simclr", use=use), Xtr, ytr, Xte, yte, cfg, seed))
            add(f"vicreg_no_{drop}", seed, evaluate(pretrain(Xtr, cfg, seed, "vicreg", use=use), Xtr, ytr, Xte, yte, cfg, seed))
        json.dump(res, open(out, "w"), indent=1)
    json.dump(res, open(out, "w"), indent=1)

if __name__ == "__main__": main(*sys.argv[1:])
