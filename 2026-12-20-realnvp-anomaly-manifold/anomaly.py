"""RealNVP density-based anomaly detection vs classical/AE baselines on a synthetic curved manifold."""
import json, sys, time
import numpy as np, torch, torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, average_precision_score

# ---------------- data ----------------
def make_dataset(seed, cfg):
    """Fixed manifold per seed. Anomaly types: shuffle2, offset, cluster (see below)."""
    rng = np.random.default_rng(seed)
    d, l = cfg["dim"], cfg["latent_dim"]
    W1 = rng.standard_normal((l, 16)) * 1.5; b1 = rng.standard_normal(16)
    W2 = rng.standard_normal((16, d)) / 2
    def gen(n):
        z = rng.uniform(-1, 1, (n, l))
        h = np.tanh(z @ W1 + b1)
        return h @ W2 + 0.5 * z @ W1[:, :d] + cfg["noise"] * rng.standard_normal((n, d))
    tr, va, tn = gen(cfg["n_train"]), gen(cfg["n_val"]), gen(cfg["n_test_normal"])
    mu, sd = tr.mean(0), tr.std(0)
    na = cfg["n_test_anom"]
    base = gen(na)
    # shuffle2: two random columns replaced by values from other samples (marginals preserved, dependencies broken)
    shuf = base.copy()
    for _ in range(1):
        cols = rng.choice(d, 2, replace=False)
        for c in cols: shuf[:, c] = gen(na * 2)[rng.permutation(na * 2)[:na], c]
    # offset: on-manifold sample pushed by a fixed-norm random direction (norm = cfg["offset"] in standardized units)
    dirs = rng.standard_normal((na, d)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    off = base + cfg["offset"] * sd * dirs
    # cluster: tight cluster centred at a random on-manifold point displaced by 1 sd-unit norm (a hidden sub-population)
    c0 = gen(1)[0] + 1.0 * sd * (lambda v: v / np.linalg.norm(v))(rng.standard_normal(d)) * np.sqrt(d) / 2
    clus = c0 + 0.1 * sd * rng.standard_normal((na, d))
    z = lambda a: ((a - mu) / sd).astype(np.float32)
    return dict(train=z(tr), val=z(va), test_normal=z(tn),
                anom={"shuffle2": z(shuf), "offset": z(off), "cluster": z(clus)})

# ---------------- RealNVP ----------------
class Coupling(nn.Module):
    def __init__(self, d, hidden, mask, affine=True, clamp=True):
        super().__init__()
        self.register_buffer("mask", mask)
        self.affine, self.clamp = affine, clamp
        out = 2 * d if affine else d
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        self.d = d
    def forward(self, x):  # x -> z, returns logdet
        xm = x * self.mask
        o = self.net(xm)
        if self.affine:
            s, t = o[:, :self.d], o[:, self.d:]
            if self.clamp: s = 2.0 * torch.tanh(s / 2.0)
        else:
            s, t = torch.zeros_like(x), o
        s = s * (1 - self.mask); t = t * (1 - self.mask)
        return xm + (1 - self.mask) * (x * torch.exp(s) + t), s.sum(1)
    def inverse(self, z):
        zm = z * self.mask
        o = self.net(zm)
        if self.affine:
            s, t = o[:, :self.d], o[:, self.d:]
            if self.clamp: s = 2.0 * torch.tanh(s / 2.0)
        else:
            s, t = torch.zeros_like(z), o
        s = s * (1 - self.mask); t = t * (1 - self.mask)
        return zm + (1 - self.mask) * ((z - t) * torch.exp(-s))

class RealNVP(nn.Module):
    def __init__(self, d, layers=6, hidden=64, affine=True, clamp=True, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.d = d; mods = []
        for i in range(layers):
            perm = torch.randperm(d, generator=g)
            mask = torch.zeros(d); mask[perm[: d // 2]] = 1.0  # random half per layer
            if i % 2 == 1: mask = 1 - mask  # complementary to previous only in alternation pattern
            mods.append(Coupling(d, hidden, mask, affine, clamp))
        self.layers = nn.ModuleList(mods)
    def log_prob(self, x):
        ld = torch.zeros(x.shape[0])
        for l in self.layers:
            x, d_ = l(x); ld = ld + d_
        return -0.5 * (x ** 2).sum(1) - 0.5 * self.d * np.log(2 * np.pi) + ld
    def inverse(self, z):
        for l in reversed(self.layers): z = l.inverse(z)
        return z

def train_flow(Xtr, Xva, fc, seed, **kw):
    torch.manual_seed(seed)
    m = RealNVP(Xtr.shape[1], fc["layers"], fc["hidden"], seed=seed, **kw)
    opt = torch.optim.AdamW(m.parameters(), lr=fc["lr"], weight_decay=fc["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, fc["epochs"])
    X = torch.tensor(Xtr); V = torch.tensor(Xva); best, bs = 1e9, None
    for ep in range(fc["epochs"]):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), fc["batch"]):
            xb = X[perm[i:i + fc["batch"]]]
            xb = xb + fc["input_noise"] * torch.randn_like(xb)
            loss = -m.log_prob(xb).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        sched.step()
        with torch.no_grad(): vl = -m.log_prob(V).mean().item()
        if vl < best: best, bs = vl, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(bs); m.eval()
    return m

def flow_score(m, X):
    with torch.no_grad(): return -m.log_prob(torch.tensor(X)).numpy()

# ---------------- baselines ----------------
def maha_fit(Xtr):
    mu = Xtr.mean(0); P = np.linalg.inv(np.cov(Xtr.T) + 1e-6 * np.eye(Xtr.shape[1]))
    return lambda X: np.einsum("ij,jk,ik->i", X - mu, P, X - mu)

def knn_fit(Xtr, k):
    nn_ = NearestNeighbors(n_neighbors=k).fit(Xtr)
    return lambda X: nn_.kneighbors(X)[0][:, -1]

def iforest_fit(Xtr, seed):
    f = IsolationForest(n_estimators=300, random_state=seed).fit(Xtr)
    return lambda X: -f.score_samples(X)

def gmm_fit(Xtr, k, seed):
    g = GaussianMixture(k, covariance_type="full", random_state=seed, reg_covar=1e-3).fit(Xtr)
    return lambda X: -g.score_samples(X)

def ae_fit(Xtr, Xva, ac, seed):
    torch.manual_seed(seed); d = Xtr.shape[1]
    net = nn.Sequential(nn.Linear(d, ac["hidden"]), nn.Tanh(), nn.Linear(ac["hidden"], ac["bottleneck"]),
                        nn.Linear(ac["bottleneck"], ac["hidden"]), nn.Tanh(), nn.Linear(ac["hidden"], d))
    opt = torch.optim.Adam(net.parameters(), lr=ac["lr"]); X = torch.tensor(Xtr); V = torch.tensor(Xva)
    best, bs = 1e9, None
    for ep in range(ac["epochs"]):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), ac["batch"]):
            xb = X[perm[i:i + ac["batch"]]]; loss = ((net(xb) - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): vl = ((net(V) - V) ** 2).mean().item()
        if vl < best: best, bs = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(bs)
    def sc(Xn):
        with torch.no_grad(): x = torch.tensor(Xn); return ((net(x) - x) ** 2).sum(1).numpy()
    return sc

# ---------------- evaluation ----------------
def _fin(s):
    """Non-finite scores (flow overflow) are treated as maximally anomalous; count is reported."""
    s = np.asarray(s, dtype=np.float64); bad = ~np.isfinite(s)
    return np.where(bad, 1e30, s), int(bad.sum())

def evaluate(score_fn, data):
    sn, nb = _fin(score_fn(data["test_normal"])); out = {}
    for name, A in data["anom"].items():
        sa, nb2 = _fin(score_fn(A)); y = np.r_[np.zeros(len(sn)), np.ones(len(sa))]; s = np.r_[sn, sa]
        out[name] = {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s)), "nonfinite": nb + nb2}
    return out

def run_seed(seed, cfg, ablations=True):
    data = make_dataset(seed, cfg); tr, va = data["train"], data["val"]; res = {}
    res["Mahalanobis"] = evaluate(maha_fit(tr), data)
    res["kNN(k=10)"] = evaluate(knn_fit(tr, cfg["knn_k"]), data)
    res["IsolationForest"] = evaluate(iforest_fit(tr, seed), data)
    res["GMM(8)"] = evaluate(gmm_fit(tr, cfg["gmm_components"], seed), data)
    res["Autoencoder(bn=3)"] = evaluate(ae_fit(tr, va, cfg["ae"], seed), data)
    m = train_flow(tr, va, cfg["flow"], seed); res["RealNVP (full)"] = evaluate(lambda X: flow_score(m, X), data)
    if ablations:
        for name, kw, fo in [("abl: 2 layers", {}, {"layers": 2}), ("abl: no scale (NICE, additive)", {"affine": False}, {}),
                             ("abl: no s-clamp", {"clamp": False}, {}), ("abl: no input noise", {}, {"input_noise": 0.0})]:
            fc = {**cfg["flow"], **fo}; mm = train_flow(tr, va, fc, seed, **kw)
            res[name] = evaluate(lambda X, mm=mm: flow_score(mm, X), data)
    return res

if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "config.json")); torch.set_num_threads(4)
    allr = {}
    for s in cfg["seeds"]:
        t = time.time(); allr[s] = run_seed(s, cfg); print("seed", s, f"{time.time()-t:.0f}s", flush=True)
    json.dump(allr, open("results/raw.json", "w"), indent=1)
