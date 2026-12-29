"""CATE estimators written from scratch on top of torch autograd.

CFR (Shalit, Johansson and Sontag, 2017): shared representation phi, one outcome head
per arm, and loss = weighted factual error + alpha * IPM(phi(treated), phi(control)).
"""
import math

import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------- IPMs
def mmd_linear(a, b):
    """Euclidean distance between the two representation means."""
    return torch.sqrt(((a.mean(0) - b.mean(0)) ** 2).sum() + 1e-12)


def mmd_rbf(a, b):
    """Biased RBF-kernel MMD^2; bandwidth = median squared distance (no gradient)."""
    z = torch.cat([a, b])
    d2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    bw = d2.detach().median().clamp_min(1e-6)
    K = torch.exp(-d2 / bw)
    n = len(a)
    return K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()


def wasserstein(a, b, eps=0.1, iters=10):
    """Entropy-regularised Wasserstein-1 via log-domain Sinkhorn; plan held fixed for gradients."""
    C = torch.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1) + 1e-12)
    with torch.no_grad():
        lam = eps * C.mean().clamp_min(1e-6)
        K = -C / lam
        la, lb = -math.log(len(a)), -math.log(len(b))
        f, g = torch.zeros(len(a)), torch.zeros(len(b))
        for _ in range(iters):
            f = la - torch.logsumexp(K + g[None, :], 1)
            g = lb - torch.logsumexp(K + f[:, None], 0)
        P = torch.exp(K + f[:, None] + g[None, :])
    return (P * C).sum()


IPMS = {"linear": mmd_linear, "rbf": mmd_rbf, "wass": wasserstein}


# ---------------------------------------------------------------- networks
def mlp(sizes, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class TwoHead(nn.Module):
    def __init__(self, d, rep=64, head=32, normalise=True):
        super().__init__()
        self.body = mlp([d, rep, rep], last_act=True)
        self.h0 = mlp([rep, head, head, 1])
        self.h1 = mlp([rep, head, head, 1])
        self.normalise = normalise

    def phi(self, x):
        r = self.body(x)
        # Without this the net can shrink phi to make any IPM small.
        return r / r.norm(dim=1, keepdim=True).clamp_min(1e-6) if self.normalise else r

    def forward(self, x):
        r = self.phi(x)
        return self.h0(r).squeeze(-1), self.h1(r).squeeze(-1)


def train_loop(model, loss_fn, val_fn, n, cfg):
    """Minibatch AdamW; keeps the weights with the best factual validation score."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, state = math.inf, None
    for _ in range(cfg["epochs"]):
        for idx in torch.randperm(n).split(cfg["batch"]):
            if len(idx) < 16:
                continue
            opt.zero_grad()
            loss_fn(idx).backward()
            opt.step()
        with torch.no_grad():
            v = float(val_fn())
        if v < best:
            best, state = v, {k: p.clone() for k, p in model.state_dict().items()}
    model.load_state_dict(state)
    return best


def split_idx(n, frac, seed):
    perm = np.random.default_rng([seed, 7]).permutation(n)
    k = int(round(n * frac))
    return perm[k:], perm[:k]


def tensors(data, idx=None):
    idx = slice(None) if idx is None else idx
    return tuple(torch.tensor(data[k][idx], dtype=torch.float32) for k in ("X", "t", "y"))


# ---------------------------------------------------------------- estimators
def fit_cfr(train, test, cfg, seed, alpha=0.0, ipm="wass", normalise=True, weighting="marginal"):
    """alpha = 0 is TARNet. weighting: marginal (CFR paper), none, or ipw (estimated propensity)."""
    torch.manual_seed(seed)
    tr, va = split_idx(len(train["y"]), cfg["val_frac"], seed)
    X, t, y = tensors(train, tr)
    Xv, tv, yv = tensors(train, va)
    ym, ys = y.mean(), y.std()
    z, zv = (y - ym) / ys, (yv - ym) / ys
    u = t.mean()

    def weights(tt, xx):
        if weighting == "none":
            return torch.ones_like(tt)
        if weighting == "ipw":
            e = torch.tensor(logistic_fit(X.numpy(), t.numpy(), xx.numpy()), dtype=torch.float32)
        else:
            e = torch.full_like(tt, float(u))
        e = e.clamp(0.05, 0.95)
        return tt * u / e + (1 - tt) * (1 - u) / (1 - e) if weighting == "ipw" else \
            tt / (2 * e) + (1 - tt) / (2 * (1 - e))

    w, wv = weights(t, X), weights(tv, Xv)
    model = TwoHead(X.shape[1], cfg["rep_width"], cfg["head_width"], normalise)
    dist = IPMS[ipm]
    kw = {"eps": cfg["sinkhorn_eps"], "iters": cfg["sinkhorn_iters"]} if ipm == "wass" else {}

    def loss(idx):
        r = model.phi(X[idx])
        ti = t[idx]
        pred = torch.where(ti > 0.5, model.h1(r).squeeze(-1), model.h0(r).squeeze(-1))
        L = (w[idx] * (pred - z[idx]) ** 2).mean()
        n1 = int(ti.sum())
        if alpha > 0 and 2 <= n1 <= len(idx) - 2:
            L = L + alpha * dist(r[ti > 0.5], r[ti <= 0.5], **kw)
        return L

    def val():
        p0, p1 = model(Xv)
        return (wv * (torch.where(tv > 0.5, p1, p0) - zv) ** 2).mean()

    best_val = train_loop(model, loss, val, len(y), cfg)
    with torch.no_grad():
        Xt = torch.tensor(test["X"], dtype=torch.float32)
        p0, p1 = model(Xt)
        # Can a linear probe still tell the arms apart from phi? (fit on train, scored on test)
        prob = logistic_fit(model.phi(X).numpy(), t.numpy(), model.phi(Xt).numpy(), lam=1e-2)
    probe_auc = auc(prob, test["t"])
    return ((p1 - p0) * ys).numpy(), {"val": best_val, "probe_auc": probe_auc}


def fit_regressor(X, y, cfg, seed):
    """Plain MLP regression (same total depth and width as one TARNet arm)."""
    torch.manual_seed(seed)
    tr, va = split_idx(len(y), cfg["val_frac"], seed)
    X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    ym, ys = y[tr].mean(), y[tr].std()
    z = (y - ym) / ys
    h, g = cfg["rep_width"], cfg["head_width"]
    net = mlp([X.shape[1], h, h, g, g, 1])
    train_loop(net, lambda i: ((net(X[tr][i]).squeeze(-1) - z[tr][i]) ** 2).mean(),
               lambda: ((net(X[va]).squeeze(-1) - z[va]) ** 2).mean(), len(tr), cfg)

    def predict(Xn):
        with torch.no_grad():
            return (net(torch.tensor(Xn, dtype=torch.float32)).squeeze(-1) * ys + ym).numpy()

    return predict


def s_learner(train, test, cfg, seed):
    f = fit_regressor(np.column_stack([train["X"], train["t"]]), train["y"], cfg, seed)
    n = len(test["y"])
    return (f(np.column_stack([test["X"], np.ones(n)])) - f(np.column_stack([test["X"], np.zeros(n)])))


def t_learner(train, test, cfg, seed):
    X, t, y = train["X"], train["t"], train["y"]
    f1 = fit_regressor(X[t == 1], y[t == 1], cfg, seed)
    f0 = fit_regressor(X[t == 0], y[t == 0], cfg, seed + 1)
    return f1(test["X"]) - f0(test["X"])


def dr_learner(train, test, cfg, seed, folds=2, clip=0.05):
    """Cross-fitted doubly robust pseudo-outcome regressed on X (Kennedy, 2020)."""
    X, t, y = train["X"], train["t"], train["y"]
    fold = np.random.default_rng([seed, 9]).permutation(len(y)) % folds
    pseudo = np.empty(len(y))
    for k in range(folds):
        a, b = fold != k, fold == k
        f1 = fit_regressor(X[a & (t == 1)], y[a & (t == 1)], cfg, seed + 10 * k)
        f0 = fit_regressor(X[a & (t == 0)], y[a & (t == 0)], cfg, seed + 10 * k + 1)
        e = np.clip(logistic_fit(X[a], t[a], X[b]), clip, 1 - clip)
        m1, m0 = f1(X[b]), f0(X[b])
        pseudo[b] = m1 - m0 + t[b] * (y[b] - m1) / e - (1 - t[b]) * (y[b] - m0) / (1 - e)
    return fit_regressor(X, pseudo, cfg, seed + 99)(test["X"])


def logistic_fit(X, t, Xnew, lam=1.0, iters=25):
    """L2 logistic regression by Newton's method."""
    A = np.column_stack([np.ones(len(X)), X]).astype(np.float64)
    pen = lam * np.eye(A.shape[1])
    pen[0, 0] = 0
    b = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        H = (A * (p * (1 - p))[:, None]).T @ A + pen + 1e-8 * np.eye(len(b))
        b += np.linalg.solve(H, A.T @ (t - p) - pen @ b)
    B = np.column_stack([np.ones(len(Xnew)), Xnew])
    return 1 / (1 + np.exp(-np.clip(B @ b, -30, 30)))


def ridge_t_learner(train, test, lam=1.0):
    X, t, y = train["X"], train["t"], train["y"]
    preds = []
    for arm in (1, 0):
        A = np.column_stack([np.ones((t == arm).sum()), X[t == arm]])
        pen = lam * np.eye(A.shape[1])
        pen[0, 0] = 0
        beta = np.linalg.solve(A.T @ A + pen, A.T @ y[t == arm])
        preds.append(np.column_stack([np.ones(len(test["X"])), test["X"]]) @ beta)
    return preds[0] - preds[1]


def diff_in_means(train, test):
    t, y = train["t"], train["y"]
    return np.full(len(test["y"]), y[t == 1].mean() - y[t == 0].mean())


def auc(score, label):
    """Area under the ROC curve from ranks (scores are continuous, so ties are negligible)."""
    rank = np.empty(len(score))
    rank[np.argsort(score)] = np.arange(1, len(score) + 1)
    n1 = int(np.sum(label == 1))
    return float((rank[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(score) - n1)))


def pehe(tau_hat, tau):
    return float(np.sqrt(np.mean((np.asarray(tau_hat) - tau) ** 2)))


def ate_error(tau_hat, tau):
    return float(abs(np.mean(tau_hat) - np.mean(tau)))
