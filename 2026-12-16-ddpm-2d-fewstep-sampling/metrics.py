import numpy as np


def mmd2(x, y, bandwidths=(0.1, 0.3, 1.0)):
    """Unbiased multi-bandwidth RBF MMD^2."""
    def k(a, b):
        d = ((a[:, None] - b[None]) ** 2).sum(-1)
        return sum(np.exp(-d / (2 * h * h)) for h in bandwidths)
    n, m = len(x), len(y)
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    return ((kxx.sum() - np.trace(kxx)) / (n * (n - 1))
            + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())


def sliced_w2(x, y, n_proj=100, seed=0):
    """Sliced 2-Wasserstein (sqrt of mean squared 1-D W2); needs len(x)==len(y)."""
    rng = np.random.default_rng(seed)
    m = min(len(x), len(y))
    x, y = x[:m], y[:m]
    th = rng.standard_normal((n_proj, 2)); th /= np.linalg.norm(th, axis=1, keepdims=True)
    px, py = np.sort(x @ th.T, 0), np.sort(y @ th.T, 0)
    return float(np.sqrt(((px - py) ** 2).mean()))
