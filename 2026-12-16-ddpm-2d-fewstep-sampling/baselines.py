import numpy as np
from sklearn.mixture import GaussianMixture


def gmm_sample(train, n, k, seed):
    g = GaussianMixture(k, covariance_type="full", n_init=2, random_state=seed, reg_covar=1e-4).fit(train)
    return g.sample(n)[0].astype(np.float32)


def kde_sample(train, n, seed, bandwidths=(0.03, 0.06, 0.1, 0.2, 0.4)):
    """Gaussian KDE; bandwidth chosen by held-out log-likelihood (own implementation)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train)); tr, va = train[perm[: len(train) * 3 // 4]], train[perm[len(train) * 3 // 4:]]
    best, bh = -np.inf, None
    for h in bandwidths:
        d = ((va[:, None] - tr[None]) ** 2).sum(-1)
        ll = np.log(np.exp(-d / (2 * h * h)).mean(1) / (2 * np.pi * h * h) + 1e-300).mean()
        if ll > best: best, bh = ll, h
    idx = rng.integers(0, len(train), n)
    return (train[idx] + bh * rng.standard_normal((n, 2))).astype(np.float32), bh
