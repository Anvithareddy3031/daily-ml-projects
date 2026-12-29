"""Synthetic observational data with known individual treatment effects.

Each seed draws a new data-generating process (new coefficients), so spread across
seeds covers both sampling noise and variation between problems.
kappa controls selection bias: propensity = sigmoid(kappa * s(x)); kappa = 0 is a
randomised trial, large kappa means poor overlap.
"""
import numpy as np


def make_dgp(seed, d=20):
    rng = np.random.default_rng([seed, 1])
    W = rng.normal(size=(6, d)) / np.sqrt(d) * 1.5   # features of the baseline outcome
    a = rng.normal(size=6)
    b = rng.normal(size=d) / np.sqrt(d)              # linear part of baseline outcome
    v = rng.normal(size=d) / np.sqrt(d) * 1.5        # effect modifier direction
    j, k = rng.choice(d, 2, replace=False)           # effect interaction
    z = rng.normal(size=d) / np.sqrt(d)              # treatment-only direction (instrument)
    return dict(d=d, W=W, a=a, b=b, v=v, j=int(j), k=int(k), z=z)


def mu0(dgp, X):
    return np.tanh(X @ dgp["W"].T) @ dgp["a"] + X @ dgp["b"]


def tau(dgp, X):
    return 1.0 + np.tanh(X @ dgp["v"]) + 0.5 * np.tanh(X[:, dgp["j"]] * X[:, dgp["k"]])


def propensity(dgp, X, kappa, mix=(1.0, 1.0)):
    # mix = (confounding, instrument): weight on the outcome surface and on a direction
    # that affects treatment only. The score is rescaled to unit variance.
    ref = np.random.default_rng(12345).normal(size=(20000, dgp["d"]))
    m, z = mu0(dgp, ref), ref @ dgp["z"]
    c, i = mix
    s = c * (mu0(dgp, X) - m.mean()) / m.std() + i * (X @ dgp["z"] - z.mean()) / z.std()
    s_ref = c * (m - m.mean()) / m.std() + i * (z - z.mean()) / z.std()
    s = s / s_ref.std()
    return 1.0 / (1.0 + np.exp(-kappa * s))


def sample(dgp, n, kappa, noise, rng, mix=(1.0, 1.0)):
    X = rng.normal(size=(n, dgp["d"]))
    e = propensity(dgp, X, kappa, mix)
    t = (rng.uniform(size=n) < e).astype(np.float64)
    y = mu0(dgp, X) + t * tau(dgp, X) + noise * rng.normal(size=n)
    return dict(X=X, t=t, y=y, e=e, tau=tau(dgp, X))


def make_split(seed, kappa, cfg, mix=(1.0, 1.0)):
    dgp = make_dgp(seed, cfg["d"])
    train = sample(dgp, cfg["n_train"], kappa, cfg["noise"], np.random.default_rng([seed, 2]), mix)
    test = sample(dgp, cfg["n_test"], kappa, cfg["noise"], np.random.default_rng([seed, 3]), mix)
    return train, test
