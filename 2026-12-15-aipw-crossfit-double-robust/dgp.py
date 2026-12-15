"""Synthetic data-generating process (DGP) with a known average treatment effect.

This is our own generator, not a public dataset. Everything is labelled synthetic.

Covariates      X ~ N(0, I_5)
Propensity      e(x) = sigmoid(kappa * (x1 - x2 + 0.5 * (x3^2 - 1)))
                 -> treatment is confounded by x1, x2, x3; the logit is NONLINEAR
                    through x3^2, so a linear propensity model is misspecified.
Control mean    mu0(x) = x1 + x2^2 + 0.5 * x3 * x4   (quadratic in x)
Effect          tau(x) = 1 + 0.5 * x1               (heterogeneous)
Outcome         Y = mu0(X) + T * tau(X) + eps,  eps ~ N(0, 1)

Because E[x1] = 0, the population ATE is E[tau(X)] = 1.0 exactly.
kappa controls overlap: larger kappa -> propensities closer to 0 and 1.
"""
import numpy as np
from scipy.special import expit

P = 5
TRUE_ATE = 1.0


def tau(X):
    return 1.0 + 0.5 * X[:, 0]


def mu0(X):
    return X[:, 0] + X[:, 1] ** 2 + 0.5 * X[:, 2] * X[:, 3]


def propensity(X, kappa):
    return expit(kappa * (X[:, 0] - X[:, 1] + 0.5 * (X[:, 2] ** 2 - 1.0)))


def simulate(n, kappa, rng):
    """Return X (n x 5), T in {0,1}, Y, and the true propensity e(X)."""
    X = rng.standard_normal((n, P))
    e = propensity(X, kappa)
    T = (rng.uniform(size=n) < e).astype(float)
    Y = mu0(X) + T * tau(X) + rng.standard_normal(n)
    return X, T, Y, e
