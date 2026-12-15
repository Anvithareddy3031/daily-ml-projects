"""Causal ATE estimators. Core pieces are implemented here from scratch:

- logistic regression for the propensity model, fitted by Newton-Raphson (IRLS)
- ridge regression for the outcome models, closed form
- cross-fitting (K-fold sample splitting for the nuisance functions)
- AIPW / doubly robust estimator with its influence-function standard error
- baselines: naive difference in means, Hajek IPW, g-computation

sklearn's HistGradientBoosting is used only as an optional flexible nuisance
learner ("gbm") in one ablation, so the estimator logic itself is not a library call.
"""
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

LOGIT_L2 = 1e-4
RIDGE_LAMBDA = 1e-3


# ---------- feature maps ----------
def features(X, kind):
    if kind == "linear":
        return X
    if kind == "poly2":  # all x_i and all products x_i * x_j (i <= j): 5 + 15 = 20 columns
        p = X.shape[1]
        cols = [X] + [(X[:, i] * X[:, j])[:, None] for i in range(p) for j in range(i, p)]
        return np.hstack(cols)
    raise ValueError(kind)


# ---------- from-scratch nuisance models ----------
def fit_logistic(Z, t, l2=LOGIT_L2, max_iter=100, tol=1e-9):
    """Newton-Raphson logistic regression with a small ridge penalty (intercept unpenalised)."""
    mu, sd = Z.mean(0), Z.std(0) + 1e-12
    A = np.hstack([np.ones((len(t), 1)), (Z - mu) / sd])
    w = np.zeros(A.shape[1])
    Pen = l2 * np.eye(A.shape[1])
    Pen[0, 0] = 0.0
    for _ in range(max_iter):
        p = expit(A @ w)
        g = A.T @ (p - t) + Pen @ w                      # gradient of penalised NLL
        H = (A * (p * (1 - p))[:, None]).T @ A + Pen     # Hessian
        step = np.linalg.solve(H, g)
        w = w - step
        if np.max(np.abs(step)) < tol:
            break

    def predict(Zn):
        An = np.hstack([np.ones((len(Zn), 1)), (Zn - mu) / sd])
        return expit(An @ w)

    return predict


def fit_ridge(Z, y, lam=RIDGE_LAMBDA):
    """Closed-form ridge regression; penalty lam * n on centred features."""
    zm, ym = Z.mean(0), y.mean()
    Zc = Z - zm
    beta = np.linalg.solve(Zc.T @ Zc + lam * len(y) * np.eye(Z.shape[1]), Zc.T @ (y - ym))
    return lambda Zn: (Zn - zm) @ beta + ym


def fit_outcome(X, y, kind, seed=0):
    if kind in ("linear", "poly2"):
        f = fit_ridge(features(X, kind), y)
        return lambda Xn: f(features(Xn, kind))
    if kind == "gbm":
        m = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, random_state=seed).fit(X, y)
        return m.predict
    raise ValueError(kind)


def fit_propensity(X, t, kind, seed=0):
    if kind in ("linear", "poly2"):
        f = fit_logistic(features(X, kind), t)
        return lambda Xn: f(features(Xn, kind))
    if kind == "gbm":
        m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=seed).fit(X, t)
        return lambda Xn: m.predict_proba(Xn)[:, 1]
    raise ValueError(kind)


# ---------- cross-fitting ----------
def make_folds(n, K, rng):
    """Balanced random fold labels in {0..K-1}."""
    return rng.permutation(n) % K


def nuisances(X, T, Y, om, pm, crossfit, K, rng):
    """Return out-of-fold (or in-sample if crossfit=False) mu1(X), mu0(X), e(X)."""
    n = len(Y)
    if not crossfit:  # ablation: nuisances fitted and evaluated on the same rows
        f1 = fit_outcome(X[T == 1], Y[T == 1], om)
        f0 = fit_outcome(X[T == 0], Y[T == 0], om)
        fe = fit_propensity(X, T, pm)
        return f1(X), f0(X), fe(X)

    mu1, mu0, e = np.empty(n), np.empty(n), np.empty(n)
    fold = make_folds(n, K, rng)
    for k in range(K):
        te = fold == k
        tr = ~te
        f1 = fit_outcome(X[tr & (T == 1)], Y[tr & (T == 1)], om)
        f0 = fit_outcome(X[tr & (T == 0)], Y[tr & (T == 0)], om)
        fe = fit_propensity(X[tr], T[tr], pm)
        mu1[te], mu0[te], e[te] = f1(X[te]), f0(X[te]), fe(X[te])
    return mu1, mu0, e


# ---------- estimators ----------
def estimate_all(Y, T, mu1, mu0, e, clip=0.01, z=1.96):
    """All estimators from the same nuisance predictions.

    Propensities are clipped to [clip, 1-clip] (floored at 1e-6) before weighting.
    """
    floor = max(clip, 1e-6)
    e = np.clip(e, floor, 1 - floor)

    naive = Y[T == 1].mean() - Y[T == 0].mean()                       # baseline 1
    w1, w0 = T / e, (1 - T) / (1 - e)
    ipw = np.sum(w1 * Y) / np.sum(w1) - np.sum(w0 * Y) / np.sum(w0)   # baseline 2 (Hajek)
    gcomp = np.mean(mu1 - mu0)                                        # baseline 3

    # AIPW pseudo-outcome: phi_i = (mu1-mu0) + T(Y-mu1)/e - (1-T)(Y-mu0)/(1-e)
    phi = (mu1 - mu0) + T * (Y - mu1) / e - (1 - T) * (Y - mu0) / (1 - e)
    aipw = phi.mean()
    se = phi.std(ddof=1) / np.sqrt(len(Y))
    return dict(naive=naive, ipw=ipw, gcomp=gcomp, aipw=aipw, aipw_se=se, aipw_z=z)


def ess_from_true_e(T, e):
    """Kish effective sample size of ATE weights built from the TRUE propensity (overlap diagnostic)."""
    w = T / e + (1 - T) / (1 - e)
    return float(np.sum(w) ** 2 / np.sum(w ** 2))
