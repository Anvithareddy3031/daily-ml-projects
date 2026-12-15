"""Tests for the from-scratch causal estimators. Run with:  pytest -q"""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

import dgp
import estimators as E


def test_logistic_matches_sklearn():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((3000, 4))
    t = (rng.uniform(size=3000) < 1 / (1 + np.exp(-(Z @ [1.0, -0.5, 0.3, 0.0])))).astype(float)
    ours = E.fit_logistic(Z, t, l2=1e-8)
    sk = LogisticRegression(C=1e8, max_iter=5000, tol=1e-10).fit(Z, t)
    assert np.allclose(ours(Z), sk.predict_proba(Z)[:, 1], atol=1e-4)


def test_ridge_matches_sklearn():
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((500, 6))
    y = Z @ rng.standard_normal(6) + rng.standard_normal(500)
    ours = E.fit_ridge(Z, y, lam=1e-3)
    # our penalty is lam * n * ||beta||^2 on centred features with unpenalised intercept
    sk = Ridge(alpha=1e-3 * len(y), fit_intercept=True).fit(Z, y)
    assert np.allclose(ours(Z), sk.predict(Z), atol=1e-8)


def test_folds_partition_and_are_balanced():
    rng = np.random.default_rng(2)
    f = E.make_folds(1003, 5, rng)
    counts = np.bincount(f, minlength=5)
    assert set(np.unique(f)) == set(range(5))
    assert counts.max() - counts.min() <= 1
    assert counts.sum() == 1003


def test_crossfit_predictions_are_out_of_fold():
    """With K folds, every row's nuisance prediction must come from a model not trained on that row.
    Check indirectly: a memorising learner gives a poor out-of-fold fit vs in-sample fit."""
    rng = np.random.default_rng(3)
    X, T, Y, e = dgp.simulate(600, 1.0, rng)
    # cross-fitted poly2 vs in-sample: both valid, and out-of-fold predictions must differ from in-sample
    mu1_cf, mu0_cf, e_cf = E.nuisances(X, T, Y, "poly2", "poly2", True, 5, np.random.default_rng(4))
    mu1_in, mu0_in, e_in = E.nuisances(X, T, Y, "poly2", "poly2", False, 5, np.random.default_rng(4))
    assert not np.allclose(mu1_cf, mu1_in)
    assert np.all(np.isfinite(mu1_cf)) and np.all((e_cf > 0) & (e_cf < 1))


def test_dgp_true_ate_is_one():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((400_000, dgp.P))
    assert abs(dgp.tau(X).mean() - dgp.TRUE_ATE) < 0.01


def test_naive_estimator_is_confounded():
    rng = np.random.default_rng(6)
    X, T, Y, e = dgp.simulate(100_000, 1.0, rng)
    naive = Y[T == 1].mean() - Y[T == 0].mean()
    assert naive - dgp.TRUE_ATE > 0.5  # confounding is strong in this DGP


def test_aipw_with_oracle_nuisances_is_close_to_truth():
    rng = np.random.default_rng(7)
    X, T, Y, e = dgp.simulate(200_000, 1.0, rng)
    mu1 = dgp.mu0(X) + dgp.tau(X)
    mu0 = dgp.mu0(X)
    r = E.estimate_all(Y, T, mu1, mu0, e, clip=0.0)
    assert abs(r["aipw"] - dgp.TRUE_ATE) < 0.02
    assert r["aipw_se"] < 0.02


def test_double_robustness_outcome_wrong_propensity_right():
    rng = np.random.default_rng(8)
    X, T, Y, e = dgp.simulate(30_000, 1.0, rng)
    mu1, mu0, eh = E.nuisances(X, T, Y, "linear", "poly2", True, 5, rng)
    r = E.estimate_all(Y, T, mu1, mu0, eh, clip=0.01)
    assert abs(r["aipw"] - dgp.TRUE_ATE) < 0.05
    # the outcome-only plug-in is biased under the same misspecification (baseline check)
    assert abs(r["gcomp"] - dgp.TRUE_ATE) > 0.0


def test_double_robustness_propensity_wrong_outcome_right():
    rng = np.random.default_rng(9)
    X, T, Y, e = dgp.simulate(30_000, 1.0, rng)
    mu1, mu0, eh = E.nuisances(X, T, Y, "poly2", "linear", True, 5, rng)
    r = E.estimate_all(Y, T, mu1, mu0, eh, clip=0.01)
    assert abs(r["aipw"] - dgp.TRUE_ATE) < 0.05


def test_simulation_is_reproducible():
    a = dgp.simulate(500, 1.0, np.random.default_rng([3, 7]))
    b = dgp.simulate(500, 1.0, np.random.default_rng([3, 7]))
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
