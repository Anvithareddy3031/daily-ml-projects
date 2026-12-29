import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
import data as D  # noqa: E402
import models as M  # noqa: E402

CFG = json.load(open(os.path.join(ROOT, "config.json")))


def test_zero_kappa_is_randomised_and_large_kappa_is_not():
    dgp = D.make_dgp(0)
    X = np.random.default_rng(0).normal(size=(5000, 20))
    assert np.allclose(D.propensity(dgp, X, 0.0), 0.5)
    e = D.propensity(dgp, X, 4.0)
    assert np.mean((e < 0.1) | (e > 0.9)) > 0.4


def test_outcome_matches_potential_outcomes_without_noise():
    dgp = D.make_dgp(1)
    s = D.sample(dgp, 200, 1.0, 0.0, np.random.default_rng(0))
    assert np.allclose(s["y"], D.mu0(dgp, s["X"]) + s["t"] * s["tau"])


def test_split_is_reproducible_and_test_set_does_not_depend_on_kappa_covariates():
    a, ta = D.make_split(3, 0.0, CFG["data"])
    b, tb = D.make_split(3, 4.0, CFG["data"])
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(ta["tau"], tb["tau"])
    assert np.array_equal(a["y"], D.make_split(3, 0.0, CFG["data"])[0]["y"])


def test_ipms_zero_for_identical_samples_and_grow_with_shift():
    torch.manual_seed(0)
    a = torch.randn(80, 8)
    b = torch.randn(70, 8)
    for name, f in M.IPMS.items():
        assert f(a, b + 2.0) > f(a, b + 0.5), name
    assert M.mmd_linear(a, a) < 1e-5 and M.mmd_rbf(a, a) < 1e-6


def test_sinkhorn_approximates_exact_transport_in_1d():
    a = torch.linspace(0, 1, 50)[:, None]
    assert abs(float(M.wasserstein(a, a + 3.0, eps=0.02, iters=200)) - 3.0) < 0.05


def test_ipm_gradient_pulls_groups_together():
    torch.manual_seed(0)
    a = (torch.randn(40, 4) + 1.0).requires_grad_()
    b = torch.randn(40, 4)
    for name, f in M.IPMS.items():
        g, = torch.autograd.grad(f(a, b), a)
        assert f(a - 0.05 * g / g.abs().max(), b) < f(a, b), name


def test_logistic_recovers_coefficients_and_ridge_t_recovers_linear_effect():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 3))
    p = 1 / (1 + np.exp(-(X @ [1.0, -1.0, 0.0])))
    t = (rng.uniform(size=len(X)) < p).astype(float)
    assert np.abs(M.logistic_fit(X, t, X) - p).mean() < 0.02
    y = X[:, 0] + t * (1 + X[:, 1])
    est = M.ridge_t_learner(dict(X=X, t=t, y=y), dict(X=X), lam=1e-6)
    assert M.pehe(est, 1 + X[:, 1]) < 1e-3


def test_cfr_is_deterministic_and_learns():
    torch.set_num_threads(1)
    train, test = D.make_split(0, 1.0, CFG["data"])
    cfg = dict(CFG["train"], epochs=15)
    a, info = M.fit_cfr(train, test, cfg, 0, alpha=0.3)
    b, _ = M.fit_cfr(train, test, cfg, 0, alpha=0.3)
    assert np.allclose(a, b)
    assert info["val"] < 1.0


def test_auc_on_known_orderings():
    label = np.array([0, 0, 1, 1])
    assert M.auc(np.array([0.1, 0.2, 0.3, 0.4]), label) == 1.0
    assert M.auc(np.array([0.4, 0.3, 0.2, 0.1]), label) == 0.0
    assert M.auc(np.array([0.1, 0.3, 0.2, 0.4]), label) == 0.75
