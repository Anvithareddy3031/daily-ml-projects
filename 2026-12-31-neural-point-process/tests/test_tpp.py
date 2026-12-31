import math

import numpy as np
import pytest
import torch

from tpp.data import PROCESSES, make_split, oracle_eval
from tpp.hawkes import fit_hawkes, hawkes_loglik
from tpp.models import TPP, const_hazard, gompertz, lognormal_mixture
from tpp.train import ks_exp1, to_gaps


@pytest.mark.parametrize("name", list(PROCESSES))
def test_time_rescaling_validates_sampler_and_oracle(name):
    # if sampler and oracle agree, rescaled intervals are iid Exp(1)
    times = make_split(name, 100, 100, seed=123)
    assert np.all(np.diff(times, axis=1) > 0)
    _, comp = oracle_eval(name, times)
    assert abs(comp.mean() - 1.0) < 0.03
    assert ks_exp1(comp) < 0.02


@pytest.mark.parametrize("name", list(PROCESSES))
def test_oracle_intensity_is_derivative_of_compensator(name):
    _, oracle, par = PROCESSES[name]
    times = make_split(name, 1, 20, seed=5)[0]
    ll, comp = oracle(times, **par)
    eps = 1e-6
    for i in (3, 10, 19):
        moved = times[: i + 1].copy()
        moved[i] += eps
        _, comp2 = oracle(moved, **par)
        assert (comp2[i] - comp[i]) / eps == pytest.approx(
            math.exp(ll[i]), rel=1e-3)


@pytest.mark.parametrize("fn,n", [(const_hazard, 1), (gompertz, 2),
                                  (lognormal_mixture, 12)])
def test_decoder_density_matches_survival(fn, n):
    torch.manual_seed(0)
    p = torch.randn(n, dtype=torch.float64) * 0.5
    if fn is gompertz:
        p[1] = abs(p[1])
    tau = torch.linspace(0.05, 4, 50, dtype=torch.float64).requires_grad_()
    logp, comp = fn(p.expand(50, n), tau)
    hazard = torch.autograd.grad(comp.sum(), tau)[0]
    assert torch.allclose(logp, torch.log(hazard) - comp, atol=1e-6)


@pytest.mark.parametrize("enc", ["none", "last", "window", "gru", "attn", "attnpos"])
@pytest.mark.parametrize("clock", [False, True])
def test_no_leakage_from_current_or_future_events(enc, clock):
    torch.manual_seed(0)
    model = TPP(enc, "ln", 16, 4, 0.0, 1.0, 1.0, clock=clock).eval()
    gaps = torch.rand(2, 30) + 0.1
    other = gaps.clone()
    other[:, 12:] = torch.rand(2, 18) + 0.1
    a, b = model.params(gaps), model.params(other)
    assert torch.allclose(a[:, :13], b[:, :13], atol=1e-6)
    if enc != "none":
        assert not torch.allclose(a[:, 13:], b[:, 13:])


def test_window_and_last_have_finite_memory():
    for enc, k in (("last", 1), ("window", 5)):
        torch.manual_seed(0)
        model = TPP(enc, "ln", 16, 4, 0.0, 1.0, 1.0)
        gaps = torch.rand(1, 30) + 0.1
        other = gaps.clone()
        other[:, :10] += 1.0
        assert torch.allclose(model.params(gaps)[:, 10 + k:],
                              model.params(other)[:, 10 + k:])


def test_time_unit_change_of_variables():
    # measuring time in units c times larger must shift the log-likelihood by log c
    for dec in ("const", "gompertz", "ln"):
        gaps = torch.rand(2, 10) + 0.2
        c, lg = 3.0, torch.log(gaps)
        torch.manual_seed(0)
        a = TPP("gru", dec, 8, 4, lg.mean().item(), lg.std().item(), gaps.mean().item())
        torch.manual_seed(0)
        b = TPP("gru", dec, 8, 4, lg.mean().item() + math.log(c), lg.std().item(),
                gaps.mean().item() * c)
        assert torch.allclose(a(gaps)[0], b(gaps * c)[0] + math.log(c), atol=1e-4)


def test_hawkes_recursion_matches_oracle_and_mle_recovers_parameters():
    times = make_split("hawkes", 200, 100, seed=7)
    gaps = to_gaps(times).double()
    truth = torch.log(torch.tensor([0.5, 0.8, 1.0], dtype=torch.float64))
    ll, _ = hawkes_loglik(truth, gaps)
    oll, _ = oracle_eval("hawkes", times)
    assert np.allclose(ll.numpy(), oll, atol=1e-3)
    est = torch.exp(fit_hawkes(gaps)).numpy()
    assert np.allclose(est, [0.5, 0.8, 1.0], rtol=0.1)
