import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import metrics
from data import parse_idx, rotate
from model import Net, RandomFeatureGP, SpectralLinear, mean_field_logits


def test_spectral_norm_is_bounded():
    torch.manual_seed(0)
    layer = SpectralLinear(16, 16, bound=0.95)
    with torch.no_grad():
        layer.linear.weight.mul_(10)
    layer.power_iterate(200)
    assert torch.linalg.matrix_norm(layer.weight(), 2).item() == pytest.approx(0.95, rel=1e-3)


def test_spectral_norm_leaves_small_weights_alone():
    torch.manual_seed(0)
    layer = SpectralLinear(8, 8, bound=100.0)
    assert torch.equal(layer.weight(), layer.linear.weight)


def test_rff_approximates_rbf_kernel():
    torch.manual_seed(0)
    gp = RandomFeatureGP(5, 3, n_features=20000, length_scale=2.0)
    h = torch.randn(6, 5)
    exact = torch.exp(-torch.cdist(h, h) ** 2 / (2 * 2.0 ** 2))
    assert (gp.features(h) @ gp.features(h).t() - exact).abs().max() < 0.05


def test_laplace_covariance_matches_direct_inverse_and_shrinks_variance():
    torch.manual_seed(0)
    gp = RandomFeatureGP(4, 3, n_features=32, length_scale=2.0, ridge=1.0)
    h = torch.randn(200, 4)
    before = gp.variance(gp.features(h))
    gp.fit_covariance(h.split(50))
    phi = gp.features(h).double()
    p = torch.softmax(gp.beta(gp.features(h)), 1).max(1).values.double()
    precision = torch.eye(32, dtype=torch.float64) + phi.t() @ torch.diag(p * (1 - p)) @ phi
    assert torch.allclose(gp.cov.double(), torch.linalg.inv(precision), atol=1e-5)
    assert (gp.variance(gp.features(h)) < before).all()


def test_mean_field_shrinks_towards_uniform():
    logits = torch.tensor([[4.0, 0.0]])
    assert torch.equal(mean_field_logits(logits, torch.zeros(1)), logits)
    adjusted = mean_field_logits(logits, torch.tensor([8 / math.pi * 3]))
    assert torch.allclose(adjusted, logits / 2)


def test_auroc_with_ties_matches_pairwise_definition():
    g = torch.Generator().manual_seed(0)
    a = torch.randint(0, 6, (40,), generator=g).float()
    b = torch.randint(2, 8, (30,), generator=g).float()
    pairs = (b[:, None] > a[None]).float() + 0.5 * (b[:, None] == a[None]).float()
    assert metrics.auroc(a, b) == pytest.approx(pairs.mean().item(), abs=1e-7)


def test_ece_and_aurc_hand_cases():
    probs = torch.tensor([[0.8, 0.2]] * 10)
    y = torch.tensor([0] * 8 + [1] * 2)
    assert metrics.ece(probs, y) == pytest.approx(0.0, abs=1e-6)
    # ordering: correct, correct, wrong -> risks 0, 0, 1/3
    assert metrics.aurc(torch.tensor([0.1, 0.2, 0.3]), torch.tensor([1.0, 1.0, 0.0])) == pytest.approx(1 / 9)


def test_temperature_recovers_overconfidence():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(20000, 4, generator=g)
    y = torch.multinomial(torch.softmax(logits, 1), 1, generator=g).squeeze(1)
    assert metrics.fit_temperature(3 * logits, y) == pytest.approx(3.0, rel=0.05)


def test_mahalanobis_and_knn_rank_far_points_higher():
    torch.manual_seed(0)
    y = torch.arange(200) % 2
    h = torch.randn(200, 3) * 0.1 + torch.eye(3)[y] * 5
    means, prec = metrics.mahalanobis_fit(h, y, 2)
    far = torch.tensor([[0.0, 0.0, 5.0]])
    assert metrics.mahalanobis_score(far, means, prec) > metrics.mahalanobis_score(h, means, prec).max()
    assert metrics.knn_score(h, far).item() > metrics.knn_score(h, h).max().item()


def test_parse_idx_and_rotation():
    raw = b"\x00\x00\x08\x02" + (2).to_bytes(4, "big") + (3).to_bytes(4, "big") + bytes(range(6))
    assert np.array_equal(parse_idx(raw), np.arange(6).reshape(2, 3))
    x = torch.rand(2, 784)
    assert torch.allclose(rotate(x, 0.0), x, atol=1e-5)


@pytest.mark.parametrize("kwargs", [{}, {"sn_bound": 0.95}, {"gp": dict(n_features=64, length_scale=8.0)}])
def test_net_shapes_and_determinism(kwargs):
    x = torch.randn(5, 784)
    torch.manual_seed(1)
    a = Net(**kwargs).eval()
    torch.manual_seed(1)
    b = Net(**kwargs).eval()
    assert a(x).shape == (5, 10)
    assert torch.equal(a(x), b(x))
