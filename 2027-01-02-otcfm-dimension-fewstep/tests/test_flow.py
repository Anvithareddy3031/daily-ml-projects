import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flow.coupling import batch_stream, ot_pair
from flow.data import Mixture
from flow.metrics import sliced_w2
from flow.model import euler, heun, straightness


def test_ot_pair_is_optimal_permutation():
    g = torch.Generator().manual_seed(0)
    x0, x1 = torch.randn(6, 3, generator=g), torch.randn(6, 3, generator=g)
    y = ot_pair(x0, x1)
    assert sorted(y[:, 0].tolist()) == sorted(x1[:, 0].tolist())
    from itertools import permutations
    best = min(float(((x0 - x1[list(p)]) ** 2).sum()) for p in permutations(range(6)))
    assert abs(float(((x0 - y) ** 2).sum()) - best) < 1e-4


def test_batch_stream_shapes_and_cost():
    mix = Mixture(2, 0)
    cost = {}
    for b in (1, 16, 128):
        s = batch_stream(mix, 64, b, torch.Generator().manual_seed(0))
        pairs = [next(s) for _ in range(20)]
        assert all(a.shape == (64, 2) == c.shape for a, c in pairs)
        cost[b] = sum(float(((c - a) ** 2).sum(1).mean()) for a, c in pairs)
    assert cost[128] < cost[16] < cost[1]


def test_exact_velocity_at_time_zero_is_mean_minus_x():
    mix = Mixture(5, 1)
    x = torch.randn(10, 5)
    v = mix.exact_velocity(x, torch.zeros(10, 1))
    mean = mix.mu.mean(0) @ mix.rot.T
    assert torch.allclose(v, mean - x, atol=1e-5)


def test_exact_velocity_transports_noise_to_target():
    for kind in ("nuisance", "dense"):
        mix = Mixture(4, 0, kind)
        g = torch.Generator().manual_seed(1)
        x = heun(mix.exact_velocity, torch.randn(3000, 4, generator=g), 64)
        ref, other = mix.sample(3000, g), mix.sample(3000, g)
        assert sliced_w2(x, ref) < 2 * sliced_w2(other, ref) + 0.05


def test_nuisance_coordinates_match_source():
    mix = Mixture(16, 0)
    y = mix.sample(20000, torch.Generator().manual_seed(0)) @ mix.rot
    assert abs(float(y[:, 2:].std(0).mean()) - 1) < 0.02


def test_samplers_and_straightness_on_known_fields():
    const = lambda x, t: torch.ones_like(x)
    x0 = torch.zeros(5, 2)
    assert torch.allclose(euler(const, x0, 3), torch.ones(5, 2))
    assert straightness(const, x0) < 1e-10
    linear_in_t = lambda x, t: 2 * t * torch.ones_like(x)
    assert torch.allclose(heun(linear_in_t, x0, 4), torch.ones(5, 2))
    assert straightness(linear_in_t, x0) > 0.1


def test_sliced_w2_identity_and_shift():
    x = torch.randn(500, 3)
    assert sliced_w2(x, x) == 0
    assert sliced_w2(x + 2, x) > 0.5
