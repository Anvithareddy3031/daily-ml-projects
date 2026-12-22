import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env import CATCH, PredatorPrey, scripted_policy  # noqa: E402
from marl import METHODS, QMixer, SumMixer, td_loss, train  # noqa: E402


def placed_env(penalty=0.5):
    env = PredatorPrey(1, penalty, seed=0)
    env.prey = np.array([[2, 2]])
    env.pos = np.array([[[2, 1], [1, 2], [0, 0]]])
    return env


@pytest.mark.parametrize("actions,reward,captured", [
    ([CATCH, CATCH, 0], 1.0, True),
    ([CATCH, 0, 0], -0.5, False),
    ([CATCH, 0, CATCH], -0.5, False),  # the far agent's catch does not count
    ([0, 0, CATCH], 0.0, False),
])
def test_reward_rule(actions, reward, captured):
    r, c, _ = placed_env().step(np.array([actions]))
    assert r[0] == reward and c[0] == captured


def test_obs_is_relative_and_bounded():
    env = PredatorPrey(32, 0.0, seed=1)
    obs, state = env.reset()
    assert obs.shape == (32, 3, env.obs_dim) and state.shape == (32, env.state_dim)
    assert np.abs(obs).max() <= 1.0
    assert np.allclose(obs[:, :, 2:4] * 4, env.prey[:, None] - env.pos)
    assert np.allclose(obs[:, :, -3:], np.eye(3))


def test_positions_stay_on_grid_and_scripted_has_no_lone_catch():
    env = PredatorPrey(64, 1.0, seed=2)
    captures = 0
    for _ in range(50):
        _, c, lone = env.step(scripted_policy(env))
        captures += c.sum()
        assert not lone.any()
        assert env.pos.min() >= 0 and env.pos.max() < env.size
    assert captures > 0


def grad_wrt_q(mixer):
    torch.manual_seed(0)
    q = torch.randn(256, 3, requires_grad=True)
    s = torch.rand(256, 8)
    mixer(q, s).sum().backward()
    return q.grad


def test_qmix_is_monotone_and_ablation_is_not():
    torch.manual_seed(0)
    assert (grad_wrt_q(QMixer(3, 8)) >= 0).all()
    torch.manual_seed(0)
    assert (grad_wrt_q(QMixer(3, 8, monotone=False)) < 0).any()


def test_sum_mixer_is_vdn():
    q = torch.randn(4, 3)
    assert torch.allclose(SumMixer()(q, None), q.sum(1))


def test_monotone_mixer_preserves_decentralised_argmax():
    torch.manual_seed(3)
    mixer, s = QMixer(3, 8), torch.rand(1, 8)
    qs = torch.randn(3, 6)
    joint = torch.tensor(list(itertools.product(range(6), repeat=3)))
    chosen = qs[torch.arange(3), joint]
    total = mixer(chosen, s.expand(len(joint), -1))
    greedy = mixer(qs.max(1).values[None], s)
    assert greedy.item() >= total.max().item() - 1e-5


def test_optimistic_loss_downweights_overestimates_only():
    pred, target = torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0])
    assert td_loss(pred, target, 1.0).item() == pytest.approx(1.0)
    assert td_loss(pred, target, 0.1).item() == pytest.approx((1.0 + 0.1) / 2)


@pytest.mark.parametrize("q,p", [(0.02, 0.0), (0.05, 0.25), (0.2, 0.5), (0.3, 2.0)])
def test_catch_advantage_formula(q, p):
    """README formula: advantage of CATCH = -p(1-q)^2 + (1+p) 2q(1-q)."""
    def reward(n_catch):
        return 1.0 if n_catch >= 2 else (-p if n_catch == 1 else 0.0)

    adv = 0.0
    for others in itertools.product([0, 1], repeat=2):
        prob = np.prod([q if x else 1 - q for x in others])
        adv += prob * (reward(1 + sum(others)) - reward(sum(others)))
    assert adv == pytest.approx(-p * (1 - q) ** 2 + (1 + p) * 2 * q * (1 - q))


@pytest.mark.parametrize("method", list(METHODS))
def test_training_is_deterministic(method):
    torch.set_num_threads(1)
    cfg = json.loads((ROOT / "config.json").read_text())
    cfg.update(env_steps=1600, warmup=200, batch=16, n_evals=2, target_every=20)
    a, b = train(method, 0.5, 0, cfg), train(method, 0.5, 0, cfg)
    assert a["curve"] == b["curve"] and len(a["curve"]) == 2
