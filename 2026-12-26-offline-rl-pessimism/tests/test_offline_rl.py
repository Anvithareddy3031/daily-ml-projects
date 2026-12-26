import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import cql_penalty, masked_argmax, support_mask, train  # noqa: E402
from data import collect, top_episodes  # noqa: E402
from env import GridWorld  # noqa: E402

CFG = json.loads((ROOT / "config.json").read_text())


def small_env(seed=0):
    return GridWorld(seed, size=6, min_start_dist=3)


def test_transitions_are_distributions_and_terminals_absorb():
    env = small_env()
    live = ~env.terminal
    assert np.allclose(env.P[live].sum(2), 1)
    assert env.P[env.terminal].sum() == 0 and env.R[env.terminal].sum() == 0


def test_exact_evaluation_matches_value_iteration_and_monte_carlo():
    env = small_env()
    Q = env.optimal_q()
    greedy = Q.argmax(1)
    J = env.evaluate(env.one_hot_policy(greedy))
    assert abs(J - Q.max(1)[env.starts].mean()) < 1e-6
    rng = np.random.default_rng(0)
    returns = []
    for _ in range(3000):
        s, g, total = int(rng.choice(env.starts)), 1.0, 0.0
        for _ in range(200):
            s = int(rng.choice(env.n_states, p=env.P[s, greedy[s]]))
            total += g * env.arrive_reward[s]
            g *= env.gamma
            if env.terminal[s]:
                break
        returns.append(total)
    assert abs(np.mean(returns) - J) < 0.03


def test_normalised_score_endpoints():
    env = small_env()
    assert abs(env.normalised_score(env.evaluate(np.full((36, 4), 0.25)))) < 1e-9
    opt = env.one_hot_policy(env.optimal_q().argmax(1))
    assert abs(env.normalised_score(env.evaluate(opt)) - 1) < 1e-9


def test_dataset_is_reproducible_and_consistent():
    env = small_env()
    a, b = (collect(env, 0.5, 500, 50, 3) for _ in range(2))
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert len(a["s"]) == 500
    assert not env.terminal[a["s"]].any()
    assert np.array_equal(a["done"].astype(bool), env.terminal[a["s2"]])
    assert (env.P[a["s"], a["a"], a["s2"]] > 0).all()


def test_top_episodes_picks_highest_return():
    data = {"ep": np.array([0, 0, 1, 1, 2]), "r": np.array([0.0, 0.0, 0.0, 1.0, -1.0])}
    assert top_episodes(data, 0.3, 0.9).tolist() == [2, 3]


def test_cql_penalty_variants():
    q = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    a = torch.tensor([3])
    lse = torch.logsumexp(q, 1).item()
    assert np.isclose(cql_penalty(q, a).item(), lse - 4)
    assert np.isclose(cql_penalty(q, a, "down_only").item(), lse)
    assert np.isclose(cql_penalty(q, a, "mean").item(), 2.5 - 4)


def test_bcq_mask_excludes_unlikely_actions():
    logits = torch.log(torch.tensor([[0.6, 0.3, 0.09, 0.01]]))
    mask = support_mask(logits, 0.3)
    assert mask.tolist() == [[True, True, False, False]]
    q = torch.tensor([[0.0, 1.0, 5.0, 9.0]])
    assert masked_argmax(q, mask).item() == 1


def test_training_is_deterministic_and_bc_clones_expert():
    env = small_env()
    data = collect(env, 0.05, 3000, 50, 0)
    cfg = dict(CFG["train"], steps=400)
    X = env.features("onehot")
    a1, _ = train("cql", X, data, cfg, env.gamma, 0)
    a2, _ = train("cql", X, data, cfg, env.gamma, 0)
    assert np.array_equal(a1, a2)
    a_bc, v = train("bc", X, data, cfg, env.gamma, 0)
    assert v is None
    counts = np.zeros((36, 4))
    np.add.at(counts, (data["s"], data["a"]), 1)
    seen = counts.sum(1) >= 20
    assert (a_bc[seen] == counts[seen].argmax(1)).mean() > 0.9


def test_fourier_features_shape():
    assert small_env().features("fourier").shape == (36, 18)


def test_cql_fixed_point_inflates_frequent_actions():
    """One state: the minimiser of E_beta[(Q-y)^2] + alpha*penalty is y + alpha/2 (beta-pi)/beta."""
    beta = torch.tensor([0.7, 0.1, 0.1, 0.1], dtype=torch.float64)
    y = torch.tensor([0.2, 0.1, 0.0, -0.1], dtype=torch.float64)
    q = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([q], lr=0.02)
    for _ in range(6000):
        loss = (beta * (q - y) ** 2).sum() + 1.0 * (torch.logsumexp(q, 0) - (beta * q).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
    pi = torch.softmax(q, 0)
    assert torch.allclose(q, y + 0.5 * (beta - pi) / beta, atol=1e-4)
    assert q[0] > y[0]
