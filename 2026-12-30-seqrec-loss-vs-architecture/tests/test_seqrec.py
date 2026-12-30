import json
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import seqrec  # noqa: E402

DATA = {"n_items": 60, "n_clusters": 6, "n_users": 50, "min_len": 6, "max_len": 12, "n_succ": 3,
        "succ_weights": [0.5, 0.3, 0.2], "w_lag1": 0.35, "w_lag2": 0.25, "w_interest": 0.3,
        "w_noise": 0.1, "zipf": 1.0}
MODEL = {"d": 16, "n_layers": 2, "n_heads": 2, "dropout": 0.2, "context": 10,
         "positional": True, "ffn": True}


@pytest.fixture(scope="module")
def data():
    return seqrec.make_dataset(DATA, 0)


def test_truth_is_a_distribution(data):
    for t in data["truth"].values():
        assert np.allclose(t.sum(1), 1) and (t > 0).all()


def test_posterior_matches_brute_force(data):
    w = data["world"]
    h = data["splits"]["test"][0][0]
    total, weight = np.zeros(w.V), 0.0
    for a, b in w.pairs:
        interest = 0.5 * (w.Q[a] + w.Q[b])
        lik = 1.0
        for t in range(len(h) + 1):
            base, wi = w.base_prob(np.array([h[t - 1] if t >= 1 else -1]),
                                   np.array([h[t - 2] if t >= 2 else -1]))
            p = base[0] + wi[0] * interest
            if t < len(h):
                lik *= p[h[t]]
        total += lik * p
        weight += lik
    assert np.allclose(total / weight, w.posterior_predictive(h))


def test_data_is_reproducible(data):
    again = seqrec.make_dataset(DATA, 0)
    assert all(np.array_equal(a, b) for a, b in zip(data["train"], again["train"]))


def test_leave_last_out(data):
    for tr, va, te, y_val in zip(data["train"], data["splits"]["val"][0], data["splits"]["test"][0],
                                 data["splits"]["val"][1]):
        assert np.array_equal(tr, va) and np.array_equal(te, np.append(tr, y_val))


def test_oracle_beats_popularity(data):
    y, truth = data["splits"]["test"][1], data["truth"]["test"]
    pop = seqrec.baseline_scores("popularity", data, "test")
    assert seqrec.ranking_metrics(truth, y, truth)["ehr"] > seqrec.ranking_metrics(pop, y, truth)["ehr"]


def test_ranking_metrics_by_hand():
    scores = np.array([[3.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0]])
    truth = np.full((2, 4), 0.25)
    m = seqrec.ranking_metrics(scores, np.array([1, 0]), truth, k=2)
    assert m["hr"] == 0.5 and m["ehr"] == 0.5
    assert m["ndcg"] == pytest.approx(0.5 / math.log2(3))


@pytest.mark.parametrize("arch", ["sasrec", "gru"])
def test_no_future_leakage(arch):
    torch.manual_seed(0)
    m = seqrec.SeqRec(60, MODEL, arch).eval()
    x = torch.randint(1, 61, (3, 10))
    y = x.clone()
    y[:, 6:] = torch.randint(1, 61, (3, 4))
    assert torch.allclose(m(x)[:, :6], m(y)[:, :6], atol=1e-5)


def test_left_padding_does_not_change_output():
    torch.manual_seed(0)
    m = seqrec.SeqRec(60, MODEL).eval()
    short = torch.randint(1, 61, (2, 6))
    padded = torch.cat([torch.zeros(2, 4, dtype=torch.long), short], 1)
    assert torch.allclose(m(short)[:, -1], m(padded)[:, -1], atol=1e-5)


def test_negatives_never_equal_positive():
    pos = torch.arange(10).repeat(50)
    neg = seqrec.sample_negatives(pos, 10, 20)
    assert (neg != pos[:, None]).all() and neg.min() >= 0 and neg.max() <= 9


def test_gbce_beta_limits():
    assert seqrec.gbce_beta(64, 1000, 0.0) == pytest.approx(1.0)  # t=0 is plain BCE
    assert seqrec.gbce_beta(64, 1000, 1.0) == pytest.approx(64 / 999)  # t=1: beta = alpha


def test_sampled_softmax_correction_is_unbiased():
    s = torch.randn(1000)
    pos, V = 0, 1000
    pool = s[1:]
    full = torch.logsumexp(pool, 0).item()
    g = torch.Generator().manual_seed(0)
    est = [(pool[torch.randint(0, V - 1, (50,), generator=g)].exp().sum() * (V - 1) / 50).item()
           for _ in range(4000)]
    assert math.log(np.mean(est)) == pytest.approx(full, abs=0.02)
    neg = pool[None, :]  # with every negative included, the loss is ordinary cross-entropy
    loss = seqrec.sampled_softmax_loss(s[pos:pos + 1], neg, V)
    assert loss.item() == pytest.approx((torch.logsumexp(s, 0) - s[0]).item(), abs=1e-4)


@pytest.mark.parametrize("spec", [{"loss": "ce"}, {"loss": "bce", "k": 4}, {"loss": "gbce", "k": 4, "t": 0.5},
                                  {"loss": "ss", "k": 4}, {"loss": "ce", "model": {"tied": False}}])
def test_training_runs(data, spec):
    r = seqrec.train_model(data, MODEL, {"lr": 0.01, "batch": 16, "max_epochs": 2, "eval_every": 1,
                                         "patience": 3}, spec, 0)
    assert 0 <= r["hr"] <= 1 and np.isfinite(r["kl"])


def test_config_loads():
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config.json")))
    assert len(cfg["seeds"]) >= 3
