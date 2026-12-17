import json, numpy as np, torch
from data import make_data, item_counts
from models import inbatch_loss
from metrics import evaluate

cfg = json.load(open("config.json"))
small = dict(cfg, n_users=100, n_items=200, train_per_user=10)


def test_data_disjoint_and_shapes():
    d = make_data(small, 0)
    for u in range(100):
        tr = set(d["train"][u]); assert len(tr) == 10
        assert not tr & set(d["test_b"][u]) and not tr & set(d["test_u"][u])
        assert not set(d["test_b"][u]) & set(d["test_u"][u])


def test_unbiased_test_less_popular():
    d = make_data(dict(small, n_users=500), 1)
    c = item_counts(d["train"], 200)
    assert c[d["test_u"]].mean() < c[d["test_b"]].mean()


def test_metrics_perfect_and_excluded_train():
    s = np.zeros((2, 10)); test = np.array([[3, 4], [5, 6]])
    s[0, [3, 4]] = 5; s[1, [5, 6]] = 5
    tm = np.zeros((2, 10), bool)
    r = evaluate(s, tm, test, np.arange(10), k=2)
    assert r["recall"] == 1.0 and abs(r["ndcg"] - 1.0) < 1e-9
    tm[0, 3] = True  # train item must be excluded
    assert evaluate(s, tm, test, np.arange(10), k=2)["recall"] == 0.75


def test_loss_matches_manual_and_masks_duplicates():
    torch.manual_seed(0)
    zu = torch.nn.functional.normalize(torch.randn(4, 5), dim=-1)
    zi = torch.nn.functional.normalize(torch.randn(4, 5), dim=-1)
    items = torch.tensor([0, 1, 2, 3]); logq = torch.log(torch.tensor([.1, .2, .3, .4]))
    got = inbatch_loss(zu, zi, items, logq, 0.5, 1.0)
    lg = zu @ zi.T / 0.5 - logq[items][None]
    want = -torch.log_softmax(lg, 1).diag().mean()
    assert torch.allclose(got, want, atol=1e-6)
    items2 = torch.tensor([0, 0, 2, 3])  # duplicate: off-diagonal copy masked
    l2 = inbatch_loss(zu, zi, items2, logq, 0.5, 0.0)
    lg = zu @ zi.T / 0.5; lg[0, 1] = -1e9; lg[1, 0] = -1e9
    assert torch.allclose(l2, -torch.log_softmax(lg, 1).diag().mean(), atol=1e-5)
