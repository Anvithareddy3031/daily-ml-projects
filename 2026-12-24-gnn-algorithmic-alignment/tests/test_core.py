import heapq
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graphs import make_batch  # noqa: E402
from model import VARIANTS, Reasoner, aggregate  # noqa: E402
from train import evaluate, hop_heuristic, rel_mae, train, truncated_bf  # noqa: E402

CFG = json.loads((ROOT / "config.json").read_text())


def dijkstra(batch):
    adj = [[] for _ in range(batch["num_nodes"])]
    for u, v, w in zip(batch["src"].tolist(), batch["dst"].tolist(), batch["w"].tolist()):
        adj[u].append((v, w))
    dist = [float("inf")] * batch["num_nodes"]
    heap = [(0.0, i) for i in torch.nonzero(batch["is_source"]).flatten().tolist()]
    for _, i in heap:
        dist[i] = 0.0
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(heap, (d + w, v))
    return torch.tensor(dist)


@pytest.mark.parametrize("family,n", [("er", 20), ("grid", 25), ("ring", 32)])
def test_bellman_ford_matches_dijkstra(family, n):
    batch = make_batch(family, n, 5, np.random.default_rng(0))
    assert torch.allclose(batch["dist"], dijkstra(batch), atol=1e-5)
    assert int(batch["steps"].max()) == len(batch["traj"]) - 1 <= n - 1


@pytest.mark.parametrize("mode", ["max", "sum", "mean", "attn"])
def test_aggregate_matches_loop(mode):
    torch.manual_seed(0)
    msg, score = torch.randn(9, 3), torch.randn(9, 1)
    dst = torch.tensor([0, 0, 0, 1, 2, 2, 2, 2, 3])
    got = aggregate(msg, dst, 4, mode, score)
    for v in range(4):
        m, s = msg[dst == v], score[dst == v]
        want = {"max": m.max(0).values, "sum": m.sum(0), "mean": m.mean(0),
                "attn": (s.softmax(0) * m).sum(0)}[mode]
        assert torch.allclose(got[v], want, atol=1e-6)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_model_is_permutation_equivariant(variant):
    torch.manual_seed(0)
    batch = make_batch("er", 12, 1, np.random.default_rng(1))
    model = Reasoner(variant)
    perm = torch.randperm(12)  # perm[old] = new
    moved = dict(batch, src=perm[batch["src"]], dst=perm[batch["dst"]],
                 is_source=torch.empty(12).scatter_(0, perm, batch["is_source"]))
    with torch.no_grad():
        a, b = model(batch, 4)[-1], model(moved, 4)[-1]
    assert torch.allclose(a, b[perm], atol=1e-5)


def test_parameter_sharing():
    count = lambda v: sum(p.numel() for p in Reasoner(v).parameters())
    assert count("fixed_depth") > 6 * count("aligned")
    batch = make_batch("er", 8, 1, np.random.default_rng(0))
    assert Reasoner("fixed_depth")(batch, 3).shape[0] == 8  # ignores requested steps
    assert Reasoner("aligned")(batch, 3).shape[0] == 3


def test_references():
    batch = make_batch("ring", 32, 4, np.random.default_rng(2))
    assert rel_mae(truncated_bf(batch, 31), batch) == 0.0
    assert rel_mae(truncated_bf(batch, 2), batch) > 0.0
    assert torch.isfinite(hop_heuristic(batch, 0.6)).all()


def test_training_is_reproducible():
    torch.set_num_threads(1)
    assert train("aligned", 0, CFG, iters=3)[1] == train("aligned", 0, CFG, iters=3)[1]


def test_fixed_depth_is_scored_at_its_last_layer():
    torch.manual_seed(0)
    batch = make_batch("er", 16, 4, np.random.default_rng(3))
    assert int(batch["steps"].max()) < 8
    res = evaluate(Reasoner("fixed_depth"), batch)
    assert abs(res["oracle"] - res["nminus1"]) < 1e-4
    with torch.no_grad():
        last = Reasoner("fixed_depth")
        out = last(batch, 1)[-1, :, 1]
    assert abs(evaluate(last, batch)["oracle"] - rel_mae(out, batch)) < 1e-6
