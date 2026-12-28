import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import model as M  # noqa: E402
import train as T  # noqa: E402

torch.set_num_threads(1)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_lag_targets():
    x, y = data.lag_batch(4, 12, gen())
    assert (y[:, :data.LAG] == data.IGNORE).all()
    assert (y[:, data.LAG:] == x[:, :-data.LAG]).all()


def test_marker_targets():
    x, y = data.marker_batch(200, 9, gen())
    assert ((x == data.MARK).sum(1) == 1).all()
    for row, tgt in zip(x.tolist(), y.tolist()):
        m = row.index(data.MARK)
        assert m <= 6
        assert tgt[: m + 2] == [data.IGNORE] * (m + 2)
        assert tgt[m + 2 :] == [row[m + 1]] * (9 - m - 2)


def test_copy_targets():
    x, y = data.copy_batch(3, 6, gen())
    assert x.shape == (3, 12) and (x[:, 6] == data.SEP).all()
    assert (y[:, 6:] == x[:, :6]).all() and (y[:, :6] == data.IGNORE).all()


def test_rope_is_norm_preserving_and_relative():
    q, k = torch.randn(1, 16), torch.randn(1, 16)
    score = lambda i, j: (M.rope_rotate(q, torch.tensor([i]), 1e4)
                          * M.rope_rotate(k, torch.tensor([j]), 1e4)).sum()
    assert torch.allclose(score(7, 3), score(57, 53), atol=1e-4)
    assert not torch.allclose(score(7, 3), score(7, 1), atol=1e-4)
    assert torch.allclose(M.rope_rotate(q, torch.tensor([9]), 1e4).norm(), q.norm())


def test_alibi_bias_values():
    b = M.alibi_bias(5, 4)
    assert b.shape == (4, 5, 5)
    assert b[0, 4, 1].item() == pytest.approx(-3 / 4)
    assert b[3, 4, 0].item() == pytest.approx(-4 / 256)
    assert (b[:, 0, 4] == 0).all()


def test_length_beta():
    b = M.length_beta(40, 10)
    assert (b[:10] == 1).all()
    assert b[-1].item() == pytest.approx(math.log(40) / math.log(10))


@pytest.mark.parametrize("pos", M.SCHEMES)
def test_causal_and_adaptive_identity_in_range(pos):
    torch.manual_seed(0)
    net = M.Transformer(data.VOCAB, 32, 4, 2, pos).eval()
    x = torch.randint(16, (2, 20))
    changed = x.clone()
    changed[:, 12:] = (changed[:, 12:] + 1) % 16
    for tl in (None, 8):
        assert torch.allclose(net(x, tl)[:, :12], net(changed, tl)[:, :12], atol=1e-5)
    assert torch.allclose(net(x), net(x, train_len=20), atol=1e-5)
    assert not torch.allclose(net(x)[:, -1], net(x, train_len=8)[:, -1], atol=1e-5)


def test_training_is_reproducible():
    cfg = json.load(open(ROOT / "config.json"))
    cfg.update(steps=5, batch=8)
    a = T.train(cfg, {"pos": "rope"}, "marker", 3)
    b = T.train(cfg, {"pos": "rope"}, "marker", 3)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_max_train_length():
    assert [data.max_train_length(t) for t in data.TASKS] == [20, 20, 20]
