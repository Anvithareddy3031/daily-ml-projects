import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import attribution as A  # noqa: E402
from model import Transformer  # noqa: E402
from task import ROLES, sample, seq_len  # noqa: E402

M = {"n_keys": 8, "n_values": 8, "n_pairs": 4, "d_model": 32, "n_layers": 2, "n_heads": 4, "d_mlp": 64}


def gen(s=0):
    return torch.Generator().manual_seed(s)


@pytest.fixture(scope="module")
def cache():
    torch.manual_seed(0)
    net = Transformer(M).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return A.Cache(net, sample(16, M, gen()))


def test_task_answers_and_swap():
    d = sample(200, M, gen())
    assert d["clean"].shape == (200, seq_len(M))
    for c, x, ans, alt in zip(d["clean"].tolist(), d["corrupt"].tolist(), d["ans"].tolist(), d["alt"].tolist()):
        q = c[-1]
        assert c[c.index(q) + 1] == ans and x[x.index(q) + 1] == alt and ans != alt
        assert sum(a != b for a, b in zip(c, x)) == 2 and q == x[-1]


def test_roles_point_at_the_swapped_keys():
    d = sample(100, M, gen())
    swapped = (d["role"] == ROLES.index("target_key")) | (d["role"] == ROLES.index("distractor_key"))
    assert torch.equal(swapped, d["clean"] != d["corrupt"])


def test_model_is_causal():
    net = Transformer(M).eval()
    x = sample(4, M, gen())["clean"]
    y = x.clone()
    y[:, -1] = (y[:, -1] - 1) % 8 + 2
    a, b = net(x, keep=True)[1], net(y, keep=True)[1]
    for u, v in zip(a, b):
        assert torch.allclose(u[:, :-1], v[:, :-1], atol=1e-6)


def test_heads_match_reference_attention():
    torch.manual_seed(1)
    blk = Transformer(M).blocks[0]
    x = torch.randn(2, 7, M["d_model"])
    ref = torch.nn.MultiheadAttention(M["d_model"], M["n_heads"], batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(blk.qkv.weight)
        ref.in_proj_bias.copy_(blk.qkv.bias)
        ref.out_proj.weight.copy_(blk.out.weight)
        ref.out_proj.bias.zero_()
        mask = torch.ones(7, 7, dtype=torch.bool).triu(1)
        z = blk.ln1(x)
        want = ref(z, z, z, attn_mask=mask, need_weights=False)[0]
        assert torch.allclose(blk.heads(x).sum(2), want, atol=1e-5)


def test_patching_nothing_and_everything(cache):
    everything = [(c, r) for c in range(cache.net.n_comp) for r in range(len(ROLES))]
    assert abs(cache.recovery([])) < 1e-5
    assert abs(cache.recovery(everything) - 1) < 1e-5


def test_linear_score_matches_finite_difference(cache):
    """grad . delta must equal the slope of a tiny step along delta."""
    scores = A.atp(cache)
    c, r = divmod(int(scores.abs().argmax()), len(ROLES))
    eps = 1e-2
    slope = (A.alpha_sweep(cache, c, r, [eps])[0] - A.alpha_sweep(cache, c, r, [-eps])[0]) / (2 * eps)
    assert slope == pytest.approx(float(scores[c, r]), rel=0.02, abs=1e-5)


def test_one_step_ig_is_midpoint_gradient(cache):
    assert torch.allclose(A.ig_inputs(cache, 1), A.atp(cache, "midpoint"))


def test_layer_ig_converges_to_layer_effect(cache):
    """Completeness: with many steps, a layer's scores sum to the effect of patching the whole layer."""
    scores = A.ig_activations(cache, 40)
    per = cache.net.n_heads + 1
    for l in range(cache.net.n_layers):
        nodes = [(c, r) for c in range(l * per, (l + 1) * per) for r in range(len(ROLES))]
        assert float(scores[l * per:(l + 1) * per].sum()) == pytest.approx(cache.recovery(nodes), rel=0.02, abs=1e-3)


def test_top_k_skips_inactive_and_orders_by_magnitude():
    score = torch.zeros(2, len(ROLES))
    score[0, 1], score[1, 2], score[1, 3] = -5.0, 3.0, 9.0
    active = torch.ones_like(score, dtype=torch.bool)
    active[1, 3] = False
    assert A.top_k(score, active, 2) == [(0, 1), (1, 2)]


def test_config_is_consistent():
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config.json")))
    assert cfg["train"]["curriculum"][-1] == cfg["model"]["n_pairs"]
    assert cfg["model"]["n_keys"] >= cfg["model"]["n_pairs"]
    assert cfg["eval"]["main_ig_steps"] in cfg["eval"]["ig_steps"]
    assert len(cfg["seeds"]) >= 3
