import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data import VOCAB, decode_ids, encode, split_of  # noqa: E402
from decode import NeuralDraft, NgramDraft, autoregressive, speculative, verify  # noqa: E402
from model import GPT  # noqa: E402


def tiny(seed, d=32):
    torch.manual_seed(seed)
    m = GPT(VOCAB, 64, d, 2, 2)
    with torch.no_grad():
        m.head.weight *= 20  # make the random model's distribution non-uniform
    return m.eval()


def test_encode_roundtrip_and_split():
    s = "def f(x):\n\treturn x\n"
    assert decode_ids(encode(s)) == s
    assert split_of("a/b.py") == split_of("a/b.py")


def test_causal_and_cache_matches_full_forward_after_rewind():
    m = tiny(0)
    x = torch.randint(0, VOCAB, (1, 20))
    with torch.no_grad():
        full = m(x)
        c = m.new_cache()
        m(x[:, :7], c)
        m(torch.randint(0, VOCAB, (1, 5)), c)  # junk that gets rolled back
        c.rewind(7)
        rest = m(x[:, 7:], c)
        y = x.clone()
        y[0, 10:] = 0
        assert torch.allclose(m(y)[0, :10], full[0, :10], atol=1e-5)
    assert torch.allclose(rest, full[:, 7:], atol=1e-5)


def test_verify_marginal_is_target_distribution():
    p = torch.tensor([0.5, 0.3, 0.15, 0.05])
    q = torch.tensor([0.1, 0.2, 0.3, 0.4])
    n = 40000
    tv = {}
    for mode in ("correct", "no_residual", "no_check"):
        gen = torch.Generator().manual_seed(0)
        counts = torch.zeros(4)
        for d in torch.multinomial(q, n, replacement=True, generator=gen).tolist():
            counts[verify(p, q, d, gen, mode)[1]] += 1
        tv[mode] = 0.5 * float((counts / n - p).abs().sum())
    assert tv["correct"] < 0.01
    assert tv["no_residual"] > 0.05 and tv["no_check"] > 0.3


def test_greedy_speculative_equals_greedy_autoregressive():
    target, draft = tiny(1), NeuralDraft(tiny(2, d=16))
    prompt = [5, 6, 7, 8]
    ref, _ = autoregressive(target, prompt, 30, 0.0, torch.Generator())
    for d, k, tau in ((draft, 4, 0.0), (draft, 8, 0.5), (NgramDraft(min_n=1), 4, 0.0),
                      (NeuralDraft(target), 5, 0.0)):
        out, st = speculative(target, d, prompt, 30, k, tau, 0.0, torch.Generator())
        assert out == ref


def test_perfect_draft_accepts_everything():
    target = tiny(3)
    out, st = speculative(target, NeuralDraft(target), [1, 2, 3], 30, 4, 0.0, 1.0,
                          torch.Generator().manual_seed(0))
    assert len(out) == 30 and st["accepted"] == st["drafted"]
    assert st["target_calls"] == 6  # 5 tokens per call


def test_gate_drafts_fewer_tokens():
    target, draft = tiny(4), NeuralDraft(tiny(5, d=16))
    g = lambda: torch.Generator().manual_seed(0)
    _, loose = speculative(target, draft, [1, 2], 20, 8, 0.0, 1.0, g())
    _, tight = speculative(target, draft, [1, 2], 20, 8, 1.01, 1.0, g())
    assert tight["drafted"] / tight["target_calls"] <= 1 < loose["drafted"] / loose["target_calls"]


def test_ngram_lookup():
    d = NgramDraft(min_n=2)
    assert d.match([1, 2, 3, 4, 9, 1, 2, 3])[:2] == [4, 9]
    assert d.match([1, 2, 3, 4]) == []
