"""Causal Transformer with five positional schemes, written from scratch.

Only torch tensors, nn.Linear / Embedding / LayerNorm and autograd are used; attention,
RoPE, ALiBi and length-adaptive temperature are implemented here.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMES = ["none", "learned", "sinusoidal", "rope", "alibi"]


def sinusoidal_table(n, d):
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2) / d)
    out = torch.zeros(n, d)
    out[:, 0::2] = torch.sin(pos * freq)
    out[:, 1::2] = torch.cos(pos * freq)
    return out


def rope_rotate(x, positions, base):
    """Rotate consecutive feature pairs of x (..., n, dh) by position-dependent angles."""
    dh = x.shape[-1]
    freq = base ** (-torch.arange(0, dh, 2, dtype=torch.float32) / dh)
    ang = positions.float()[:, None] * freq          # (n, dh/2)
    cos, sin = ang.cos(), ang.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


def alibi_bias(n, heads, scale=1.0):
    """(heads, n, n) penalty  -m_h * (i - j)  with m_h = scale * 2^(-8h/heads)."""
    m = scale * 2.0 ** (-8.0 * torch.arange(1, heads + 1, dtype=torch.float32) / heads)
    i = torch.arange(n)
    dist = (i[:, None] - i[None, :]).clamp(min=0).float()
    return -m[:, None, None] * dist


def length_beta(n, train_len):
    """Per-query inverse temperature  max(1, log(i+1) / log(train_len)), i = 0..n-1."""
    seen = torch.arange(1, n + 1, dtype=torch.float32)
    return (seen.log() / math.log(train_len)).clamp(min=1.0)


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x, pos, rope_base, slope_scale, train_len):
        b, n, d = x.shape
        q, k, v = (t.view(b, n, self.heads, -1).transpose(1, 2)
                   for t in self.qkv(x).chunk(3, -1))
        if pos == "rope":
            p = torch.arange(n)
            q, k = rope_rotate(q, p, rope_base), rope_rotate(k, p, rope_base)
        s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        if pos == "alibi":
            s = s + alibi_bias(n, self.heads, slope_scale)
        if train_len is not None:                     # test-time sharpening
            s = s * length_beta(n, train_len)[None, None, :, None]
        causal = torch.ones(n, n, dtype=torch.bool).tril()
        a = s.masked_fill(~causal, float("-inf")).softmax(-1)
        return self.out((a @ v).transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))


class Transformer(nn.Module):
    def __init__(self, vocab, d=64, heads=4, layers=3, pos="rope", max_len=256,
                 rope_base=10000.0, slope_scale=1.0):
        super().__init__()
        assert pos in SCHEMES
        self.pos, self.rope_base, self.slope_scale = pos, rope_base, slope_scale
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.1)
        if pos == "learned":
            self.pos_emb = nn.Parameter(0.1 * torch.randn(max_len, d))
        elif pos == "sinusoidal":
            # scaled to the same order of magnitude as the token embeddings
            self.register_buffer("pos_emb", 0.1 * sinusoidal_table(max_len, d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x, train_len=None):
        """train_len: if given, sharpen attention for queries beyond that length."""
        h = self.emb(x)
        if self.pos in ("learned", "sinusoidal"):
            h = h + self.pos_emb[: x.shape[1]]
        for blk in self.blocks:
            h = h + blk.attn(blk.n1(h), self.pos, self.rope_base, self.slope_scale, train_len)
            h = h + blk.ff(blk.n2(h))
        return self.head(self.norm(h))


def loss_fn(logits, y):
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
