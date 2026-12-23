"""Small pre-LN transformer written from scratch, with per-component patching.

A "component" is one attention head or one MLP; its output is what it adds to
the residual stream, a tensor [batch, time, d_model].
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from task import seq_len, vocab_size


class Block(nn.Module):
    def __init__(self, d, h, d_mlp):
        super().__init__()
        self.h, self.dh = h, d // h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, d_mlp), nn.GELU(), nn.Linear(d_mlp, d))

    def heads(self, x):
        """Per-head outputs [B, T, H, d]; their sum is ordinary multi-head attention."""
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        score = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        causal = torch.ones(T, T, dtype=torch.bool).triu(1)
        z = F.softmax(score.masked_fill(causal, -torch.inf), -1) @ v  # [B,H,T,dh]
        W = self.out.weight.view(d, self.h, self.dh)
        return torch.einsum("bhte,dhe->bthd", z, W)


class Transformer(nn.Module):
    def __init__(self, m):
        super().__init__()
        d = m["d_model"]
        self.n_layers, self.n_heads = m["n_layers"], m["n_heads"]
        self.tok = nn.Embedding(vocab_size(m), d)
        self.pos = nn.Parameter(torch.randn(seq_len(m), d) * 0.02)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(d, self.n_heads, m["d_mlp"]) for _ in range(self.n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.unembed = nn.Linear(d, vocab_size(m), bias=False)

    @property
    def n_comp(self):
        return self.n_layers * (self.n_heads + 1)

    def comp_names(self):
        return [n for l in range(self.n_layers)
                for n in [f"L{l}H{h}" for h in range(self.n_heads)] + [f"L{l}MLP"]]

    def embed(self, tok):
        # Positions are counted from the end, so shorter curriculum prompts share
        # the query-position embeddings with full-length ones.
        return self.tok(tok) + self.pos[-tok.shape[1]:]

    def forward(self, tok=None, emb=None, patch=None, keep=False):
        """patch: {comp_index: (mask [B,T] bool, value [B,T,d])} overwrites outputs.

        keep=True also returns the list of component outputs (graph attached).
        """
        x = self.embed(tok) if emb is None else emb
        outs = []

        def apply(c, o):
            if patch is not None and c in patch:
                mask, val = patch[c]
                o = torch.where(mask[..., None], val, o)
            outs.append(o)
            return o

        c = 0
        for blk in self.blocks:
            hs = blk.heads(x)
            add = 0
            for h in range(self.n_heads):
                add = add + apply(c, hs[:, :, h])
                c += 1
            x = x + add
            x = x + apply(c, blk.mlp(blk.ln2(x)))
            c += 1
        logits = self.unembed(self.ln_f(x[:, -1]))  # only the final position is scored
        return (logits, outs) if keep else logits
