"""Small causal transformer written from scratch, with a rewindable KV cache."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Cache:
    """Preallocated keys/values. Rewinding after a rejected draft is just lowering `n`."""

    def __init__(self, layers, heads, capacity, dim_head):
        self.k = [torch.zeros(heads, capacity, dim_head) for _ in range(layers)]
        self.v = [torch.zeros(heads, capacity, dim_head) for _ in range(layers)]
        self.n = 0

    def rewind(self, n):
        self.n = min(self.n, n)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cache=None, layer=0):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        past = 0
        if cache is not None:  # batch size is 1 during decoding
            past = cache.n
            cache.k[layer][:, past:past + T] = k[0]
            cache.v[layer][:, past:past + T] = v[0]
            k = cache.k[layer][None, :, :past + T]
            v = cache.v[layer][None, :, :past + T]
        att = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        future = torch.ones(T, past + T, dtype=torch.bool).triu(past + 1)
        att = att.masked_fill(future, float("-inf")).softmax(-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, block, d, layers, heads):
        super().__init__()
        self.block, self.heads, self.d = block, heads, d
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def new_cache(self):
        return Cache(len(self.blocks), self.heads, self.block, self.d // self.heads)

    def forward(self, idx, cache=None):
        past = 0 if cache is None else cache.n
        x = self.tok(idx) + self.pos(torch.arange(past, past + idx.shape[1]))
        for i, b in enumerate(self.blocks):
            x = b(x, cache, i)
        if cache is not None:
            cache.n = past + idx.shape[1]
        return self.head(self.ln(x))


def batches(data, block, batch, generator):
    ix = torch.randint(0, len(data) - block - 1, (batch,), generator=generator)
    x = torch.stack([data[i:i + block] for i in ix.tolist()])
    y = torch.stack([data[i + 1:i + block + 1] for i in ix.tolist()])
    return x, y


def train(model, data, block, steps, batch, lr, seed, teacher=None, log=None):
    """Cross-entropy on data, or KL to `teacher` (distillation) if one is given."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    warm = max(1, steps // 20)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm + 1))))
    for step in range(steps):
        x, y = batches(data, block, batch, g)
        logits = model(x)
        if teacher is None:
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        else:
            with torch.no_grad():
                t = teacher(x).log_softmax(-1)
            loss = F.kl_div(logits.log_softmax(-1), t, log_target=True, reduction="none").sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        if log and (step % 300 == 0 or step == steps - 1):
            log(f"  step {step} loss {loss.item():.3f}")
    return model


@torch.no_grad()
def nll(model, data, block, n_batches=40):
    g = torch.Generator().manual_seed(123)
    tot = 0.0
    for _ in range(n_batches):
        x, y = batches(data, block, 16, g)
        tot += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    return tot / n_batches
