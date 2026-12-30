"""Sequential recommendation: synthetic world, exact Bayes oracle, models, losses, metrics."""
import copy
import itertools
import math
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- data
class World:
    """Item ids are 0..V-1 here; the neural nets use id+1 (0 is padding).

    P(next = j | history, user pair {a,b}) =
        w_lag1 * S1[x_{t-1}, j] + w_lag2 * S2[x_{t-2}, j]
      + w_interest * (Q_a[j] + Q_b[j]) / 2 + w_noise * G[j]
    A missing lag (start of a sequence) gives its weight to the interest term.
    """

    def __init__(self, cfg, seed):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        V, C = cfg["n_items"], cfg["n_clusters"]
        self.V, self.C = V, C
        self.cluster = rng.permutation(np.arange(V) % C)
        pop = rng.permutation(1.0 / np.arange(1, V + 1) ** cfg["zipf"])
        self.G = pop / pop.sum()
        self.Q = np.zeros((C, V))
        for c in range(C):
            m = self.cluster == c
            self.Q[c, m] = pop[m] / pop[m].sum()
        self.S = [self._successors(rng), self._successors(rng)]
        self.pairs = np.array(list(itertools.combinations(range(C), 2)))

    def _successors(self, rng):
        """Each cluster points to a next cluster; each item has a few successors there."""
        next_cluster = rng.permutation(self.C)
        S = np.zeros((self.V, self.V))
        for i in range(self.V):
            members = np.flatnonzero(self.cluster == next_cluster[self.cluster[i]])
            S[i, rng.choice(members, self.cfg["n_succ"], replace=False)] = self.cfg["succ_weights"]
        return S

    def base_prob(self, x1, x2):
        """Part of the next-item distribution that does not depend on the user (n, V).

        x1, x2 are the previous and second previous item, -1 if absent.
        Returns (base, interest_weight)."""
        c = self.cfg
        base = np.tile(c["w_noise"] * self.G, (len(x1), 1))
        wi = np.full(len(x1), c["w_interest"])
        for x, S, w in ((x1, self.S[0], c["w_lag1"]), (x2, self.S[1], c["w_lag2"])):
            has = x >= 0
            base[has] += w * S[x[has]]
            wi[~has] += w
        return base, wi

    def sample(self, rng):
        c = self.cfg
        n, L = c["n_users"], c["max_len"]
        lengths = rng.integers(c["min_len"], L + 1, n)
        pair = rng.integers(0, len(self.pairs), n)
        interest = 0.5 * (self.Q[self.pairs[pair, 0]] + self.Q[self.pairs[pair, 1]])
        seqs = np.full((n, L), -1, dtype=np.int64)
        for t in range(L):
            x1 = seqs[:, t - 1] if t >= 1 else np.full(n, -1)
            x2 = seqs[:, t - 2] if t >= 2 else np.full(n, -1)
            base, wi = self.base_prob(x1, x2)
            cdf = np.cumsum(base + wi[:, None] * interest, axis=1)
            u = rng.random(n) * cdf[:, -1]
            seqs[:, t] = np.minimum((cdf < u[:, None]).sum(1), self.V - 1)
        return [seqs[u, : lengths[u]] for u in range(n)], pair

    def posterior_predictive(self, history):
        """Exact Bayes next-item distribution: the hidden cluster pair is marginalised."""
        h = np.asarray(history)
        x1 = np.concatenate([[-1], h[:-1]])
        x2 = np.concatenate([[-1, -1], h[:-2]])[: len(h)]
        c = self.cfg
        b = c["w_noise"] * self.G[h]
        wi = np.full(len(h), c["w_interest"])
        for x, S, w in ((x1, self.S[0], c["w_lag1"]), (x2, self.S[1], c["w_lag2"])):
            has = x >= 0
            b[has] += w * S[x[has], h[has]]
            wi[~has] += w
        q = self.Q[:, h]  # (C, t)
        lik = b + wi * 0.5 * (q[self.pairs[:, 0]] + q[self.pairs[:, 1]])  # (pairs, t)
        logp = np.log(lik).sum(1)
        post = np.exp(logp - logp.max())
        post /= post.sum()
        cluster_w = np.zeros(self.C)
        np.add.at(cluster_w, self.pairs[:, 0], 0.5 * post)
        np.add.at(cluster_w, self.pairs[:, 1], 0.5 * post)
        last1 = np.array([h[-1]])
        last2 = np.array([h[-2] if len(h) > 1 else -1])
        base, wi_next = self.base_prob(last1, last2)
        return base[0] + wi_next[0] * (cluster_w @ self.Q)


def make_dataset(data_cfg, seed):
    world = World(data_cfg, seed)
    seqs, _ = world.sample(np.random.default_rng(10_000 + seed))
    train = [s[:-2] for s in seqs]
    splits = {
        "val": ([s[:-2] for s in seqs], np.array([s[-2] for s in seqs])),
        "test": ([s[:-1] for s in seqs], np.array([s[-1] for s in seqs])),
    }
    truth = {k: np.stack([world.posterior_predictive(h) for h in v[0]]) for k, v in splits.items()}
    return {"world": world, "train": train, "splits": splits, "truth": truth}


def pad_left(seqs, length):
    """Item ids shifted by one, left padded with 0, keeping the most recent items."""
    out = np.zeros((len(seqs), length), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[-length:]
        if len(s):
            out[i, length - len(s):] = s + 1
    return torch.from_numpy(out)


# --------------------------------------------------------------------------- metrics
def ranking_metrics(scores, target, truth, k=10):
    """Full ranking over all items (seen items are not filtered; the generator repeats).

    hr / ndcg use the sampled target; ehr is the true probability mass of the top k,
    i.e. HR@k with the sampling noise of the target integrated out."""
    scores = np.asarray(scores, dtype=np.float64)
    n = len(target)
    rank = (scores > scores[np.arange(n), target][:, None]).sum(1)
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    hit = rank < k
    return {
        "hr": float(hit.mean()),
        "ndcg": float(np.where(hit, 1 / np.log2(rank + 2), 0).mean()),
        "ehr": float(np.take_along_axis(truth, top, 1).sum(1).mean()),
    }


def successor_recall(scores, hist, world, k=10):
    """Share of the true successors of the last item (lag 1) and of the item before it
    (lag 2) that appear in the top k, averaged over users."""
    top = np.argpartition(-np.asarray(scores), k - 1, axis=1)[:, :k]
    out = []
    for lag in (1, 2):
        S = world.S[lag - 1][[h[-lag] for h in hist]]
        out.append(float((np.take_along_axis(S, top, 1) > 0).sum(1).mean() / world.cfg["n_succ"]))
    return {"lag1": out[0], "lag2": out[1]}


def kl_to_truth(logp, truth):
    return float((truth * (np.log(truth + 1e-300) - logp)).sum(1).mean())


# --------------------------------------------------------------------------- non-neural baselines
def baseline_scores(name, data, split):
    world, train = data["world"], data["train"]
    V = world.V
    hist = data["splits"][split][0]
    pop = np.bincount(np.concatenate(train), minlength=V).astype(float)
    pop /= pop.sum()
    if name == "popularity":
        return np.tile(pop, (len(hist), 1))
    lags = {"markov1": [1], "markov_lag12": [1, 2]}[name]
    scores = np.tile(1e-3 * pop, (len(hist), 1))  # popularity back-off for ties
    for lag in lags:
        T = np.zeros((V, V))
        for s in train:
            np.add.at(T, (s[:-lag], s[lag:]), 1.0)
        T /= np.maximum(T.sum(1, keepdims=True), 1)
        scores += T[[h[-lag] for h in hist]]
    return scores


# --------------------------------------------------------------------------- models
class Block(nn.Module):
    """Pre-norm causal self-attention block, written out by hand."""

    def __init__(self, d, heads, dropout, ffn):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.ffn = None
        if ffn:
            self.n2 = nn.LayerNorm(d)
            self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, mask):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        att = q @ k.transpose(-1, -2) / math.sqrt(d // self.heads)
        att = att.masked_fill(~mask, -1e9).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(B, L, d)
        x = x + self.drop(self.out(y))
        if self.ffn is not None:
            x = x + self.drop(self.ffn(self.n2(x)))
        return x


def attention_mask(x):
    """(B,1,L,L): position i may attend to j <= i that is not padding (or to itself)."""
    L = x.shape[1]
    causal = torch.ones(L, L, dtype=torch.bool).tril()
    mask = causal[None] & (x != 0)[:, None, :]
    return (mask | torch.eye(L, dtype=torch.bool)[None])[:, None]


class SeqRec(nn.Module):
    def __init__(self, n_items, m, arch="sasrec"):
        super().__init__()
        d = m["d"]
        self.arch, self.context = arch, m["context"]
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)
        nn.init.normal_(self.item.weight, std=d ** -0.5)
        with torch.no_grad():
            self.item.weight[0] = 0
        self.out_item = None
        if not m.get("tied", True):
            self.out_item = nn.Embedding(n_items + 1, d)
            nn.init.normal_(self.out_item.weight, std=d ** -0.5)
        self.drop = nn.Dropout(m["dropout"])
        self.norm = nn.LayerNorm(d)
        if arch == "sasrec":
            self.pos = nn.Parameter(torch.randn(m["context"], d) * 0.02) if m["positional"] else None
            self.blocks = nn.ModuleList(
                [Block(d, m["n_heads"], m["dropout"], m["ffn"]) for _ in range(m["n_layers"])])
        elif arch == "gru":
            self.gru = nn.GRU(d, d, batch_first=True)
        else:
            raise ValueError(arch)

    def forward(self, x):
        h = self.item(x) * math.sqrt(self.item.embedding_dim)
        if self.arch == "sasrec":
            if self.pos is not None:
                h = h + self.pos[-x.shape[1]:]
            h = self.drop(h)
            mask = attention_mask(x)
            for b in self.blocks:
                h = b(h, mask)
        else:
            h, _ = self.gru(self.drop(h))
        return self.norm(h)

    def out_table(self):
        """Output item embeddings (V+1, d); tied to the input table by default."""
        return (self.item if self.out_item is None else self.out_item).weight

    def scores(self, h):
        return h @ self.out_table()[1:].T


# --------------------------------------------------------------------------- losses
def sample_negatives(pos, n_items, k, generator=None):
    """k uniform negatives per positive, never equal to it. ids are 0-based."""
    neg = torch.randint(0, n_items - 1, (len(pos), k), generator=generator)
    return neg + (neg >= pos[:, None]).long()


def gbce_beta(k, n_items, t):
    """Exponent on the positive probability (Petrov & Macdonald, 2023)."""
    alpha = k / (n_items - 1)
    return alpha * (t * (1 - 1 / alpha) + 1 / alpha)


def bce_loss(s_pos, s_neg, beta=1.0):
    """-(beta log sig(s+) + sum_k log(1 - sig(s-))) / (k+1), mean over positions."""
    total = beta * F.logsigmoid(s_pos) + F.logsigmoid(-s_neg).sum(1)
    return -(total / (s_neg.shape[1] + 1)).mean()


def sampled_softmax_loss(s_pos, s_neg, n_items, correct=True):
    """Softmax over 1 positive + k uniform negatives.

    With the logQ correction each negative logit gets -log(k / (V-1)), so that
    sum_k exp(s_neg) is an unbiased estimate of the sum over all V-1 negatives."""
    if correct:
        s_neg = s_neg + math.log((n_items - 1) / s_neg.shape[1])
    logits = torch.cat([s_pos[:, None], s_neg], 1)
    return F.cross_entropy(logits, torch.zeros(len(s_pos), dtype=torch.long))


def compute_loss(model, h, pos, n_items, spec):
    kind = spec["loss"]
    if kind == "ce":
        return F.cross_entropy(model.scores(h), pos)
    neg = sample_negatives(pos, n_items, spec["k"])
    E = model.out_table()
    s_pos = (h * E[pos + 1]).sum(-1)
    s_neg = torch.bmm(F.embedding(neg + 1, E), h[:, :, None]).squeeze(-1)
    if kind == "bce":
        return bce_loss(s_pos, s_neg)
    if kind == "gbce":
        return bce_loss(s_pos, s_neg, gbce_beta(spec["k"], n_items, spec["t"]))
    if kind == "ss":
        return sampled_softmax_loss(s_pos, s_neg, n_items, spec.get("correct", True))
    raise ValueError(kind)


# --------------------------------------------------------------------------- train / eval
@torch.no_grad()
def predict(model, hist, batch=512):
    model.eval()
    x = pad_left(hist, model.context)
    return torch.cat([model.scores(model(x[i:i + batch])[:, -1]) for i in range(0, len(x), batch)]).numpy()


def evaluate(model, data, split, sigmoid):
    scores = predict(model, data["splits"][split][0])
    truth = data["truth"][split]
    out = ranking_metrics(scores, data["splits"][split][1], truth)
    out.update(successor_recall(scores, data["splits"][split][0], data["world"]))
    s = torch.from_numpy(scores).double()
    if sigmoid:  # BCE-type scores are per-item logits
        logq = F.logsigmoid(s)
        out["prob_mass"] = float(logq.exp().sum(1).mean())
        out["kl"] = kl_to_truth(logq.log_softmax(1).numpy(), truth)
    else:
        out["kl"] = kl_to_truth(s.log_softmax(1).numpy(), truth)
    return out


def train_model(data, model_cfg, train_cfg, spec, seed):
    """Early stopping on validation NDCG@10; test is scored once with the best weights."""
    torch.manual_seed(seed)
    V = data["world"].V
    mcfg = {**model_cfg, **spec.get("model", {})}
    model = SeqRec(V, mcfg, spec.get("arch", "sasrec"))
    L = mcfg["context"]
    seq = pad_left(data["train"], data["world"].cfg["max_len"] - 2)
    # fixed non-overlapping windows, so that a short context still trains on every transition
    x_all, y_all = seq[:, :-1], seq[:, 1:]
    T = x_all.shape[1]
    wins = [(max(0, e - L), e) for e in range(T, 0, -L)]
    xs = torch.cat([F.pad(x_all[:, a:b], (L - (b - a), 0)) for a, b in wins])
    ys = torch.cat([F.pad(y_all[:, a:b], (L - (b - a), 0)) for a, b in wins])
    keep = ((xs != 0) & (ys != 0)).any(1)
    xs, ys = xs[keep], ys[keep]
    batch = train_cfg["batch"] * max(1, len(xs) // len(data["train"]))  # similar steps per epoch

    opt = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"], betas=(0.9, 0.98))
    sigmoid = spec["loss"] in ("bce", "gbce")
    best, best_state, best_epoch, bad, curve = -1.0, None, 0, 0, []
    start = time.time()
    for epoch in range(1, train_cfg["max_epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(xs)).split(batch):
            x, y = xs[idx], ys[idx]
            cols = (x != 0).any(0)
            x, y = x[:, cols], y[:, cols]  # drop all-padding columns (they are on the left)
            h = model(x)
            valid = (x != 0) & (y != 0)
            loss = compute_loss(model, h[valid], y[valid] - 1, V, spec)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % train_cfg["eval_every"] == 0 or epoch == train_cfg["max_epochs"]:
            scores = predict(model, data["splits"]["val"][0])
            val = ranking_metrics(scores, data["splits"]["val"][1], data["truth"]["val"])
            curve.append([epoch, val["ndcg"], val["ehr"]])
            if val["ndcg"] > best:
                best, best_epoch, bad = val["ndcg"], epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= train_cfg["patience"]:
                    break
    model.load_state_dict(best_state)
    out = evaluate(model, data, "test", sigmoid)
    out.update(best_epoch=best_epoch, last_epoch=epoch, capped=bad < train_cfg["patience"],
               seconds=time.time() - start, curve=curve)
    return out
