"""Two-tower retrieval with in-batch sampled softmax and tunable logQ correction,
plus MF-BPR and popularity baselines (all implemented here)."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F


class Tower(nn.Module):
    def __init__(self, n, emb, hidden, mlp=True):
        super().__init__()
        self.emb = nn.Embedding(n, emb)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.mlp = nn.Sequential(nn.Linear(emb, hidden), nn.ReLU(), nn.Linear(hidden, emb)) if mlp else None

    def forward(self, idx):
        h = self.emb(idx)
        if self.mlp is not None:
            h = h + self.mlp(h)
        return F.normalize(h, dim=-1)


class TwoTower(nn.Module):
    def __init__(self, nu, ni, emb=32, hidden=64, mlp=True):
        super().__init__()
        self.ut, self.it = Tower(nu, emb, hidden, mlp), Tower(ni, emb, hidden, mlp)

    @torch.no_grad()
    def score_matrix(self):
        return (self.ut(torch.arange(self.ut.emb.num_embeddings)) @
                self.it(torch.arange(self.it.emb.num_embeddings)).T).numpy()


def inbatch_loss(zu, zi, items, logq, tau, lam):
    """Sampled-softmax with in-batch negatives.
    logits_ij = zu_i.zi_j / tau - lam * log Q_{j}, Q = item sampling prob. in batch stream.
    lam=0: uncorrected; lam=1: standard logQ correction (Yi et al. 2019).
    Duplicate items of the positive in the batch are masked out of the negatives."""
    logits = zu @ zi.T / tau - lam * logq[items][None, :]
    same = items[:, None] == items[None, :]
    eye = torch.eye(len(items), dtype=torch.bool)
    logits = logits.masked_fill(same & ~eye, -1e9)
    return F.cross_entropy(logits, torch.arange(len(items)))


def train_twotower(data, counts, cfg, seed, lam, mlp=True, tau=None, epochs=None):
    torch.manual_seed(seed); np.random.seed(seed)
    tau = tau or cfg["temperature"]; epochs = epochs or cfg["epochs"]
    nu, ni = data["n_users"], data["n_items"]
    m = TwoTower(nu, ni, cfg["emb_dim"], cfg["hidden"], mlp)
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"])
    pairs = np.stack([np.repeat(np.arange(nu), data["train"].shape[1]), data["train"].ravel()], 1)
    pairs = torch.tensor(pairs)
    p = (counts + 1.0) / (counts + 1.0).sum()          # empirical Q (smoothed)
    logq = torch.tensor(np.log(p), dtype=torch.float32)
    bs = cfg["batch_size"]
    for ep in range(epochs):
        perm = torch.randperm(len(pairs))
        for s in range(0, len(perm) - bs + 1, bs):
            b = pairs[perm[s:s + bs]]
            loss = inbatch_loss(m.ut(b[:, 0]), m.it(b[:, 1]), b[:, 1], logq, tau, lam)
            opt.zero_grad(); loss.backward(); opt.step()
    return m.score_matrix()


def train_bpr(data, cfg, seed, dim=32, epochs=None):
    """Matrix factorisation with BPR loss and uniform negative sampling."""
    torch.manual_seed(seed)
    nu, ni = data["n_users"], data["n_items"]
    U = nn.Embedding(nu, dim); V = nn.Embedding(ni, dim)
    nn.init.normal_(U.weight, std=0.1); nn.init.normal_(V.weight, std=0.1)
    opt = torch.optim.Adam(list(U.parameters()) + list(V.parameters()), lr=cfg["lr"])
    pairs = torch.tensor(np.stack([np.repeat(np.arange(nu), data["train"].shape[1]), data["train"].ravel()], 1))
    tm = torch.tensor(data["train_mask"])
    bs = cfg["batch_size"]
    for ep in range(epochs or cfg["epochs"]):
        perm = torch.randperm(len(pairs))
        for s in range(0, len(perm) - bs + 1, bs):
            b = pairs[perm[s:s + bs]]
            neg = torch.randint(0, ni, (bs,))
            ok = ~tm[b[:, 0], neg]
            u, i, j = U(b[:, 0]), V(b[:, 1]), V(neg)
            x = (u * (i - j)).sum(-1)
            loss = -(F.logsigmoid(x) * ok).sum() / ok.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
    return (U.weight @ V.weight.T).detach().numpy()


def popularity_scores(counts, nu):
    return np.tile(counts.astype(float), (nu, 1))
