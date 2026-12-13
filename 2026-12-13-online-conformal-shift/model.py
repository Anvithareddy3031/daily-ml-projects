import numpy as np, torch, torch.nn as nn

class MLP(nn.Module):
    def __init__(s, w, h, out=1):
        super().__init__(); s.net = nn.Sequential(nn.Linear(w, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, out))
    def forward(s, x): return s.net(x)

def pinball(pred, y, qs):
    d = y[:, None] - pred
    return torch.maximum(qs * d, (qs - 1) * d).mean()

def fit(X, y, w, hidden, epochs, seed, quantiles=None, lr=2e-3):
    """Point forecaster (MSE) or, if quantiles given, a joint quantile regressor (pinball)."""
    torch.manual_seed(seed)
    mu, sd = X.mean(), X.std()
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32); yt = torch.tensor((y - mu) / sd, dtype=torch.float32)
    qs = None if quantiles is None else torch.tensor(quantiles, dtype=torch.float32)
    m = MLP(w, hidden, 1 if qs is None else len(qs)); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]; p = m(Xt[b])
            loss = ((p[:, 0] - yt[b]) ** 2).mean() if qs is None else pinball(p, yt[b], qs)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    def predict(Xn):
        with torch.no_grad(): out = m(torch.tensor((Xn - mu) / sd, dtype=torch.float32)).numpy() * sd + mu
        return out[:, 0] if qs is None else out
    return predict
