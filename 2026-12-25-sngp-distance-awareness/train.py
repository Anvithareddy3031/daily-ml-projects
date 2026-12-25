import torch
import torch.nn.functional as F


def train(model, x, y, cfg, seed):
    """Adam + cosine schedule; minibatch order depends only on `seed`."""
    gen = torch.Generator().manual_seed(1000 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * (len(x) // cfg["batch_size"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(len(x), generator=gen)
        for i in range(len(x) // cfg["batch_size"]):
            idx = perm[i * cfg["batch_size"]: (i + 1) * cfg["batch_size"]]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    if model.gp is not None:
        with torch.no_grad():
            model.gp.fit_covariance(model.backbone(part) for part in x.split(2000))
    return model
