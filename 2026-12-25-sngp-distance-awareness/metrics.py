"""Metrics and post-hoc baselines, all implemented with tensor ops."""
import torch
import torch.nn.functional as F


def accuracy(probs, y):
    return (probs.argmax(1) == y).float().mean().item()


def nll(probs, y):
    return -torch.log(probs[torch.arange(len(y)), y].clamp_min(1e-12)).mean().item()


def ece(probs, y, bins=15):
    """Expected calibration error with equal-width confidence bins."""
    conf, pred = probs.max(1)
    correct = (pred == y).double()
    idx = torch.clamp((conf * bins).long(), max=bins - 1)
    gap = torch.zeros(bins, dtype=torch.float64).scatter_add_(0, idx, correct - conf.double())
    return (gap.abs().sum() / len(y)).item()


def auroc(score_in, score_out):
    """P(score_out > score_in) with ties counted half (Mann-Whitney U with average ranks)."""
    scores = torch.cat([score_in, score_out]).double()
    _, inverse, counts = torch.unique(scores, sorted=True, return_inverse=True, return_counts=True)
    avg_rank = torch.cumsum(counts, 0).double() - (counts.double() - 1) / 2
    ranks = avg_rank[inverse]
    n_in, n_out = len(score_in), len(score_out)
    return ((ranks[n_in:].sum() - n_out * (n_out + 1) / 2) / (n_in * n_out)).item()


def aurc(uncertainty, correct):
    """Area under the risk-coverage curve: mean error over all coverages, most certain first."""
    order = torch.argsort(uncertainty, stable=True)
    errors = 1.0 - correct[order].double()
    return (torch.cumsum(errors, 0) / torch.arange(1, len(errors) + 1)).mean().item()


def fit_temperature(logits, y, iters=50):
    """One scalar T minimising validation NLL."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()


def mahalanobis_fit(h, y, n_classes):
    means = torch.stack([h[y == k].mean(0) for k in range(n_classes)])
    centred = (h - means[y]).double()
    cov = centred.t() @ centred / len(h)
    prec = torch.linalg.inv(cov + 1e-6 * torch.eye(h.shape[1], dtype=torch.float64))
    return means.double(), prec


def mahalanobis_score(h, means, prec):
    """Squared distance to the nearest class mean under a tied covariance."""
    d = h.double().unsqueeze(1) - means.unsqueeze(0)
    return torch.stack([((d[:, k] @ prec) * d[:, k]).sum(1) for k in range(len(means))], 1).min(1).values


def knn_score(h_train, h, k=10, chunk=2000):
    """Distance to the k-th nearest training point on L2-normalised features."""
    bank = F.normalize(h_train, dim=1)
    out = []
    for part in F.normalize(h, dim=1).split(chunk):
        sim = (part @ bank.t()).topk(k, 1).values[:, -1]
        out.append(torch.sqrt((2 - 2 * sim).clamp_min(0)))
    return torch.cat(out)
