"""Classical exponential-kernel Hawkes process fitted by maximum likelihood."""
import torch


def hawkes_loglik(raw, gaps):
    """raw = (log mu, log alpha, log beta). Returns per-event ll and compensator."""
    mu, alpha, beta = torch.exp(raw)
    S = torch.zeros(gaps.shape[0], dtype=gaps.dtype)
    lls, comps = [], []
    for i in range(gaps.shape[1]):              # O(N) recursion over events
        decay = torch.exp(-beta * gaps[:, i])
        comp = mu * gaps[:, i] + S / beta * (1 - decay)
        lls.append(torch.log(mu + S * decay) - comp)
        comps.append(comp)
        S = S * decay + alpha * beta
    return torch.stack(lls, 1), torch.stack(comps, 1)


def fit_hawkes(gaps, iters=100):
    gaps = gaps.double()
    raw = torch.log(torch.tensor([0.5 / gaps.mean().item(), 0.5, 1.0],
                                 dtype=torch.float64)).requires_grad_()
    opt = torch.optim.LBFGS([raw], lr=0.5, max_iter=iters,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = -hawkes_loglik(raw, gaps)[0].mean()
        loss.backward()
        return loss

    opt.step(closure)
    return raw.detach()
