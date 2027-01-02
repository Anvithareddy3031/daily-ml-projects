"""Couplings between noise x0 and data x1."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def ot_pair(x0, x1, cost_map=None):
    """Reorder x1 so that sum ||x0_i - x1_pi(i)||^2 is minimal (exact minibatch OT).

    cost_map optionally projects both sets before computing the cost.
    """
    a, b = (x0, x1) if cost_map is None else (cost_map(x0), cost_map(x1))
    cost = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    _, col = linear_sum_assignment(cost.numpy())
    return x1[torch.from_numpy(np.asarray(col))]


def batch_stream(mix, batch, ot_batch, gen, cost_map=None):
    """Yield (x0, x1) training batches of size `batch` with OT solved in groups of `ot_batch`.

    ot_batch <= 1 gives the independent coupling. For ot_batch > batch one large
    problem is solved and its pairs are shuffled and used over several steps.
    """
    while True:
        n = max(batch, ot_batch)
        x0 = torch.randn(n, mix.d, generator=gen)
        x1 = mix.sample(n, gen)
        if ot_batch > 1:
            x1 = torch.cat([ot_pair(x0[i:i + ot_batch], x1[i:i + ot_batch], cost_map)
                            for i in range(0, n, ot_batch)])
        if n > batch:
            p = torch.randperm(n, generator=gen)
            x0, x1 = x0[p], x1[p]
        for i in range(0, n - batch + 1, batch):
            yield x0[i:i + batch], x1[i:i + batch]


def pair_stream(x0_all, x1_all, batch, gen):
    """Batches from a fixed set of pairs (used by reflow)."""
    while True:
        i = torch.randint(len(x0_all), (batch,), generator=gen)
        yield x0_all[i], x1_all[i]
