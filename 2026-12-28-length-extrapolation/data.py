"""Three synthetic tasks that need positional information in different ways.

Each generator returns (tokens, targets): targets has the shape of tokens and is -100
wherever a position is not scored. All rows of a batch share one length, so there is
no padding.

lag    : predict the symbol LAG steps back          -> fixed relative offset
marker : one MARK token; repeat the symbol after it -> found by content, any distance
copy   : x1..xn SEP -> x1..xn                       -> offset n+1 grows with length
"""
import torch

N_SYM = 16  # symbols: ids 0..15
MARK = N_SYM
SEP = N_SYM + 1
VOCAB = N_SYM + 2
LAG = 5
IGNORE = -100

TASKS = ["lag", "marker", "copy"]
# size = sequence length (lag, marker) or string length (copy)
TRAIN_SIZES = {"lag": (8, 20), "marker": (8, 20), "copy": (2, 10)}


def lag_batch(batch, n, gen):
    x = torch.randint(N_SYM, (batch, n), generator=gen)
    y = torch.full_like(x, IGNORE)
    y[:, LAG:] = x[:, :-LAG]
    return x, y


def marker_batch(batch, n, gen):
    """Exactly one MARK per row, uniform over positions 0..n-3. Every position after
    the marked symbol must predict that symbol."""
    x = torch.randint(N_SYM, (batch, n), generator=gen)
    m = torch.randint(n - 2, (batch, 1), generator=gen)
    x.scatter_(1, m, MARK)
    answer = x.gather(1, m + 1)
    later = torch.arange(n)[None, :] >= m + 2
    y = torch.where(later, answer, IGNORE)
    return x, y


def copy_batch(batch, n, gen):
    s = torch.randint(N_SYM, (batch, n), generator=gen)
    x = torch.cat([s, torch.full((batch, 1), SEP), s[:, :-1]], 1)
    y = torch.full_like(x, IGNORE)
    y[:, n:] = s
    return x, y


MAKERS = {"lag": lag_batch, "marker": marker_batch, "copy": copy_batch}


def make_batch(task, batch, size, gen):
    return MAKERS[task](batch, size, gen)


def max_train_length(task):
    """Number of tokens in the longest training sequence."""
    return make_batch(task, 1, TRAIN_SIZES[task][1], torch.Generator().manual_seed(0))[0].shape[1]
