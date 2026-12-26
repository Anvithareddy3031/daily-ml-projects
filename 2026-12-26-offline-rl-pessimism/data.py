"""Offline datasets collected from eps-greedy versions of the optimal policy."""
import numpy as np


def collect(env, eps, n, horizon, seed):
    """Return dict of arrays s, a, r, s2, done, ep. eps=None gives i.i.d. uniform (s, a) pairs."""
    rng = np.random.default_rng(seed)
    cdf = env.P.cumsum(2)

    def step(s, a):
        t = min(int(np.searchsorted(cdf[s, a], rng.random() * cdf[s, a, -1], side="right")),
                env.n_states - 1)
        return t, env.arrive_reward[t], bool(env.terminal[t])

    rows = []
    if eps is None:
        for i in range(n):
            s, a = int(rng.choice(env.valid)), int(rng.integers(env.n_actions))
            rows.append((s, a, *_reorder(step(s, a)), i))
    else:
        greedy = env.optimal_q().argmax(1)
        ep = 0
        while len(rows) < n:
            s = int(rng.choice(env.valid))
            for _ in range(horizon):
                a = int(rng.integers(env.n_actions)) if rng.random() < eps else int(greedy[s])
                t, r, done = step(s, a)
                rows.append((s, a, r, t, done, ep))
                s = t
                if done or len(rows) == n:
                    break
            ep += 1
    s, a, r, s2, done, ep = map(np.array, zip(*rows))
    return {"s": s.astype(np.int64), "a": a.astype(np.int64), "r": r.astype(np.float32),
            "s2": s2.astype(np.int64), "done": done.astype(np.float32), "ep": ep}


def _reorder(out):
    t, r, done = out
    return r, t, done


def top_episodes(data, frac, gamma):
    """Indices of transitions in the best `frac` of episodes by discounted return."""
    eps = data["ep"]
    starts = np.flatnonzero(np.r_[True, eps[1:] != eps[:-1]])
    t = np.arange(len(eps)) - np.repeat(starts, np.diff(np.r_[starts, len(eps)]))
    returns = np.add.reduceat(data["r"] * gamma**t, starts)
    k = max(1, int(round(frac * len(starts))))
    best = eps[starts][np.argsort(-returns, kind="stable")[:k]]
    return np.flatnonzero(np.isin(eps, best))
