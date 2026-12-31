"""Synthetic point processes with exact conditional intensities.

For every generator we implement (a) a sampler and (b) an oracle that returns, for
each event i, log lambda(t_i | history) and Lambda_i = int_{t_{i-1}}^{t_i} lambda.
The per-event log-likelihood is log lambda - Lambda. t_0 = 0, empty history.
"""
import numpy as np
from scipy.stats import norm

HAWKES = dict(mu=0.5, alpha=0.8, beta=1.0)
DELAYED = dict(mu=0.5, alpha=0.8, d=1.0, s=0.15)
SELFC = dict(mu=1.0, alpha=1.0)
INHIB = dict(b=3.0, w=2.0, beta=1.0)


def softplus(x):
    return np.logaddexp(0.0, x)


# ---------------- Hawkes, exponential kernel: mu + sum alpha*beta*exp(-beta s)
def sim_hawkes(n, rng, mu, alpha, beta):
    t, S, out = 0.0, 0.0, []          # S = excitation just after time t
    while len(out) < n:
        bound = mu + S                # intensity only decays until the next event
        w = rng.exponential(1.0 / bound)
        t += w
        S *= np.exp(-beta * w)
        if rng.random() * bound <= mu + S:
            out.append(t)
            S += alpha * beta
    return np.array(out)


def oracle_hawkes(times, mu, alpha, beta):
    ll, comp = np.empty(len(times)), np.empty(len(times))
    S, prev = 0.0, 0.0
    for i, t in enumerate(times):
        tau = t - prev
        decay = np.exp(-beta * tau)
        comp[i] = mu * tau + S / beta * (1.0 - decay)
        ll[i] = np.log(mu + S * decay)
        S, prev = S * decay + alpha * beta, t
    return ll, comp


# ---------------- Hawkes with a delayed bump kernel: alpha * N(s; d, s^2)
def sim_delayed(n, rng, mu, alpha, d, s):
    t, out = 0.0, []
    peak = alpha / (s * np.sqrt(2 * np.pi))
    horizon = d + 6 * s               # older events no longer matter for sampling
    while len(out) < n:
        recent = np.array([x for x in out[-60:] if t - x < horizon])
        bound = mu + peak * len(recent)
        t += rng.exponential(1.0 / bound)
        lam = mu + (alpha * norm.pdf(t - recent, d, s).sum() if len(recent) else 0.0)
        if rng.random() * bound <= lam:
            out.append(t)
    return np.array(out)


def oracle_delayed(times, mu, alpha, d, s):
    ll, comp = np.empty(len(times)), np.empty(len(times))
    prev = 0.0
    for i, t in enumerate(times):
        past = times[:i]
        lam = mu + alpha * norm.pdf(t - past, d, s).sum()
        comp[i] = mu * (t - prev) + alpha * (
            norm.cdf(t - past, d, s) - norm.cdf(prev - past, d, s)).sum()
        ll[i], prev = np.log(lam), t
    return ll, comp


# ---------------- Self-correcting: lambda = exp(mu*t - alpha*N(t))
def sim_selfcorrect(n, rng, mu, alpha):
    t, out = 0.0, []
    for k in range(n):
        c = mu * t - alpha * k
        t += np.log1p(mu * rng.exponential() * np.exp(-c)) / mu
        out.append(t)
    return np.array(out)


def oracle_selfcorrect(times, mu, alpha):
    k = np.arange(len(times))
    prev = np.concatenate([[0.0], times[:-1]])
    comp = np.exp(mu * prev - alpha * k) * np.expm1(mu * (times - prev)) / mu
    return mu * times - alpha * k, comp


# ---------------- Inhibitory: lambda = softplus(b - w * sum exp(-beta s))
def sim_inhibit(n, rng, b, w, beta):
    t, S, out = 0.0, 0.0, []
    bound = softplus(b)               # inhibition can only lower the rate
    while len(out) < n:
        step = rng.exponential(1.0 / bound)
        t += step
        S *= np.exp(-beta * step)
        if rng.random() * bound <= softplus(b - w * S):
            out.append(t)
            S += 1.0
    return np.array(out)


_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def oracle_inhibit(times, b, w, beta):
    ll, comp = np.empty(len(times)), np.empty(len(times))
    S, prev = 0.0, 0.0
    for i, t in enumerate(times):
        tau = t - prev
        u = 0.5 * tau * (_GL_X + 1.0)
        comp[i] = 0.5 * tau * (_GL_W * softplus(b - w * S * np.exp(-beta * u))).sum()
        S *= np.exp(-beta * tau)
        ll[i] = np.log(softplus(b - w * S))
        S, prev = S + 1.0, t
    return ll, comp


PROCESSES = {
    "hawkes": (sim_hawkes, oracle_hawkes, HAWKES),
    "delayed": (sim_delayed, oracle_delayed, DELAYED),
    "selfcorrect": (sim_selfcorrect, oracle_selfcorrect, SELFC),
    "inhibit": (sim_inhibit, oracle_inhibit, INHIB),
}


def make_split(name, n_seq, seq_len, seed):
    """Return (n_seq, seq_len) array of event times."""
    sim, _, par = PROCESSES[name]
    rng = np.random.default_rng(seed)
    return np.stack([sim(seq_len, rng, **par) for _ in range(n_seq)])


def make_dataset(name, cfg, seed):
    base = 10_000 * (seed + 1) + 100 * list(PROCESSES).index(name)
    return {k: make_split(name, cfg["n_" + k], cfg["seq_len"], base + j)
            for j, k in enumerate(["train", "val", "test"])}


def oracle_eval(name, times):
    """Per-event log-likelihood and compensator for a batch of sequences."""
    _, oracle, par = PROCESSES[name]
    res = [oracle(seq, **par) for seq in times]
    ll = np.stack([r[0] for r in res])
    comp = np.stack([r[1] for r in res])
    return ll - comp, comp
