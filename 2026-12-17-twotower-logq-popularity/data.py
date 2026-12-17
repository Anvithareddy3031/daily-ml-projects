"""Synthetic implicit-feedback data with popularity-biased exposure.

True model: user/item latent vectors u,v ~ N(0,I). Item popularity prior
log q_i = -alpha*log(rank_i) (Zipf, ranks randomly assigned, independent of v).
Training/biased-test interactions for user u are drawn WITHOUT replacement from
  p_biased(i|u) ∝ exp(pop_strength*log q_i + affinity_scale * u.v_i / sqrt(d))
Unbiased test interactions are drawn (excluding train items) from
  p_unbiased(i|u) ∝ exp(affinity_scale * u.v_i / sqrt(d))
i.e. what a user would choose if exposure were uniform.
"""
import numpy as np, torch


def gumbel_topk(scores, k, rng, mask=None):
    g = rng.gumbel(size=scores.shape)
    s = scores + g
    if mask is not None:
        s = np.where(mask, -np.inf, s)
    return np.argsort(-s, axis=1)[:, :k]


def make_data(cfg, seed):
    rng = np.random.default_rng(seed)
    U, I, d = cfg["n_users"], cfg["n_items"], cfg["latent_dim"]
    u = rng.normal(size=(U, d)); v = rng.normal(size=(I, d))
    aff = cfg["affinity_scale"] * (u @ v.T) / np.sqrt(d)
    ranks = rng.permutation(I) + 1
    logq = -cfg["zipf_alpha"] * np.log(ranks)
    logq = logq - np.log(np.exp(logq).sum())
    nb, nu, nt = cfg["train_per_user"], cfg["biased_test_per_user"], cfg["unbiased_test_per_user"]
    biased = gumbel_topk(cfg["pop_strength"] * logq[None] + aff, nb + nu, rng)
    train, test_b = biased[:, :nb], biased[:, nb:]
    mask = np.zeros((U, I), bool)
    np.put_along_axis(mask, biased, True, axis=1)  # exclude all biased draws
    test_u = gumbel_topk(aff, nt, rng, mask=mask)
    train_mask = np.zeros((U, I), bool)
    np.put_along_axis(train_mask, train, True, axis=1)
    return dict(train=train, test_b=test_b, test_u=test_u, train_mask=train_mask,
                aff=aff, logq_true=logq, n_users=U, n_items=I)


def item_counts(train, n_items):
    return np.bincount(train.ravel(), minlength=n_items)
