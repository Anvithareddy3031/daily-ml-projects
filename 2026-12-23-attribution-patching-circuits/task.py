"""In-context key->value recall with a paired counterfactual (swapped keys).

Layout: BOS k1 v1 ... kn vn Q kq  ->  predict the value paired with kq.
"""
import torch

ROLES = ["query", "sep", "target_key", "target_value", "distractor_key", "distractor_value", "other"]


def vocab_size(m):
    return 2 + m["n_keys"] + m["n_values"]  # BOS=0, Q=1, keys, values


def seq_len(m):
    return 2 * m["n_pairs"] + 3


def sample(n, m, gen):
    """Return dict with clean/corrupt tokens, answers and per-position role ids."""
    P = m["n_pairs"]
    keys = torch.rand(n, m["n_keys"], generator=gen).argsort(1)[:, :P] + 2
    vals = torch.rand(n, m["n_values"], generator=gen).argsort(1)[:, :P] + 2 + m["n_keys"]
    i = torch.randint(P, (n,), generator=gen)
    j = (i + torch.randint(1, P, (n,), generator=gen)) % P  # j != i
    r = torch.arange(n)
    clean = torch.zeros(n, seq_len(m), dtype=torch.long)
    clean[:, 1:2 * P + 1:2] = keys
    clean[:, 2:2 * P + 2:2] = vals
    clean[:, 2 * P + 1] = 1
    clean[:, 2 * P + 2] = keys[r, i]
    corrupt = clean.clone()
    corrupt[r, 1 + 2 * i] = keys[r, j]
    corrupt[r, 1 + 2 * j] = keys[r, i]
    role = torch.full((n, seq_len(m)), ROLES.index("other"))
    role[:, -1] = ROLES.index("query")
    role[:, -2] = ROLES.index("sep")
    role[r, 1 + 2 * i] = ROLES.index("target_key")
    role[r, 2 + 2 * i] = ROLES.index("target_value")
    role[r, 1 + 2 * j] = ROLES.index("distractor_key")
    role[r, 2 + 2 * j] = ROLES.index("distractor_value")
    return {"clean": clean, "corrupt": corrupt, "ans": vals[r, i], "alt": vals[r, j], "role": role}
