"""Speculative sampling (rejection sampling with residual correction) and draft sources."""
import torch

from data import VOCAB


def to_probs(logits, temperature):
    if temperature == 0:
        return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    return (logits / temperature).softmax(-1)


def sample(p, gen):
    return int(torch.multinomial(p, 1, generator=gen))


def verify(p, q, token, gen, mode="correct"):
    """Decide the fate of one drafted `token` ~ q when the target says p.

    Returns (accepted, token_to_emit). `correct` accepts with min(1, p/q) and otherwise
    samples the residual max(p - q, 0). The two other modes are deliberately wrong ablations:
    `no_residual` resamples from p after a rejection, `no_check` always accepts."""
    if mode == "no_check":
        return True, token
    if float(torch.rand((), generator=gen)) * float(q[token]) < float(p[token]):
        return True, token
    if mode == "no_residual":
        return False, sample(p, gen)
    r = (p - q).clamp_min(0)
    return False, sample(r if float(r.sum()) > 0 else p, gen)


class NeuralDraft:
    def __init__(self, model):
        self.model = model

    def reset(self):
        self.cache = self.model.new_cache()

    def propose(self, seq, k, tau, temperature, gen):
        """Draft up to k tokens; stop early once the running product of draft
        probabilities (at temperature 1) falls below tau."""
        tokens, qs, conf = [], [], 1.0
        feed = seq[self.cache.n:]
        while len(tokens) < k:
            logits = self.model(torch.tensor([feed]), self.cache)[0, -1]
            q = to_probs(logits, temperature)
            t = sample(q, gen)
            tokens.append(t)
            qs.append(q)
            conf *= float(logits.softmax(-1)[t])
            if conf < tau:
                break
            feed = [t]
        return tokens, qs

    def commit(self, n_valid):
        self.cache.rewind(n_valid)


class NgramDraft:
    """Prompt lookup: find the latest earlier occurrence of the last n tokens and copy
    what followed. The proposal is deterministic, so q is a point mass."""

    def __init__(self, max_n=8, min_n=3):
        self.max_n, self.min_n = max_n, min_n

    def reset(self):
        pass

    def match(self, seq, min_n=None):
        for n in range(self.max_n, (min_n or self.min_n) - 1, -1):
            if len(seq) <= n:
                continue
            tail = seq[-n:]
            for start in range(len(seq) - n - 1, -1, -1):
                if seq[start:start + n] == tail:
                    return seq[start + n:]
        return []

    def propose(self, seq, k, tau, temperature, gen):
        tokens = self.match(seq)[:k]
        qs = [torch.nn.functional.one_hot(torch.tensor(t), VOCAB).float() for t in tokens]
        return tokens, qs

    def commit(self, n_valid):
        pass


class HybridDraft:
    """Copy when a long n-gram match exists, otherwise use the neural draft."""

    def __init__(self, neural, long_n=6):
        self.neural, self.ngram, self.long_n = neural, NgramDraft(max_n=12), long_n

    def reset(self):
        self.neural.reset()

    def propose(self, seq, k, tau, temperature, gen):
        if self.ngram.match(seq, self.long_n):
            return self.ngram.propose(seq, k, tau, temperature, gen)
        return self.neural.propose(seq, k, tau, temperature, gen)

    def commit(self, n_valid):
        self.neural.commit(n_valid)


@torch.no_grad()
def autoregressive(target, prompt, new_tokens, temperature, gen):
    cache, seq, feed = target.new_cache(), list(prompt), list(prompt)
    for _ in range(new_tokens):
        t = sample(to_probs(target(torch.tensor([feed]), cache)[0, -1], temperature), gen)
        seq.append(t)
        feed = [t]
    return seq[len(prompt):], {"target_calls": new_tokens, "drafted": 0, "accepted": 0, "log": []}


@torch.no_grad()
def speculative(target, draft, prompt, new_tokens, k, tau, temperature, gen, mode="correct"):
    cache, seq = target.new_cache(), list(prompt)
    draft.reset()
    stats = {"target_calls": 0, "drafted": 0, "accepted": 0, "log": []}  # log: (q(token), accepted)
    end = len(prompt) + new_tokens
    while len(seq) < end:
        start = len(seq)
        room = min(k, end - start - 1, target.block - start)
        tokens, qs = draft.propose(seq, room, tau, temperature, gen) if room > 0 else ([], [])
        # one target pass scores the pending token plus every drafted token
        logits = target(torch.tensor([seq[cache.n:] + tokens]), cache)[0]
        ps = to_probs(logits[-(len(tokens) + 1):], temperature)
        stats["target_calls"] += 1
        stats["drafted"] += len(tokens)
        n_acc, rejected = 0, False
        for i, (t, q) in enumerate(zip(tokens, qs)):
            ok, out = verify(ps[i], q, t, gen, mode)
            stats["log"].append((float(q[t]), ok))
            seq.append(out)
            if not ok:
                rejected = True
                break
            n_acc += 1
        if not rejected:
            seq.append(sample(ps[len(tokens)], gen))  # free bonus token
        stats["accepted"] += n_acc
        cache.rewind(start + n_acc)
        draft.commit(start + n_acc)
    return seq[len(prompt):], stats
