"""Train target and drafts for each seed, tune drafting on validation prompts, evaluate on test prompts."""
import json
import platform
import time

import torch

from data import VOCAB, load_corpus, prompts
from decode import HybridDraft, NeuralDraft, NgramDraft, autoregressive, speculative, verify, to_probs, sample
from model import GPT, nll, train


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build(cfg, spec, seed):
    torch.manual_seed(seed)
    return GPT(VOCAB, cfg["block"], spec["d"], spec["layers"], spec["heads"])


def evaluate(target, configs, prompt_list, new_tokens, seed):
    """Run every config on every prompt, interleaved so timing drift hits all equally."""
    tot = {name: {"time": 0.0, "tokens": 0, "target_calls": 0, "drafted": 0, "accepted": 0, "log": []}
           for name in configs}
    names = list(configs)
    for i, pr in enumerate(prompt_list):
        for name in names[i % len(names):] + names[:i % len(names)]:  # rotate order
            c = configs[name]
            gen = torch.Generator().manual_seed(seed * 1000 + i)
            t0 = time.perf_counter()
            if c.get("draft") is None:
                out, st = autoregressive(target, pr, new_tokens, c["T"], gen)
            else:
                out, st = speculative(target, c["draft"], pr, new_tokens, c["k"], c.get("tau", 0.0), c["T"], gen)
            r = tot[name]
            r["time"] += time.perf_counter() - t0
            r["tokens"] += len(out)
            for key in ("target_calls", "drafted", "accepted", "log"):
                r[key] += st[key]
    res = {}
    for name, r in tot.items():
        res[name] = {"tok_per_s": r["tokens"] / r["time"],
                     "tokens_per_target_call": r["tokens"] / r["target_calls"],
                     "drafted_per_call": r["drafted"] / r["target_calls"],
                     "acceptance": r["accepted"] / r["drafted"] if r["drafted"] else None}
    base = next((v["tok_per_s"] for n, v in res.items() if n.startswith("ar")), None)
    for v in res.values():
        v["speedup"] = v["tok_per_s"] / base if base else None
    return res, {n: r["log"] for n, r in tot.items()}


@torch.no_grad()
def exactness(target, draft, prefix, n, seed):
    """Total-variation distance of the first two generated tokens from the exact target joint."""
    p1 = to_probs(target(torch.tensor([prefix]))[0, -1], 1.0)
    q1 = to_probs(draft(torch.tensor([prefix]))[0, -1], 1.0)
    ext = torch.tensor([prefix + [v] for v in range(VOCAB)])
    p2 = to_probs(target(ext)[:, -1], 1.0)
    q2 = to_probs(draft(ext)[:, -1], 1.0)
    joint = (p1[:, None] * p2).double()

    def tv(counts):
        return 0.5 * float((counts.double() / counts.sum() - joint).abs().sum())

    out = {}
    for mode in ("correct", "no_residual", "no_check"):
        gen = torch.Generator().manual_seed(seed)
        counts = torch.zeros(VOCAB, VOCAB)
        d1 = torch.multinomial(q1, n, replacement=True, generator=gen).tolist()
        for a in d1:  # K = 1: one drafted token, then a bonus or a second round
            ok, x1 = verify(p1, q1, a, gen, mode)
            if ok:
                x2 = sample(p2[x1], gen)
            else:  # next round starts after x1 and drafts again
                _, x2 = verify(p2[x1], q2[x1], sample(q2[x1], gen), gen, mode)
            counts[x1, x2] += 1
        out[mode] = tv(counts)
    gen = torch.Generator().manual_seed(seed + 1)
    idx = torch.multinomial(joint.flatten(), n, replacement=True, generator=gen)
    out["direct_sampling_floor"] = tv(torch.bincount(idx, minlength=VOCAB * VOCAB).view(VOCAB, VOCAB).float())
    return out


def run_seed(cfg, seed, corpus, docs):
    torch.set_num_threads(cfg["train_threads"])
    block = cfg["block"]
    t, d = cfg["target"], cfg["draft"]
    log(f"seed {seed}: training target")
    target = train(build(cfg, t, seed), corpus["train"], block, t["steps"], t["batch"], t["lr"], seed, log=log)
    drafts = {}
    for name, spec, teacher in (("distill", d, target), ("data", d, None),
                                ("tiny", {**d, **cfg["tiny_draft"]}, target)):
        log(f"seed {seed}: training draft '{name}'")
        drafts[name] = train(build(cfg, spec, seed + 100), corpus["train"], block, spec["steps"],
                             spec["batch"], spec["lr"], seed + 100, teacher=teacher, log=log)
    models = {"target": target, **drafts}
    for m in models.values():
        m.eval()
    quality = {n: {"test_nll_nats": nll(m, corpus["test"], block),
                   "params": sum(p.numel() for p in m.parameters())} for n, m in models.items()}
    log(f"seed {seed}: quality {quality}")

    torch.set_num_threads(cfg["eval_threads"])
    T, L, N, km = cfg["temperature"], cfg["prompt_len"], cfg["new_tokens"], cfg["k_max"]
    val = prompts(docs["val"], cfg["val_prompts"], L, N, seed)
    test = prompts(docs["test"], cfg["test_prompts"], L, N, seed)
    nd = NeuralDraft(drafts["distill"])

    # ---- tuning on validation prompts (by wall-clock tokens/s) ----
    grid = {"ar": {"T": T}}
    for k in cfg["fixed_k"]:
        grid[f"fixed_k{k}"] = {"draft": nd, "k": k, "T": T}
    for tau in cfg["taus"]:
        grid[f"gated_tau{tau}"] = {"draft": nd, "k": km, "tau": tau, "T": T}
    for k in cfg["ngram_k"]:
        grid[f"ngram_k{k}"] = {"draft": NgramDraft(), "k": k, "T": T}
    log(f"seed {seed}: validation sweep")
    val_res, _ = evaluate(target, grid, val, N, seed)

    def best(prefix):
        return max((n for n in val_res if n.startswith(prefix)), key=lambda n: val_res[n]["tok_per_s"])

    bf, bg, bn = best("fixed_"), best("gated_"), best("ngram_")
    tau, kf = grid[bg]["tau"], grid[bf]["k"]
    log(f"seed {seed}: selected {bf}, {bg}, {bn}")

    # ---- test: headline methods and ablations ----
    main = {"ar": {"T": T}, "ngram": grid[bn], "fixed": grid[bf], "gated": grid[bg],
            "hybrid": {"draft": HybridDraft(NeuralDraft(drafts["distill"])), "k": km, "tau": tau, "T": T},
            "abl_data_draft_gated": {"draft": NeuralDraft(drafts["data"]), "k": km, "tau": tau, "T": T},
            "abl_tiny_draft_gated": {"draft": NeuralDraft(drafts["tiny"]), "k": km, "tau": tau, "T": T}}
    log(f"seed {seed}: test")
    test_res, test_log = evaluate(target, main, test, N, seed)
    sweep, _ = evaluate(target, grid, test, N, seed)  # for the K / tau curves only
    temps = {}
    for temp in cfg["extra_temperatures"]:
        c = {"ar": {"T": temp}, "ngram": {**grid[bn], "T": temp}, "fixed": {**grid[bf], "T": temp},
             "gated": {**grid[bg], "T": temp}}
        temps[str(temp)], _ = evaluate(target, c, test, N, seed)
    log(f"seed {seed}: exactness")
    ex = exactness(target, drafts["distill"], test[0], cfg["exactness_samples"], seed)

    # draft-confidence calibration from the fixed-K test run
    lg = test_log["fixed"]
    calib = []
    for lo in range(10):
        sel = [a for q, a in lg if lo / 10 <= q < (lo + 1) / 10 or (lo == 9 and q >= 1)]
        calib.append({"bin": lo / 10 + 0.05, "n": len(sel), "acceptance": sum(sel) / len(sel) if sel else None})
    return {"seed": seed, "quality": quality, "selected": {"fixed_k": kf, "tau": tau, "ngram_k": grid[bn]["k"]},
            "val": val_res, "test": test_res, "sweep_test": sweep, "temperature": temps,
            "exactness": ex, "calibration": calib}


def main():
    cfg = json.load(open("config.json"))
    torch.set_num_threads(cfg["train_threads"])
    t0 = time.time()
    corpus, docs, n_files = load_corpus()
    meta = {"python": platform.python_version(), "torch": torch.__version__, "files": n_files,
            "chars": {k: len(v) for k, v in corpus.items()}}
    log(str(meta))
    runs = []
    for seed in cfg["seeds"]:
        runs.append(run_seed(cfg, seed, corpus, docs))
        meta["minutes"] = (time.time() - t0) / 60
        json.dump({"meta": meta, "runs": runs}, open("results/results.json", "w"), indent=1)
    log(f"done in {meta['minutes']:.1f} min")


if __name__ == "__main__":
    main()
