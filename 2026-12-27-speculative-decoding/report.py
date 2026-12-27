"""Turn results/results.json into markdown tables and plots."""
import json
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results/results.json"))
runs = R["runs"]


def ms(vals, d=2):
    return f"{st.mean(vals):.{d}f} ± {st.stdev(vals) if len(vals) > 1 else 0:.{d}f}"


def table(key, names, sub=None):
    out = ["| method | tokens / target call | acceptance | tokens/s (1 thread) | speed-up vs AR |",
           "|---|---|---|---|---|"]
    for name, label in names:
        rs = [r[key][sub][name] if sub else r[key][name] for r in runs]
        acc = [x["acceptance"] for x in rs if x["acceptance"] is not None]
        out.append(f"| {label} | {ms([x['tokens_per_target_call'] for x in rs])} | {ms(acc) if acc else '–'} "
                   f"| {ms([x['tok_per_s'] for x in rs], 0)} | {ms([x['speedup'] for x in rs])}× |")
    return "\n".join(out)


HEAD = [("ar", "Autoregressive + KV cache (baseline)"), ("ngram", "n-gram prompt lookup (baseline)"),
        ("fixed", "Fixed-K neural draft (baseline)"), ("gated", "**Confidence-gated neural draft**"),
        ("hybrid", "Hybrid: n-gram else gated")]
ABL = [("gated", "gated, distilled draft (73k)"), ("abl_data_draft_gated", "gated, data-trained draft (73k)"),
       ("abl_tiny_draft_gated", "gated, tiny distilled draft (16k)")]


def main():
    md = ["## Main (T=1, test files)", table("test", HEAD), "", "## Draft ablation", table("test", ABL)]
    for t in runs[0]["temperature"]:
        md += ["", f"## Temperature {t}", table("temperature", HEAD[:4], t)]
    md += ["", "## Model quality", "| model | parameters | test NLL (nats/char) |", "|---|---|---|"]
    for n in runs[0]["quality"]:
        md.append(f"| {n} | {runs[0]['quality'][n]['params']:,} | "
                  f"{ms([r['quality'][n]['test_nll_nats'] for r in runs], 3)} |")
    md += ["", "## Exactness (TV distance, first two tokens, one prefix per seed)",
           "| sampler | " + " | ".join(f"seed {r['seed']}" for r in runs) + " |", "|---|" + "---|" * len(runs)]
    for k, label in (("direct_sampling_floor", "direct sampling from target (noise floor)"),
                     ("correct", "speculative, correct"), ("no_residual", "resample from p on reject"),
                     ("no_check", "accept every draft token")):
        md.append(f"| {label} | " + " | ".join(f"{r['exactness'][k]:.5f}" for r in runs) + " |")
    md += ["", "## Selected on validation"] + [f"- seed {r['seed']}: {r['selected']}" for r in runs]
    md += ["", "## Full test sweep", table("sweep_test", [(n, n) for n in runs[0]["sweep_test"]])]
    open("results/tables.md", "w").write("\n".join(md) + "\n")

    def series(names, key):
        return [[r["sweep_test"][n][key] for r in runs] for n in names]

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, key, label in ((ax[0], "tokens_per_target_call", "tokens per target call"),
                          (ax[1], "speedup", "wall-clock speed-up vs AR")):
        for prefix, lab, mk in (("fixed_k", "fixed K", "o"), ("gated_tau", "gated (tau)", "s"),
                                ("ngram_k", "n-gram (K)", "^")):
            names = [n for n in runs[0]["sweep_test"] if n.startswith(prefix)]
            x = series(names, "drafted_per_call")
            y = series(names, key)
            a.errorbar([st.mean(v) for v in x], [st.mean(v) for v in y], [st.stdev(v) for v in y],
                       marker=mk, capsize=3, label=lab)
        a.set_xlabel("drafted tokens per target call")
        a.set_ylabel(label)
        a.grid(alpha=0.3)
    ax[1].axhline(1, color="k", lw=0.8, ls="--")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig("results/sweep.png", dpi=130)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for r in runs:
        pts = [c for c in r["calibration"] if c["n"] >= 20]
        ax[0].plot([c["bin"] for c in pts], [c["acceptance"] for c in pts], marker="o", label=f"seed {r['seed']}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set_xlabel("draft probability of its own token, q(x)")
    ax[0].set_ylabel("observed acceptance rate")
    ax[0].legend()
    modes = ["direct_sampling_floor", "correct", "no_residual", "no_check"]
    for i, r in enumerate(runs):
        ax[1].bar([j + (i - 1) * 0.27 for j in range(4)], [r["exactness"][m] for m in modes], 0.27,
                  label=f"seed {r['seed']}")
    ax[1].set_xticks(range(4), ["floor", "correct", "no residual", "no check"])
    ax[1].legend()
    ax[1].set_yscale("log")
    ax[1].set_ylabel("TV distance from target (2 tokens)")
    fig.tight_layout()
    fig.savefig("results/calibration_exactness.png", dpi=130)
    print("\n".join(md))


if __name__ == "__main__":
    main()
