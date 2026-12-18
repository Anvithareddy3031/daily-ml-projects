import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = json.load(open("results_raw.json")); cfg = json.load(open("config.json"))
def get(method, bits, key="acc"):
    return np.array([x[key] for x in sorted(r, key=lambda x: x["seed"]) if x["method"] == method and x["bits"] == bits])
fp = get("FP32", 32)
names = list(cfg["methods"]); bits = cfg["bits"]
lines = [f"FP32 test accuracy: {fp.mean():.4f} ± {fp.std(ddof=1):.4f} (n={len(fp)} seeds)\n",
         "| method | " + " | ".join(f"{b}-bit" for b in bits) + " | " + " | ".join(f"{b}-bit before FT" for b in bits) + " |",
         "|---|" + "---|" * (2 * len(bits))]
for n in names:
    cells = [f"{get(n,b).mean():.3f} ± {get(n,b).std(ddof=1):.3f}" for b in bits]
    pre = [f"{get(n,b,'acc_before_ft').mean():.3f}" for b in bits]
    lines.append(f"| {n} | " + " | ".join(cells) + " | " + " | ".join(pre) + " |")
lines.append("\nPaired differences (per-seed), mean ± std, [wins/ties/losses]:")
def pair(a, b, bt):
    d = get(a, bt) - get(b, bt)
    return f"{a} − {b} @ {bt}b: {d.mean():+.3f} ± {d.std(ddof=1):.3f} [{(d>0).sum()}/{(d==0).sum()}/{(d<0).sum()}]"
for bt in bits:
    for b in ["QAT-fixed-max", "QAT-fixed-mse", "PTQ-mse"]:
        lines.append("- " + pair("LSQ", b, bt))
    for b in ["LSQ-noGscale", "LSQ-maxInit", "LSQ-unitInit", "LSQ-perChannel"]:
        lines.append("- " + pair("LSQ", b, bt))
open("results_table.md", "w").write("\n".join(lines)); print("\n".join(lines))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for n in ["PTQ-max", "PTQ-mse", "QAT-fixed-max", "QAT-fixed-mse", "LSQ", "LSQ-perChannel"]:
    m = [get(n, b).mean() for b in bits]; s = [get(n, b).std(ddof=1) for b in bits]
    ax[0].errorbar(bits, m, s, marker="o", capsize=3, label=n)
ax[0].axhline(fp.mean(), color="k", ls="--", label="FP32"); ax[0].set_xticks(bits); ax[0].set_xlabel("bits (W=A)"); ax[0].set_ylabel("test acc"); ax[0].legend(fontsize=7); ax[0].set_title("Methods vs bit-width (mean±std, 5 seeds)")
w = 0.2
for i, n in enumerate(["LSQ", "LSQ-noGscale", "LSQ-maxInit", "LSQ-unitInit"]):
    ax[1].bar(np.arange(len(bits)) + i * w, [get(n, b).mean() for b in bits], w, yerr=[get(n, b).std(ddof=1) for b in bits], capsize=2, label=n)
ax[1].set_xticks(np.arange(len(bits)) + 1.5 * w); ax[1].set_xticklabels(bits); ax[1].set_ylim(0, 1); ax[1].set_title("LSQ ablation"); ax[1].legend(fontsize=7); ax[1].set_xlabel("bits")
plt.tight_layout(); plt.savefig("results.png", dpi=110)
