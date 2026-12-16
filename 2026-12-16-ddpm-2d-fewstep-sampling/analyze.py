import json, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ddpm import make_data

rows = json.load(open("results_raw.json"))
agg = collections.defaultdict(list)
for r in rows: agg[(r["dataset"], r["method"])].append((r["mmd"], r["sw2"]))
methods = list(dict.fromkeys(r["method"] for r in rows))
datasets = list(dict.fromkeys(r["dataset"] for r in rows))
out = ["| method | " + " | ".join(f"{d} MMD² ×1e3 | {d} SW₂" for d in datasets) + " | mean MMD² ×1e3 |", "|---|" + "---|" * (2 * len(datasets) + 1)]
mean_mmd = {}
for m in methods:
    cells, allm = [], []
    for d in datasets:
        a = np.array(agg[(d, m)]); allm.append(a[:, 0].mean() * 1e3)
        cells.append(f"{a[:,0].mean()*1e3:.1f} ± {a[:,0].std(ddof=1)*1e3:.1f}"); cells.append(f"{a[:,1].mean():.3f} ± {a[:,1].std(ddof=1):.3f}")
    mean_mmd[m] = np.mean(allm)
    out.append(f"| {m} | " + " | ".join(cells) + f" | {np.mean(allm):.1f} |")
open("results_table.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))

# plot 1: samples
fig, ax = plt.subplots(len(datasets), 4, figsize=(12, 3 * len(datasets)))
for i, d in enumerate(datasets):
    s = np.load(f"samples_{d}.npy").astype(np.float32)
    for j, t in enumerate(["train data", "DDPM T=100", "DDIM 5 steps", "DDIM 25 steps"]):
        ax[i, j].scatter(s[j, :, 0], s[j, :, 1], s=2, alpha=.5); ax[i, j].set_title(f"{d}: {t}", fontsize=9)
        ax[i, j].set_xlim(-4, 4); ax[i, j].set_ylim(-4, 4); ax[i, j].set_aspect("equal")
plt.tight_layout(); plt.savefig("samples.png", dpi=90); plt.close()

# plot 2: MMD vs sampling steps
fig, ax = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 3.5))
for i, d in enumerate(datasets):
    for v in ["cosine+eps+EMA (full)", "linear schedule", "x0 prediction", "no EMA", "cosine, alpha_bar floor 0.007"]:
        xs, ys, es = [], [], []
        for st in [5, 10, 25, 50, 100]:
            m = f"{v} / DDPM T=100" if st == 100 else f"{v} / DDIM {st}"
            a = np.array(agg[(d, m)])[:, 0] * 1e3; xs.append(st); ys.append(a.mean()); es.append(a.std(ddof=1))
        ax[i].errorbar(xs, ys, es, marker="o", label=v, capsize=2)
    for b in ["GMM (K=16)", "KDE (CV bandwidth)", "oracle (fresh true samples)"]:
        ax[i].axhline(np.array(agg[(d, b)])[:, 0].mean() * 1e3, ls="--", c="gray", lw=.8)
        ax[i].text(5, np.array(agg[(d, b)])[:, 0].mean() * 1e3, b.split(" ")[0], fontsize=7)
    ax[i].set_xscale("log"); ax[i].set_yscale("symlog", linthresh=1); ax[i].set_title(d); ax[i].set_xlabel("sampling steps (100 = ancestral DDPM)"); ax[i].set_ylabel("MMD² ×1e3")
ax[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig("mmd_vs_steps.png", dpi=90); plt.close()
