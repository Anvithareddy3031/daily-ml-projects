import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open("results/results.json")); seeds = sorted(next(iter(R.values())).keys())
def ms(name, key):
    v = np.array([R[name][s][key] for s in seeds if s in R[name]]); return v.mean(), v.std(ddof=1) if len(v) > 1 else 0, len(v)
keys = ["acc20", "acc100", "eff_rank"]; lines = ["| config | acc@20 labels | acc@100 labels | eff. rank (of 64) | n seeds |", "|---|---|---|---|---|"]
for n in R:
    a, b = ms(n, 'acc20'), ms(n, 'acc100'); c = ms(n, 'eff_rank') if n != 'supervised_scratch' else (0, 0, 0)
    lines.append(f"| {n} | {a[0]:.3f} ± {a[1]:.3f} | {b[0]:.3f} ± {b[1]:.3f} | " + (f"{c[0]:.1f} ± {c[1]:.1f}" if n != "supervised_scratch" else "-") + f" | {a[2]} |")
open("results/table.md", "w").write("\n".join(lines)); print("\n".join(lines))
# paired differences
def paired(a, b, k):
    d = np.array([R[a][s][k] - R[b][s][k] for s in seeds if s in R[a] and s in R[b]]); return d.mean(), d.std(ddof=1), int((d > 0).sum()), len(d)
out = []
for a, b in [("simclr", "vicreg"), ("simclr", "barlow"), ("vicreg", "barlow"), ("simclr", "supervised_scratch"), ("vicreg", "supervised_scratch"), ("simclr", "simclr_batch16"), ("vicreg", "vicreg_batch16"), ("barlow", "barlow_batch16"), ("simclr", "simclr_no_projector"), ("vicreg", "vicreg_no_projector"), ("vicreg", "vicreg_no_var"), ("vicreg", "vicreg_no_cov")]:
    for k in ["acc20", "acc100"]:
        m, s, w, n = paired(a, b, k); out.append(f"{a} - {b} [{k}]: {m:+.3f} (sd {s:.3f}), {a} wins {w}/{n}")
open("results/paired.txt", "w").write("\n".join(out)); print("\n".join(out))
fig, ax = plt.subplots(1, 2, figsize=(11, 4)); names = ["raw_pixels", "random_encoder", "supervised_scratch", "simclr", "barlow", "vicreg"]
for i, k in enumerate(["acc20", "acc100"]):
    m = [ms(n, k)[0] for n in names]; s = [ms(n, k)[1] for n in names]; ax[0].bar(np.arange(6) + i*0.4 - 0.2, m, 0.4, yerr=s, label=k, capsize=2)
ax[0].set_xticks(range(6)); ax[0].set_xticklabels(names, rotation=30, ha="right"); ax[0].set_ylim(0.4, 1); ax[0].legend(); ax[0].set_title("Test accuracy (mean ± sd, 3 seeds)")
for m_, c in [("simclr", "C0"), ("barlow", "C1"), ("vicreg", "C2")]:
    for b, mk in [("", "o"), ("_batch16", "s")]:
        n = m_ + b; ax[1].scatter(*[ms(n, k)[0] for k in ["eff_rank", "acc100"]], c=c, marker=mk, s=60, label=n)
ax[1].set_xlabel("effective rank of test embeddings"); ax[1].set_ylabel("acc@100"); ax[1].legend(fontsize=7); ax[1].set_title("Dimensional collapse vs accuracy")
plt.tight_layout(); plt.savefig("results/main.png", dpi=120)
fig, ax = plt.subplots(figsize=(8, 4)); ab = [n for n in R if n.startswith(("simclr", "vicreg"))]
ax.barh(range(len(ab)), [ms(n, "acc100")[0] for n in ab], xerr=[ms(n, "acc100")[1] for n in ab]); ax.set_yticks(range(len(ab))); ax.set_yticklabels(ab, fontsize=7); ax.set_xlim(0.5, 1); ax.set_title("Ablations, acc@100 (mean ± sd)")
plt.tight_layout(); plt.savefig("results/ablation.png", dpi=120)
