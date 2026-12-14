import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = json.load(open("results.json")); acc = r["acc"]; H = r["cfg"]["homophily"]
models = [m for m in acc if not m.startswith("_")]
lines = ["| model | " + " | ".join(f"h={h}" for h in H) + " |", "|---|" + "---|" * len(H)]
for m in models:
    lines.append(f"| {m} | " + " | ".join(f"{np.mean(acc[m][str(h)]):.3f}±{np.std(acc[m][str(h)]):.3f}" for h in H) + " |")
lines.append("| empirical edge homophily | " + " | ".join(f"{np.mean(acc['_emp_h'][str(h)]):.2f}" for h in H) + " |")
open("results_table.md", "w").write("\n".join(lines)); print("\n".join(lines))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for m in models:
    mu = np.array([np.mean(acc[m][str(h)]) for h in H]); sd = np.array([np.std(acc[m][str(h)]) for h in H])
    a = ax[0] if m in ["MLP", "GCN", "SAGE", "GPR"] else ax[1]
    a.errorbar(H, mu, sd, marker="o", capsize=3, label=m)
ax[1].errorbar(H, [np.mean(acc["GPR"][str(h)]) for h in H], [np.std(acc["GPR"][str(h)]) for h in H], marker="o", capsize=3, label="GPR (full)", color="k")
for a, t in zip(ax, ["Baselines vs GPR-GNN", "Ablations"]):
    a.axvline(0.25, ls=":", c="grey"); a.set_xlabel("edge homophily h (0.25 = random mixing)"); a.set_ylabel("test accuracy"); a.set_title(t); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("accuracy_vs_homophily.png", dpi=110)
fig, a = plt.subplots(figsize=(6, 4))
for h in [0.0, 0.5, 0.9]:
    g = np.array(r["gamma"][str(h)]); a.errorbar(range(g.shape[1]), g.mean(0), g.std(0), marker="o", capsize=3, label=f"h={h}")
a.axhline(0, c="k", lw=.5); a.set_xlabel("hop k"); a.set_ylabel("learned gamma_k"); a.legend(); a.set_title("GPR-GNN learned hop weights (mean±sd, 5 seeds)")
plt.tight_layout(); plt.savefig("gamma_weights.png", dpi=110)
for h in [0.0, 0.5, 0.9]: print(h, np.round(np.array(r["gamma"][str(h)]).mean(0), 3))
