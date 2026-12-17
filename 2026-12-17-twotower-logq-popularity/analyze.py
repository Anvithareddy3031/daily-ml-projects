import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = json.load(open("results_raw.json")); cfg = json.load(open("config.json"))
def ms(name, t, m):
    v = np.array([r[m] for r in R[name][t]]); return v.mean(), v.std(ddof=1)
rows = []
lines = ["| Model | Recall@20 biased | Recall@20 unbiased | NDCG@20 unbiased | Tail recall@20 unbiased | Rec. popularity pctile |", "|---|---|---|---|---|---|"]
for n in R:
    f = lambda t, m: "%.3f ± %.3f" % ms(n, t, m)
    lines.append(f"| {n} | {f('test_b','recall')} | {f('test_u','recall')} | {f('test_u','ndcg')} | {f('test_u','tail_recall')} | {f('test_u','rec_pop')} |")
open("results_table.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
lams = cfg["lambdas"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for t, lab, c in (("test_b", "biased test", "tab:red"), ("test_u", "unbiased test", "tab:blue")):
    m = [ms(f"twotower lam={l}", t, "recall") for l in lams]
    ax[0].errorbar(lams, [a for a, _ in m], [b for _, b in m], marker="o", label=lab, color=c, capsize=3)
ax[0].set_xlabel("logQ strength λ"); ax[0].set_ylabel("Recall@20"); ax[0].legend(); ax[0].set_title("Effect of logQ correction")
m = [ms(f"twotower lam={l}", "test_u", "rec_pop") for l in lams]
ax[1].errorbar(lams, [a for a, _ in m], [b for _, b in m], marker="o", color="k", capsize=3)
ax[1].set_xlabel("logQ strength λ"); ax[1].set_ylabel("mean popularity percentile of top-20 (1=head)"); ax[1].set_title("Popularity of recommendations")
plt.tight_layout(); plt.savefig("lambda_sweep.png", dpi=130)
