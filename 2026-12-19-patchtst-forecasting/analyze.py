import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
r = json.load(open('results_raw.json')); names = [k for k in r if not k.endswith('_mae')]
rows = ["| Model | Test MSE (mean ± std, 3 seeds) | Test MAE | per-seed MSE |", "|---|---|---|---|"]
for n in names:
    m, a = np.array(r[n]), np.array(r[n+'_mae'])
    rows.append(f"| {n} | {m.mean():.3f} ± {m.std(ddof=1):.3f} | {a.mean():.3f} ± {a.std(ddof=1):.3f} | {', '.join(f'{v:.3f}' for v in m)} |")
open('results_table.md', 'w').write('\n'.join(rows)+'\n'); print('\n'.join(rows))
ref = np.array(r['DLinear']); print('\npaired diff vs DLinear (MSE, model - DLinear):')
for n in names:
    d = np.array(r[n])-ref; print(f"{n:28s} {d.mean():+.4f} ± {d.std(ddof=1):.4f}  wins {(d<0).sum()}/3")
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(names))
for i, n in enumerate(names):
    v = np.array(r[n]); ax.bar(i, v.mean(), yerr=v.std(ddof=1), capsize=3, color='#4c72b0' if n.startswith('PatchTST') else '#999')
    ax.scatter([i]*len(v), v, c='k', s=10, zorder=3)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha='right', fontsize=8); ax.set_ylabel('test MSE (lower better)')
ax.set_title('Forecast MSE, H=48, L=192 (dots = seeds)'); plt.tight_layout(); plt.savefig('results.png', dpi=130)
