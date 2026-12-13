import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
def make(res, tr, cfg):
    y, yh = tr["y"], tr["yh"]; err = np.abs(y - yh)
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    k = 100; roll = lambda c: np.convolve(c, np.ones(k) / k, "valid")
    for name, hw in [("static split", tr["static"]), ("ACI + rolling window", tr["aci_r"])]:
        ax[0].plot(roll((err <= hw).astype(float)), label=name)
    ax[0].axhline(1 - cfg["alpha"], c="k", ls="--"); ax[0].set_ylabel("coverage (100-step avg)"); ax[0].legend()
    ax[1].plot(tr["static"], label="static"); ax[1].plot(tr["aci_r"], label="ACI+rolling", lw=.6); ax[1].set_ylabel("half-width"); ax[1].set_xlabel("test step (seed 0)"); ax[1].legend()
    plt.tight_layout(); plt.savefig("results/coverage_over_time.png", dpi=110); plt.close()
    ms = list(res["main"]); fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(ms, [res["main"][m]["coverage"][0] for m in ms], yerr=[res["main"][m]["coverage"][1] for m in ms])
    ax.axhline(1 - cfg["alpha"], c="k", ls="--"); ax.set_ylabel("marginal coverage"); plt.xticks(rotation=30, ha="right")
    plt.tight_layout(); plt.savefig("results/coverage_bars.png", dpi=110); plt.close()
