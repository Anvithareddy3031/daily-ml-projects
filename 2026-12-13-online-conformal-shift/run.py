import json, sys, time, numpy as np
import data, model, conformal as C
cfg = json.load(open("config.json")); A = cfg["alpha"]

def one_seed(seed, cfg):
    w = cfg["window"]; y = data.make_series(seed, cfg["T_train"], cfg["T_cal"], cfg["T_test"])
    X, Y = data.windows(y, w); ntr = cfg["T_train"] - w; ncal = cfg["T_cal"]
    tr, cal, te = slice(0, ntr), slice(ntr, ntr + ncal), slice(ntr + ncal, None)
    f = model.fit(X[tr], Y[tr], w, cfg["hidden"], cfg["epochs"], seed)
    yh = f(X); res = np.abs(Y - yh); scal, ste = res[cal], res[te]; yt, ph = Y[te], yh[te]
    R = {}
    # baseline: Gaussian interval from training-residual std
    z = 1.6449; sd = res[tr].std(); R["gaussian"] = C.evaluate(yt, ph, np.full(len(yt), z * sd))
    # baseline: quantile regression (5%/95%), CQR-free raw interval
    fq = model.fit(X[tr], Y[tr], w, cfg["hidden"], cfg["epochs"], seed, quantiles=[A / 2, 1 - A / 2])
    q = fq(X[te]); hw = (q[:, 1] - q[:, 0]) / 2; R["quantile_reg"] = C.evaluate(yt, (q[:, 1] + q[:, 0]) / 2, np.maximum(hw, 0))
    R["static_split"] = C.evaluate(yt, ph, C.run_static(scal, ste, A))
    R["rolling"] = C.evaluate(yt, ph, C.run_rolling(scal, ste, A, cfg["roll_window"]))
    R["decay_weighted"] = C.evaluate(yt, ph, C.run_decay(scal, ste, A, cfg["decay"]))
    R["aci"] = C.evaluate(yt, ph, C.run_aci(scal, ste, A, cfg["gamma"]))
    R["aci_rolling (ours)"] = C.evaluate(yt, ph, C.run_aci(scal, ste, A, cfg["gamma"], window=cfg["roll_window"]))
    # ablations
    ab = {}
    for g in cfg["gamma_grid"]:
        ab[f"gamma={g}"] = C.evaluate(yt, ph, C.run_aci(scal, ste, A, g, window=cfg["roll_window"]))
    for wd in cfg["window_grid"]:
        ab[f"window={wd}"] = C.evaluate(yt, ph, C.run_aci(scal, ste, A, cfg["gamma"], window=wd))
    cov = {k: None for k in ()}
    trace = dict(static=C.run_static(scal, ste, A), aci_r=C.run_aci(scal, ste, A, cfg["gamma"], window=cfg["roll_window"]),
                 y=yt, yh=ph)
    return R, ab, trace

def agg(runs):
    keys = runs[0].keys(); out = {}
    for k in keys:
        out[k] = {m: (float(np.mean([r[k][m] for r in runs])), float(np.std([r[k][m] for r in runs]))) for m in runs[0][k]}
    return out

if __name__ == "__main__":
    t0 = time.time(); RS, AS, tr0 = [], [], None
    for s in cfg["seeds"]:
        R, ab, tr = one_seed(s, cfg); RS.append(R); AS.append(ab); tr0 = tr0 or tr
        print("seed", s, f"{time.time()-t0:.0f}s", {k: round(v["coverage"], 3) for k, v in R.items()}, flush=True)
    res = dict(main=agg(RS), ablation=agg(AS)); json.dump(res, open("results/results.json", "w"), indent=1)
    lines = ["| Method | Coverage (target 0.90) | Mean width | Worst 250-step coverage |", "|---|---|---|---|"]
    for k, v in res["main"].items():
        lines.append(f"| {k} | {v['coverage'][0]:.3f} ± {v['coverage'][1]:.3f} | {v['width'][0]:.2f} ± {v['width'][1]:.2f} | {v['worst_window_cov'][0]:.3f} ± {v['worst_window_cov'][1]:.3f} |")
    lines += ["", "| Ablation | Coverage | Mean width | Worst 250-step coverage |", "|---|---|---|---|"]
    for k, v in res["ablation"].items():
        lines.append(f"| {k} | {v['coverage'][0]:.3f} ± {v['coverage'][1]:.3f} | {v['width'][0]:.2f} ± {v['width'][1]:.2f} | {v['worst_window_cov'][0]:.3f} ± {v['worst_window_cov'][1]:.3f} |")
    open("results/table.md", "w").write("\n".join(lines)); print("\n".join(lines))
    import plots; plots.make(res, tr0, cfg)
    print("total", time.time() - t0)
