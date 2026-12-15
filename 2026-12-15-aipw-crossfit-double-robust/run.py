"""Run every experiment in the README from config.json and write results/.

Usage:  python run.py            (about 3-5 minutes on 4 CPU cores)

Each replicate uses rng = default_rng([seed, rep]), so the same simulated dataset
is reused across configs (common random numbers) and every number is reproducible.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # avoid oversubscription in the process pool

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import dgp
import estimators as E

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ESTS = ["naive", "ipw", "gcomp", "aipw"]


def build_configs(cfg):
    k, kg = cfg["kappa_main"], cfg["clip_main"]
    cfgs = []
    # 1) double-robustness grid: which nuisance models are correct (poly2 contains the truth)
    for om in ["linear", "poly2"]:
        for pm in ["linear", "poly2"]:
            cfgs.append(dict(name=f"DR out={om}|prop={pm}", kappa=k, om=om, pm=pm,
                             crossfit=True, clip=kg, reps=cfg["reps_main"]))
    # 2) overlap sweep, both nuisances poly2
    for kap in cfg["kappa_overlap_grid"]:
        cfgs.append(dict(name=f"overlap k={kap}", kappa=kap, om="poly2", pm="poly2",
                         crossfit=True, clip=kg, reps=cfg["reps_main"]))
    # 3) clipping ablation under poor overlap
    for c in cfg["clip_grid"]:
        cfgs.append(dict(name=f"clip={c} (k={cfg['kappa_clip_ablation']})", kappa=cfg["kappa_clip_ablation"],
                         om="poly2", pm="poly2", crossfit=True, clip=c, reps=cfg["reps_main"]))
    # 4) cross-fitting ablation, flexible GBM nuisances (and simple poly2 for reference)
    for cf in [True, False]:
        cfgs.append(dict(name=f"GBM crossfit={cf}", kappa=k, om="gbm", pm="gbm",
                         crossfit=cf, clip=kg, reps=cfg["reps_gbm"]))
    cfgs.append(dict(name="poly2 crossfit=False", kappa=k, om="poly2", pm="poly2",
                     crossfit=False, clip=kg, reps=cfg["reps_main"]))
    return cfgs


def run_task(args):
    """One (config, seed) block of replicates. Returns per-rep arrays."""
    c, seed, cfg = args
    n, K = cfg["n"], cfg["folds"]
    out = {e: np.empty(c["reps"]) for e in ESTS}
    out["aipw_se"] = np.empty(c["reps"])
    out["ess_frac"] = np.empty(c["reps"])
    out["extreme_frac"] = np.empty(c["reps"])
    for r in range(c["reps"]):
        rng = np.random.default_rng([seed, r])
        X, T, Y, e = dgp.simulate(n, c["kappa"], rng)
        mu1, mu0, eh = E.nuisances(X, T, Y, c["om"], c["pm"], c["crossfit"], K, rng)
        res = E.estimate_all(Y, T, mu1, mu0, eh, clip=c["clip"], z=cfg["ci_z"])
        for est in ESTS:
            out[est][r] = res[est]
        out["aipw_se"][r] = res["aipw_se"]
        out["ess_frac"][r] = E.ess_from_true_e(T, e) / n
        out["extreme_frac"][r] = np.mean((e < 0.05) | (e > 0.95))
    return c["name"], seed, out


def summarise(c, blocks, cfg):
    truth = cfg["true_ate"]
    z = cfg["ci_z"]
    per_est = {}
    for est in ESTS:
        bias, rmse, sd = [], [], []
        for seed in cfg["seeds"]:
            v = blocks[seed][est]
            bias.append(v.mean() - truth)
            rmse.append(np.sqrt(np.mean((v - truth) ** 2)))
            sd.append(v.std(ddof=1))
        per_est[est] = dict(bias_mean=float(np.mean(bias)), bias_sd=float(np.std(bias, ddof=1)),
                            rmse_mean=float(np.mean(rmse)), rmse_sd=float(np.std(rmse, ddof=1)),
                            empirical_sd_mean=float(np.mean(sd)))
    cov, se_mean = [], []
    for seed in cfg["seeds"]:
        b = blocks[seed]
        cov.append(np.mean(np.abs(b["aipw"] - truth) <= z * b["aipw_se"]))
        se_mean.append(b["aipw_se"].mean())
    allb = [blocks[s] for s in cfg["seeds"]]
    return dict(kappa=c["kappa"], outcome_model=c["om"], propensity_model=c["pm"],
                crossfit=c["crossfit"], clip=c["clip"], reps_per_seed=c["reps"],
                estimators=per_est,
                aipw_se_mean=float(np.mean(se_mean)),
                aipw_ci_coverage_mean=float(np.mean(cov)), aipw_ci_coverage_sd=float(np.std(cov, ddof=1)),
                ess_frac_mean=float(np.mean([b["ess_frac"].mean() for b in allb])),
                extreme_prop_frac=float(np.mean([b["extreme_frac"].mean() for b in allb])))


def fmt(x, d=3):
    return f"{x:+.{d}f}" if d else f"{x:.3f}"


def write_table(results, path):
    lines = ["| Config | κ | Outcome / propensity | cross-fit | clip | Estimator | Bias (mean ± sd over seeds) | RMSE (mean ± sd) | AIPW 95% CI coverage |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, r in results["configs"].items():
        for i, est in enumerate(ESTS):
            e = r["estimators"][est]
            cov = f"{r['aipw_ci_coverage_mean']:.3f} ± {r['aipw_ci_coverage_sd']:.3f}" if est == "aipw" else ""
            lines.append(f"| {name.replace('|', '/') if i == 0 else ''} | {r['kappa'] if i == 0 else ''} | "
                         f"{(r['outcome_model'] + '/' + r['propensity_model']) if i == 0 else ''} | "
                         f"{('yes' if r['crossfit'] else 'no') if i == 0 else ''} | "
                         f"{(r['clip'] if i == 0 else '')} | {est} | "
                         f"{fmt(e['bias_mean'])} ± {e['bias_sd']:.3f} | {e['rmse_mean']:.3f} ± {e['rmse_sd']:.3f} | {cov} |")
    path.write_text("\n".join(lines) + "\n")


def main():
    cfg = json.loads((HERE / "config.json").read_text())
    OUT.mkdir(exist_ok=True)
    cfgs = build_configs(cfg)
    tasks = [(c, s, cfg) for c in cfgs for s in cfg["seeds"]]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as pool:
        done = list(pool.map(run_task, tasks))
    print(f"ran {len(tasks)} blocks in {time.time() - t0:.1f}s")

    by_cfg = {}
    for name, seed, out in done:
        by_cfg.setdefault(name, {})[seed] = out
    results = dict(config=cfg, configs={})
    raw = {}
    for c in cfgs:
        results["configs"][c["name"]] = summarise(c, by_cfg[c["name"]], cfg)
        for seed in cfg["seeds"]:
            for k, v in by_cfg[c["name"]][seed].items():
                raw[f"{c['name']}|seed{seed}|{k}"] = v
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    write_table(results, OUT / "results_table.md")
    np.savez_compressed(OUT / "raw_estimates.npz", **{k.replace(" ", "_").replace("=", "-").replace("|", "__"): v
                                                       for k, v in raw.items()})
    for name, r in results["configs"].items():
        a = r["estimators"]["aipw"]
        print(f"{name:32s} aipw bias {a['bias_mean']:+.3f}±{a['bias_sd']:.3f} rmse {a['rmse_mean']:.3f} "
              f"cov {r['aipw_ci_coverage_mean']:.3f} | ipw rmse {r['estimators']['ipw']['rmse_mean']:.3f} "
              f"| gcomp rmse {r['estimators']['gcomp']['rmse_mean']:.3f} | naive bias {r['estimators']['naive']['bias_mean']:+.3f} "
              f"| ESS {r['ess_frac_mean']:.3f} extreme {r['extreme_prop_frac']:.3f}")


if __name__ == "__main__":
    main()
