"""Train and evaluate every method and ablation variant.  python run.py [--smoke]"""
import json
import platform
import sys
import time
from pathlib import Path

import torch

import metrics
from data import checksums, load
from model import Net, SpectralLinear, mean_field_logits
from train import train

ROOT = Path(__file__).parent


def build(cfg, seed, sn=None, gp_on=False, dropout=0.0, length_scale=None, layer_norm=False):
    torch.manual_seed(seed)
    gp = None
    if gp_on:
        gp = dict(n_features=cfg["n_features"], length_scale=length_scale or cfg["length_scale"],
                  ridge=cfg["ridge"], layer_norm=layer_norm)
    return Net(width=cfg["width"], depth=cfg["depth"], sn_bound=sn, dropout=dropout, gp=gp)


@torch.no_grad()
def forward_parts(model, x, chunk=2000):
    """(logits, GP predictive variance or None) in eval mode."""
    logits, var = [], []
    for part in x.split(chunk):
        h = model.backbone(part)
        if model.gp is None:
            logits.append(model.head(h))
        else:
            phi = model.gp.features(h)
            logits.append(model.gp.beta(phi))
            var.append(model.gp.variance(phi))
    return torch.cat(logits), torch.cat(var) if var else None


def evaluate(predict, data):
    """`predict(x)` -> (probs, {score_name: uncertainty}).  'msp' is the common score."""
    xt, yt = data["test"]
    probs, scores = predict(xt)
    correct = probs.argmax(1) == yt
    out = {"acc": metrics.accuracy(probs, yt), "nll": metrics.nll(probs, yt), "ece": metrics.ece(probs, yt),
           "aurc": metrics.aurc(scores["msp"], correct.float())}
    for name, x_ood in data["ood"].items():
        _, s_out = predict(x_ood)
        for key in scores:
            out[f"auroc_{name}_{key}"] = metrics.auroc(scores[key], s_out[key])
    out["shift"] = {}
    for name, x_shift in data["shift"].items():
        p, _ = predict(x_shift)
        out["shift"][name] = {"acc": metrics.accuracy(p, yt), "nll": metrics.nll(p, yt), "ece": metrics.ece(p, yt)}
    for m in ["acc", "nll", "ece"]:
        out[f"shift_{m}"] = sum(v[m] for v in out["shift"].values()) / len(out["shift"])
    return out


def msp(p):
    return 1 - p.max(1).values


def softmax_predictor(model, temperature=1.0):
    def predict(x):
        p = torch.softmax(forward_parts(model, x)[0] / temperature, 1)
        return p, {"msp": msp(p)}
    return predict


def ensemble_predictor(models):
    def predict(x):
        ps = torch.stack([torch.softmax(forward_parts(m, x)[0], 1) for m in models])
        p = ps.mean(0)
        entropy = lambda q: -(q * q.clamp_min(1e-12).log()).sum(-1)
        return p, {"msp": msp(p), "mutual_info": entropy(p) - entropy(ps).mean(0)}
    return predict


def mc_dropout_predictor(model, samples, seed):
    def predict(x):
        torch.manual_seed(seed)
        model.train()  # only dropout is stochastic here: this variant has no spectral layers
        with torch.no_grad():
            p = sum(torch.softmax(torch.cat([model(c) for c in x.split(2000)]), 1)
                    for _ in range(samples)) / samples
        model.eval()
        return p, {"msp": msp(p)}
    return predict


def gp_predictor(model, mean_field=True):
    def predict(x):
        logits, var = forward_parts(model, x)
        if mean_field:
            logits = mean_field_logits(logits, var)
        p = torch.softmax(logits, 1)
        k = logits.shape[1]
        ds = k / (k + torch.exp(logits.double()).sum(1))  # Dempster-Shafer score
        return p, {"msp": msp(p), "gp_var": var, "ds": ds}
    return predict


@torch.no_grad()
def feature_predictor(model, data, cfg, kind):
    """Post-hoc distance scores on the features of an ordinary softmax network."""
    x, y = data["train"]
    h_train = torch.cat([model.backbone(c) for c in x.split(2000)])
    if kind == "mahalanobis":
        means, prec = metrics.mahalanobis_fit(h_train, y, 10)
    base = softmax_predictor(model)

    def predict(z):
        p, _ = base(z)
        with torch.no_grad():
            h = torch.cat([model.backbone(c) for c in z.split(2000)])
        if kind == "mahalanobis":
            return p, {"msp": msp(p), "feature": metrics.mahalanobis_score(h, means, prec)}
        return p, {"msp": msp(p), "feature": metrics.knn_score(h_train, h, cfg["knn_k"])}
    return predict


@torch.no_grad()
def diagnostics(model, x, n_pairs=5000):
    """Spread of ||h(a)-h(b)|| / ||a-b|| and the exact spectral norms of the residual layers."""
    g = torch.Generator().manual_seed(0)
    i, j = torch.randint(len(x), (2, n_pairs), generator=g)
    keep = i != j
    a, b = x[i[keep]], x[j[keep]]
    ratio = (model.backbone(a) - model.backbone(b)).norm(dim=1) / (a - b).norm(dim=1)
    norms = [torch.linalg.matrix_norm(
        l.weight() if isinstance(l, SpectralLinear) else l.weight, 2).item() for l in model.backbone.blocks]
    q = torch.quantile(ratio, torch.tensor([0.01, 0.5, 0.99]))
    return {"ratio_p01": q[0].item(), "ratio_p50": q[1].item(), "ratio_p99": q[2].item(),
            "max_block_sigma": max(norms)}


def run_seed(seed, cfg, data):
    xtr, ytr = data["train"]
    base = seed * 100
    res, diag = {}, {}

    def fit(**kw):
        offset = kw.pop("offset", 0)
        t = time.time()
        model = train(build(cfg, base + offset, **kw), xtr, ytr, cfg, base + offset)
        return model, time.time() - t

    members = [fit(offset=i) for i in range(cfg["ensemble_size"])]
    plain = members[0][0]
    res["softmax"] = evaluate(softmax_predictor(plain), data)
    res["softmax"]["train_s"] = members[0][1]
    diag["softmax"] = diagnostics(plain, data["test"][0])

    temperature = metrics.fit_temperature(forward_parts(plain, data["val"][0])[0], data["val"][1])
    res["temp_scaling"] = evaluate(softmax_predictor(plain, temperature), data)
    res["temp_scaling"]["temperature"] = temperature
    res["mahalanobis"] = evaluate(feature_predictor(plain, data, cfg, "mahalanobis"), data)
    res["knn"] = evaluate(feature_predictor(plain, data, cfg, "knn"), data)

    res["ensemble"] = evaluate(ensemble_predictor([m for m, _ in members]), data)
    res["ensemble"]["train_s"] = sum(t for _, t in members)

    drop, t = fit(dropout=cfg["dropout"])
    res["mc_dropout"] = evaluate(mc_dropout_predictor(drop, cfg["mc_samples"], base), data)
    res["mc_dropout"]["train_s"] = t

    sn_only, t = fit(sn=cfg["sn_bound"])
    res["sn_only"] = evaluate(softmax_predictor(sn_only), data)
    res["sn_only"]["train_s"] = t
    diag["sn_only"] = diagnostics(sn_only, data["test"][0])

    variants = {
        "gp_only": dict(gp_on=True),
        "sngp": dict(gp_on=True, sn=cfg["sn_bound"]),
        "sngp_c0.5": dict(gp_on=True, sn=0.5),
        "sngp_c3": dict(gp_on=True, sn=3.0),
        "sngp_ls4": dict(gp_on=True, sn=cfg["sn_bound"], length_scale=4.0),
        "sngp_ls16": dict(gp_on=True, sn=cfg["sn_bound"], length_scale=16.0),
        "sngp_layernorm": dict(gp_on=True, sn=cfg["sn_bound"], layer_norm=True),
    }
    for name, kw in variants.items():
        model, t = fit(**kw)
        res[name] = evaluate(gp_predictor(model), data)
        res[name]["train_s"] = t
        if name in ("gp_only", "sngp", "sngp_c0.5", "sngp_c3"):
            diag[name] = diagnostics(model, data["test"][0])
        if name == "sngp":
            res["sngp_no_meanfield"] = evaluate(gp_predictor(model, mean_field=False), data)
            if seed == cfg["seeds"][0]:
                conf = {}
                for split, x in [("fashion", data["test"][0]), ("mnist", data["ood"]["mnist"])]:
                    conf[f"sngp_{split}"] = gp_predictor(model)(x)[0].max(1).values.tolist()
                    conf[f"softmax_{split}"] = softmax_predictor(plain)(x)[0].max(1).values.tolist()
                (ROOT / "results" / "confidences_seed0.json").write_text(
                    json.dumps({k: [round(v, 4) for v in vs] for k, vs in conf.items()}))
    return {"seed": seed, "methods": res, "diagnostics": diag}


def main():
    cfg = json.loads((ROOT / "config.json").read_text())
    smoke = "--smoke" in sys.argv
    if smoke:
        cfg.update(seeds=[0], epochs=1, ensemble_size=2, mc_samples=3)
    torch.set_num_threads(cfg["threads"])
    data = load(cfg)
    if smoke:
        data["train"] = tuple(t[:2000] for t in data["train"])
    out = ROOT / ("results_smoke" if smoke else "results")
    out.mkdir(exist_ok=True)
    start = time.time()
    for seed in cfg["seeds"]:
        result = run_seed(seed, cfg, data)
        (out / f"seed{seed}.json").write_text(json.dumps(result, indent=1))
        m = result["methods"]
        print(f"seed {seed} done at {time.time() - start:.0f}s  " + "  ".join(
            f"{k}:{m[k]['auroc_mnist_msp']:.3f}" for k in ["softmax", "ensemble", "sngp"]), flush=True)
    (out / "environment.json").write_text(json.dumps(
        {"torch": torch.__version__, "python": platform.python_version(), "total_s": time.time() - start,
         "sha256": checksums()}, indent=1))


if __name__ == "__main__":
    main()
