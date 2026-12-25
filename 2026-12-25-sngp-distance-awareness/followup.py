"""Post-hoc experiments, added AFTER seeing the main results (hence a separate script).

1. relu_head: the GP head's fixed random cosine features replaced by fixed random ReLU features,
   no spectral norm, no predictive variance.  Is the OOD gain specific to the cosine features?
2. Reproducibility: retrain seed-0 SNGP and compare with the stored result.
3. Per-class accuracy and share of confident MNIST images (failure analysis).
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import load
from model import RandomFeatureGP
from run import build, evaluate, gp_predictor, softmax_predictor
from train import train

ROOT = Path(__file__).parent


class RandomReLU(RandomFeatureGP):
    def features(self, h):
        return math.sqrt(2.0 / len(self.b)) * F.relu(h @ self.W.t() / self.length_scale + self.b)

    def fit_covariance(self, batches):
        pass  # this control uses plain softmax; no posterior


def main():
    cfg = json.loads((ROOT / "config.json").read_text())
    torch.set_num_threads(cfg["threads"])
    data = load(cfg)
    out = {"relu_head": [], "per_class_acc_seed0": {}}
    for seed in cfg["seeds"]:
        model = build(cfg, seed * 100, gp_on=True)
        model.gp.__class__ = RandomReLU
        train(model, *data["train"], cfg, seed * 100)
        r = evaluate(softmax_predictor(model), data)
        out["relu_head"].append({k: r[k] for k in
                                 ["acc", "nll", "ece", "auroc_mnist_msp", "auroc_uniform_msp", "shift_nll"]})
        print(seed, out["relu_head"][-1], flush=True)

    xt, yt = data["test"]
    models = {}
    for name, kw, predictor in [("softmax", {}, softmax_predictor),
                                ("sngp", dict(gp_on=True, sn=cfg["sn_bound"]), gp_predictor)]:
        models[name] = predictor(train(build(cfg, 0, **kw), *data["train"], cfg, 0))
        correct = models[name](xt)[0].argmax(1) == yt
        out["per_class_acc_seed0"][name] = [correct[yt == k].float().mean().item() for k in range(10)]

    stored = json.loads((ROOT / "results" / "seed0.json").read_text())["methods"]["sngp"]
    again = evaluate(models["sngp"], data)
    out["reproducibility_max_abs_diff"] = max(
        abs(again[k] - stored[k]) for k in ["acc", "nll", "ece", "auroc_mnist_msp", "shift_nll"])

    conf = json.loads((ROOT / "results" / "confidences_seed0.json").read_text())
    out["share_conf_above_0.9_seed0"] = {k: float(np.mean(np.array(v) > 0.9)) for k, v in conf.items()}
    (ROOT / "results" / "followup.json").write_text(json.dumps(out, indent=1))
    for k in out["relu_head"][0]:
        v = np.array([r[k] for r in out["relu_head"]])
        print(f"{k}: {v.mean():.3f} ± {v.std(ddof=1):.3f}")
    print({k: v for k, v in out.items() if k != "relu_head"})


if __name__ == "__main__":
    main()
