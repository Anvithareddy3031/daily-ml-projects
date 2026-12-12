"""Tabular modelling: does probability calibration help on breast-cancer diagnosis?
Compares a majority baseline, logistic regression, and gradient boosting
(raw, sigmoid-calibrated, isotonic-calibrated) with repeated stratified CV."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def expected_calibration_error(y, p, bins=10):
    """Weighted mean |accuracy - confidence| over equal-width probability bins."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return ece


def make_models(seed=0):
    gb = lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, random_state=seed)
    return {
        "majority baseline": DummyClassifier(strategy="prior"),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "boosting (raw)": gb(),
        "boosting + sigmoid": CalibratedClassifierCV(gb(), method="sigmoid", cv=3),
        "boosting + isotonic": CalibratedClassifierCV(gb(), method="isotonic", cv=3),
    }


def evaluate(n_splits=5, n_repeats=2, seed=0):
    X, y = load_breast_cancer(return_X_y=True)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    res = {}
    oof = {}
    for name in make_models(seed):
        res[name] = {k: [] for k in ["accuracy", "auc", "brier", "logloss", "ece"]}
        oof[name] = ([], [])
    for tr, te in cv.split(X, y):
        for name, model in make_models(seed).items():
            model.fit(X[tr], y[tr])
            p = np.clip(model.predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6)
            r = res[name]
            r["accuracy"].append(accuracy_score(y[te], p > 0.5))
            r["auc"].append(roc_auc_score(y[te], p) if name != "majority baseline" else 0.5)
            r["brier"].append(brier_score_loss(y[te], p))
            r["logloss"].append(log_loss(y[te], p))
            r["ece"].append(expected_calibration_error(y[te], p))
            oof[name][0].append(y[te]); oof[name][1].append(p)
    summary = {n: {k: [float(np.mean(v)), float(np.std(v))] for k, v in r.items()} for n, r in res.items()}
    return summary, {n: (np.concatenate(a), np.concatenate(b)) for n, (a, b) in oof.items()}


def plot(oof, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    for name, (y, p) in oof.items():
        if name == "majority baseline":
            continue
        fr, mp = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(mp, fr, marker="o", label=name)
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed fraction positive")
    ax.set_title("Reliability diagram (out-of-fold, breast cancer)"); ax.legend(); fig.tight_layout()
    fig.savefig(path, dpi=120)


if __name__ == "__main__":
    summary, oof = evaluate()
    json.dump(summary, open("metrics.json", "w"), indent=2)
    plot(oof, "reliability.png")
    print(f"{'model':22s} acc    auc    brier  logloss ece")
    for n, s in summary.items():
        print(f"{n:22s} " + " ".join(f"{s[k][0]:.4f}" for k in ["accuracy", "auc", "brier", "logloss", "ece"]))
