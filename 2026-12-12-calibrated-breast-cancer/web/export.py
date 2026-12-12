"""Fit the project's logistic regression and export it for the browser demo."""
import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
PROJECT = HERE.parent

data = load_breast_cancer()
X, y = data.data, data.target  # target: 0 = malignant, 1 = benign
scaler = StandardScaler().fit(X)
model = LogisticRegression(max_iter=2000).fit(scaler.transform(X), y)
p_benign = model.predict_proba(scaler.transform(X))[:, 1]


def closest(label, probability):
    rows = [i for i in range(len(y)) if y[i] == label]
    return min(rows, key=lambda i: abs(p_benign[i] - probability))


examples = [
    ("Typical benign", closest(1, 0.99)),
    ("Typical malignant", closest(0, 0.01)),
    ("Borderline case", min(range(len(y)), key=lambda i: abs(p_benign[i] - 0.5))),
]
# sliders: the measurements the model weighs most
top = sorted(range(X.shape[1]), key=lambda i: -abs(model.coef_[0][i]))[:8]

payload = {
    "names": list(map(str, data.feature_names)),
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "coef": model.coef_[0].tolist(),
    "intercept": float(model.intercept_[0]),
    "min": X.min(axis=0).tolist(),
    "max": X.max(axis=0).tolist(),
    "top": top,
    "examples": [
        {"label": name, "values": X[i].tolist(), "truth": "benign" if y[i] else "malignant"}
        for name, i in examples
    ],
    "metrics": {k: {m: v[0] for m, v in r.items()}
                for k, r in json.loads((PROJECT / "metrics.json").read_text()).items()},
}
(HERE / "site").mkdir(exist_ok=True)
(HERE / "site" / "model.js").write_text("var MODEL = " + json.dumps(payload) + ";\n", encoding="utf-8")
(HERE / "site" / "reliability.png").write_bytes((PROJECT / "reliability.png").read_bytes())
print("exported; sliders:", [payload["names"][i] for i in top])
