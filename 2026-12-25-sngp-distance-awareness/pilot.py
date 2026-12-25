"""Length-scale pilot: one seed, Fashion-MNIST VALIDATION split only (no test or OOD data used)."""
import json
import time
from pathlib import Path

import torch

import metrics
from data import load
from model import Net, mean_field_logits
from train import train

ROOT = Path(__file__).parent
cfg = json.loads((ROOT / "config.json").read_text())
torch.set_num_threads(cfg["threads"])
data = load(cfg)
xv, yv = data["val"]
rows = []
for ls in [2.0, 4.0, 8.0, 16.0]:
    torch.manual_seed(0)
    t = time.time()
    m = Net(width=cfg["width"], depth=cfg["depth"], sn_bound=cfg["sn_bound"],
            gp=dict(n_features=cfg["n_features"], length_scale=ls, ridge=cfg["ridge"]))
    train(m, *data["train"], cfg, 0)
    with torch.no_grad():
        phi = m.gp.features(m.backbone(xv))
        p = torch.softmax(mean_field_logits(m.gp.beta(phi), m.gp.variance(phi)), 1)
    rows.append({"length_scale": ls, "val_acc": metrics.accuracy(p, yv), "val_nll": metrics.nll(p, yv)})
    print(rows[-1], f"{time.time() - t:.0f}s", flush=True)
(ROOT / "results" / "pilot.json").write_text(json.dumps(rows, indent=1))
