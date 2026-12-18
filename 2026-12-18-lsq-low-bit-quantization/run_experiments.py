import json, copy, time, sys
import numpy as np, torch, torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from quant import Net

cfg = json.load(open("config.json"))
torch.set_num_threads(4)


def data(seed):
    d = load_digits()
    X = torch.tensor(d.images / 16.0, dtype=torch.float32).unsqueeze(1); y = torch.tensor(d.target)
    i_tr, i_te = train_test_split(np.arange(len(y)), train_size=cfg["n_train"], test_size=cfg["n_test"], stratify=d.target, random_state=seed)
    return X[i_tr], y[i_tr], X[i_te], y[i_te]


def augment(x):  # random +-1 pixel shift
    dx, dy = np.random.randint(-1, 2, 2)
    return torch.roll(x, (int(dx), int(dy)), (2, 3))


def train(model, Xtr, ytr, epochs, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        model.train(); perm = torch.randperm(len(ytr))
        for i in range(0, len(perm), cfg["batch"]):
            b = perm[i:i + cfg["batch"]]
            loss = F.cross_entropy(model(augment(Xtr[b])), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()


@torch.no_grad()
def acc(model, X, y):
    model.eval(); return (model(X).argmax(1) == y).float().mean().item()


def quantized(fp, m, bits, Xtr):
    q = copy.deepcopy(fp)
    q.quantize(bits, m["mode"], m.get("per_channel", False), m.get("gscale", True), m["init"])
    calib = Xtr[:cfg["calib_n"]]
    how = m["init"]
    if how == "mse":
        q.calibrate(calib, "mse", "mse")
    else:
        # activation init for 'lsq' uses 2*mean|x|/sqrt(qp) on calibration activations
        q.calibrate(calib, how, how)
    return q


def main():
    res = []
    t0 = time.time()
    for seed in cfg["seeds"]:
        torch.manual_seed(seed); np.random.seed(seed)
        Xtr, ytr, Xte, yte = data(seed)
        fp = Net(); train(fp, Xtr, ytr, cfg["fp_epochs"], cfg["fp_lr"])
        res.append(dict(seed=seed, bits=32, method="FP32", acc=acc(fp, Xte, yte)))
        for bits in cfg["bits"]:
            for name, m in cfg["methods"].items():
                torch.manual_seed(1000 * seed + bits); np.random.seed(1000 * seed + bits)
                q = quantized(fp, m, bits, Xtr)
                a0 = acc(q, Xte, yte)
                if m["qat"]:
                    train(q, Xtr, ytr, cfg["qat_epochs"], cfg["qat_lr"])
                res.append(dict(seed=seed, bits=bits, method=name, acc=acc(q, Xte, yte), acc_before_ft=a0))
            print(f"seed {seed} bits {bits} done, {time.time()-t0:.0f}s", flush=True)
    json.dump(res, open("results_raw.json", "w"), indent=1)


if __name__ == "__main__":
    main()
