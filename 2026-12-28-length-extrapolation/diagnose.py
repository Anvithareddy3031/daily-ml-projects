"""Failure analysis on copy, seed 0: where in the output do the errors happen, and what
is predicted instead? Retrains RoPE and ALiBi (identical to the runs in results.json,
which it checks) and writes results/diagnosis.json."""
import json

import torch

import data
import train as T


@torch.no_grad()
def inspect(net, n, examples=1000):
    gen = torch.Generator().manual_seed(10_000_000 + 1000 * data.TASKS.index("copy") + n)
    x, y = data.copy_batch(examples, n, gen)
    pred = net(x).argmax(-1)[:, n:]
    src = x[:, :n]
    ok = pred == src
    quarter = max(1, n // 4)
    # agreement of the prediction for output j with the source symbol at j + shift
    shifts = {}
    for sh in range(-6, 7):
        a, b = (pred[:, -sh:], src[:, :sh]) if sh < 0 else (pred[:, : n - sh], src[:, sh:])
        shifts[sh] = (a == b).float().mean().item()
    return {"acc": ok.float().mean().item(),
            "acc_by_quarter": [ok[:, i * quarter:(i + 1) * quarter].float().mean().item()
                               for i in range(4)],
            "non_symbol_fraction": (pred >= data.N_SYM).float().mean().item(),
            "most_common_prediction_fraction":
                (torch.bincount(pred.flatten()).max() / pred.numel()).item(),
            "best_shift": max(shifts, key=shifts.get), "best_shift_agreement": max(shifts.values())}


def main():
    torch.set_num_threads(1)
    cfg = json.load(open("config.json"))
    rows = json.load(open("results/results.json"))["rows"]
    out = {}
    for name in ("rope", "alibi"):
        net = T.train(cfg, cfg["variants"][name], "copy", 0).eval()
        ref = next(r for r in rows if (r["variant"], r["task"], r["seed"]) == (name, "copy", 0))
        out[name] = {}
        for s in cfg["scales"]:
            n = data.TRAIN_SIZES["copy"][1] * s
            out[name][str(s)] = inspect(net, n)
            out[name][str(s)]["matches_results_json"] = (
                abs(out[name][str(s)]["acc"] - ref["acc"][str(s)]) < 1e-6)
    json.dump(out, open("results/diagnosis.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
