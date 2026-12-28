"""Train one (variant, task, seed) model and evaluate it at several lengths."""
import math
import time

import torch

import data
import model as M


def build(cfg, spec, seed):
    torch.manual_seed(seed)
    return M.Transformer(data.VOCAB, cfg["d"], cfg["heads"], cfg["layers"], spec["pos"],
                         rope_base=spec.get("rope_base", 10000.0),
                         slope_scale=spec.get("slope_scale", 1.0))


def train(cfg, spec, task, seed, log_every=0):
    net = build(cfg, spec, seed)
    # the data stream depends only on (task, seed): every variant sees the same batches
    gen = torch.Generator().manual_seed(1000 * seed + data.TASKS.index(task))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps, lo_hi = cfg["steps"], data.TRAIN_SIZES[task]
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm,
                           0.5 * (1 + math.cos(math.pi * max(0, s - warm) / max(1, steps - warm)))))
    for step in range(steps):
        lo, hi = lo_hi
        size = int(torch.randint(lo, hi + 1, (1,), generator=gen))
        if spec.get("fixed_length"):
            size = hi
        x, y = data.make_batch(task, cfg["batch"], size, gen)
        loss = M.loss_fn(net(x), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if log_every and step % log_every == 0:
            print(step, size, round(loss.item(), 4), flush=True)
    return net


@torch.no_grad()
def accuracy(net, task, size, n_examples, train_len=None, chunk=250):
    """Token accuracy over scored positions; the test set is the same for every model."""
    gen = torch.Generator().manual_seed(10_000_000 + 1000 * data.TASKS.index(task) + size)
    hit = tot = 0
    for start in range(0, n_examples, chunk):
        x, y = data.make_batch(task, min(chunk, n_examples - start), size, gen)
        mask = y != data.IGNORE
        hit += (net(x, train_len=train_len).argmax(-1)[mask] == y[mask]).sum().item()
        tot += mask.sum().item()
    return hit / tot


def run_one(job):
    cfg, name, spec, task, seed = job
    torch.set_num_threads(1)
    t0 = time.time()
    net = train(cfg, spec, task, seed)
    net.eval()
    tl = data.max_train_length(task)
    out = {"variant": name, "task": task, "seed": seed, "acc": {}, "acc_adaptive": {}}
    for s in cfg["scales"]:
        size = data.TRAIN_SIZES[task][1] * s
        out["acc"][str(s)] = accuracy(net, task, size, cfg["eval_examples"])
        out["acc_adaptive"][str(s)] = accuracy(net, task, size, cfg["eval_examples"], train_len=tl)
    out["seconds"] = time.time() - t0
    return out
