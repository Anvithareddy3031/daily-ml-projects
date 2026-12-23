"""Curriculum training: the number of key-value pairs grows once each stage is learned.

Training directly on 6 pairs stayed at chance (1/6) for >11k steps in a first
attempt, and with lr=1e-3 one seed never left chance even on 2 pairs.
"""
import torch
import torch.nn.functional as F

from model import Transformer
from task import sample


def train_model(cfg, seed, log=print):
    torch.manual_seed(seed)
    m, t = cfg["model"], cfg["train"]
    stages = t["curriculum"]
    assert stages[-1] == m["n_pairs"]
    gen = torch.Generator().manual_seed(seed + 1000)
    net = Transformer(m)
    opt = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"], betas=tuple(t["betas"]))
    history, k = [], 0
    for step in range(1, t["max_steps"] + 1):
        stage = dict(m, n_pairs=stages[k])
        d = sample(t["batch"], stage, gen)
        loss = F.cross_entropy(net(d["clean"]), d["ans"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), t["clip"])
        opt.step()
        if step % t["eval_every"] == 0:
            val = sample(2000, stage, torch.Generator().manual_seed(999))
            with torch.no_grad():
                acc = (net(val["clean"]).argmax(-1) == val["ans"]).float().mean().item()
            history.append((step, loss.item(), acc, stages[k]))
            log(f"seed {seed} step {step} pairs {stages[k]} loss {loss.item():.4f} acc {acc:.4f}")
            last = k == len(stages) - 1
            if last and acc >= t["target_acc"]:
                break
            if not last and acc >= t["advance_acc"]:
                k += 1
    if history[-1][3] != m["n_pairs"] or history[-1][2] < t["target_acc"]:
        raise RuntimeError(f"seed {seed} did not learn the task: {history[-1]}")
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, history
