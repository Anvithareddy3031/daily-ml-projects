"""IQL, VDN, QMIX and optimistically weighted variants, written from scratch."""
import time

import numpy as np
import torch
from torch import nn

from env import N_ACTIONS, PredatorPrey


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class SumMixer(nn.Module):
    """VDN: Q_tot = sum_i Q_i."""

    def forward(self, q, s):
        return q.sum(-1)


class QMixer(nn.Module):
    """QMIX: state-conditioned two-layer mixer; `monotone` takes |weights|."""

    def __init__(self, n, state_dim, embed=32, monotone=True, use_state=True):
        super().__init__()
        self.n, self.embed = n, embed
        self.monotone, self.use_state = monotone, use_state
        self.w1 = mlp(state_dim, 64, n * embed)
        self.b1 = nn.Linear(state_dim, embed)
        self.w2 = mlp(state_dim, 64, embed)
        self.v = mlp(state_dim, 32, 1)

    def forward(self, q, s):
        if not self.use_state:  # ablation: hypernetworks see a constant
            s = torch.zeros_like(s)
        w1 = self.w1(s).view(-1, self.n, self.embed)
        w2 = self.w2(s).view(-1, self.embed, 1)
        if self.monotone:
            w1, w2 = w1.abs(), w2.abs()
        # scale by 1/n so the initial Q_tot does not grow with layer width
        h = torch.nn.functional.elu(torch.bmm(q.unsqueeze(1), w1 / self.n).squeeze(1) + self.b1(s))
        return torch.bmm(h.unsqueeze(1), w2 / self.n).view(-1) + self.v(s).view(-1)


# name -> (mixer, optimism weight alpha, extra kwargs). alpha=1 is plain TD.
METHODS = {
    "iql": ("none", 1.0, {}),
    "vdn": ("sum", 1.0, {}),
    "qmix": ("qmix", 1.0, {}),
    "ow_vdn": ("sum", 0.1, {}),
    "ow_qmix": ("qmix", 0.1, {}),
    "qmix_nostate": ("qmix", 1.0, {"use_state": False}),
    "qmix_nonmono": ("qmix", 1.0, {"monotone": False}),
}


def make_mixer(kind, n, state_dim, **kw):
    if kind == "sum":
        return SumMixer()
    if kind == "qmix":
        return QMixer(n, state_dim, **kw)
    return None


def td_loss(pred, target, alpha):
    """Squared TD error; samples with pred >= target are down-weighted to alpha."""
    w = torch.where(target > pred.detach(), 1.0, alpha)
    return (w * (pred - target) ** 2).mean()


class Buffer:
    def __init__(self, cap, n, obs_dim, state_dim):
        self.data = {
            "o": np.zeros((cap, n, obs_dim), np.float32), "s": np.zeros((cap, state_dim), np.float32),
            "a": np.zeros((cap, n), np.int64), "r": np.zeros(cap, np.float32),
            "o2": np.zeros((cap, n, obs_dim), np.float32), "s2": np.zeros((cap, state_dim), np.float32),
        }
        self.cap, self.i, self.size = cap, 0, 0

    def add(self, **batch):
        m = len(batch["r"])
        idx = (self.i + np.arange(m)) % self.cap
        for k, v in batch.items():
            self.data[k][idx] = v
        self.i = (self.i + m) % self.cap
        self.size = min(self.size + m, self.cap)

    def sample(self, m, rng):
        idx = rng.integers(0, self.size, m)
        return {k: torch.from_numpy(v[idx]) for k, v in self.data.items()}


def greedy(net, obs):
    with torch.no_grad():
        return net(torch.from_numpy(obs)).argmax(-1).numpy()


def evaluate(policy, penalty, cfg, seed=10_000, episodes=200):
    """Greedy evaluation. `policy(env, obs)` -> actions. Returns per-episode means."""
    env = PredatorPrey(episodes, penalty, cfg["n_agents"], cfg["size"], cfg["horizon"], seed)
    obs, _ = env.observe()
    ret = cap = lone = 0.0
    for _ in range(cfg["horizon"]):
        r, c, l = env.step(policy(env, obs))
        ret, cap, lone = ret + r.mean(), cap + c.mean(), lone + l.mean()
        obs, _ = env.observe()
    return {"return": float(ret), "captures": float(cap), "lone_catches": float(lone)}


def train(method, penalty, seed, cfg, log=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    E, n = cfg["n_envs"], cfg["n_agents"]
    env = PredatorPrey(E, penalty, n, cfg["size"], cfg["horizon"], seed)
    kind, alpha, kw = METHODS[method]
    alpha = cfg.get("alpha", alpha)  # used by the alpha ablation
    net = mlp(env.obs_dim, cfg["hidden"], N_ACTIONS)  # parameters shared by agents
    mixer = make_mixer(kind, n, env.state_dim, **kw)
    tnet = mlp(env.obs_dim, cfg["hidden"], N_ACTIONS)
    tmixer = make_mixer(kind, n, env.state_dim, **kw)
    params = list(net.parameters()) + (list(mixer.parameters()) if mixer else [])

    def sync():
        tnet.load_state_dict(net.state_dict())
        if mixer:
            tmixer.load_state_dict(mixer.state_dict())

    sync()
    opt = torch.optim.Adam(params, lr=cfg["lr"])
    buf = Buffer(cfg["buffer"], n, env.obs_dim, env.state_dim)
    obs, state = env.reset()
    curve, t0 = [], time.time()
    iters = cfg["env_steps"] // E
    for it in range(1, iters + 1):
        frac = min(1.0, it * E / cfg["eps_steps"])
        eps = 1.0 + frac * (cfg["eps_end"] - 1.0)
        a = greedy(net, obs)
        explore = rng.random((E, n)) < eps
        a = np.where(explore, rng.integers(0, N_ACTIONS, (E, n)), a)
        r = env.step(a)[0]
        obs2, state2 = env.observe()
        buf.add(o=obs, s=state, a=a, r=r, o2=obs2, s2=state2)
        obs, state = obs2, state2
        if env.t >= cfg["horizon"]:  # truncation: stored s2 is still bootstrapped
            obs, state = env.reset()

        if buf.size >= cfg["warmup"]:
            b = buf.sample(cfg["batch"], rng)
            q = net(b["o"]).gather(-1, b["a"].unsqueeze(-1)).squeeze(-1)  # (B, n)
            with torch.no_grad():  # double Q-learning target
                a2 = net(b["o2"]).argmax(-1, keepdim=True)
                q2 = tnet(b["o2"]).gather(-1, a2).squeeze(-1)
            if mixer:
                pred = mixer(q, b["s"])
                with torch.no_grad():
                    y = b["r"] + cfg["gamma"] * tmixer(q2, b["s2"])
            else:  # IQL: each agent regresses on the team reward on its own
                pred = q
                y = b["r"][:, None] + cfg["gamma"] * q2
            loss = td_loss(pred, y, alpha)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
        if it % cfg["target_every"] == 0:
            sync()
        if it % (iters // cfg["n_evals"]) == 0:
            m = evaluate(lambda e, o: greedy(net, o), penalty, cfg)
            m["step"] = it * E
            curve.append(m)
            if log:
                print(method, penalty, seed, m, f"{time.time() - t0:.0f}s", flush=True)
    return {"method": method, "penalty": penalty, "seed": seed, "curve": curve,
            "seconds": time.time() - t0}
