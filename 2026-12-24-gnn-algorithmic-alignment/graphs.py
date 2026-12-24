"""Random weighted graphs and exact Bellman-Ford trajectories (synthetic data)."""
import numpy as np
import torch

INF = float("inf")


def _edges_er(n, rng, mean_degree):
    """Random spanning tree (connectivity) plus uniform extra edges."""
    order = rng.permutation(n)
    edges = {tuple(sorted((int(order[i]), int(order[rng.integers(i)])))) for i in range(1, n)}
    target = min(int(round(mean_degree * n / 2)), n * (n - 1) // 2)
    while len(edges) < target:
        u, v = rng.integers(n, size=2)
        if u != v:
            edges.add((int(min(u, v)), int(max(u, v))))
    return sorted(edges)


def _edges_grid(n, rng, mean_degree):
    s = int(round(n ** 0.5))
    assert s * s == n, "grid size must be a square"
    right = [(r * s + c, r * s + c + 1) for r in range(s) for c in range(s - 1)]
    down = [(r * s + c, (r + 1) * s + c) for r in range(s - 1) for c in range(s)]
    return right + down


def _edges_ring(n, rng, mean_degree):
    """Cycle with n // 16 random chords: a long-diameter family."""
    edges = {tuple(sorted((i, (i + 1) % n))) for i in range(n)}
    target = n + n // 16
    while len(edges) < target:
        u, v = rng.integers(n, size=2)
        if u != v:
            edges.add((int(min(u, v)), int(max(u, v))))
    return sorted(edges)


FAMILIES = {"er": _edges_er, "grid": _edges_grid, "ring": _edges_ring}


def make_batch(family, n, num_graphs, rng, low=0.2, high=1.0, mean_degree=4.0):
    """Disjoint union of graphs. Both edge directions and zero-weight self-loops."""
    src, dst, w, sources = [], [], [], []
    for g in range(num_graphs):
        und = np.array(FAMILIES[family](n, rng, mean_degree)) + g * n
        wt = rng.uniform(low, high, size=len(und))
        loops = np.arange(n) + g * n
        src.append(np.concatenate([und[:, 0], und[:, 1], loops]))
        dst.append(np.concatenate([und[:, 1], und[:, 0], loops]))
        w.append(np.concatenate([wt, wt, np.zeros(n)]))
        sources.append(g * n + rng.integers(n))
    is_source = torch.zeros(n * num_graphs)
    is_source[torch.tensor(np.array(sources))] = 1.0
    batch = {
        "src": torch.from_numpy(np.concatenate(src)).long(),
        "dst": torch.from_numpy(np.concatenate(dst)).long(),
        "w": torch.from_numpy(np.concatenate(w)).float(),
        "is_source": is_source,
        "n": n,
        "num_graphs": num_graphs,
        "num_nodes": n * num_graphs,
    }
    batch["traj"] = bellman_ford(batch)
    batch["dist"] = batch["traj"][-1]
    # Per node: number of relaxation rounds after which its whole graph stops changing.
    changed = (batch["traj"][1:] != batch["traj"][:-1]).view(-1, num_graphs, n).any(-1)
    batch["steps"] = changed.sum(0).repeat_interleave(n)
    return batch


def relax(d, batch):
    """One synchronous Bellman-Ford round: d'(v) = min over u of d(u) + w(u,v)."""
    cand = d[batch["src"]] + batch["w"]
    return torch.full_like(d, INF).scatter_reduce(0, batch["dst"], cand, "amin")


def bellman_ford(batch):
    """Tensor [T+1, num_nodes] of tentative distances, T = rounds that changed something."""
    d = torch.where(batch["is_source"] > 0, 0.0, INF)
    traj = [d]
    while True:
        new = relax(traj[-1], batch)
        if torch.equal(new, traj[-1]):
            return torch.stack(traj)
        traj.append(new)
