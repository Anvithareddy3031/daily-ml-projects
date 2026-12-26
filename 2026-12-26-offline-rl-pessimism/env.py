"""Slippery gridworld with walls and lava, plus exact dynamic-programming tools."""
from collections import deque

import numpy as np

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right


class GridWorld:
    def __init__(self, seed, size=20, wall_frac=0.15, lava_frac=0.08, slip=0.1, gamma=0.98,
                 step_reward=-0.01, goal_reward=1.0, lava_reward=-1.0, min_start_dist=10):
        self.size, self.gamma = size, gamma
        self.n_states, self.n_actions = size * size, 4
        rng = np.random.default_rng(seed)
        for _ in range(1000):  # rejection-sample a map with enough reachable start cells
            u = rng.random((size, size))
            wall = u < wall_frac
            lava = (u >= wall_frac) & (u < wall_frac + lava_frac)
            free = np.flatnonzero(~(wall | lava).ravel())
            goal = int(rng.choice(free))
            dist = self._distances(wall, lava, goal)
            starts = np.flatnonzero(dist >= min_start_dist)
            if len(starts) >= 0.3 * len(free):
                break
        else:
            raise RuntimeError("could not generate a solvable map")
        self.wall, self.lava, self.goal, self.starts = wall, lava, goal, starts
        self.terminal = lava.ravel().copy()
        self.terminal[goal] = True
        self.valid = np.flatnonzero(~wall.ravel() & ~self.terminal)  # states an agent acts in

        S, A = self.n_states, self.n_actions
        self.P = np.zeros((S, A, S))
        for s in range(S):
            for a in range(A):
                for b in range(A):
                    p = slip / A + (1 - slip) * (a == b)
                    self.P[s, a, self._move(s, b)] += p
        arrive = np.full(S, step_reward)
        arrive[goal] = goal_reward
        arrive[lava.ravel()] = lava_reward
        self.arrive_reward = arrive
        self.R = self.P @ arrive  # expected reward for (s, a)
        self.P[self.terminal] = 0.0  # nothing happens after a terminal state
        self.R[self.terminal] = 0.0

    def _move(self, s, a):
        r, c = divmod(s, self.size)
        nr, nc = r + MOVES[a][0], c + MOVES[a][1]
        if not (0 <= nr < self.size and 0 <= nc < self.size) or self.wall[nr, nc]:
            return s
        return nr * self.size + nc

    def _distances(self, wall, lava, goal):
        n = self.size
        dist = np.full(n * n, -1)
        dist[goal] = 0
        queue = deque([goal])
        while queue:
            s = queue.popleft()
            r, c = divmod(s, n)
            for dr, dc in MOVES:
                nr, nc = r + dr, c + dc
                t = nr * n + nc
                if 0 <= nr < n and 0 <= nc < n and not wall[nr, nc] and not lava[nr, nc] and dist[t] < 0:
                    dist[t] = dist[s] + 1
                    queue.append(t)
        return dist

    def features(self, kind="onehot"):
        """Network input, one row per state: one-hot id, or Fourier features of (row, col)."""
        if kind == "onehot":
            return np.eye(self.n_states, dtype=np.float32)
        r, c = np.divmod(np.arange(self.n_states), self.size)
        xy = np.stack([r, c], 1) / (self.size - 1) * 2 - 1
        feats = [xy]
        for f in (1, 2, 4, 8):
            feats += [np.sin(np.pi * f * xy / 2), np.cos(np.pi * f * xy / 2)]
        return np.concatenate(feats, 1).astype(np.float32)

    def optimal_q(self, tol=1e-10):
        Q = np.zeros((self.n_states, self.n_actions))
        while True:
            new = self.R + self.gamma * self.P @ Q.max(1)
            if np.abs(new - Q).max() < tol:
                return new
            Q = new

    def evaluate(self, policy):
        """Exact return of a policy given as (S, A) probabilities, averaged over start states."""
        P_pi = np.einsum("sa,sat->st", policy, self.P)
        r_pi = (policy * self.R).sum(1)
        V = np.linalg.solve(np.eye(self.n_states) - self.gamma * P_pi, r_pi)
        return float(V[self.starts].mean())

    def one_hot_policy(self, actions):
        return np.eye(self.n_actions)[actions]

    def normalised_score(self, J):
        lo = self.evaluate(np.full((self.n_states, self.n_actions), 0.25))
        hi = self.evaluate(self.one_hot_policy(self.optimal_q().argmax(1)))
        return (J - lo) / (hi - lo)
