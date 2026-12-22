"""Vectorised cooperative predator-prey with a miscoordination penalty (numpy)."""
import numpy as np

# stay, up, down, left, right, catch
MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]])
CATCH = 5
N_ACTIONS = 6


class PredatorPrey:
    """`n_envs` independent games on a `size` x `size` grid.

    Team reward per step: +1 if at least two predators that are next to the prey
    (Manhattan distance <= 1) choose CATCH; -`penalty` if exactly one does.
    CATCH away from the prey does nothing. A caught prey respawns at random.
    Episodes are truncated (never terminated) after `horizon` steps.
    """

    def __init__(self, n_envs, penalty, n_agents=3, size=5, horizon=25, seed=0):
        self.n_envs, self.penalty, self.n = n_envs, float(penalty), n_agents
        self.size, self.horizon = size, horizon
        self.rng = np.random.default_rng(seed)
        self.obs_dim = 2 + 3 * self.n + self.n  # see observe()
        self.state_dim = 2 * (self.n + 1)
        self.reset()

    def reset(self):
        self.pos = self.rng.integers(0, self.size, (self.n_envs, self.n, 2))
        self.prey = self.rng.integers(0, self.size, (self.n_envs, 2))
        self.t = 0
        return self.observe()

    def adjacent(self):
        return np.abs(self.pos - self.prey[:, None]).sum(-1) <= 1

    def observe(self):
        """Per-agent obs (E, n, obs_dim) and global state (E, state_dim).

        obs = own position, then for [prey, each other agent in cyclic order]
        (relative row, relative col, is-next-to-prey flag; flag of the prey slot
        is own adjacency), then a one-hot agent id.
        """
        E, n, s = self.n_envs, self.n, self.size - 1
        adj = self.adjacent().astype(np.float32)
        obs = np.zeros((E, n, self.obs_dim), np.float32)
        for i in range(n):
            parts = [self.pos[:, i] / s, (self.prey - self.pos[:, i]) / s, adj[:, i:i + 1]]
            for k in range(1, n):
                j = (i + k) % n
                parts += [(self.pos[:, j] - self.pos[:, i]) / s, adj[:, j:j + 1]]
            x = np.concatenate(parts, 1)
            obs[:, i, :x.shape[1]] = x
            obs[:, i, x.shape[1] + i] = 1.0
        state = np.concatenate([self.pos.reshape(E, -1), self.prey], 1) / s
        return obs, state.astype(np.float32)

    def step(self, actions):
        """actions: int array (E, n). Returns reward, captured, lone (each (E,))."""
        catching = (actions == CATCH) & self.adjacent()
        k = catching.sum(1)
        captured, lone = k >= 2, k == 1
        reward = captured.astype(np.float32) - self.penalty * lone.astype(np.float32)
        self.pos = np.clip(self.pos + MOVES[actions], 0, self.size - 1)
        # prey: uniform random move among stay/4 directions, clipped to the grid
        move = MOVES[self.rng.integers(0, 5, self.n_envs)]
        self.prey = np.clip(self.prey + move, 0, self.size - 1)
        n_new = int(captured.sum())
        if n_new:
            self.prey[captured] = self.rng.integers(0, self.size, (n_new, 2))
        self.t += 1
        return reward, captured, lone


def scripted_policy(env):
    """Reference heuristic with full information: walk to the prey, catch in pairs."""
    d = env.prey[:, None] - env.pos
    adj = env.adjacent()
    a = np.where(np.abs(d[..., 0]) >= np.abs(d[..., 1]),
                 np.where(d[..., 0] < 0, 1, 2), np.where(d[..., 1] < 0, 3, 4))
    a = np.where(adj, 0, a)
    return np.where(adj & (adj.sum(1, keepdims=True) >= 2), CATCH, a)


def random_policy(env):
    return env.rng.integers(0, N_ACTIONS, (env.n_envs, env.n))
