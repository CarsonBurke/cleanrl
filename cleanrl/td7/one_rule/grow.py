"""The rule "outrun your own past" (benchmarks/one_rule/DESIGN.md, v2). numpy only, called at episode ends."""
from math import erf

import numpy as np

_erf = np.vectorize(erf, otypes=[float])


class Memory:
    """Linear memory, one row per episode, for a readout that moves (P += q I); many outputs share P. One copy per (prior size, q), the likeliest by its
    past forecasts is read. Each output's level of doubt comes from its last 100 errors."""

    SIZES, MOVES, RECENT = 10.0 ** np.arange(-2, 5), np.concatenate([[0.0], 10.0 ** np.arange(-5, 2)]), 100

    def __init__(self, keys, outputs):
        size, q = (a.ravel() for a in np.meshgrid(self.SIZES, self.MOVES, indexing="ij"))
        self.size, self.q, self.eye = size, q, np.eye(keys)
        self.W, self.P = np.zeros((len(size), keys, outputs)), size[:, None, None] * self.eye
        self.loss, self.whitened, self.pick = np.zeros(len(size)), [], 0

    def level(self):
        return np.mean(self.whitened[-self.RECENT :], 0)

    def write(self, key, out):
        g = self.P @ key
        spread, error = 1 + g @ key, out - np.einsum("k,ckm->cm", key, self.W)
        if len(self.whitened) > 2:
            level = self.level() + 1e-12
            self.loss += 0.5 * (error**2 / spread[:, None] / level + np.log(level * spread[:, None])).sum(1)
            self.pick = int(self.loss.argmin())
        self.whitened.append(error**2 / spread[:, None])
        self.W = self.W + (g / spread[:, None])[:, :, None] * error[:, None]
        self.P = self.P - g[:, :, None] * g[:, None] / spread[:, None, None] + self.q[:, None, None] * self.eye

    def read(self, keys):
        """Means (n, outputs) and variances (n, outputs) of the next episode, its noise included."""
        P = self.P[self.pick]
        return keys @ self.W[self.pick], (1 + np.einsum("ij,jk,ik->i", keys, P, keys))[:, None] * self.level()[self.pick]


class Grow:
    def __init__(self, sensors, seed):
        self.dim, self.memory, self.past = 1 + sensors, Memory(2 * (1 + sensors), sensors + 1), np.eye(sensors)
        self.rng, self.best, self.goal = np.random.default_rng(seed), -np.inf, None

    @staticmethod
    def key(U):
        return np.concatenate([np.maximum(U, 0), np.maximum(-U, 0)], -1)

    def lived(self, goal, x, pay):
        """goal None: random acting. x in units of random acting."""
        self.memory.write(np.zeros(2 * self.dim) if goal is None else self.key(goal), np.append(x, pay))
        self.past += np.outer(x, x)

    def score(self, U, best):
        """(gain per loss, gain, loss) of unit goals U; best: pay of the best self."""
        mean, var = self.memory.read(self.key(U))
        inverse = np.linalg.inv(self.past)
        gain = np.log1p(np.einsum("ij,jk,ik->i", mean[:, :-1], inverse, mean[:, :-1]) + var[:, :-1] @ np.diag(inverse))
        sd, short = np.sqrt(var[:, -1]) + 1e-9, best - mean[:, -1]
        a = short / sd
        loss = short * 0.5 * (1 + _erf(a / 2**0.5)) + sd * np.exp(-0.5 * a**2) / (2 * np.pi) ** 0.5
        return gain / (loss + 1e-9), gain, loss

    def choose(self, best):
        U = np.concatenate([np.eye(self.dim), -np.eye(self.dim), self.rng.standard_normal((512, self.dim))] + ([self.goal[None]] if self.goal is not None else []))
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        value, step = self.score(U, best)[0], 0.5
        for _ in range(24):
            order = np.argsort(-value, kind="stable")[:16]
            new = np.repeat(U[order], 7, 0) + step * self.rng.standard_normal((112, self.dim)) / np.sqrt(self.dim)
            new /= np.linalg.norm(new, axis=1, keepdims=True)
            U, value, step = np.concatenate([U[order], new]), np.concatenate([value[order], self.score(new, best)[0]]), step * 0.8
        self.goal = U[value.argmax()]
        return self.goal
