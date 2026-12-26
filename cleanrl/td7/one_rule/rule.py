"""The rule of td7_one_rule. numpy only, called at episode ends: arrays in, arrays out. Derivation: benchmarks/one_rule/DESIGN.md."""
from math import erf

import numpy as np

_erf = np.vectorize(erf, otypes=[float])


class Memory:
    """Linear memory with doubt, one row per episode, for a readout that moves: after each row P += q I (v = 1).

    One copy per (prior size, q). Forecasts come from the copy whose past forecasts were likeliest; the level of doubt from its last 100 errors.
    """

    SIZES, MOVES, RECENT = 10.0 ** np.arange(-3, 5), np.concatenate([[0.0], 10.0 ** np.arange(-6, 2)]), 100

    def __init__(self, keys):
        size, q = (a.ravel() for a in np.meshgrid(self.SIZES, self.MOVES, indexing="ij"))
        self.size, self.q, self.eye = size, q, np.eye(keys)
        self.W, self.P = np.zeros((len(size), keys)), size[:, None, None] * self.eye
        self.loss, self.whitened, self.pick = np.zeros(len(size)), [], 0

    def write(self, key, pay):
        """Returns forecast, its spread, for the copy in use."""
        g = self.P @ key
        spread, forecast = 1 + g @ key, self.W @ key
        error, k = pay - forecast, self.pick
        level = np.mean(self.whitened[-self.RECENT :], 0) if self.whitened else np.zeros(len(self.size))
        told = forecast[k], np.sqrt(level[k] * spread[k])
        self.whitened.append(error**2 / spread)
        if len(self.whitened) > 2:
            self.loss += 0.5 * (error**2 / spread / level + np.log(level * spread))
        self.W = self.W + g * (error / spread)[:, None]
        self.P = self.P - g[:, :, None] * g[:, None] / spread[:, None, None] + self.q[:, None, None] * self.eye
        self.pick = int(self.loss.argmin())
        return told

    def read(self):
        """Readout and covariance of its error, in units of pay."""
        k = self.pick
        return self.W[k], self.P[k], np.mean(self.whitened[-self.RECENT :], 0)[k]


class Rule:
    """Live for the goal of largest index: the largest level m of sure pay per episode that some course of b more episodes for the goal, then the
    better of m and what the learner will have become, is worth giving up for the rest of the life.

    A goal is a unit vector u over (pay, sensors). S sums u u' over the episodes lived: n = u'Su episodes have gone into any goal u, and the learner has
    become z = sqrt(n) u of it. The memory's key is z, its outcome the pay of the episode above that of random acting.
    """

    def __init__(self, sensors, life, seed):
        self.dim, self.life, self.t = 1 + sensors, life, 0
        self.memory, self.S = Memory(self.dim), np.zeros((self.dim, self.dim))
        self.random, self.rng = [], np.random.default_rng(seed)
        self.goal, self.said = None, {}
        self.saved, self.again = None, False  # the best self so far, by the pay of its own episodes; whether it is being lived again

    def begin(self):
        """End of random acting: practice of no goal more than another."""
        self.t, self.S = len(self.random), np.eye(self.dim) * len(self.random) / self.dim
        self.floor = np.mean(self.random)
        for pay in self.random:
            self.memory.write(np.zeros(self.dim), pay - self.floor)
        return self.choose()

    def lived(self, pay):
        """An episode was lived for the goal and paid `pay`. Returns the record of the decision that led to it with its outcome, and whether the self
        that lived it is the best so far, to be saved."""
        self.t += 1
        if self.again:  # a saved self: weights and practice as they were
            z = self.saved["z"]
        else:
            self.S += np.outer(self.goal, self.goal)
            z = np.sqrt(self.goal @ self.S @ self.goal) * self.goal
        mean, spread = self.memory.write(z, pay - self.floor)
        better = False
        if self.again:
            self.saved["paid"].append(pay)
        elif self.saved is None or pay > np.mean(self.saved["paid"]):
            self.saved, better = dict(goal=self.goal, z=z, paid=[pay]), True
        return dict(self.said, t=self.t - 1, forecast=mean + self.floor, spread=spread, paid=pay), better

    def index(self, U):
        """(index, the b that gives it) for unit goals U."""
        left = max(self.life - self.t, 1)
        W, P, level = self.memory.read()
        n, slope, doubt = np.einsum("ij,jk,ik->i", U, self.S, U)[:, None], (U @ W)[:, None], np.einsum("ij,jk,ik->i", U, P, U)[:, None]
        b = np.unique(np.round(np.geomspace(1, left, 24)))
        steps = np.sqrt(n + np.arange(1, left + 1))
        while_ = slope * np.cumsum(steps, 1)[:, b.astype(int) - 1]  # pay of the practice itself
        rows = b * n + b * (b + 1) / 2  # evidence of b more rows with keys sqrt(n + i) u
        mean, sd = slope * np.sqrt(n + b), np.sqrt(level * (n + b) * doubt**2 * rows / (1 + rows * doubt)) + 1e-9
        low = np.minimum(while_ + (left - b) * mean, 0) / left - 1.0
        high = (np.abs(while_) + (left - b) * (np.abs(mean) + sd)) / b + 1.0
        for _ in range(40):
            m = (low + high) / 2
            a = (mean - m) / sd
            better = m + (mean - m) * 0.5 * (1 + _erf(a / 2**0.5)) + sd * np.exp(-0.5 * a**2) / (2 * np.pi) ** 0.5
            ok = while_ + (left - b) * better >= left * m
            low, high = np.where(ok, m, low), np.where(ok, high, m)
        k = low.argmax(1)
        return low[np.arange(len(U)), k], b[k]

    def choose(self):
        # Before any goal was lived all have the same index; then the first listed, pay itself, is as good as any.
        U = np.concatenate([np.eye(self.dim), -np.eye(self.dim)] + ([self.goal[None]] if self.goal is not None else []) + [self.rng.standard_normal((512, self.dim))])
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        step, value, b = 0.5, *self.index(U)
        for _ in range(0 if np.ptp(value) < 1e-6 * (1 + abs(value[0])) else 24):  # random ascent on the sphere, looking closer and closer around the best
            order = np.argsort(-value, kind="stable")[:16]
            new = np.repeat(U[order], 7, 0) + step * self.rng.standard_normal((112, self.dim)) / np.sqrt(self.dim)
            new /= np.linalg.norm(new, axis=1, keepdims=True)
            v, c = self.index(new)
            U, value, b = np.concatenate([U[order], new]), np.concatenate([value[order], v]), np.concatenate([b[order], c])
            step *= 0.8
        k = 0 if np.ptp(value) < 1e-6 * (1 + abs(value[0])) else int(value.argmax())
        best = float(value[k]) + self.floor
        self.again = self.saved is not None and np.mean(self.saved["paid"]) > best
        if self.again:  # nothing that could still be built beats living the best self again
            self.goal, best, b[k] = np.array(self.saved["goal"]), float(np.mean(self.saved["paid"])), 0
        else:
            self.goal = U[k]
        self.said = dict(goal=self.goal.tolist(), index=best, b=int(b[k]), size=self.memory.size[self.memory.pick], q=self.memory.q[self.memory.pick])
        return self.goal
