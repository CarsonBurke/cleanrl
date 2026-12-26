"""Prototype of the rule for benchmarks/one_rule/rule_check.py; the trainer carries its own copy."""
import numpy as np


class Rule:
    """value of a goal = (what the memory says an episode pays once the learner has become it, plus its width) x (episodes left after getting there).

    A goal is a unit vector u over (pay, sensors). The learner after S = sum of u u' over its episodes has become z = sqrt(n) u, n = u'Su, for every u.
    Memory: pay of a find ~ W'z, one row per find, unit prior and unit noise in a pay scale read off its own forecast errors.
    """

    def __init__(self, dim, life, random_episodes, seed, updates=60):
        self.dim, self.life, self.t = dim, life, random_episodes
        self.S = np.eye(dim) * random_episodes / dim  # random acting favours no goal
        self.W, self.P = np.zeros(dim), np.eye(dim)
        self.miss, self.finds = 0.0, 0  # squared forecast errors in units of their claimed variance
        self.best = None  # (pay, S) of the best find
        self.rng, self.phases, self.log = np.random.default_rng(seed), 0, []
        self.goal = np.eye(dim)[0]  # before anything is known every goal has the same value, and only this one is pay itself
        self.phases = 1

    def claims(self, U):
        """(value, episodes to get there, claimed pay there) for unit goals U."""
        left = self.life - self.t
        n = np.einsum("ij,jk,ik->i", U, self.S, U)
        beta = np.sqrt(-np.linalg.slogdet(self.P)[1] + 2 * np.log(self.life))
        slope = U @ self.W + beta * self.scale() * np.sqrt(np.einsum("ij,jk,ik->i", U, self.P, U))
        need = np.maximum((left - 2 * n) / 3, 0)
        pay = slope * np.sqrt(n + need)
        return pay * (left - need), need, pay

    def scale(self):
        return np.sqrt(self.miss / max(self.finds, 1))

    def choose(self):
        U = self.rng.standard_normal((4096, self.dim))
        U = np.concatenate([U, np.eye(self.dim), -np.eye(self.dim), self.W[None] + 1e-12])
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        step = 0.5
        for _ in range(200):  # random ascent on the sphere: keep the best, look closer and closer around them
            keep = U[np.argsort(-self.claims(U)[0])[:64]]
            U = np.concatenate([keep, np.repeat(keep, 7, 0) + step * self.rng.standard_normal((448, self.dim)) / np.sqrt(self.dim)])
            U /= np.linalg.norm(U, axis=1, keepdims=True)
            step *= 0.96
        value, need, pay = self.claims(U)
        k = int(value.argmax())
        return U[k], value[k], need[k], pay[k]

    def lived(self, pay):
        """An episode was lived for the goal. True if the memory has learned one more unit and the learner chooses again."""
        self.t += 1
        self.S += np.outer(self.goal, self.goal)
        phi = np.sqrt(self.goal @ self.S @ self.goal) * self.goal
        Pphi = self.P @ phi
        spread = 1 + phi @ Pphi
        if np.log(spread) < 1:
            return False
        error = pay - self.W @ phi
        self.miss, self.finds = self.miss + error**2 / spread, self.finds + 1
        self.W = self.W + Pphi / spread * error
        self.P = self.P - np.outer(Pphi, Pphi) / spread
        self.goal, value, need, claim = self.choose()
        self.phases += 1
        self.log.append(dict(t=self.t, find=pay, forecast=pay - error, scale=self.scale(), need=need, claim=claim, goal=self.goal))
        return True
