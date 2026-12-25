"""Exploratory, written after forecast.py was scored: a belief that goes through the change a want reaches.

Per want, both exact conjugate updates on blocks of 0.5k own steps:  change = features of own practice,  pay = u + k change.
The pay course is their composition, drawn by Monte Carlo. Older practice counts less, in proportion to n_i / n, because change
sets in late and then grows. Nothing is shared across wants or lives; the priors are the same for every want and were chosen once.

usage: python benchmarks/practice_course/chain.py OUT.json
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).parent))
from data import LAST, PAY, SHORT  # noqa: E402
from forecast import AHEAD, GRID, HORIZONS, Bayes, Life, cases  # noqa: E402

DRAWS = 2000


def blocks(life, k, t):
    """Practice at the middle, steps, pay, change per 1000 steps / 100."""
    T, S, P, C = life.runs[k]
    j = np.searchsorted(T, t, side="right") - 1
    out, i = [], 0
    for e in range(1, j + 1):
        s = S[e] - S[i]
        if s >= 0.5:
            out.append(((S[e] + S[i]) / 2, s, (P[e] - P[i]) / s, (C[e] - C[i]) / s / 100))
            i = e
    return np.array(out).reshape(-1, 4)


def growth(n):
    n = np.atleast_1d(n)
    return np.c_[np.ones(len(n)), np.sqrt(n), n / 10]


def draw(model, rng):
    """Weights and noise from the posterior."""
    cov = np.linalg.inv(model.L)
    mean = cov @ model.r
    b = model.b + 0.5 * max(model.yy - model.r @ mean, 0.0)
    s2 = b / rng.gamma(model.a, size=DRAWS)
    return mean + np.sqrt(s2)[:, None] * (rng.standard_normal((DRAWS, len(mean))) @ np.linalg.cholesky(cov).T), np.sqrt(s2)


class Chain:
    def __init__(self, life, k, t, rng):
        self.rng = rng
        b, n = blocks(life, k, t), life.own(k, t)
        # Prior widths are in units of the noise: change noise about 0.05 (5 ranges per 1000 steps), pay noise about 1 per step.
        change = Bayes(np.diag([1 / 4.0, 1 / 4.0, 1 / 4.0]), a=2.0, b=2 * 0.05**2)
        pay = Bayes(np.diag([1 / 9.0, 1 / 100.0]), a=2.0, b=2.0)
        if len(b):
            w, power = b[:, 1] / (b[:, 1] + 0.5), b[:, 0] / n
            change.add(growth(b[:, 0]), b[:, 3], w, power)
            pay.add(np.c_[np.ones(len(b)), b[:, 3]], b[:, 2], w, power)
        self.grow, self.wobble = draw(change, rng)
        self.link, self.noise = draw(pay, rng)

    def course(self, n, weight):
        """Draws of pay at practice n over steps of this weight, without the noise of pay itself, and the size of that noise."""
        change = self.grow @ growth(n)[0] + self.wobble / np.sqrt(weight) * self.rng.standard_normal(DRAWS)
        return self.link[:, 0] + self.link[:, 1] * change, self.noise / np.sqrt(weight)

    def chance(self, n, level):
        x, sd = self.course(n, 0.67)
        return float(ndtr((x - level) / sd).mean())


def run(name):
    life, rng, scores, chances = Life(name), np.random.default_rng(1), {}, []
    for h, (rows, _) in cases(life).items():
        out, last = [], {}
        for t, k, _, _, then, y, s in rows:
            if (t, k) not in last:
                last[t, k] = Chain(life, int(k), t, rng)
            c = last[t, k]
            x, sd = c.course(then, s / (s + 0.5))
            logp = np.log(np.mean(np.exp(-0.5 * ((y - x) / sd) ** 2) / sd) + 1e-12) - 0.5 * np.log(2 * np.pi)
            u = float((x + sd * rng.standard_normal(DRAWS) < y).mean())
            out.append([t, k, y, float(np.median(x)), logp, u])
        scores[f"{h} | chain"] = out
    for t in np.arange(40, life.last + 0.1, GRID):
        level = life.level(t)
        row = dict(t=float(t), level=level, chain=[], reach=[])
        for k in range(PAY):
            c = Chain(life, k, t, rng)
            n = life.own(k, t)
            row["chain"].append(c.chance(n + AHEAD, 0.9 * level))
            row["reach"].append(c.chance(n + 50, 0.9 * level))
        chances.append(row)
    return name, dict(scores=scores, chances=chances)


if __name__ == "__main__":
    assert max(HORIZONS) == 50
    with mp.Pool(6) as pool:
        out = {SHORT[n]: r for n, r in pool.imap_unordered(run, LAST)}
    json.dump(out, open(sys.argv[1], "w"), default=float)
