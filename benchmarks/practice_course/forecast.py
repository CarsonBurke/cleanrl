"""Forecasts of a want's pay under further practice, and whether they tell apart wants that come to pay. See RESULTS.md for the question.

usage: python benchmarks/practice_course/forecast.py OUT.json [path of price_replay2.py]
"""

import importlib.util
import itertools
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import t as student

sys.path.insert(0, str(Path(__file__).parent))
from data import LAST, PAY, SHORT, load  # noqa: E402

HORIZONS = (5, 20, 50)
GRID = 5  # life steps between forecasts, in thousands
EVIDENCE = {"both": (0, 1, 2, 3, 4, 5, 6, 7), "pay": (0, 2, 3, 4, 5, 6), "change": (1, 2, 3, 4, 5, 7), "neither": (2, 3, 4, 5)}
PRIORS = ("wide", "lives", "lives without pitch")
POWER = 0.1
AHEAD = 20.0  # own practice in the question whether a want comes to pay
TWINS = {"practice_value_v3": "practice_value_v3_full", "practice_value_v3_full": "practice_value_v3"}


class Bayes:
    """y = w x + noise / sqrt(weight), w ~ N(0, s2 / prior), s2 inverse gamma (a, b). Sufficient statistics only."""

    def __init__(self, precision, a=2.0, b=2.0):
        self.L, self.r, self.a, self.b, self.yy = np.atleast_2d(np.asarray(precision, float)).copy(), 0.0, a, b, 0.0
        self.r = np.zeros(len(self.L))

    def add(self, x, y, weight, power=1.0):
        """``weight`` is a row's precision; ``power`` tempers its likelihood, so it also counts for less in the noise level."""
        power = np.broadcast_to(power, len(y))
        w = weight * power
        self.L += (x * w[:, None]).T @ x
        self.r += (x * w[:, None]).T @ y
        self.yy += (w * y * y).sum()
        self.a += 0.5 * power.sum()
        return self

    def copy(self):
        other = Bayes(self.L)
        other.r, other.a, other.b, other.yy = self.r.copy(), self.a, self.b, self.yy
        return other

    def predict(self, x, weight):
        if not len(self.L) or x.shape[1] == 0:
            mean, spread = np.zeros(len(x)), np.zeros(len(x))
            b = self.b + 0.5 * self.yy
        else:
            solved = np.linalg.solve(self.L, np.c_[self.r, x.T])
            mean, spread = x @ solved[:, 0], np.einsum("ij,ji->i", x, solved[:, 1:])
            b = self.b + 0.5 * max(self.yy - self.r @ solved[:, 0], 0.0)
        return mean, np.sqrt(b / self.a * (1 / weight + spread)), 2 * self.a


def score(mean, sd, df, y):
    z = (y - mean) / sd
    logp = gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(df * np.pi) - np.log(sd) - (df + 1) / 2 * np.log1p(z * z / df)
    return logp, student.cdf(z, df)


class Life:
    """Per want the cumulative steps, pay and change over its own stretches, so any window is a difference."""

    def __init__(self, name):
        self.name, d = name, load(name)
        self.raw, self.last = d, LAST[name]
        self.runs = []
        for k in range(PAY + 1):
            m = d["want"] == k
            s = d["steps"][m]
            self.runs.append((np.r_[0, d["t"][m]], np.r_[0, s.cumsum()], np.r_[0, (s * d["rate"][m]).cumsum()], np.r_[0, d["toward"][m].cumsum()]))

    def own(self, k, t):
        T, S, *_ = self.runs[k]
        return S[np.searchsorted(T, t, side="right") - 1]

    def window(self, k, lo, hi):
        T, S, P, C = self.runs[k]
        i, j = np.searchsorted(T, [lo, hi], side="right") - 1
        s = S[j] - S[i]
        return s, (P[j] - P[i]) / max(s, 1e-9), (C[j] - C[i]) / max(s, 1e-9)

    def recent(self, k, t, back=0.0, span=1.0):
        """Mean pay and change over ``span`` own steps ending ``back`` own steps ago."""
        T, S, P, C = self.runs[k]
        j = np.searchsorted(T, t, side="right") - 1
        j = np.searchsorted(S[: j + 1], S[j] - back + 1e-9, side="right") - 1
        i = max(np.searchsorted(S[: j + 1], S[j] - span + 1e-9, side="right") - 1, 0)
        s = max(S[j] - S[i], 1e-9)
        return (P[j] - P[i]) / s, (C[j] - C[i]) / s

    def state(self, k, t):
        y, c = self.recent(k, t)
        n = self.own(k, t)
        y1, c1 = self.recent(k, t, back=min(1.0, n / 2)) if n > 0 else (y, c)
        level = self.window(PAY, t - 20, t)[1]
        return np.array([y / 10, c / 100, np.log1p(n) / 3, level / 10, (y - y1) / 5, (c - c1) / 50]), y, n

    def level(self, t):
        """Best pay of the pay self over any 20k steps up to t."""
        return max((self.window(PAY, s - 20, s)[1] for s in np.arange(45, t + 1, 5)), default=self.window(PAY, 25, t)[1])


def base(state, n, further, t, dt):
    y, c, logn, level, dy, dc = state
    return np.array([y, c, logn, np.log((n + further + 1) / (n + 1)), np.log((t + dt) / t), level, dy, dc])


def expand(b, evidence):
    b = b[:, EVIDENCE[evidence]]
    i, j = np.triu_indices(b.shape[1])
    return np.c_[np.ones(len(b)), b, b[:, i] * b[:, j]]


def cases(life):
    """Every forecast that can be scored: per horizon arrays (t, want, base features, pay now, practice now, practice then, outcome, weight, pay now minus outcome)."""
    out = {}
    for h in HORIZONS:
        rows, X = [], []
        for t in np.arange(40, life.last - h + 0.1, GRID):
            for k in range(PAY):
                n = life.own(k, t)
                if n < 0.5:
                    continue
                w = min(h, 10)
                s, y, _ = life.window(k, t + h - w, t + h)
                if s < 0.3:
                    continue
                state, now, _ = life.state(k, t)
                then = life.own(k, t + h) - s / 2
                X.append(base(state, n, then - n, t, h))
                rows.append((t, k, now, n, then, y, s))
        out[h] = (np.array(rows).reshape(-1, 7), np.array(X).reshape(-1, 8))
    return out


def weigh(rows):
    return rows[:, 6] / (rows[:, 6] + 0.5)


def overlap(h):
    """Power of one past forecast: those made GRID apart over h steps share their outcomes."""
    return min(1.0, GRID / h)


def fit_step(tables, h, evidence, skip_pitch=False, start=None, power=1.0, until=None):
    dim = expand(np.zeros((1, 8)), evidence).shape[1]
    model = start.copy() if start else Bayes(np.eye(dim))
    for table in tables:
        rows, X = table[h]
        m = np.ones(len(rows), bool)
        if skip_pitch:
            m &= rows[:, 1] != 1
        if until is not None:
            m &= rows[:, 0] + h <= until
        if m.any():
            model.add(expand(X[m], evidence), rows[m, 5] - rows[m, 2], weigh(rows[m]), power * overlap(h))
    return model


def blocks(life, k, t):
    """Own stretches up to t in blocks of at least 0.5k steps: practice at the middle, life time, steps, pay."""
    T, S, P, _ = life.runs[k]
    j = np.searchsorted(T, t, side="right") - 1
    out, i = [], 0
    for e in range(1, j + 1):
        if S[e] - S[i] >= 0.5:
            out.append(((S[e] + S[i]) / 2, T[e], S[e] - S[i], (P[e] - P[i]) / (S[e] - S[i])))
            i = e
    return np.array(out).reshape(-1, 4)


def curve_features(n, t, k, shared):
    n, t = np.atleast_1d(n), np.atleast_1d(t)
    if not shared:
        return np.c_[np.ones(len(n)), np.log1p(n)]
    f = np.c_[np.ones(len(n)), np.log1p(n), np.log(t / 100), np.log1p(n) * np.log(t / 100)]
    own = np.zeros((len(n), 2 * PAY))
    own[:, 2 * k], own[:, 2 * k + 1] = 1, np.log1p(n)
    return np.c_[f, own]


def curves(life, t, shared):
    """Posterior(s) of pay as a function of practice at time t."""
    if shared:
        model = Bayes(np.diag(np.r_[np.full(4, 0.04), np.full(2 * PAY, 0.25)]))
        for k in range(PAY):
            b = blocks(life, k, t)
            if len(b):
                model.add(curve_features(b[:, 0], b[:, 1], k, True), b[:, 3], b[:, 2] / (b[:, 2] + 0.5))
        return model
    out = []
    for k in range(PAY):
        model, b = Bayes(np.diag([0.04, 0.04])), blocks(life, k, t)
        if len(b):
            model.add(curve_features(b[:, 0], b[:, 1], k, False), b[:, 3], b[:, 2] / (b[:, 2] + 0.5))
        out.append(model)
    return out


def replay_belief(module, life, t):
    d, R = life.raw, []
    for k in range(PAY + 1):
        m = (d["want"] == k) & (d["t"] <= t)
        R.append(np.c_[d["steps"][m].cumsum(), d["steps"][m], d["rate"][m], d["t"][m] * 1000, d["toward"][m], d["before"][m]].reshape(-1, 6))
    return module.Belief(R, {"learn": True})


def run(name):
    path = sys.argv[2] if len(sys.argv) > 2 else None
    module = None
    if path:
        spec = importlib.util.spec_from_file_location("price_replay2", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    life = Life(name)
    mine = cases(life)
    others = [cases(Life(o)) for o in LAST if o not in (name, TWINS.get(name))]
    starts = {(h, e, p): None if p == "wide" else fit_step(others, h, e, p.endswith("pitch"), power=POWER) for h in HORIZONS for e in EVIDENCE for p in PRIORS}
    scores = {}
    rng = np.random.default_rng(1)
    for h in HORIZONS:
        rows, X = mine[h]
        for t in np.unique(rows[:, 0]):
            m = rows[:, 0] == t
            r, weight = rows[m], weigh(rows[m])
            forecasts = {}
            past = Bayes(np.eye(1))
            old = rows[:, 0] + h <= t
            past.L = np.zeros((0, 0))
            past.yy = overlap(h) * (weigh(rows[old]) * (rows[old, 5] - rows[old, 2]) ** 2).sum()
            past.a += 0.5 * overlap(h) * old.sum()
            mean, sd, df = past.predict(np.zeros((len(r), 0)), weight)
            forecasts["no change"] = (r[:, 2] + mean, sd, df)
            own = curves(life, t, False)
            parts = [own[int(k)].predict(curve_features(n, t, 0, False), w[None]) for k, n, w in zip(r[:, 1], r[:, 4], weight)]
            forecasts["own curve"] = tuple(np.array([np.ravel(p[i])[0] for p in parts]) for i in range(3))
            shared = curves(life, t, True)
            F = np.concatenate([curve_features(n, t + h, int(k), True) for k, n in zip(r[:, 1], r[:, 4])])
            forecasts["shared curve"] = shared.predict(F, weight)
            for e, p in itertools.product(EVIDENCE, PRIORS):
                model = fit_step([mine], h, e, start=starts[h, e, p], until=t)
                mean, sd, df = model.predict(expand(X[m], e), weight)
                forecasts[f"step | {e} | {p}"] = (r[:, 2] + mean, sd, df)
            for label, (mean, sd, df) in forecasts.items():
                logp, u = score(mean, sd, df, r[:, 5])
                scores.setdefault(f"{h} | {label}", []).extend(np.c_[r[:, 0], r[:, 1], r[:, 5], mean, logp, u].tolist())
            if module and t % 20 == 0:
                belief = replay_belief(module, life, t)
                for i, k in enumerate(r[:, 1].astype(int)):
                    n, then, s = r[i, 3], r[i, 4], r[i, 6]
                    lo, hi = max(then - s / 2 - n, 1e-3), max(then + s / 2 - n, 2e-3)
                    x, _ = belief.draws(k, np.array([0.0, lo, hi]), rng, 1000)
                    x, sd = x[:, -1], np.sqrt(belief.v[k] / s)
                    z = (r[i, 5] - x) / sd
                    logp = np.log(np.exp(-0.5 * z * z).mean() + 1e-12) - np.log(sd) - 0.5 * np.log(2 * np.pi)
                    u = (x + sd * rng.standard_normal(1000) < r[i, 5]).mean()
                    scores.setdefault(f"{h} | course model", []).append([t, k, r[i, 5], x.mean(), logp, float(u)])

    # The chance of reaching the pay self's level after AHEAD more own steps, taking 50k life steps.
    first = None
    chances = []
    for t in np.arange(40, life.last + 0.1, GRID):
        level = life.level(t)
        row = dict(t=float(t), level=level, own=[], pay=[], change=[])
        X = []
        for k in range(PAY):
            state, y, n = life.state(k, t)
            X.append(base(state, n, AHEAD, t, 50))
            row["own"].append(n)
            row["pay"].append(y)
            row["change"].append(state[1] * 100)
            if first is None:
                s, mean, _ = life.window(k, t - 20, t)
                if s >= 1.0 and mean >= 0.9 * level:
                    first = (float(t), k)
        X, now = np.array(X), np.array(row["pay"])
        for e, p in itertools.product(EVIDENCE, PRIORS):
            mean, sd, df = fit_step([mine], 50, e, start=starts[50, e, p], until=t).predict(expand(X, e), np.full(PAY, 0.67))
            row[f"{e} | {p}"] = student.sf((0.9 * level - now - mean) / sd, df).tolist()
        shared = curves(life, t, True)
        F = np.concatenate([curve_features(row["own"][k] + AHEAD, t + 50, k, True) for k in range(PAY)])
        mean, sd, df = shared.predict(F, np.full(PAY, 0.67))
        row["shared curve"] = student.sf((0.9 * level - mean) / sd, df).tolist()
        chances.append(row)
    return name, dict(scores=scores, chances=chances, first=first)


if __name__ == "__main__":
    out = {}
    with mp.Pool(6) as pool:
        for name, result in pool.imap_unordered(run, LAST):
            out[SHORT[name]] = result
            print(name, "first want that pays:", result["first"], flush=True)
    json.dump(out, open(sys.argv[1], "w"), default=float)
