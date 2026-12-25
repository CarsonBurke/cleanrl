"""One linear memory over all wants, run through recorded practice lives in order. See RESULTS.md for the question.

usage (repo root): python benchmarks/practice_memory/memory.py OUT.pkl [DIR_WITH_CLAIMS]
"""

import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "benchmarks/practice_course")
import data  # noqa: E402
from forecast import Life, score  # noqa: E402

data.LAST["practice_value_v11"], data.SHORT["practice_value_v11"] = 325, "v11"
PAY, START = data.PAY, 26.0
ANCHORS = np.r_[0, 0.25 * 2.0 ** np.arange(14)]
OFFSET = 0.25  # own steps (k) added before counting doublings
LEVEL, DRIVE = ["1", "f", "c", "L", "q"], ["1", "f", "c", "y", "L", "q"]
NAMES = ["y", "entry"] + LEVEL + ["l*" + x for x in DRIVE] + ["m*" + x for x in DRIVE] + ["paid", "l*paid"]
D0 = len(NAMES)
NAMES += [f"{a}{b}{i}" for a in ("", "l*") for b in ("w", "ww") for i in range(17)]
CENTRE = np.zeros(len(NAMES))
CENTRE[:2] = 1
SD = np.r_[0.3, 0.5, np.ones(D0 - 2), np.full(68, 0.5)]
HAS = {x: np.array([x in n.replace("l*", "").replace("m*", "").split() for n in NAMES]) for x in "fcq"}
DIRECTION = np.arange(len(NAMES)) >= D0
VARIANTS = {"shared": ~HAS["q"], "no change": ~HAS["q"] & ~HAS["c"], "no freedom": ~HAS["q"] & ~HAS["f"], "pay alone": ~HAS["q"] & ~HAS["c"] & ~HAS["f"], "with claim": np.ones(len(NAMES), bool)}
SEPARATE = ~HAS["q"] & ~HAS["f"] & ~DIRECTION & ~np.array(["paid" in n for n in NAMES])


class Memory:
    """y = theta x + noise / sqrt(weight): Gaussian theta, one unknown noise level (inverse gamma)."""

    def __init__(self, use, a=2.0, b=2.0):
        self.use, self.P, self.S, self.a, self.b = use, np.diag(SD[use] ** 2), CENTRE[use].copy(), a, b

    def predict(self, x, noise):
        """mean, sd, degrees of freedom of a mean of pay whose own noise has variance ``noise`` in units of the noise level."""
        x = x[..., self.use]
        spread = np.einsum("...i,ij,...j->...", x, self.P, x)
        return x @ self.S, np.sqrt(self.b / self.a * (noise + spread)), 2 * self.a

    def width(self, x):
        x = x[..., self.use]
        return np.sqrt(self.b / self.a * np.einsum("...i,ij,...j->...", x, self.P, x))

    def write(self, x, y, noise):
        x = x[self.use]
        Px = self.P @ x
        s, e = noise + x @ Px, y - x @ self.S
        self.S += Px * e / s
        self.P -= np.outer(Px, Px) / s
        self.a, self.b = self.a + 0.5, self.b + 0.5 * e * e / s


def features(state, k, l, m, entry=0.0):
    """``state`` = (y, c, L, f, q); l and m may be arrays."""
    y, c, L, f, q = state
    l, m = np.broadcast_arrays(np.asarray(l, float), np.asarray(m, float))
    x = np.zeros((*l.shape, len(NAMES)))
    drive = np.array([1, f, c / 100, y / 10, L / 10, q])
    x[..., 0], x[..., 1], x[..., 2:7] = y, entry, drive[[0, 1, 2, 4, 5]]
    x[..., 7:13], x[..., 13:19] = l[..., None] * drive, m[..., None] * drive
    if k == PAY:
        x[..., 19], x[..., 20] = 1, l
    else:
        i, sign = k % 17, 1 if k < 17 else -1
        x[..., D0 + i], x[..., D0 + 17 + i], x[..., D0 + 34 + i], x[..., D0 + 51 + i] = sign, 1, l * sign, l
    return x


def carried(speed, y, s):
    """Pay per step that a stretch of ``s`` steps (k) begun at ``speed`` pay per step owes to it: it fades over 50 steps."""
    return (speed - y) * 0.05 * (1 - np.exp(-s / 0.05)) / s


def clocks(n, t, n1, t1):
    return np.log2((n1 + OFFSET) / (n + OFFSET)), np.log2(t1 / t)


class Course:
    def __init__(self, name, claims):
        self.life = Life(name)
        self.last = data.LAST[name]
        d = self.life.raw
        self.d = d
        bare = (d["want"] >= 0) & (d["want"] < PAY)
        self.T, self.S, self.R = np.r_[0, d["t"][bare]], np.r_[0, d["steps"][bare].cumsum()], np.r_[0, (d["steps"] * d["rate"])[bare].cumsum()]
        self.free = np.r_[np.load(next(claims.glob("*_100000.npz")))["free"], 0.0]
        self.q = {}
        for step in (100, 200, 300):
            path = claims / f"{name}_{step}000.npz"
            if path.exists() and step <= self.last:
                z = np.load(path)
                self.q[step] = np.r_[np.clip(z["pool_claim"].mean(1) / z["pool_twin"], -10, 10) / 5, 0.0]

    def speed(self, t):
        """Pay per step at which stretches began over the last 10k steps: what a want can expect to be handed."""
        d = self.d
        return d["before"][(d["t"] > t - 10) & (d["t"] <= t)].mean()

    def state(self, k, t):
        life = self.life
        n = life.own(k, t)
        y, c = life.recent(k, t)
        if n == 0:
            i, j = np.searchsorted(self.T, [t - 10, t], side="right") - 1
            y, c = (self.R[j] - self.R[i]) / max(self.S[j] - self.S[i], 1e-9) if j > i else 0.0, 0.0
        L = life.window(PAY, max(t - 20, START - 1), t)[1]
        steps = [s for s in self.q if s <= t]
        return (y, 0.0 if k == PAY else c, L, self.free[k], self.q[max(steps)][k] if steps else 0.0), n


def rest(course, k, state, n, t, H):
    """psi: mean features over the ``H`` steps (k) to come if want k is followed without a break."""
    j = (np.arange(200) + 0.5) / 200 * H
    return features(state, k, *clocks(n, t, n + j, t + j)).mean(0)


def run(args):
    name, claims = args
    course = Course(name, Path(claims))
    d, life, last = course.d, course.life, course.last
    shared = {v: Memory(use) for v, use in VARIANTS.items()}
    fresh = Memory(VARIANTS["shared"])  # written on the state just before the stretch
    apart = [Memory(SEPARATE) for _ in range(PAY + 1)]
    held, held_entry = Memory(np.zeros(len(NAMES), bool)), Memory(np.zeros(len(NAMES), bool))
    anchor, one, end, replay, rows = {}, [], [], [], []
    grid = list(np.arange(40, last, 5.0))

    def look(t):
        out = {}
        if t % 10 == 0:
            for k in range(PAY + 1):
                T, S, P, _ = life.runs[k]
                i = np.searchsorted(T, t, side="right") - 1
                state, n = course.state(k, t)
                if n < 0.5 or S[-1] - S[i] < 1:
                    continue
                s, mid, tm = np.diff(S[i:]), (S[i:-1] + S[i + 1 :]) / 2, T[i + 1 :] - np.diff(S[i:]) / 2
                w = s / s.sum()
                psi, noise, y = w @ features(state, k, *clocks(n, t, mid, tm), carried(course.speed(t), state[0], s)), (w * w * (s + 0.5) / s).sum(), (P[-1] - P[i]) / s.sum()
                f = {v: m.predict(psi, noise) for v, m in shared.items()} | {"fresh write": fresh.predict(psi, noise), "separate": apart[k].predict(psi, noise)}
                half, errors = START + (t - START) / 2, []
                for j in range(PAY + 1):
                    got, mean, _ = life.window(j, half, t)
                    if life.own(j, half) >= 0.5 and got >= 0.3:
                        errors.append(mean - life.recent(j, half)[0])
                a = 2 + 0.5 * len(errors)
                f["held"] = state[0], np.sqrt((2 + 0.5 * np.square(errors).sum()) / a), 2 * a
                end.append((t, k, n, s.sum(), y, {v: (float(m), float(sd), float(df)) for v, (m, sd, df) in f.items()}))
        psi, now = [], []
        for k in range(PAY + 1):
            state, n = course.state(k, t)
            psi.append(rest(course, k, state, n, t, last - t))
            now.append((n, state[0], state[1], state[2]))
        psi = np.array(psi)
        for v, m in (*shared.items(), ("fresh write", fresh)):
            out[v] = (psi[:, m.use] @ m.S, m.width(psi))
        out["separate"] = tuple(np.array(x) for x in zip(*[(psi[k, SEPARATE] @ apart[k].S, apart[k].width(psi[k])) for k in range(PAY + 1)]))
        replay.append((t, np.array(now), out, shared["shared"].S[4], np.sqrt(shared["shared"].b / shared["shared"].a * shared["shared"].P[4, 4])))

    for t1, k, s, rate, before in zip(d["t"], d["want"], d["steps"], d["rate"], d["before"]):
        t = t1 - s
        while grid and grid[0] <= t:
            look(grid.pop(0))
        if k < 0:
            continue
        state, n = course.state(k, t + 1e-6)
        noise = (s + 0.5) / s
        x = features(state, k, *clocks(n, t, n + s / 2, t + s / 2), carried(before, state[0], s))
        f = {v: m.predict(x, noise) for v, m in shared.items()} | {"fresh write": fresh.predict(x, noise), "separate": apart[k].predict(x, noise)}
        for label, m, e in (("held", held, 0.0), ("held and entry", held_entry, carried(before, state[0], s))):
            _, sd, df = m.predict(x, noise)
            f[label] = state[0] + e, sd, df
            m.write(x, rate - state[0] - e, noise)
        one.append((t, k, n, s, rate, {v: (float(m), float(sd), float(df)) for v, (m, sd, df) in f.items()}))
        level = np.searchsorted(ANCHORS, n + 1e-9, side="right")
        if k not in anchor or anchor[k][0] < level:
            anchor[k] = level, state, n, t
        _, was, n0, t0 = anchor[k]
        old = features(was, k, *clocks(n0, t0, n + s / 2, t + s / 2), carried(before, was[0], s))
        for m in shared.values():
            m.write(old, rate, noise)
        apart[k].write(old, rate, noise)
        fresh.write(x, rate, noise)
        rows.append((t, k, n, s, rate, old, x, anchor[k]))
    while grid:
        look(grid.pop(0))
    final = {v: (m.S, m.P, m.a, m.b) for v, m in shared.items()}
    print(name, len(one), len(end), flush=True)
    return data.SHORT[name], dict(one=one, end=end, replay=replay, final=final, rows=rows, last=last)


if __name__ == "__main__":
    where = sys.argv[2] if len(sys.argv) > 2 else "/var/tmp/practice_critic"
    with mp.get_context("spawn").Pool(4) as pool:
        out = dict(pool.imap_unordered(run, [(n, where) for n in data.LAST], chunksize=1))
    pickle.dump(out, open(sys.argv[1], "wb"))
