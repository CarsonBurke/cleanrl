"""Does what paid at one length still pay at twice the length? See the second part of SCALES.md, written before this ran. usage (repo root): python benchmarks/whole_life_v1/ladder.py doing|practising"""

import pickle
import sys

import numpy as np
import torch

sys.path[:0] = ["benchmarks/whole_life_v1", "benchmarks/practice_memory", "benchmarks/practice_course", "."]
import scales as S  # noqa: E402
import data  # noqa: E402

from forecast import Life  # noqa: E402

PITCH, BACK, BLOCK = 1, 5, 10


# -- doing it for longer
def sources():
    streams = pickle.load(open("/var/tmp/practice_memory/streams.pkl", "rb"))
    reach = streams["random 1"]["reach"]
    rand = [streams[f"random {i}"] for i in range(1, 18)]
    out = {"random, 17 phases": [tuple(np.asarray(v[:26000], float) for v in (r["state"], r["change"] / reach, r["pay"])) for r in rand]}
    x = np.fromfile(S.TAPE, np.float32).reshape(-1, 44).astype(float)
    turn = np.arctan2(x[:, 40], x[:, 41]) - np.arctan2(x[:, 16], x[:, 17])
    other = x[:, 24:40] - x[:, :16]
    tape = x[:, :18], np.c_[other[:, :1], (turn + np.pi) % (2 * np.pi) - np.pi, other[:, 1:]] / reach, x[:, 42]
    y = torch.load(S.REBUILT, map_location="cpu", weights_only=False, mmap=True)["storage"].numpy().astype(float)
    built = y[:, :25], y[:, 56:73] / reach, y[:, 73]
    for name, d in (("plain life", tape), ("practising life", built)):
        for lo, hi in ((26, 100), (100, 300), (300, len(d[2]) // 1000)):
            out[f"{name}, {lo}k to {hi}k"] = [tuple(v[lo * 1000 : hi * 1000] for v in d)]
    return out


def past(v):
    """Mean of the last BACK episodes, same place in the episode."""
    c = np.cumsum(np.concatenate([np.zeros_like(v[:1]), v]), 0)
    return (c[BACK:-1] - c[: -BACK - 1]) / BACK


def doing(parts, tau):
    """One row per pair of windows: block, e_A, e_B, how far B goes on along A's change (1: as far as A)."""
    rows, sd = [], None
    got = []
    for _, change, pay in parts:
        E = len(pay) // 1000
        n = 1000 // tau
        P = pay[: E * 1000].reshape(E, 1000)[:, : n * tau].reshape(E, n, tau).mean(2)
        Z = change[: E * 1000].reshape(E, 1000, 17)[:, : n * tau].reshape(E, n, tau, 17).sum(2)
        got.append((P[BACK:] - past(P), Z[BACK:] - past(Z)))
    sd = np.concatenate([z.reshape(-1, 17) for _, z in got]).std(0)
    for i, (e, z) in enumerate(got):
        z = z / sd
        a, b = z[:, :-1], z[:, 1:]
        on = (a * b).sum(2) / (a * a).sum(2)
        block = np.broadcast_to((np.arange(len(e)) // BLOCK + 1000 * i)[:, None], on.shape)
        rows.append(np.stack([block, e[:, :-1], e[:, 1:], on], -1).reshape(-1, 4))
    return np.concatenate(rows), np.concatenate([e.ravel() for e, _ in got]).std()


def resample(stat, rows, rng, times=400):
    """Statistic, and its draws under resampling of blocks."""
    _, g = np.unique(rows[:, 0], return_inverse=True)
    at = [np.flatnonzero(g == i) for i in range(g.max() + 1)]
    return stat(rows), np.array([stat(rows[np.concatenate([at[i] for i in rng.integers(len(at), size=len(at))])]) for _ in range(times)])


def ends(draws):
    d = draws[np.isfinite(draws)]
    return f"[{np.percentile(d, 5):.2f}, {np.percentile(d, 95):.2f}]" if len(d) > 20 else "[-]"


def slopes(parts, L):
    """Pay per step over L steps on the 17 net changes in random units, start state held; coefficient and standard error over episodes."""
    X, y, g = [], [], []
    for i, (state, change, pay) in enumerate(parts):
        E, n = len(pay) // 1000, 1000 // L
        X.append(np.c_[change[: E * 1000].reshape(E, 1000, 17)[:, : n * L].reshape(E * n, L, 17).sum(1), state[: E * 1000].reshape(E, 1000, -1)[:, : n * L : L].reshape(E * n, -1)])
        y.append(pay[: E * 1000].reshape(E, 1000)[:, : n * L].reshape(E * n, L).mean(1))
        g.append(np.repeat(np.arange(E) + 1000 * i, n))
    X, y, g = np.concatenate(X), np.concatenate(y), np.unique(np.concatenate(g), return_inverse=True)[1]
    unit = X[:, :17].std(0)
    X = np.c_[(X - X.mean(0)) / (X.std(0) + 1e-9), np.ones(len(X))]
    G = np.linalg.inv(X.T @ X + 1e-6 * np.eye(X.shape[1]))
    b = G @ X.T @ y
    u = np.stack([np.bincount(g, c) for c in (X * (y - X @ b)[:, None]).T], 1)
    return b[:17], np.sqrt(np.diag(G @ (u.T @ u) @ G))[:17], unit


def main_doing():
    rng = np.random.default_rng(1)
    for name, parts in sources().items():
        print(f"\n{name}\n   tau   windows   paid  kept up | still pays [90%], pays more: kept up; not kept up; any window | p at least | filled both ways, share still paying | w = e_B/s (se), step to the next length (se)")
        last = None
        for tau in (30, 60, 125, 250, 500):
            rows, s = doing(parts, tau)
            paid = lambda r: r[:, 1] > s  # noqa: E731,B023
            kept = lambda r: paid(r) & (r[:, 3] >= 0.5)  # noqa: E731,B023
            share = lambda r: (r[kept(r), 2] > 0).mean() if kept(r).any() else np.nan  # noqa: E731,B023
            v, d = resample(share, rows, rng)
            w, dw = resample(lambda r: r[kept(r), 2].mean() / s if kept(r).any() else np.nan, rows, rng)  # noqa: B023
            k, a = kept(rows), paid(rows)
            good = (rows[k, 2] > 0).sum()
            step = "" if last is None else f"{w - last[0]:+.2f} ({np.hypot(np.nanstd(dw), last[1]):.2f})"
            last = w, np.nanstd(dw)
            rest = rows[a & ~k, 2]
            print(f"   {tau:4} {len(rows):8} {a.sum():6} {k.sum():6}   | {v:.2f} {ends(d)}, {(rows[k, 2] > rows[k, 1]).mean() if k.any() else np.nan:.2f}; {(rest > 0).mean():.2f}, {(rest > rows[a & ~k, 1]).mean():.2f}; {(rows[:, 2] > 0).mean():.2f} | {max(2 * v - 1, 0):.2f} {ends(np.maximum(2 * d - 1, 0))} | {good / a.sum():.2f} to {(good + (a & ~k).sum()) / a.sum():.2f} | {w:+.2f} ({last[1]:.2f}) {step}")
        print("   forward pitch, pay per step for one spread of its net change over L steps, the rest held (se); rank among the 34 signed changes; and all 17:")
        for L in (10, 20, 30, 60, 125, 250, 500):
            b, se, unit = slopes(parts, L)
            print(f"   L {L:4}  {b[PITCH]:+.3f} ({se[PITCH]:.3f})  rank {1 + (np.r_[b, -b] > b[PITCH]).sum():2}  spread {unit[PITCH]:.2f} ranges  | t: {np.round(b / se, 1).tolist()}")


# -- practising it for longer
def wilson(k, n, z=1.645):
    if n == 0:
        return "-"
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{p:.2f} [{max(m - h, 0):.2f}, {min(m + h, 1):.2f}]"


def average(steps, rate):
    """Mean pay per step and its standard error over stretches."""
    m = np.average(rate, weights=steps)
    if len(steps) < 3:
        return m, np.inf
    return m, np.sqrt((steps**2 * (rate - m) ** 2).sum() * len(steps) / (len(steps) - 1)) / steps.sum()


class Practice:
    def __init__(self, name):
        self.d = d = data.load(S.NAMES[name])
        self.own = {k: np.flatnonzero(d["want"] == k) for k in range(34)}
        self.done = {k: np.cumsum(d["steps"][i]) for k, i in self.own.items()}

    def e(self, k, lo, hi):
        """Pay less level (a) and (b), with standard errors, over own practice lo to hi; None if it didn't get there. Then the life time at its end and the pay itself."""
        d, done = self.d, self.done[k]
        if not len(done) or done[-1] < hi - 0.02:
            return None
        i = self.own[k][(done > lo) & (done <= hi + 0.02)]
        if len(i) < 3:
            return None
        m, se = average(d["steps"][i], d["rate"][i])
        t = d["t"][i[-1]]
        a = (d["t"] <= t) & (d["t"] > t - 20)
        b = (d["t"] <= t) & (d["t"] > min(d["t"][i[0]], t - 20)) & (d["want"] >= 0) & (d["want"] < 34) & (d["want"] != k)
        la, sa = average(d["steps"][a], d["rate"][a])
        lb, sb = average(d["steps"][b], d["rate"][b]) if b.sum() > 2 else (np.nan, np.nan)
        return ((m - la, np.hypot(se, sa)), (m - lb, np.hypot(se, sb))), t, m


def sign(e):
    return 0 if not np.isfinite(e[0]) or abs(e[0]) <= 2 * e[1] else int(np.sign(e[0]))


def main_practising():
    lives = {n: Practice(n) for n in S.NAMES}
    TAU = (0.25, 0.5, 1, 2, 4, 8, 16)
    for which, level in enumerate(("(a) everything lived lately", "(b) the other bare wants")):
        print(f"\nlevel {level}\n  tau (k)  got there  paid | known at 2 tau: still pays, unclear, turned | p, unclear as no; as yes | over all that paid, unknown as no; as yes | which still paid | after not paying: share that pays at 2 tau")
        for tau in TAU:
            got, paid, known, late = 0, 0, [], [0, 0]
            names = []
            for n, L in lives.items():
                for k in range(34):
                    x = L.e(k, tau / 2, tau)
                    if x is None:
                        continue
                    got += 1
                    y = L.e(k, tau, 2 * tau)
                    if sign(x[0][which]) > 0:
                        paid += 1
                        if y is not None:
                            known.append(sign(y[0][which]))
                            if known[-1] > 0:
                                names.append(f"{n}:{data.WANTS[k]}")
                    elif y is not None:
                        late[0] += 1
                        late[1] += sign(y[0][which]) > 0
            c = [known.count(v) for v in (1, 0, -1)]
            m, u = len(known), paid - len(known)
            print(f"  {tau:6}  {got:8} {paid:6} | {m:3}: {c[0]:3} {c[1]:3} {c[2]:3} | {wilson(c[0], m)}; {wilson(c[0] + c[1], m)} | {wilson(c[0], paid)}; {wilson(c[0] + c[1] + u, paid)} | {names[:14]} | {late[1]} of {late[0]}")
    print("\nWANTS THAT CAME TO PAY: e per step (se) against (a); against (b), over the half before each mark of own practice")
    tally = {}
    for n, L in lives.items():
        life = Life(S.NAMES[n])
        for k in range(34):
            t = next((t for t in np.arange(40, life.last + 0.1, 5) if (q := life.window(k, t - 20, t))[0] >= 1 and q[1] >= 0.9 * life.level(t)), None)
            if t is None:
                continue
            own = life.own(k, t)
            line = f"  {n:12} {data.WANTS[k]:4} paid at {t:.0f}k with {own:.1f}k own:"
            for part in (1, 2, 4, 8, 16):
                x = L.e(k, own / part / 2, own / part)
                if x is None:
                    line += f"  1/{part} -"
                    continue
                a, b = x[0]
                line += f"  1/{part} ({x[1]:.0f}k) {a[0]:+.1f} ({a[1]:.1f}); {b[0]:+.1f} ({b[1]:.1f})"
                if k == PITCH:
                    for q, v in (("a", a), ("b", b)):
                        tally.setdefault((q, part), []).append(sign(v))
            print(line)
    print("  +pitch: lives where it paid, had shown nothing, or less than the level:", {f"({q}) 1/{p}": tuple(v.count(s) for s in (1, 0, -1)) for (q, p), v in sorted(tally.items())})
    print("\n+PITCH BY OWN PRACTICE, all lives: e against (a); (b); pay per step")
    for tau in (0.125, *TAU, 32):
        x = {n: L.e(PITCH, tau / 2, tau) for n, L in lives.items()}
        x = {n: v for n, v in x.items() if v is not None}
        if x:
            a, b, m = (np.array([f(v) for v in x.values()]) for f in (lambda v: v[0][0][0], lambda v: v[0][1][0], lambda v: v[2]))
            print(f"  {tau:6}k  lives {len(x):2}  (a) {S.show(a)} over 0 in {(a > 0).sum()}   (b) {S.show(b)} over 0 in {(b > 0).sum()}   pay {m.mean():.1f}   {dict(zip(x, a.round(1).tolist()))}")


if __name__ == "__main__":
    {"doing": main_doing, "practising": main_practising}[sys.argv[1]]()
