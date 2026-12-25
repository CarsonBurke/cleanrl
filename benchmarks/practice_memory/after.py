"""Looked at after the first tables: is it the write, the widths, or the linearity? usage (repo root): python benchmarks/practice_memory/after.py OUT.pkl"""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "benchmarks/practice_memory")
from memory import CENTRE, NAMES, PAY, SD, SEPARATE, START, VARIANTS, Course, Memory, carried, clocks, data, features, rest, score  # noqa: E402
from tables import ORDER, first_pay  # noqa: E402

USE, PITCH = VARIANTS["shared"], 1
NAME = {s: n for n, s in data.SHORT.items()}
C = [i for i, n in enumerate(np.array(NAMES)[USE]) if n in ("c", "l*c", "m*c")]


def ends(course):
    """Every to-the-end case: t, want, psi over the stretches left, noise, outcome, value held, steps left."""
    out = []
    for t in np.arange(40, course.last, 10.0):
        for k in range(PAY + 1):
            T, S, P, _ = course.life.runs[k]
            i = np.searchsorted(T, t, side="right") - 1
            state, n = course.state(k, t)
            if n < 0.5 or S[-1] - S[i] < 1:
                continue
            s = np.diff(S[i:])
            w = s / s.sum()
            out.append((t, k, w @ features(state, k, *clocks(n, t, (S[i:-1] + S[i + 1 :]) / 2, T[i + 1 :] - s / 2), carried(course.speed(t), state[0], s)), (w * w * (s + 0.5) / s).sum(), (P[-1] - P[i]) / s.sum(), state[0], s.sum()))
    return out


def main():
    out = pickle.load(open(sys.argv[1], "rb"))
    courses = {n: Course(NAME[n], Path("/var/tmp/practice_critic")) for n in ORDER}
    cases = {n: ends(courses[n]) for n in ORDER}
    first = {n: first_pay(out, n) for n in ORDER}

    print("1. FORGETTING: the prior's spread is given back, `drift` times per doubling of life time, also over the time ahead. To the end, the 34 wants, then forward pitch")
    print("model      drift   nats over held (lives)   1 width  2 widths  abs err   held err | pitch: nats, 1, 2, err | one stretch nats, abs err")
    base = {}
    for model, use in (("shared", USE), ("no change", VARIANTS["no change"]), ("pay alone", VARIANTS["pay alone"]), ("separate", SEPARATE)):
        Q = np.diag(SD[use] ** 2)
        for drift in (0.0, 0.1, 1.0, 3.0):
            res, claims = [], {}
            for name in ORDER:
                last, look, last_t = out[name]["last"], sorted({c[0] for c in cases[name]}), START
                mem = [Memory(use) for _ in range(PAY + 1)] if model == "separate" else [Memory(use)] * (PAY + 1)
                every = list({id(m): m for m in mem}.values())
                held = {(r[0], r[1]): r[5]["held"] for r in out[name]["end"]}
                got, one = [], []
                for r in [*out[name]["rows"], None]:
                    t = r[0] if r else np.inf
                    while look and look[0] <= t:
                        now = look.pop(0)
                        P = [m.P + drift * np.log2(now / last_t) * Q for m in mem]
                        ahead = drift * np.log2((now + last) / 2 / now) * Q
                        for c in (c for c in cases[name] if c[0] == now):
                            x, m = c[2][use], mem[c[1]]
                            sd = np.sqrt(m.b / m.a * (c[3] + x @ (P[c[1]] + ahead) @ x))
                            off = abs(c[4] - x @ m.S)
                            got.append((c[1], score(x @ m.S, sd, 2 * m.a, c[4])[0], score(*held[now, c[1]], c[4])[0], off / sd, off, abs(c[4] - c[5])))
                        psi = np.array([rest(courses[name], k, *courses[name].state(k, now), now, last - now) for k in range(PAY + 1)])[:, use]
                        claims[name, now] = np.array([(x @ m.S, np.sqrt(m.b / m.a * x @ p @ x)) for x, m, p in zip(psi, mem, P)]).T
                    if r is None:
                        break
                    for m in every:
                        m.P += drift * np.log2(t / last_t) * Q
                    last_t = t
                    noise, m = (r[3] + 0.5) / r[3], mem[r[1]]
                    if r[1] < PAY:
                        mean, sd, df = m.predict(r[6], noise)
                        one.append((score(mean, sd, df, r[4])[0], abs(mean - r[4])))
                    m.write(r[5], r[4], noise)
                g = np.array(got)
                w, p = g[g[:, 0] < PAY], g[g[:, 0] == PITCH]
                res.append([(w[:, 1] - w[:, 2]).mean(), (w[:, 3] < 1).mean(), (w[:, 3] < 2).mean(), w[:, 4].mean(), w[:, 5].mean(), (p[:, 1] - p[:, 2]).mean(), (p[:, 3] < 1).mean(), (p[:, 3] < 2).mean(), p[:, 4].mean(), *np.mean(one, 0)])
            a = np.array(res)
            base[model, drift] = a[:, 0]
            print(f"{model:10} {drift:5} {a[:, 0].mean():9.2f} ({(a[:, 0] > 0).sum()}/11) " + " ".join(f"{x:8.2f}" for x in a[:, 1:].mean(0)))
            line = []
            for name in ORDER:
                if first[name]:
                    mean, sd = claims[name, 10 * np.floor((first[name][0] - 50) / 10)][:, :PAY]
                    line.append(name + " " + "/".join(f"{1 + (x > x[PITCH]).sum()}" for x in (mean, mean + sd)))
            print("      rank of forward pitch 50k before it pays, beta 0/1:", ", ".join(line))
    for model in ("no change", "pay alone", "separate"):
        for drift in (1.0, 3.0):
            d = base["shared", drift] - base[model, drift]
            print(f"shared less {model}, both drift {drift}: {d.mean():+.2f} nats, {(d > 0).sum()}/11")

    print("\n2. IS THE PAY TO COME LINEAR AT ALL? psi fitted directly to the pay to the end, by ridge with the prior above. Mean absolute error, the 34 wants / forward pitch")
    print("life".ljust(12), "held".rjust(13), "in sample".rjust(13), "other lives".rjust(13), "same, no pitch".rjust(15))

    def fit(rows):
        X, y = np.array([r[2][USE] for r in rows]), np.array([r[4] for r in rows])
        A = X.T @ X + np.diag(1 / SD[USE] ** 2)
        return CENTRE[USE] + np.linalg.solve(A, X.T @ (y - X @ CENTRE[USE]))

    means = []
    for name in ORDER:
        mine = [r for r in cases[name] if r[1] < PAY]
        near = {"v3", "v3_full", "v3_pitchenc"} if name.startswith("v3") else {name}
        others = [r for n in ORDER if n not in near for r in cases[n] if r[1] < PAY]
        err = lambda S, keep: np.mean([abs(r[4] - (r[5] if S is None else r[2][USE] @ S)) for r in mine if keep(r)] or [np.nan])  # noqa: E731
        row = [[err(S, lambda r: True), err(S, lambda r: r[1] == PITCH)] for S in (None, fit(mine), fit(others), fit([r for r in others if r[1] != PITCH]))]
        means.append(row)
        print(name.ljust(12), " ".join(f"{a:.2f}/{b:.2f}".rjust(13) for a, b in row))
    print("mean".ljust(12), " ".join(f"{a:.2f}/{b:.2f}".rjust(13) for a, b in np.nanmean(means, 0)))

    print("\n3. THE WALL. Forward pitch in blocks of 1k own steps: slope of pay on change (pay per step for 100 ranges per 1k steps) where change is under / over 20 ranges per 1k steps; correlation; pay at change 0-10, 10-20, 20-40, 40-80, 80+")
    for name in ORDER:
        T, S, P, G = courses[name].life.runs[PITCH]
        blocks, i = [], 0
        for e in range(1, len(S)):
            if S[e] - S[i] >= 1:
                blocks.append(((G[e] - G[i]) / (S[e] - S[i]), (P[e] - P[i]) / (S[e] - S[i]), S[e], T[e]))
                i = e
        b = np.array(blocks)
        low, high = b[:, 0] < 20, b[:, 0] >= 20
        slope = lambda m: np.polyfit(b[m, 0] / 100, b[m, 1], 1)[0] if m.sum() > 4 else np.nan  # noqa: E731
        bins = [b[(b[:, 0] >= lo) & (b[:, 0] < hi), 1] for lo, hi in ((-99, 10), (10, 20), (20, 40), (40, 80), (80, 999))]
        over = np.flatnonzero(high)
        print(name.ljust(12), f"{slope(low):7.1f} ({low.sum()}) {slope(high):7.1f} ({high.sum()})  r {np.corrcoef(b[:, 0], b[:, 1])[0, 1]:.2f}  ", " ".join(f"{x.mean():.1f}({len(x)})" if len(x) else "-" for x in bins),
              f"  change over 20 first at {b[over[0], 2]:.1f}k own, {b[over[0], 3]:.0f}k life" if len(over) else "  never over 20", f"; pays at {first[name]}")

    print("\n4. WHO TEACHES THE COEFFICIENTS OF CHANGE? c, l*c, m*c at the end of the life: all rows / without forward pitch; and width left at 50k before it pays, of a prior of 1")
    for name in ORDER:
        full, less, early = Memory(USE), Memory(USE), None
        for r in out[name]["rows"]:
            if first[name] and early is None and r[0] >= first[name][0] - 50:
                early = np.sqrt(np.diag(full.P)[C])
            noise = (r[3] + 0.5) / r[3]
            full.write(r[5], r[4], noise)
            if r[1] != PITCH:
                less.write(r[5], r[4], noise)
        show = lambda m: " ".join(f"{m.S[i]:+.1f}({np.sqrt(m.b / m.a * m.P[i, i]):.1f})" for i in C)  # noqa: E731
        print(name.ljust(12), show(full), " | ", show(less), " | ", "" if early is None else np.round(early, 2))

    print("\n5. THE OWN-PATH TERM WITH THE WIDTHS THAT CAME, 2 beta sum of widths, pay per step; and claims at the theorem's beta: how many of 34 wants stay above the pay self, mean over looks, and at the last look")
    for name in ORDER:
        S, P, a, b = out[name]["final"]["shared"]
        v, m, total, steps = b / a, Memory(USE), 0.0, 0.0
        for r in out[name]["rows"]:
            x = r[5][USE]
            total += np.sqrt(v * x @ m.P @ x) * r[3]
            steps += r[3]
            m.write(r[5], r[4], (r[3] + 0.5) / r[3])
        J = 2 * (np.log(SD[USE]).sum()) - np.linalg.slogdet(P)[1]
        beta = np.sqrt((((S - CENTRE[USE]) ** 2) / (SD[USE] ** 2 * v)).sum() + J + 2 * np.log(20))
        above = [(r[2]["shared"][0] + beta * r[2]["shared"][1])[:PAY] > (r[2]["shared"][0] + beta * r[2]["shared"][1])[PAY] for r in out[name]["replay"]]
        print(name.ljust(12), f"beta {beta:5.1f}  own path {2 * beta * total / steps:6.1f}  above {np.sum(above, 1).mean():5.1f} {np.sum(above[-1]):3}   mean width of an episode {total / steps:.2f}")


if __name__ == "__main__":
    main()
