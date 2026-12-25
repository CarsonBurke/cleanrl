"""Drag: speed lost per range of the wanted change, over the lives. See DRAG.md. usage (repo root): python benchmarks/td7_selves/drag.py STREAMS.pkl"""

import pickle
import sys
from math import comb

import numpy as np
import torch

sys.path[:0] = ["benchmarks/practice_memory", "."]
from memory import data  # noqa: E402  (adds v11)

data.LAST["practice_value_v11_fine"], data.SHORT["practice_value_v11_fine"] = 500, "v11_fine"
from forecast import Life  # noqa: E402
from steps import MAIN, NAME, PITCH, SPEED, Fit, held, life_rows, main_fit, show, signed, windows  # noqa: E402

NAME["v11_fine"] = "practice_value_v11_fine"
TAKERS = ("v3", "v3_full", "v5", "v7", "v8", "v11", "fixedshare")
OTHERS = ("v1", "v1_pitchenc", "v3_pitchenc", "v4", "v11_fine")
PAY, REST = 34, [i for i in range(17) if i != SPEED]
B, PER, FULL = 3.7, 8.0, 2.46


def slope(d, m, k):
    """Drag over the stretches m: coordinate k with its sign."""
    s = d["steps"][m]
    if m.sum() < 10:
        return np.nan, np.nan
    fade = 0.05 * (1 - np.exp(-s / 0.05)) / s
    x = d["change"][m] / s[:, None] / 100
    f = Fit(x[:, [k % 17]] * (1 if k < 17 else -1), np.c_[d["before"][m], d["before"][m] * fade, fade], x[:, SPEED], d["t"][m].astype(int), s)
    return f.b[0], f.width[0]


class Course:
    def __init__(self, n):
        self.d, self.life, self.last = life_rows(NAME[n]), Life(NAME[n]), data.LAST[NAME[n]]

    def looks(self, k, step=1.0, span=3.0, rays=True):
        """(life time, own steps, D, width) at every ``step`` own steps."""
        d = self.d
        mine = (d["want"] == k) | (rays & (d["want"] == -1) & (d["ray"] == k))
        own = np.where(mine, d["steps"], 0).cumsum()
        out = []
        for n in np.arange(span, own[-1], step):
            i = np.searchsorted(own, n)
            out.append((d["t"][i], n, *slope(d, mine & (own > n - span) & (own <= own[i]), k)))
        return np.array(out).reshape(-1, 4)

    def at(self, k, t, span=3.0):
        d = self.d
        mine = ((d["want"] == k) | ((d["want"] == -1) & (d["ray"] == k))) & (d["t"] <= t)
        own = np.where(mine, d["steps"], 0).cumsum()
        return slope(d, mine & (own > own[-1] - span), k)

    def moves(self, k, upto=np.inf, level=20):
        T, S, _, C = self.life.runs[k]
        run = 0
        for n in np.arange(1, S[-1], 1.0):
            i, j = np.searchsorted(S, [n - 1, n])
            if T[j] > min(upto, self.last):
                return None
            run = run + 1 if (C[j] - C[i]) / max(S[j] - S[i], 1e-9) >= level else 0
            if run == 2:
                return T[j], n
        return None

    def pays(self, k):
        for t in np.arange(40, self.last + 0.1, 5):
            s, mean, _ = self.life.window(k, t - 20, t)
            if s >= 1 and mean >= 0.9 * self.life.level(t):
                return t
        return None


def gone(L):
    there = run = 0
    for t, n, D, w in L:
        if np.isnan(D):
            continue
        there = there or D < -0.5
        run = run + 1 if D > -0.5 else 0
        if there and run == 2:
            return t, n
    return None


def rows_of(path):
    r = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["storage"].numpy().astype(float)
    return np.c_[np.arctan2(r[:, :8], r[:, 8:16]), r[:, 16:25]], r[:, 56:73], r[:, 73], r[:, 74] == 0


def blocks(s, lo, hi, drop=()):
    d = windows(s, MAIN, hi, lo)
    k = ~np.isin(d["episode"], drop)
    f = Fit(d["X"][k][:, REST], held(d["state"][k]), d["X"][k, SPEED], d["episode"][k])
    p = d["X"][k, PITCH]
    return f"{show(f.b[1], f.width[1])} fwd {(p > .2).mean():.2f}"


def main():
    S = pickle.load(open(sys.argv[1], "rb"))
    C = {n: Course(n) for n in TAKERS + OTHERS}

    print("1. DRAG of the +pitch self (bare and rays, last 3k own steps) and of the pay self (last 3k steps) at the same life time")
    lead = {}
    for n, c in C.items():
        L, bare = c.looks(1), c.looks(1, rays=False)
        g, g2, m, p = gone(L), gone(bare), c.moves(1), c.pays(1)
        lead[n] = g, m, p
        d = c.d
        own = np.where((d["want"] == 1) | ((d["want"] == -1) & (d["ray"] == 1)), d["steps"], 0).cumsum()
        at = lambda t: own[np.searchsorted(d["t"], t, side="right") - 1]  # noqa: E731
        print(f"   {n:12} {'taker' if n in TAKERS else 'other'}: gone {g and (round(g[0]), round(g[1], 1))}, by bare stretches alone {g2 and (round(g2[0]), round(g2[1], 1))}; moves {m and (round(m[0]), round(at(m[0]), 1))}; pays {p and (p, round(at(p), 1))}   (life k, own k)")
        few = L[:: max(len(L) // 12, 1)]
        pay = [slope(d, (d["want"] == PAY) & (d["t"] > t - 5) & (d["t"] <= t), 1) for t in few[:, 0]]
        print("      life k ", " ".join(f"{t:11.0f}" for t in few[:, 0]), "\n      +pitch ", " ".join(show(a, b) for a, b in few[:, 2:]), "\n      pay    ", " ".join(show(a, b) for a, b in pay))
    q = [(g, m) for n, (g, m, p) in lead.items() if n in TAKERS]
    print("   takers: gone before moves", sum(bool(g and m and g[0] < m[0]) for g, m in q), "of", len(q), "  others gone:", [n for n in OTHERS if lead[n][0]], "  coin, 6 or more of 7:", sum(comb(7, i) for i in (6, 7)) / 128)

    print("\n   other wants with 6k own steps or more: ever below -.5, then gone; and did they move?")
    tally = np.zeros((2, 2), int)
    seen = []
    for n, c in C.items():
        for k in range(PAY):
            if k in (1, SPEED, SPEED + 17):
                continue
            L = c.looks(k)
            if len(L) < 4:
                continue
            g, m = gone(L), c.moves(k)
            tally[int(bool(g)), int(bool(m))] += 1
            if m:
                seen.append((n, data.WANTS[k], round(m[0]), g and round(g[0])))
    print("      not gone: still", tally[0, 0], "moved", tally[0, 1], "  gone: still", tally[1, 0], "moved", tally[1, 1], "  movers:", seen)

    print("\n   STEPS: D in blocks of 5k life steps (share of windows that pitch forward over 20 ranges per 1k steps)")
    full = {}
    for name, path in (("b1", "/var/tmp/infogain/pay/start_b1.full"), ("e", "/var/tmp/infogain/pay/start_e.full"), ("past 2", None)):
        if path:
            state, change, pay, bad = rows_of(path)
            s = dict(state=state, change=change, pay=pay, bad=bad, reach=S["past 1"]["reach"])
        else:
            s = S[name]
        full[name] = s
        for lo in range(30 if name != "e" else 100, len(s["pay"]) // 1000, 5):
            print(f"      {name:7}{lo:4}-{lo + 5:3}k {blocks(s, lo * 1000, lo * 1000 + 5000)}")
    print("4. EVENT, relived v8: 50-75k", blocks(full["b1"], 50000, 75000), " 75-95k", blocks(full["b1"], 75000, 95000), " 95-100k", blocks(full["b1"], 95000, 100000), " the same without episodes 95 and 99", blocks(full["b1"], 95000, 100000, (95, 99)))

    print("\n2. FORECASTS of the +pitch self's pay per step, looking every 10k from 50k; root mean square error by life")
    for h in (25, 50):
        E, table = {}, []
        for n, c in C.items():
            for t in range(50, int(c.last) - h + 1, 10):
                s, came, _ = c.life.window(1, t + h - 10, t + h)
                if s < 0.3 or c.life.own(1, t) < 1:
                    continue
                y, ch = c.life.recent(1, t)
                D, w = c.at(1, t)
                if np.isnan(D):
                    continue
                table.append((n, came, y, ch / 100, D, B * FULL + PER * D * FULL, B * FULL, t / 100))
        names = np.array([r[0] for r in table])
        T = np.array([r[1:] for r in table], float)
        came = T[:, 0]
        ways = {"last value": T[:, 1], "claim with drag": T[:, 4], "claim without": T[:, 5]}
        for label, cols in (("fitted: last, change", (1, 2)), ("fitted: last, change, drag", (1, 2, 3)), ("fitted: last", (1,)), ("fitted: last, drag", (1, 3))):
            f = np.zeros(len(T))
            X = np.c_[np.ones(len(T)), T[:, cols]]
            for n in set(names):
                o = names != n
                w = 1 / np.array([(names == q).sum() for q in names[o]])
                f[~o] = X[~o] @ np.linalg.solve((X[o] * w[:, None]).T @ X[o] + 1e-6 * np.eye(X.shape[1]), (X[o] * w[:, None]).T @ came[o])
            ways[label] = f
        lives = [n for n in C if n in names]
        for label, f in ways.items():
            E[label] = np.array([np.sqrt(((f - came)[names == n] ** 2).mean()) for n in lives])
            print(f"   {h}k later  {label:28} mean {E[label].mean():6.2f}  ", " ".join(f"{e:6.2f}" for e in E[label]))
        a = E["claim with drag"]
        print("      with drag beats last value in", (a < E["last value"]).sum(), "the claim without in", (a < E["claim without"]).sum(), "of", len(lives), lives)
        print("      drag added to the fit helps in", (E["fitted: last, change, drag"] < E["fitted: last, change"]).sum(), "and beside the last value alone in", (E["fitted: last, drag"] < E["fitted: last"]).sum())
        rise = came - T[:, 1]
        print("      by life, slope of later rise of pay on D:", {n: round(float(np.polyfit(T[names == n, 3], rise[names == n], 1)[0]), 1) for n in lives if (names == n).sum() > 3}, " correlation", {n: round(float(np.corrcoef(T[names == n, 3], rise[names == n])[0, 1]), 2) for n in lives if (names == n).sum() > 3})

    print("\n3. REACH: rank of later movers among the wants with 0.5k own steps or more")
    r = S["random 1"]
    b0, free = signed(main_fit(r, MAIN, 26000).b), np.tile(r["free"], 2)
    ranks = []
    for t in (50, 75, 100):
        for n, c in C.items():
            if t >= c.last:
                continue
            d, scores = c.d, {}
            for k in range(PAY):
                if k in (SPEED, SPEED + 17):
                    continue
                m = (d["want"] == k) & (d["t"] <= t)
                own = np.where(m, d["steps"], 0).cumsum()
                if own[-1] < 0.5:
                    continue
                m &= own > own[-1] - 3
                w, x, y = d["steps"][m], d["toward"][m] / d["steps"][m], d["rate"][m]
                se = lambda v: np.sqrt((w**2 * (v - np.average(v, weights=w)) ** 2).sum()) / w.sum()  # noqa: E731
                scores[k] = (np.average(x, weights=w) + 2 * se(x), np.average(x, weights=w), se(x), np.average(y, weights=w) + 2 * se(y), free[k], b0[k] * free[k])
            if len(scores) < 5:
                continue
            ks = np.array(list(scores))
            A = np.array(list(scores.values()))
            for i, k in enumerate(ks):
                if c.moves(k, t) is None and (m := c.moves(k)):
                    rk = [1 + (A[:, j] > A[i, j]).sum() + ((A[:, j] == A[i, j]).sum() - 1) / 2 for j in range(A.shape[1])]
                    ranks.append((t, n, data.WANTS[k], len(ks), rk))
                    print(f"   {t:3}k {n:12} {data.WANTS[k]:4} moves at {m[0]:4.0f}k, of {len(ks)}: reach+2se {rk[0]:g}  mean change {rk[1]:g}  its width {rk[2]:g}  pay+2se {rk[3]:g}  freedom {rk[4]:g}  b0 f {rk[5]:g}")
    for t in (50, 75, 100):
        for who, test in (("+pitch", lambda k: k == "+1"), ("others", lambda k: k != "+1")):
            a = np.array([q[4] for q in ranks if q[0] == t and test(q[2])])
            if len(a):
                print(f"   {t}k {who:7} n {len(a):2}  mean rank", a.mean(0).round(1), " chance", np.mean([(q[3] + 1) / 2 for q in ranks if q[0] == t and test(q[2])]).round(1))


if __name__ == "__main__":
    main()
