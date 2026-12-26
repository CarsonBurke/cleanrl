"""Does "what committing to z will come to" rank the wants that later paid, at equal own practice? See DESIGN.md. usage (repo root): python benchmarks/whole_life_v1/claim.py STREAMS.pkl

Recorded stretches of eleven lives, in order; nothing is read ahead of its time but the outcome it is scored against."""

import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path[:0] = ["benchmarks/practice_memory", "benchmarks/practice_course", "benchmarks/td7_selves", "."]
from memory import ANCHORS, OFFSET  # noqa: E402
from steps import NAME, ORDER, PITCH, Fit, data, held, life_rows, windows  # noqa: E402
from tables import first_pay  # noqa: E402
from forecast import Life  # noqa: E402
from want import posterior  # noqa: E402

AT, GOAL = (0.25, 0.5, 1, 2, 4), 30.0  # own practice in 1000 steps
CENTRE, SD = np.array([0, 0, 1.0, 0, 0, 0]), np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.3])  # 100 ranges per 1000 steps


class Law:
    """Movement along the want: [1, freedom, change so far] and the same times doublings of own practice since that state."""

    def __init__(self):
        self.P, self.S, self.a, self.b = np.diag(SD**2), CENTRE.copy(), 2.0, 2 * 0.05**2

    def write(self, x, y, noise):
        Px = self.P @ x
        s, e = noise + x @ Px, y - x @ self.S
        self.S += Px * e / s
        self.P -= np.outer(Px, Px) / s
        self.a, self.b = self.a + 0.5, self.b + 0.5 * e * e / s

    def ahead(self, x):
        return x @ self.S, np.sqrt(self.b / self.a * (x @ self.P @ x))


def row(f, c, doublings):
    return np.r_[1, f, c, doublings, doublings * f, doublings * c]


def course(short, streams):
    life, d = Life(NAME[short]), life_rows(NAME[short])
    s = streams["random 1"]
    free = s["free"]
    w = windows(s, 30, s["random"])
    b0, P0, _ = posterior(w["X"], held(w["state"]), w["y"], w["episode"])
    law, anchor, out = Law(), {}, {}
    fade = 0.05 * (1 - np.exp(-d["steps"] / 0.05)) / d["steps"]
    for i, (t1, k, s_) in enumerate(zip(d["t"], d["want"], d["steps"])):
        if not 0 <= k < 34:
            continue
        t = t1 - s_ + 1e-6
        n = life.own(k, t)
        c = life.recent(k, t)[1] / 100 if n > 0 else 0.0
        level = np.searchsorted(ANCHORS, n + 1e-9, side="right")
        if anchor.get(k, (None,))[0] != level:
            anchor[k] = level, c, n
        _, was, n0 = anchor[k]
        law.write(row(free[k % 17], was, np.log2((n + s_ / 2 + OFFSET) / (n0 + OFFSET))), d["toward"][i] / s_ / 100, (s_ + 0.5) / s_)
        now, y = life.recent(k, t1)[1] / 100, life.recent(k, t1)[0]
        for mark in AT:
            if n < mark <= n + s_:
                m = (d["t"] <= t1) & (d["steps"] >= 0.01)
                fit = Fit(d["change"][m] / d["steps"][m, None] / 100, np.c_[d["before"][m], d["before"][m] * fade[m], fade[m]], d["rate"][m], d["t"][m].astype(int), d["steps"][m])
                move, width = law.ahead(row(free[k % 17], now, np.log2((GOAL + OFFSET) / (n + s_ + OFFSET))))
                j, sign = k % 17, 1 if k < 17 else -1
                a, wa, b, wb = sign * b0[j], np.sqrt(P0[j, j]), sign * fit.b[j], fit.width[j]
                ahead = life.window(k, t1, life.last)
                out[k, mark] = dict(t=t1, later=ahead[1] if ahead[0] >= 1 else np.nan, change=now, pay=y, **{"b0 f": a * free[j], "b0 change": a * now, "draft, frozen": a * move, "draft, frozen, 1 width": a * move + np.hypot(a * width, wa * move),
                                    "draft, live": b * move, "draft, live, 1 width": b * move + np.hypot(b * width, wb * move), "movement to come": move})
    return out, first_pay(None, short)


def main():
    streams = pickle.load(open(sys.argv[1], "rb"))
    lives = {n: course(n, streams) for n in ORDER}
    scores = ["change", "pay", "b0 f", "b0 change", "movement to come", "draft, frozen", "draft, frozen, 1 width", "draft, live", "draft, live, 1 width"]
    takers = [n for n in ORDER if lives[n][1]]
    print("lives where pitch paid", {n: lives[n][1] for n in takers})
    for mark in AT:
        print(f"\nafter {mark}k own steps. Rank of +pitch among the wants that got as far (how many), per life; mean; rank correlation with what each want paid later, mean over 11 lives (se)")
        table = {n: {k: v for (k, m), v in lives[n][0].items() if m == mark} for n in ORDER}
        print("   life time of +pitch's mark", {n: round(table[n][PITCH]["t"]) for n in ORDER if PITCH in table[n]}, "\n   wants", {n: len(table[n]) for n in ORDER})
        for q in scores:
            ranks, rho, rest = [], [], []
            for n in ORDER:
                T = table[n]
                if n in takers and PITCH in T:
                    x = np.array([v[q] for k, v in T.items() if k != PITCH])
                    ranks.append(1 + (x > T[PITCH][q]).sum() + (x == T[PITCH][q]).sum() / 2)
                ok = [k for k, v in T.items() if np.isfinite(v["later"])]
                if len(ok) >= 8:
                    rho.append(spearmanr([T[k][q] for k in ok], [T[k]["later"] for k in ok])[0])
                    no = [k for k in ok if k != PITCH]
                    rest.append(spearmanr([T[k][q] for k in no], [T[k]["later"] for k in no])[0])
            show = lambda r: f"{np.mean(r):+.2f} ({np.std(r, ddof=1) / np.sqrt(len(r)):.2f}, {len(r)})" if len(r) > 1 else "-"  # noqa: E731
            print(f"   {q:24} {' '.join(f'{r:4g}' for r in ranks)}   mean {np.mean(ranks):5.1f}   rho {show(rho)}   without pitch {show(rest)}")


if __name__ == "__main__":
    main()
