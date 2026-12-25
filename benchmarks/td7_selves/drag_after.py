"""After the fact: is "drag gone" more than noise, and is it earlier than a small change reached? See DRAG.md. usage (repo root): python benchmarks/td7_selves/drag_after.py STREAMS.pkl"""

import json
import pickle
import sys

import numpy as np

sys.path[:0] = ["benchmarks/td7_selves", "benchmarks/practice_memory", "."]
from drag import MAIN, OTHERS, PAY, PITCH, REST, SPEED, TAKERS, Course, Fit, gone, held, rows_of, show, windows  # noqa: E402


def strict(L, z=1.0):
    """Below -.5 by z widths once, later above -.5 by z widths at two looks in a row."""
    there = run = 0
    for t, n, D, w in L:
        if np.isnan(D):
            continue
        there = there or D < -0.5 - z * w
        run = run + 1 if D > -0.5 + z * w else 0
        if there and run == 2:
            return t, n
    return None


def main():
    S = pickle.load(open(sys.argv[1], "rb"))
    C = {n: Course(n) for n in TAKERS + OTHERS}
    keys = [(n, k) for n in C for k in range(PAY) if k not in (SPEED, SPEED + 17)]
    L = {q: C[q[0]].looks(q[1]) for q in keys}
    signs = {"drag gone": lambda n, k: gone(L[n, k]), "gone, 1 width": lambda n, k: strict(L[n, k]), "gone, 2 widths": lambda n, k: strict(L[n, k], 2)}
    for c in (1, 2, 3, 5, 10):
        signs[f"change {c}"] = lambda n, k, c=c: C[n].moves(k, level=c)
    moved = {q: C[q[0]].moves(q[1]) for q in keys}
    still = [q for q in keys if q[1] != 1 and len(L[q]) >= 4]
    first = [n for n in C if moved[n, 1]]
    print("A. SIGNS. +pitch in the", len(first), "lives where it moves:", first, "; false: same sign in", len(still), "wants that never move")
    for name, f in signs.items():
        g = [f(n, 1) for n in first]
        early = [bool(a and a[0] < moved[n, 1][0]) for a, n in zip(g, first)]
        gap = [moved[n, 1][0] - a[0] for a, n in zip(g, first) if a]
        before = [n for n in first if early[first.index(n)]]
        # false alarms within the same number of own steps that +pitch needed to move
        wrong = np.mean([bool(f(*q)) for q in still])
        print(f"   {name:15} before it moves in {sum(early)} of {len(first)}, by {np.median(gap) if gap else np.nan:.0f}k life steps (median); at", [a and round(a[0]) for a in g], f"; false {wrong:.2f}")
    print("   others (never moves):", {name: [bool(f(n, 1)) for n in C if n not in first] for name, f in signs.items()})

    print("B. NOISE of a look (3k own steps): median width of D before it moves, after; D before")
    pre = [r[3] for n in first for r in L[n, 1] if r[0] < moved[n, 1][0]]
    post = [r[3] for n in first for r in L[n, 1] if r[0] >= moved[n, 1][0]]
    print("   +pitch", np.nanmedian(pre).round(2), np.nanmedian(post).round(2), " mean D before", np.nanmean([r[2] for n in first for r in L[n, 1] if r[0] < moved[n, 1][0]]).round(2), " still wants: sd of D between looks", np.nanmedian([np.nanstd(L[q][:, 2]) for q in still]).round(2), "width", np.nanmedian(np.concatenate([L[q][:, 3] for q in still])).round(2))
    print("   variance of pitch explains it? standard deviation of the +pitch self's change per stretch (ranges per 1k), before and after it moves")
    for n in first:
        d = C[n].d
        m = (d["want"] == 1) & (d["steps"] >= 0.03)
        x, t = d["change"][m, 1] / d["steps"][m], d["t"][m]
        print(f"      {n:12} {x[t < moved[n, 1][0]].std():.0f} {x[t >= moved[n, 1][0]].std():.0f}", end="")

    print("\nC. EVENT in steps: blocks of 2.5k to 100k, relived v8; by who acted")
    state, change, pay, bad = rows_of("/var/tmp/infogain/own/fork.pt")
    s = dict(state=state, change=change, pay=pay, bad=bad, reach=S["past 1"]["reach"])
    who = np.full(100000, -3)
    import glob
    for r in map(json.loads, open(glob.glob("runs/HalfCheetah-v4__td7_practice_value_v8__1__*")[0] + "/stretches.jsonl")):
        if r["step"] <= 100000:
            to = 1 if r["coord"] == 1 and r["want"][1] > 0 and r["ray"] != -1 else -1 if r["ray"] == -1 else 0
            who[r["step"] - r["steps"] : r["step"]] = to
    d = windows(s, MAIN, 100000, 30000)
    act, X, Z, e, t = who[d["first"]], d["X"], held(d["state"]), d["episode"], d["first"] / 1000
    for lo in np.arange(75, 100, 2.5):
        m = (t >= lo) & (t < lo + 2.5)
        f = Fit(X[m][:, REST], Z[m], X[m, SPEED], e[m])
        g = Fit(X[m][:, [PITCH]], Z[m], X[m, SPEED], e[m])
        print(f"   {lo:5.1f}k  all changes held {show(f.b[1], f.width[1])}  pitch alone {show(g.b[0], g.width[0])}")
    for a, b in ((30, 75), (75, 95), (95, 100)):
        line = []
        for label, w in (("pay", -1), ("+pitch", 1), ("others", 0)):
            m = (t >= a) & (t < b) & (act == w)
            f = Fit(X[m][:, REST], Z[m], X[m, SPEED], e[m]) if m.sum() > 60 else Fit(X[m][:, [PITCH]], Z[m], X[m, SPEED], e[m])
            line.append(f"{label} {show(f.b[1 if m.sum() > 60 else 0], f.width[1 if m.sum() > 60 else 0])} ({m.sum()})")
        print(f"   {a}-{b}k ", "  ".join(line))

    print("D. OPTIMISM IN DRAG: rank of +pitch by D + 2 widths, by width alone, by D, among wants with 0.5k own steps, lives where it moves later")
    for T in (75, 100):
        out = []
        for n in first:
            if moved[n, 1][0] <= T:
                continue
            v = {k: C[n].at(k, T) for k in range(PAY) if k not in (SPEED, SPEED + 17)}
            v = {k: q for k, q in v.items() if not np.isnan(q[0])}
            if 1 in v:
                A = np.array([(D + 2 * w, w, D) for D, w in v.values()])
                i = list(v).index(1)
                out.append([1 + (A[:, j] > A[i, j]).sum() for j in range(3)] + [(len(v) + 1) / 2])
        print(f"   {T}k n {len(out)}", np.mean(out, 0).round(1), "(last: chance)")


if __name__ == "__main__":
    main()
