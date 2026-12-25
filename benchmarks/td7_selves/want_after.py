"""After the fact: why the coefficient of +pitch stays above 0 once the change of speed is in x. See WANT.md. usage (repo root): python benchmarks/td7_selves/want_after.py STREAMS.pkl"""

import pickle
import sys

import numpy as np

sys.path[:0] = ["benchmarks/practice_memory", "benchmarks/td7_selves", "."]
import streams  # noqa: E402
from steps import MAIN, NAME, ORDER, PITCH, SPEED, Fit, held, life_rows, show, windows  # noqa: E402

REST = [i for i in range(17) if i != SPEED]


def part(s, w, lo, hi):
    d = windows(s, w, hi, lo)
    Z = held(d["state"])
    full, bare = Fit(d["X"], Z, d["y"], d["episode"]), Fit(d["X"][:, REST], Z, d["y"], d["episode"])
    loss = Fit(d["X"][:, REST], Z, d["X"][:, SPEED], d["episode"])  # what happens to speed when the body pitches
    alone = Fit(d["X"][:, [PITCH]], Z, d["y"], d["episode"])
    return f"with speed {show(full.b[1], full.width[1])} without {show(bare.b[1], bare.width[1])} = {full.b[1]:+.2f} + {full.b[8]:.2f} x {loss.b[1]:+.2f}   pitch alone {show(alone.b[0], alone.width[0])}"


def main():
    S = pickle.load(open(sys.argv[1], "rb"))
    streams.STEPS = 300000
    S["tape"] = streams.tape()
    print("A. COEFFICIENT OF +PITCH by who acted: with and without the change of speed in x")
    for n in ("tape", "past 1", "past 2"):
        for lo, hi in ((0, 26), (30, 50), (50, 75), (75, 100), (30, 100), (100, 200), (200, 300)):
            if hi * 1000 > len(S[n]["pay"]):
                continue
            for w in (30, 100) if (lo, hi) in ((0, 26), (30, 100), (100, 200)) else (30,):
                lo_ = lo * 1000
                print(f"   {n:7} {lo:3}-{hi:3}k w{w:<3}", part(S[n], w, lo_, hi * 1000))
    print("B. ROLLING WINDOWS of saved policies: what they say themselves; slope of pay on pitch's part alone, coefficient of the tape at 26k, 100k (with speed)")
    b26, b100 = (Fit(d["X"], held(d["state"]), d["y"], d["episode"]).b[1] for d in (windows(S["tape"], MAIN, 25000), windows(S["tape"], MAIN, 100000)))
    for run, step in (("v7", 200000), ("v7", 300000), ("v8", 200000), ("v8", 300000)):
        z = np.load(f"/var/tmp/practice/lives/{run}_{step}.npz")
        flat = lambda x: x.swapaxes(0, 1).reshape(25000, *x.shape[2:]).astype(float)  # noqa: E731
        first = flat(z["life_first"]).astype(bool)
        first[::1000] = False
        d = windows(dict(state=flat(z["life_obs"]), change=flat(z["life_nxt"] - z["life_obs"]), pay=flat(z["life_rew"]), bad=flat(z["life_broke"]).astype(bool) | first, reach=S["random 1"]["reach"]), MAIN, 25000)
        k = d["X"][:, 1] > 0.2
        f = Fit(d["X"][k], held(d["state"][k]), d["y"][k], d["episode"][k])
        p = d["X"][k, 1]
        loss = Fit(d["X"][k][:, REST], held(d["state"][k]), d["X"][k, SPEED], d["episode"][k])
        print(f"   {run} {step // 1000}k {k.sum()} windows, pitch {p.mean():.2f}, pay {d['y'][k].mean():.1f}; own coefficient {show(f.b[1], f.width[1])}; speed gained per pitch {show(loss.b[1], loss.width[1])}; slope on pitch's part {np.polyfit(p * b26, d['y'][k], 1)[0]:+.2f} {np.polyfit(p * b100, d['y'][k], 1)[0]:+.2f}")
    print("C. LIVES' OWN STRETCHES up to a time: coefficient of +pitch without, with the change of speed")
    count = {}
    for n in ORDER:
        d, line = life_rows(NAME[n]), []
        for t in (50, 75, 100, 150):
            m = (d["t"] <= t) & (d["steps"] >= 0.03)
            s = d["steps"][m]
            fade = 0.05 * (1 - np.exp(-s / 0.05)) / s
            X = d["change"][m] / s[:, None] / 100
            Z = np.c_[d["before"][m], d["before"][m] * fade, fade]
            a, b = (Fit(x, Z, d["rate"][m], d["t"][m].astype(int), s) for x in (X[:, REST], X))
            line.append(f"{t}k {show(a.b[1], a.width[1])} {show(b.b[1], b.width[1])}")
            count.setdefault(t, []).append((a.b[1] > 0, b.b[1] > 0, b.b[1] > 2 * b.width[1]))
        print(f"   {n:12}", "  ".join(line))
    print("   above 0 without, with, with and beyond 2 widths:", {t: np.sum(c, 0).tolist() + [len(c)] for t, c in count.items()})
    print("D. FORECASTS of the next 1k steps from all before (30 to 100k): share within 1 / 2 widths, without and with the change of speed")
    for n in ("tape", "past 1", "past 2"):
        for cols in (REST, range(17)):
            q = []
            for t in range(30000, 100000, 5000):
                a, b = windows(S[n], MAIN, t), windows(S[n], MAIN, t + 1000, t)
                mean, sd = Fit(a["X"][:, cols], held(a["state"]), a["y"], a["episode"]).forecast(b["X"][:, cols], held(b["state"]))
                q += list(np.abs(b["y"] - mean) / sd)
            print(f"   {n:7} {len(cols)} changes  {(np.array(q) < 1).mean():.2f} / {(np.array(q) < 2).mean():.2f}")


if __name__ == "__main__":
    main()
