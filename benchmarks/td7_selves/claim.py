"""The numbers of V12.md: claims after a random phase, the take-off scale, the allowance on recorded pay. usage (repo root): python benchmarks/td7_selves/claim.py STREAMS.pkl

A replay on recorded steps. It shows what the rule would ask for, not what a learner would gain."""

import glob
import json
import pickle
import sys

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, "benchmarks/practice_memory")
from steps import MAIN, OTHERS, main_fit, signed, windows  # noqa: E402

SPREAD = np.log(1.7)  # between like runs, td7_selves/RESULTS.md


def claims(s):
    """b0 (pay per episode for one range), freedom, and the fastest window seen (ranges per episode), per signed want."""
    b = signed(main_fit(s, MAIN, s["random"]).b) * 10
    X = np.zeros((len(windows(s, MAIN, s["random"])["y"]), 17))
    X[:, OTHERS] = windows(s, MAIN, s["random"])["X"][:, OTHERS] * 100
    return b, np.tile(s["free"], 2), np.r_[X.max(0), -X.min(0)]


def index(worth, chance, n, M0, left, grid=np.arange(0.5, 400.5, 0.5)):
    """Most pay per episode of practice from here, over all times to stop: worth per episode x time left after the take-off, by the chance that it comes, over the practice spent."""
    cdf = lambda m: ndtr(np.log(np.maximum(m, 1e-9) / M0) / SPREAD)  # noqa: E731
    F, now = cdf(n + grid), float(cdf(np.array(n)))
    alive = 1 - chance * now
    hit = np.diff(np.r_[now, F]) * chance / alive
    spent = np.cumsum(0.5 * (1 - np.r_[0, np.cumsum(hit)[:-1]]))
    return (worth * np.cumsum(hit * np.maximum(left - grid, 0)) / spent).max()


def lived(name):
    """Pay per 1000 steps of the pay self, by life time, from its lived stretches; steps above 26k an episode are capped there."""
    d = glob.glob(f"runs/HalfCheetah-v4__{name}__1__*")[0]
    rows = [json.loads(l) for l in open(d + "/stretches.jsonl")]
    rows = [(r["step"], r["steps"], r["pay"]) for r in rows if r["ray"] == -1]
    t, n, p = np.array(rows, float).T
    k = ((t - 26000) // 5000).astype(int)
    return 26 + 5 * np.arange(k.max() + 1) + 2.5, np.bincount(k, p) / np.bincount(k, n) * 1000, np.bincount(k, n) / 1000


def fastest_pay(s):
    """Best pay per episode of any window of random acting, kept up."""
    return windows(s, MAIN, s["random"])["y"].max() * 1000


def forecast(pay, t, N, back=20):
    """Pay per episode now, and the most the earner can still come to: the slope of its last episodes kept up to the end."""
    y = pay[max(t - back, 0) : t]
    slope = max(np.polyfit(np.arange(len(y)), y, 1)[0], 0) if len(y) > 5 else np.inf
    return y.mean(), y.mean() + slope * (N - t)


def replay(pay, N, a, b0, free, top, best, start=26, end=500):
    """The rule on a recorded earner, all practice on one want that never moves: when each episode of practice would be allowed and asked for. ``pay``: per own episode after the random phase."""
    own, seen, got, first, until = 0, 0, 0.0, {}, None
    for t in range(start, end):
        if own < 6 or own >= len(pay):
            y = most = np.inf
        else:
            y, most = forecast(pay, own, N - seen - start)
            level = max(y, 1)
            M0 = 1 + np.argmax(pay[:own] >= level / 2)
            asked = index(b0 * top * max(level / best, 1), free, seen, M0, N - t)
            if until is None and seen and asked < y:
                until = (seen, t)
        if own >= 6 and own < len(pay) and asked >= y and (seen + 2) * most <= a * (got + y * (N - t - 2)):
            seen += 1
            first[seen] = t
        else:
            if own < len(pay):
                got += pay[own]
            own += 1
    return first, until


if __name__ == "__main__":
    S = pickle.load(open(sys.argv[1], "rb"))
    R = [claims(s) for n, s in S.items() if n.startswith("random")]
    b, f, x = (np.array(v) for v in zip(*R))
    best = np.array([fastest_pay(s) for n, s in S.items() if n.startswith("random")])
    now = np.maximum(b, 0) * x  # pay per episode if the fastest window were kept up
    for k in np.argsort(-(now * f).mean(0))[:7]:
        print(f"want {'+-'[k // 17]}{k % 17}: b0 {b[:, k].mean():.1f} per range, free {f[:, k].mean():.2f}, fastest {x[:, k].mean():.0f} ranges, pay kept up {now[:, k].mean():.0f} (sd {now[:, k].std():.0f})")
    print("+pitch first in", ((now * f).argmax(1) == 1).sum(), "of", len(b))
    print(f"best window of pay under random acting, kept up: {best.mean():.0f} (sd {best.std():.0f})")
    for u in (6000, 9500, 12000):
        q = u / best
        print(f"pay self at {u}: {q.mean():.1f} times that; +pitch as many times its own fastest: {(x[:, 1] * q).mean():.0f} ranges (sd {(x[:, 1] * q).std():.0f}), {(now[:, 1] * q).mean():.0f} per episode (sd {(now[:, 1] * q).std():.0f}); +height {(now[:, 0] * q).mean():.0f}")
        for M0 in (5, 10, 20, 30):
            out = {}
            for k, name in ((1, "+pitch"), (0, "+height"), (6, "+6")):
                w, fr = (now[:, k] * q).mean(), f[:, k].mean()
                n = next((n for n in range(300) if index(w, fr, n, M0, 900 - n) < u), 300)
                out[name] = (round(index(w, fr, 0, M0, 900)), n)
            print("   take-off scale", M0, "claim, episodes until given up:", out)
    # do two equal wants share, or does one get all?
    w = (now[:, 1] * 9500 / best).mean()
    n = [0, 0]
    order = []
    for _ in range(40):
        i = int(np.argmax([index(w, 0.83, m, 10, 900) for m in n]))
        n[i] += 1
        order.append(i)
    print("two equal wants, scale 10, who practises:", "".join(map(str, order)))
    names = ("td7_practice_control_v2", "td7_practice_control_v2_fine")
    for name in names:
        d = glob.glob(f"runs/HalfCheetah-v4__{name}__1__*")[0]
        rows = np.array([(r["step"], r["steps"], r["pay"]) for r in map(json.loads, open(d + "/stretches.jsonl"))], float)
        pay = np.bincount((rows[:, 0] // 1000).astype(int), rows[:, 2])[26:500]
        print(name, "life pay", (pay.sum() / 1e6).round(2), "without episodes above 26k", (pay[pay <= 26000].sum() / 1e6).round(2), "count", (pay > 26000).sum())
        later = np.array([np.convolve(pay[t:], np.ones(20) / 20, "valid").max() if t + 20 <= len(pay) else np.nan for t in range(len(pay))])
        for N in (500, 1000):
            most = np.array([forecast(pay, t, N - 26)[1] if t >= 6 else np.inf for t in range(len(pay))])
            ok = ~np.isnan(later)
            print("   planned", N, "forecast of the most to come under the best 20 episodes later on in", round(float((most[ok] < later[ok]).mean()), 2), "of the time")
            for a in (0.1, 0.2, 0.3):
                first, until = replay(pay, N, a, b[:, 1].mean(), 0.83, x[:, 1].mean(), best.mean())
                print("      allowance", a, "life episode at which practice episode 1, 5, 10, 20, 30, 50 is lived:", [first.get(m) for m in (1, 5, 10, 20, 30, 50)], "in all", len(first), "given up unmoved after", until)
