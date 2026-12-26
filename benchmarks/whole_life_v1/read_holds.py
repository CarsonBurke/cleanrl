"""Readings 3 and 4 of RECORDING.md. usage (repo root): python benchmarks/whole_life_v1/read_holds.py EXP_NAME

Gap of a hold: its pay per step less that of the base stretches next to it, up to 2,000 steps on either side. The first 100 steps of an episode, where the body still
gets going, are left out of both. Noise: sd of the base's 100-step blocks there. A hold outpays its base if the gap is above 2 standard errors.
Placebo: the same timetables laid over the control arms, where nothing was held."""

import glob
import re
import sys
from itertools import combinations

import numpy as np
from scipy.stats import t as student

NEAR, START = 2000, 100


def load(name):
    out = {}
    for run in sorted(glob.glob(f"runs/HalfCheetah-v4__{name}_*__*__*")):
        x = np.load(f"{run}/steps.npy", mmap_mode="r")
        x = x[x["episode"] > 0]
        arm = re.search(rf"__{name}_(.+)__\d+__\d+$", run)[1]
        out[arm] = np.array(x["pay"], float), np.array(x["place"]), dict(np.load(f"{run}/holds.npz")) if arm.split("_")[0] != "control" else None
    return out


def blocks(v):
    n = len(v) // 100
    return v[: n * 100].reshape(n, 100).mean(1)


def gaps(pay, place, h):
    """Rows: hold, start, steps held, gap per step, its standard error, own practice of the line before."""
    keep, end, rows = place >= START, len(pay), []
    for i, (a, b) in enumerate(zip(h["start"], np.minimum(h["stop"], end))):
        before = h["stop"][i - 1] if i else a
        after = h["start"][i + 1] if i + 1 < len(h["start"]) else end
        sides = [slice(max(before, a - NEAR), a), slice(b, min(after, b + NEAR))]
        base = np.concatenate([pay[s][keep[s]] for s in sides])
        own = pay[a:b][keep[a:b]]
        if len(own) < 50 or len(base) < 200:
            continue
        sd = max(blocks(base).std(ddof=1), 1e-6)
        rows.append((i, a, b - a, own.mean() - base.mean(), sd * np.sqrt(100 / len(own) + 100 / len(base)), h["line"][i]))
    return np.array(rows)


def related(h, i, j):
    """Is j a variation, at any remove, of i?"""
    while j > i:
        j = h["parent"][j]
    return j == i


def twice(h, g):
    """Pairs of holds of one line that both outpaid their base, the second begun later."""
    good = [int(r[0]) for r in g if r[3] > 2 * r[4]]
    return len(good), [(i, j) for i, j in combinations(good, 2) if related(h, i, j)]


def over(values):
    v = np.array([x for x in values if np.isfinite(x)])
    se = v.std(ddof=1) / len(v) ** 0.5
    return f"{v.mean():+.3f} (se {se:.3f}, {len(v)} arms, t {v.mean() / se:+.1f}, one-sided p {student.sf(v.mean() / se, len(v) - 1):.2f})"


def slope(g, least):
    g = g[g[:, 2] >= least]
    return (np.polyfit(g[:, 1] / 1e5, -g[:, 3], 1)[0], len(g)) if len(g) >= 4 else (np.nan, len(g))


arms = load(sys.argv[1])
held = {a: (h, gaps(pay, place, h)) for a, (pay, place, h) in arms.items() if h is not None}
placebo = {(a, c): (h, gaps(*arms[c][:2], h)) for a, (h, _) in held.items() for c in arms if c.startswith("control")}

print("READING 3. holds that outpaid their base by 2 se; pairs in one line, the second later")
for a, (h, g) in held.items():
    n, pairs = twice(h, g)
    control = [twice(h, placebo[a, c][1]) for c in arms if c.startswith("control")]
    print(f"  {a}: {n} of {len(g)} holds, {len(pairs)} pairs; same timetable on the controls {[x[0] for x in control]} holds, {[len(x[1]) for x in control]} pairs")
    best = sorted((r for r in g if r[2] >= 400 and r[3] > 2 * r[4]), key=lambda r: -r[3] * r[2])[:4]
    print("      largest total gains, 400 steps or more:", "; ".join(f"hold {int(r[0])} at {r[1] / 1000:.0f}k, {int(r[2])} steps, {r[3]:+.2f} per step (se {r[4]:.2f})" for r in best) or "none")
    for i, j in pairs[:6]:
        p, q = (g[g[:, 0] == k][0] for k in (i, j))
        print(f"      {i} -> {j}: at {p[1] / 1000:.0f}k {int(p[2])} steps {p[3]:+.2f}; at {q[1] / 1000:.0f}k {int(q[2])} steps {q[3]:+.2f}")

print("\nCOST of a hold per step (base less own), median over holds, by length and by when it began")
edges, spans = [100, 200, 400, 800, 1600, 3200, 10**9], [(26000, 100000), (100000, 250000), (250000, 500001)]
for kind in ("acts", "practice"):
    g = np.concatenate([x[1] for a, x in held.items() if a.startswith(kind)])
    print(f"  {kind}: steps       " + "  ".join(f"{a // 1000}k-{b // 1000}k".rjust(14) for a, b in spans))
    for lo, hi in zip(edges[:-1], edges[1:]):
        cells = [g[(g[:, 2] >= lo) & (g[:, 2] < hi) & (g[:, 1] >= a) & (g[:, 1] < b)] for a, b in spans]
        print(f"      {lo:5d} and more " + "  ".join(f"{np.median(-c[:, 3]):8.2f} ({len(c):3d})" if len(c) else "       -      " for c in cells))

print("\nREADING 4a. slope of the cost per step on the time a hold began, per 100k steps, holds of 1,600 steps and more; over arms")
for kind in ("acts", "practice", ""):
    s = {a: slope(g, 1600) for a, (_, g) in held.items() if a.startswith(kind)}
    print(f"  {kind or 'all held'}: {over([x for x, _ in s.values()])}; arms", {a: f"{x:+.2f} of {n}" for a, (x, n) in s.items()})
for kind in ("acts", "practice"):
    print(f"  {kind}, timetable on controls: {over([np.mean([slope(placebo[a, c][1], 1600)[0] for c in arms if c.startswith('control')]) for a in held if a.startswith(kind)])}")

print("\nREADING 4b. gap per step in holds after 100k, lines held 5k steps or more before 100k against lines begun after 100k, at 5k steps or more of own practice before the hold")
for kind in ("acts", "practice"):
    early, late = [], []
    for a, (h, g) in held.items():
        if not a.startswith(kind):
            continue
        root, length = h["root"], h["stop"] - h["start"]
        for r in np.unique(root):
            mine = np.flatnonzero(root == r)
            before = sum(max(0, min(h["stop"][i], 100000) - h["start"][i]) for i in mine)
            rows = g[np.isin(g[:, 0], mine) & (g[:, 1] >= 100000) & (g[:, 5] >= 5000)]
            if len(rows) and (before >= 5000 or h["start"][mine[0]] >= 100000):
                (early if before >= 5000 else late).append((a, int(r), len(rows), np.average(rows[:, 3], weights=rows[:, 2])))
    text = lambda x: ", ".join(f"{a} line {r}: {v:+.2f} in {n} holds" for a, r, n, v in x) or "none"  # noqa: E731
    print(f"  {kind}: early {len(early)} ({text(early)})\n        late {len(late)} ({text(late)})")
    if early and late:
        v = np.array([x[3] for x in early + late])
        d = [v[list(c)].mean() - np.delete(v, list(c)).mean() for c in combinations(range(len(v)), len(early))]
        print(f"        early less late {d[0]:+.2f}, p {np.mean(np.array(d) >= d[0] - 1e-9):.2f}")
