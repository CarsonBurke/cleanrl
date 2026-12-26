"""Readings 1 and 3 of RECORDING.md: does what paid at one length pay at twice the length, and does any held draw come to outpay running?

usage (repo root):
  python benchmarks/whole_life_v1/ladder_read.py read FILE.npz ...   one file per arm
  python benchmarks/whole_life_v1/ladder_read.py power               the same reading on made-up recordings with a known chance per doubling

An arm's file, after its random phase, from the start of an episode, in units of 100 steps (10 to an episode):
  kind "control" / "held acts" / "held practice";  pay[u] mean pay per step;  hold[u] number of the hold lived, -1 for plain pay;
  parent[h] the hold that h varies, -1 if fresh;  start[h] the n its law of keeping on began with (0 as RECORDING.md has it).

How it reads
- Windows of a hold don't overlap: n = 1, 2, 3-4, 5-8 ... "Paid at tau" is the window that ends at tau, "pays at 2 tau" the one after it. The luck that made a hold pass at tau is not
  in the window it is judged by, so falling back to the mean shows as falling back. Holds that chance ended before 2 tau are left out: chance doesn't look at pay.
- Gap = pay less the level of plain pay around that time (local line through plain units only, the first after a hold left out) less the usual pay at that place in the episode.
- What is left in common between two windows (level error, noise of an episode, the state a hold was entered in) is measured and not assumed: every control arm is read with every held arm's
  timetable laid over it, as if it had held. Those false holds give the noise, the carry-over from the unit before the entry, and the carry-over from one window to the next, both taken out.
- "Outpaid by more than its noise": above the 90% point of the false holds at tau, above their 97.5% point at 2 tau. The chance p of a true payer to pay on is bounded from the share that
  passes, with the false ones among the chosen counted, for payers worth DELTA pay per step or more.
"""

import multiprocessing as mp
import sys

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import beta, fisher_exact, norm

EPISODE, RUNGS, WIDTHS, ENOUGH = 10, 9, (8, 16, 32, 64, 128, 256, 512), 12
CHOOSE, PASS, DELTA, BAR = 0.10, 0.025, 1.0, 0.08


# ---- reading -----------------------------------------------------------------------------------------------------------------------------
def level(pay, plain, widths=WIDTHS):
    """Local line through the plain units, at the smallest width that has enough of them around."""
    out, left = np.zeros(len(pay)), np.ones(len(pay), bool)
    for w in widths:
        d = np.arange(-3 * w, 3 * w + 1)
        k = np.exp(-0.5 * (d / w) ** 2)
        conv = lambda x, kk: fftconvolve(x, kk, "same") if len(x) >= len(kk) else np.convolve(x, kk)[3 * w : 3 * w + len(x)]  # noqa: E731, B023
        m = plain.astype(float)
        s0, s1, s2, t0, t1 = conv(m, k), conv(m, -k * d), conv(m, k * d * d), conv(m * pay, k), conv(m * pay, -k * d)
        ok = left & (s0 >= ENOUGH) if w != widths[-1] else left
        ridge = s2 + 0.05 * w * w * s0
        out[ok] = ((ridge * t0 - s1 * t1) / np.maximum(s0 * ridge - s1 * s1, 1e-9))[ok]
        left &= ~ok
    return out


def gaps(pay, hold, place):
    plain = hold < 0
    plain[1:] &= hold[:-1] < 0
    x = pay - place
    line = level(x, plain, WIDTHS[3:])  # broad first, so that a bad plain episode can't pull its own yardstick down and make its neighbours look like payers
    for widths in (WIDTHS[3:], WIDTHS, WIDTHS, WIDTHS):
        spread = 1.48 * np.median(np.abs((x - line)[plain])) if plain.any() else 1.0
        line = level(np.clip(x, line - 2 * spread, line + 2 * spread), plain, widths)
    return x - line


def places(arms):
    """Usual pay at each place of an episode less the mean of the episode, slowly changing, from episodes lived all plain."""
    U = max(len(a["pay"]) for a in arms) // EPISODE * EPISODE
    num, den = np.zeros((U // EPISODE, EPISODE)), np.zeros((U // EPISODE, 1))
    for a in arms:
        y, h = a["pay"][:U].reshape(-1, EPISODE), a["hold"][:U].reshape(-1, EPISODE)
        whole = (h < 0).all(1)
        num[: len(y)][whole] += (y - y.mean(1, keepdims=True))[whole]
        den[: len(y)][whole] += 1
    k = np.exp(-0.5 * (np.arange(-90, 91) / 30) ** 2)
    smooth = lambda z: np.stack([np.convolve(c, k)[90 : 90 + len(c)] for c in z.T], 1)  # noqa: E731
    return (smooth(num) / np.maximum(smooth(den), 1e-9)).ravel()


def windows(gap, hold, start):
    """Per hold: the first own rung, the mean gap per rung (nan if not finished), the gap of the unit before the entry."""
    edge = np.flatnonzero(np.r_[True, hold[1:] != hold[:-1]])
    end = np.r_[edge[1:], len(hold)]
    out = {}
    for a, b in zip(edge, end):
        h = hold[a]
        if h < 0:
            continue
        n0, n1, row = int(start[h]), int(start[h]) + b - a, np.full(RUNGS, np.nan)
        for j in range(RUNGS):
            lo, hi = (0, 1) if j == 0 else (2 ** (j - 1), 2**j)
            if n0 <= lo and hi <= n1:
                row[j] = gap[a + lo - n0 : a + hi - n0].mean()
        out[h] = row, gap[a - 1] if a else 0.0, a
    return out


def read(arms, delta=DELTA):
    """arms: list of dicts. Returns the rungs per kind of arm and the take-offs."""
    place = places(arms)
    controls, held = [a for a in arms if a["kind"] == "control"], [a for a in arms if a["kind"] != "control"]
    false = []
    for c in controls:
        for a in held:
            n = min(len(c["pay"]), len(a["pay"]))
            false.append(windows(gaps(c["pay"][:n], a["hold"][:n], place[:n]), a["hold"][:n], a["start"]))
    F = np.array([w[0] for f in false for w in f.values()])
    before = np.array([w[1] for f in false for w in f.values()])
    fits = lambda x, y: (x @ y / (x @ x)) if len(x) > 20 else 0.0  # noqa: E731
    entry = np.zeros(RUNGS)
    for j in range(RUNGS):
        ok = np.isfinite(F[:, j])
        entry[j] = fits(before[ok], F[ok, j])
    F = F - before[:, None] * entry
    carry, noise, cut, high, rest, slip = np.zeros(RUNGS), *(np.full(RUNGS, np.nan) for _ in range(4)), np.full(RUNGS, PASS)
    mark = lambda y, q: np.quantile(y, 1 - q) if len(y) >= 200 else norm.isf(q) * y.std()  # noqa: E731
    for j in range(RUNGS):
        y = F[np.isfinite(F[:, j]), j]
        if len(y) < 20:
            continue
        noise[j] = y.std()
        cut[j], high[j] = mark(y, CHOOSE), mark(y, PASS)
        if j + 1 < RUNGS:
            ok = np.isfinite(F[:, j]) & np.isfinite(F[:, j + 1])
            carry[j] = fits(F[ok, j], F[ok, j + 1])
            if ok.sum() >= 20:
                rest[j] = mark(F[ok, j + 1] - carry[j] * F[ok, j], PASS)  # the same mark for the window after, the carry-over taken out
                again = F[ok, j + 1][F[ok, j] > cut[j]] - carry[j] * F[ok, j][F[ok, j] > cut[j]]
                slip[j] = max(PASS, (np.sum(again > rest[j]) + 40 * PASS) / (len(again) + 40))  # what still passes of false holds that were chosen
    top = np.array([np.nanmax(np.r_[-9, [(w[0][3:] / noise[3:])[np.isfinite(w[0][3:] / noise[3:])].max(initial=-9) for w in f.values()]]) for f in false])
    calm = top.mean() - 0.45 * top.std() - 0.78 * top.std() * np.log(-np.log(0.95 ** (1 / len(held))))  # largest of a life, Gumbel, over all held arms
    calm = max(calm, 1.25 * top.max())  # three controls are few, and the tail is long
    result = {}
    for kind in dict.fromkeys(a["kind"] for a in held):
        mine = [a for a in held if a["kind"] == kind]
        rows, takes = {(way, j): [] for way in ("goes on", "variation", "fresh") for j in range(RUNGS - 1)}, []
        chosen, seen = np.zeros(RUNGS), np.zeros(RUNGS)
        for i, a in enumerate(mine):
            W = {h: (r - b * entry, s) for h, (r, b, s) in windows(gaps(a["pay"], a["hold"], place[: len(a["pay"])]), a["hold"], a["start"]).items()}
            for h, (r, s) in W.items():
                p = a["parent"][h]
                seen += np.isfinite(r)
                chosen += r > cut
                for j in range(RUNGS - 1):
                    if np.isfinite(r[j + 1]):
                        if r[j] > cut[j]:
                            rows["goes on", j].append((r[j + 1] - carry[j] * r[j], i, h))
                        if p < 0:
                            rows["fresh", j].append((r[j + 1], i, h))
                        elif p in W and W[p][0][j] > cut[j]:
                            rows["variation", j].append((r[j + 1], i, h))
                z = r / noise
                for j in np.flatnonzero(np.nan_to_num(z[3:], nan=-9) > calm) + 3:
                    takes.append((i, int(h), 100 * 2 ** int(j), float(r[j]), int(s)))
        table = {}
        for (way, j), v in rows.items():
            bar = rest[j] if way == "goes on" else high[j + 1]
            n, k = len(v), int(sum(x[0] > bar for x in v))
            if not n or not np.isfinite(bar):
                continue
            lo, hi = beta.ppf(0.025, k, n - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
            wrong = slip[j] if way == "goes on" else PASS
            true = np.clip(1 - CHOOSE * seen[j] / max(chosen[j], 1), 0, 1) if way != "fresh" else 1.0  # share of real payers among the chosen, all others taken to be nothing
            power = norm.sf((bar - delta * (1 - (carry[j] if way == "goes on" else 0))) / noise[j + 1])
            see = true * (power - wrong)
            top_p = max(hi - wrong, 0) / see if see > 0 else np.inf
            table[way, j] = dict(tries=n, passed=k, share=k / n, lo=lo, hi=hi, true=true, power=power, wrong=wrong, p_lo=max(lo - wrong, 0.0) / (1 - wrong), p_hi=float(np.clip(top_p, 0, 1)))
        for way in ("goes on", "variation"):
            for name, first in (("all", 0), ("from 400", 2)):
                v = [(table[way, j], table[way, j]["tries"]) for j in range(first, RUNGS - 1) if (way, j) in table]
                n, k = sum(x[1] for x in v), sum(x[0]["passed"] for x in v)
                if n:
                    lo, hi = beta.ppf(0.025, k, n - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
                    see = sum(max(x["true"] * (x["power"] - x["wrong"]), 0) * m for x, m in v) / n
                    wrong = sum(x["wrong"] * m for x, m in v) / n
                    table[way, name] = dict(tries=n, passed=k, share=k / n, lo=lo, hi=hi, true=np.nan, power=see, p_lo=max(lo - wrong, 0.0) / (1 - wrong), p_hi=float(np.clip((hi - wrong) / see, 0, 1)) if see > 0 else 1.0)
        result[kind] = table, takes
    return result, noise


def show(result, noise):
    print("noise of a gap, by length:", " ".join(f"{100 * 2**j}:{x:.2f}" for j, x in enumerate(noise)))
    for kind, (table, takes) in result.items():
        print(f"\n{kind}\n  way         tau -> 2 tau   tries passed   share (95%)         real among chosen, power   p between")
        for (way, j), r in table.items():
            verdict = "" if way == "fresh" else "refuted" if r["p_hi"] < BAR else "above 8%" if r["p_lo"] > BAR else "open"
            if way == "variation" and ("fresh", j) in table:
                f = table["fresh", j]
                verdict += f", against fresh p = {fisher_exact([[r['passed'], r['tries'] - r['passed']], [f['passed'], f['tries'] - f['passed']]], 'greater')[1]:.3f}"
            where = f"{j:>13}" if isinstance(j, str) else f"{100 * 2**j:6} {200 * 2**j:6}"
            print(f"  {way:10} {where}   {r['tries']:5} {r['passed']:5}   {r['share']:.3f} ({r['lo']:.3f}, {r['hi']:.3f})   {r['true']:.2f}, {r['power']:.2f}   {r['p_lo']:.3f}, {r['p_hi']:.3f}   {verdict}")
        print("  take-offs, beyond what 5% of false recordings reach anywhere (arm, hold, length, gap, unit of life):", takes[:20])


# ---- made-up recordings --------------------------------------------------------------------------------------------------------------------
SPEC = dict(inherit=False, pick="even", plain="law", cap=10**9, held=(3, 4), vary=0.5, rungs=None)
TRUTH = dict(p=0.08, first=0.1, gain=1.0, cost=0.0, keep=0.5)


def by_rungs(rng, spec, length, worth):
    """Lengths a, 2a, 4a ... get equal shares of life. A try at 2 tau is a variation of a hold that ended at tau and outpaid plain pay there, and lives the steps tau to 2 tau; one in four is
    a fresh draw that lives all of 2 tau. Its end is fixed when it starts."""
    first, count = spec["rungs"]
    sizes = first * 2 ** np.arange(count)
    cost = np.r_[first, sizes[1:] // 2] + spec["plain"]
    rung = int(rng.choice(sizes, p=(1 / cost) / (1 / cost).sum()))
    pool = np.flatnonzero(np.array(worth, bool) & (np.array(length, int) == rung // 2))
    if rung == first or rng.random() < 0.25:
        return rung, -1
    return (rung, int(rng.choice(pool))) if len(pool) else (first, -1)


def life(rng, units, spec, truth, control=False):
    """Pay as measured on the plain TD7 life: a rising level with drift, pay by place in the episode, noise of the episode (some bad ones), noise that lasts a few units, effects that
    linger into what follows."""
    t = np.arange(units)
    base = 4 + 11 * (1 - np.exp(-t / 900)) + 0.03 * rng.standard_normal(units).cumsum()
    e = units // EPISODE + 1
    slump = 0.35 * rng.standard_normal(e) - (rng.random(e) < 0.03) * rng.uniform(1, 8, e)
    ar = np.zeros(units)
    for u in range(1, units):
        ar[u] = 0.6 * ar[u - 1] + 0.55 * rng.standard_normal()
    pay = base + np.repeat(slump, EPISODE)[:units] + np.tile(np.r_[-0.7, -0.1, np.full(8, 0.1)], e)[:units] * base * 0.5 + ar
    hold, parent, start, reach, length, worth, effect, u = np.full(units, -1), [], [], [], [], [], np.zeros(units), 0
    survive = lambda n0: max(int(np.ceil(max(n0, 1) / (1 - rng.random()))) - n0, 1)  # chance n0 / n to get to n  # noqa: E731
    while u < units and not control:
        u += survive(0) if spec["plain"] == "law" else spec["plain"]
        if u >= units:
            break
        h, p, rung = len(parent), -1, None
        if spec["rungs"]:
            rung, p = by_rungs(rng, spec, length, worth)
        elif h and rng.random() < spec["vary"]:
            pool = np.arange(h)
            if spec["pick"] != "even":  # by length, evenly over octaves; "paid": only those that seemed to outpay the plain units (noise and all)
                if spec["pick"] == "paid":
                    best = np.flatnonzero(worth)
                    pool = best if len(best) else pool
                octave = np.log2(np.maximum(np.array(length)[pool], 1)).astype(int)
                pool = pool[octave == rng.choice(np.unique(octave))]
            p = int(rng.choice(pool))
        fresh = -1
        if rng.random() < truth["first"]:
            fresh = 0
            while rng.random() < truth["p"] and fresh < 20:
                fresh += 1
        r = fresh
        if p >= 0 and reach[p] >= 0:
            x = rng.random()
            r = reach[p] + 1 if x < truth["p"] else max(reach[p], fresh) if x < truth["p"] + truth["keep"] else fresh
        n0 = min(int(length[p]), spec["cap"] // 2) if p >= 0 and spec["inherit"] else 0
        n0 = 2 ** int(np.log2(n0)) if n0 else 0
        n = min(survive(n0), spec["cap"] - n0, units - u)
        if rung is not None:
            n0 = rung // 2 if p >= 0 else 0
            n = min(rung - n0, units - u)
        own = n0 + 1 + np.arange(n)
        effect[u : u + n] = np.where(np.ceil(np.log2(own)) <= r, truth["gain"], -truth["cost"])
        hold[u : u + n] = h
        parent.append(p), start.append(n0), reach.append(r), length.append(n0 + n)
        last = slice(u + n // 2, u + n)
        spread = np.hypot(0.4, 0.7 * min(1.0, (4 / n) ** 0.5))  # of what the trainer can see of a hold: level error and noise of its later half
        worth.append(effect[last].mean() + rng.normal(0, spread) > spec.get("strict", 1.3) * spread)
        u += n
    felt = np.zeros(units)
    for i in range(units):
        felt[i] = effect[i] + 0.3 * ((felt[i - 1] if i else 0) - effect[i])
    return dict(pay=pay + felt, hold=hold, parent=np.array(parent, int), start=np.array(start, int), reach=np.array(reach, int), length=np.array(length, int))


def recording(job):
    seed, units, spec, truth = job
    rng, spec, truth = np.random.default_rng(seed), SPEC | spec, TRUTH | truth
    arms = [life(rng, units, spec, truth, True) | dict(kind="control") for _ in range(3)] + [life(rng, units, spec, truth) | dict(kind="held") for _ in range(sum(spec["held"]))]
    table, takes = read(arms, truth["gain"])[0]["held"]
    # what one who sees the truth would have to go on: tries that start from a real payer at tau
    real, went = np.zeros(RUNGS - 1), np.zeros(RUNGS - 1)
    for a in arms[3:]:
        for h, (p, s, r, n) in enumerate(zip(a["parent"], a["start"], a["reach"], a["length"])):
            for j in range(RUNGS - 1):
                if n >= 2 ** (j + 1):
                    from_parent = p >= 0 and a["length"][p] >= 2**j and a["reach"][p] >= j and s <= 2**j
                    if from_parent or (s == 0 and r >= j):
                        real[j] += 1
                        went[j] += r > j
    return table, len(takes), real, went, sum(len(a["parent"]) for a in arms[3:])


def power(reps=60):
    specs = {"as specified, 7 arms": {}, "by rungs 400 to 6400, 7 arms": dict(rungs=(4, 5), plain=4, strict=1.64)}
    truths = [dict(p=p, gain=g) for g in (1.0, 2.0) for p in (0.0, 0.08, 0.3)] + [dict(p=0.0, first=0.0)]
    with mp.Pool(10) as pool:
        for name, spec in specs.items():
            for truth in truths:
                out = pool.map(recording, [(s, 4750, spec, truth) for s in range(reps)])
                print(f"\n== {name}; {TRUTH | truth}; {np.mean([o[4] for o in out]):.0f} holds, take-offs called in {np.mean([o[1] > 0 for o in out]):.2f} of recordings")
                print(" " * 34, "".join(f"{x:>9}" for x in [*(100 * 2**j for j in range(RUNGS - 1)), "all", "from 400"]))
                both = lambda k: np.r_[(m := np.mean([o[k] for o in out], 0)), m.sum(), m[2:].sum()]  # noqa: E731, B023
                print(f"   {'real payers tried':31}", "".join(f"{x:9.1f}" for x in both(2)))
                print(f"   {'of them paid on':31}", "".join(f"{x:9.1f}" for x in both(3)))
                for way in ("goes on", "variation"):
                    cells = [[o[0][way, j] for o in out if (way, j) in o[0]] for j in [*range(RUNGS - 1), "all", "from 400"]]
                    say = lambda label, f, form: print(f"   {way:10} {label:20}", "".join(f"{f(c):9{form}}" if c else f"{'-':>9}" for c in cells))  # noqa: E731, B023
                    say("tries read", lambda c: sum(x["tries"] for x in c) / reps, ".0f")
                    say("share passed", lambda c: sum(x["passed"] for x in c) / sum(x["tries"] for x in c), ".3f")
                    say("0 ruled out", lambda c: sum(x["p_lo"] > 0 for x in c) / reps, ".2f")
                    say("8% ruled out", lambda c: sum(x["p_hi"] < BAR for x in c) / reps, ".2f")


def noises(tape="runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/life.f32"):
    """Noise of a gap by length: made-up controls against the plain TD7 life, both under made-up timetables."""
    pay = np.fromfile(tape, np.float32).reshape(-1, 44)[25000:500000, 42].reshape(-1, 100).mean(1).astype(float)
    out = []
    for label in ("made up", "plain TD7 life"):
        N = []
        for s in range(12):
            rng = np.random.default_rng(1000 + s)
            arms = [life(rng, 4750, SPEC, TRUTH, True) | dict(kind="control") for _ in range(3)] if label == "made up" else [dict(pay=pay, hold=np.full(4750, -1), kind="control")]
            N.append(read(arms + [life(rng, 4750, SPEC, TRUTH) | dict(kind="held") for _ in range(7)])[1])
        out.append(np.nanmean(N, 0))
        print(f"   {label:15}", " ".join(f"{100 * 2**j}:{x:.2f}" for j, x in enumerate(out[-1])))
    return out[1]


def one_doubling(noise, reps=2000):
    """All of the held life spent on one doubling, tau to 2 tau: a third on fresh draws of length tau, those that pass (10% of nothings do) lived again (5% do), the rest of life on variations of the
    twice passed, each judged by its second half. Plain pay 4 units after each. Independent noise of the size measured; no drift beyond what is in it. Shares ruled out as in ``read``."""
    rng = np.random.default_rng(0)
    print("\nONE DOUBLING, payers confirmed by a second hold. arms, tau, chance that a fresh draw pays at tau, gain: confirmed (real), tries; 0 ruled out if p = 8% / if p = 0; 8% ruled out if p = 0 / if p = 8%")
    for arms in (4, 7):
        for j in (2, 4):
            for first in (0.1, 0.02):
                for gain in (1.0, 2.0):
                    tau, a, b, got = 2**j, noise[j], noise[j + 1], []
                    for p in (0.08, 0.0):
                        for _ in range(reps):
                            budget = 4750 * arms
                            n = int(budget / 3 / (tau + 4))
                            real = rng.random(n) < first
                            one = real * gain + a * rng.standard_normal(n) > norm.isf(0.1) * a
                            two = one & (real * gain + a * rng.standard_normal(n) > norm.isf(0.05) * a)
                            tries = max(int((budget * 2 / 3 - one.sum() * (tau + 4)) / (2 * tau + 4)), 0) if two.any() else 0
                            who = rng.choice(np.flatnonzero(two), tries) if tries else np.zeros(0, int)
                            k = int((real[who] * (rng.random(tries) < p) * gain + b * rng.standard_normal(tries) > norm.isf(PASS) * b).sum())
                            sure = max(1 - 0.005 * n / max(two.sum(), 1), 0)
                            see = sure * (norm.sf(norm.isf(PASS) - gain / b) - PASS)
                            lo, hi = (beta.ppf(0.025, k, tries - k + 1) if k else 0.0, beta.ppf(0.975, k + 1, tries - k) if k < tries else 1.0) if tries else (0.0, 1.0)
                            got.append((p, two.sum(), (two & real).sum(), tries, lo > PASS, see > 0 and (hi - PASS) / see < BAR))
                    g = np.array(got, float)
                    y, z = g[g[:, 0] > 0].mean(0), g[g[:, 0] == 0].mean(0)
                    print(f"   {arms} arms {100 * tau:5} {first:.2f} {gain:.0f}: {y[1]:5.0f} ({y[2]:4.0f}) {y[3]:5.0f};  {y[4]:.2f} / {z[4]:.2f};  {z[5]:.2f} / {y[5]:.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "power":
        one_doubling(noises())
        power()
    else:
        show(*read([dict(np.load(f)) | dict(kind=str(np.load(f)["kind"])) for f in sys.argv[2:]]))
