"""Pay regressed on the changes of the coordinates, step by step. See RESULTS.md, second part. usage (repo root): python benchmarks/practice_memory/steps.py STREAMS.pkl OUT.pkl"""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "benchmarks/practice_memory")
from memory import PAY, Course, data  # noqa: E402
from tables import ORDER, first_pay  # noqa: E402

PITCH, SPEED, HEIGHT = 1, 8, 0
OTHERS = np.array([i for i in range(17) if i != SPEED])
AT = {i: j for j, i in enumerate(OTHERS)}
WINDOWS, CUTS, MAIN = (1, 3, 10, 30, 100), (26, 50, 75, 100), 30
SAVED = [(r, s) for r in ("v7", "v8") for s in (100000, 200000, 300000)]
NAME = {s: n for n, s in data.SHORT.items()}


class Fit:
    """Gaussian linear memory in standard deviations of its own rows: spread 1 for the changes X, 10 for what is held fixed Z. Widths from the memory and from episodes."""

    def __init__(self, X, Z, y, episode, weight=None):
        w = np.ones(len(y)) if weight is None else weight / weight.mean()
        F = np.c_[X, Z] if Z is not None else X
        self.mean, self.my = np.average(F, 0, w), np.average(y, weights=w)
        self.scale, self.sy = np.sqrt(np.average((F - self.mean) ** 2, 0, w)) + 1e-12, np.sqrt(np.average((y - self.my) ** 2, weights=w))
        F, y = (F - self.mean) / self.scale, (y - self.my) / self.sy
        self.n = X.shape[1]
        prior = np.r_[np.ones(self.n), np.full(F.shape[1] - self.n, 0.01)]
        self.P = np.linalg.inv((F * w[:, None]).T @ F + np.diag(prior))
        S = self.P @ (F * w[:, None]).T @ y
        e = y - F @ S
        self.noise = (2 + (w * e * e).sum() + S @ (prior * S)) / (2 + len(y))
        self.S = S
        ids = np.unique(episode, return_inverse=True)[1]
        g = np.zeros((ids.max() + 1, F.shape[1]))
        np.add.at(g, ids, F * (w * e)[:, None])
        G = self.P @ (g.T @ g * len(g) / max(len(g) - 1, 1)) @ self.P
        unit = self.sy / self.scale[: self.n]
        self.b, self.own, self.cluster = S[: self.n] * unit, np.sqrt(self.noise * np.diag(self.P)[: self.n]) * unit, np.sqrt(np.diag(G)[: self.n]) * unit
        self.width = np.maximum(self.own, self.cluster)

    def forecast(self, X, Z):
        F = (np.c_[X, Z] - self.mean) / self.scale
        return F @ self.S * self.sy + self.my, np.sqrt(self.noise * (1 + np.einsum("ij,jk,ik->i", F, self.P, F))) * self.sy


def held(state):
    level = np.delete(state, PITCH, 1)
    return np.c_[level, level**2, np.sin(state[:, PITCH]), np.cos(state[:, PITCH])]


def windows(s, w, upto, start=0, ahead=1):
    """Windows inside episodes: changes (100 ranges per 1k steps), start states, mean pay over the window and over the ``ahead`` windows from its start, episode, first rows."""
    first = np.arange(start, upto, w)
    first = first[(first % 1000) + w * ahead <= 1000]
    total = lambda x, m: np.add.reduceat(x, np.c_[first, np.minimum(first + m, len(x) - 1)].ravel(), axis=0)[::2]  # noqa: E731
    pad = lambda x: np.concatenate([x, np.zeros_like(x[:1])])  # noqa: E731
    ok = total(pad(s["bad"].astype(float)), w * ahead) == 0
    change = total(pad(s["change"]), w) / s["reach"] / w * 10
    return dict(X=change[ok], state=s["state"][first][ok], y=total(pad(s["pay"]), w)[ok] / w, far=total(pad(s["pay"]), w * ahead)[ok] / w, episode=first[ok] // 1000, first=first[ok])


def main_fit(s, w, upto, start=0):
    d = windows(s, w, upto, start)
    return Fit(d["X"][:, OTHERS], held(d["state"]), d["y"], d["episode"])


def caused(s, w):
    """Random phase: changes predicted from the actions of the window, first stage from the other half of the episodes. All coordinates together, and pitch alone."""
    d = windows(s, w, s["random"])
    A = np.stack([s["action"][d["first"] + j] for j in range(w)], 1).reshape(len(d["y"]), -1)
    X, y = d["X"][:, OTHERS] - d["X"][:, OTHERS].mean(0), d["y"] - d["y"].mean()
    half, H = d["episode"] % 2, np.zeros_like(X)
    for h in (0, 1):
        a, x = A[half != h], X[half != h]
        H[half == h] = A[half == h] @ np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ x)
    out = []
    for keep in (slice(None), slice(AT[PITCH], AT[PITCH] + 1)):
        h, x = H[:, keep], X[:, keep]
        J = np.linalg.pinv(h.T @ x)
        b = J @ h.T @ y
        e = y - x @ b
        g = np.array([(h[d["episode"] == i] * e[d["episode"] == i, None]).sum(0) for i in np.unique(d["episode"])])
        i = AT[PITCH] if keep == slice(None) else 0
        out += [b[i], np.sqrt((J @ g.T @ g @ J.T)[i, i])]
    return out, np.corrcoef(H[:, AT[PITCH]], X[:, AT[PITCH]])[0, 1]


def show(b, width):
    return f"{b:+.2f}({width:.2f}){'*' if abs(b) > 2 * width else ' '}"


def rank(worth):
    """Of forward pitch among the 32 wants on unpaid coordinates."""
    x = np.delete(worth, [SPEED, SPEED + 17])
    return 1 + (x > x[PITCH]).sum() + ((x == x[PITCH]).sum() - 1) / 2


def signed(b):
    full = np.zeros(17)
    full[OTHERS] = b
    return np.r_[full, -full]


def stretches(d, upto, reach):
    """A coefficient from a life's own stretches so far: pay per step on the 17 changes, with the speed at the start and its fading held fixed."""
    m = (d["t"] <= upto) & (d["steps"] >= 0.01)
    s = d["steps"][m]
    fade = 0.05 * (1 - np.exp(-s / 0.05)) / s
    return Fit((d["change"][m] / s[:, None] / 100)[:, OTHERS], np.c_[d["before"][m], d["before"][m] * fade, fade], d["rate"][m], (d["t"][m]).astype(int), s)


def life_rows(name):
    """Stretches with all 17 changes; the changes are in ranges already."""
    import glob
    import json

    d = data.load(name)
    rows = [json.loads(x) for x in open(f"{glob.glob(f'runs/HalfCheetah-v4__td7_{name}__1__*')[0]}/stretches.jsonl")]
    d["change"] = np.array([r["change"] for r in rows if r["step"] / 1000 <= data.LAST[name]])
    return d


def main():
    streams, keep = pickle.load(open(sys.argv[1], "rb")), {}
    lives = ("tape", "past 1", "past 2")
    print("0. WHICH COORDINATE IS PAID: share of one-step pay explained by the level of each coordinate, random phase (largest three)")
    for n in lives:
        s = streams[n]
        r = np.array([np.corrcoef(s["state"][: s["random"], i] + s["change"][: s["random"], i], s["pay"][: s["random"]])[0, 1] ** 2 for i in range(17)])
        print(f"   {n:7}", ", ".join(f"{i} {r[i]:.2f}" for i in np.argsort(-r)[:3]))

    print("\n1. COEFFICIENT ON PITCH (pay per step for 100 ranges per 1k steps; width; * beyond 2 widths)")
    for n in lives:
        for cut in CUTS:
            s = streams[n]
            upto = s["random"] if cut == 26 else cut * 1000
            for label in ("plain", "fixed start", "alone", "after", "up", "down (-pitch)", "to 4w"):
                line = []
                for w in WINDOWS:
                    d = windows(s, w, upto)
                    X, Z, y, e, i = d["X"][:, OTHERS], held(d["state"]), d["y"], d["episode"], AT[PITCH]
                    if label == "plain":
                        f = Fit(X, None, y, e)
                    elif label == "fixed start":
                        f = Fit(X, Z, y, e)
                        keep[n, cut, w] = f
                    elif label == "alone":
                        f, i = Fit(X[:, [AT[PITCH]]], Z, y, e), 0
                    elif label == "to 4w" and 4 * w <= 400:
                        d = windows(s, w, upto, ahead=4)
                        f = Fit(d["X"][:, OTHERS], held(d["state"]), d["far"], d["episode"])
                    elif label == "after":
                        d = windows(s, w, upto, ahead=2)
                        end = s["state"][d["first"] + w, SPEED]
                        f = Fit(d["X"][:, OTHERS], np.c_[held(d["state"]), end, end**2], d["far"] - d["y"], d["episode"])
                    elif label in ("up", "down (-pitch)"):
                        p = X[:, AT[PITCH]]
                        up = label == "up"
                        f, i = Fit(np.c_[np.maximum(p, 0) if up else np.maximum(-p, 0), np.maximum(-p, 0) if up else np.maximum(p, 0), np.delete(X, AT[PITCH], 1)], Z, y, e), 0
                    line.append(show(f.b[i], f.width[i]))
                if label in ("plain", "fixed start") or cut in (26, 100):
                    print(f"   {n:7} {cut:3}k {label:14}", " ".join(f"w{w}:{x}" for w, x in zip(WINDOWS, line)))
    print("   caused by the random actions: all together, pitch alone (strength: correlation of predicted with real pitch change)")
    for n in lives:
        for w in (3, 10):
            (a, sa, b, sb), r = caused(streams[n], w)
            print(f"   {n:7} w{w:<3} {show(a, sa)} {show(b, sb)}  strength {r:.2f}")

    print(f"\n   all coordinates, fixed start, w {MAIN}, at 26k and 100k")
    for n in lives:
        for cut in (26, 100):
            f = keep[n, cut, MAIN]
            print(f"   {n:7} {cut:3}k", " ".join(f"{i}:{show(f.b[j], f.width[j])}" for j, i in enumerate(OTHERS)))

    print("\n   20 random phases of 26k, fixed start: share with +pitch above 0, beyond 2 widths above / below 0; mean, scatter over seeds against mean width; seed 1 is the lives' own")
    for w in WINDOWS:
        fits = [main_fit(streams[f"random {i}"], w, 26000) for i in range(1, 21)]
        for label, i in (("pitch", PITCH), ("height", HEIGHT)):
            b, sd = np.array([(f.b[AT[i]], f.width[AT[i]]) for f in fits]).T
            print(f"   w{w:<3} {label:6} >0 {(b > 0).mean():.2f}  beyond {(b > 2 * sd).mean():.2f}/{(b < -2 * sd).mean():.2f}  mean {b.mean():+.2f}  scatter {b.std(ddof=1):.2f}  width {sd.mean():.2f}  seed 1 {show(b[0], sd[0])}")
        if w == MAIN:
            ranks = [rank(signed(f.b) * np.tile(streams[f"random {i}"]["free"], 2)) for i, f in enumerate(fits, 1)]
            free = [rank(np.tile(streams[f"random {i}"]["free"], 2)) for i in range(1, 21)]
    print("   rank of +pitch by b f over the 20 phases:", ranks, "\n   by f alone:", free)
    print("   how many random steps are needed: the 20 phases joined, first N k of them, w 30:", end=" ")
    joined = {k: np.concatenate([streams[f"random {i}"][k] for i in range(1, 21)]) for k in ("state", "change", "pay", "bad", "action")} | {"reach": streams["random 1"]["reach"]}
    for N in (26, 52, 104, 208, 520):
        f = main_fit(joined, MAIN, N * 1000)
        print(f"{N}k {show(f.b[AT[PITCH]], f.width[AT[PITCH]])}", end="  ")

    print("\n\n2. WORTH = b f, rank of +pitch of 32 (f alone gives a tie with -pitch); first three; the paid coordinate apart: b of speed's own change x f")
    for n in lives:
        s = streams[n]
        for cut in CUTS:
            f = keep[n, cut, MAIN]
            worth = signed(f.b) * np.tile(s["free"], 2)
            order = [k for k in np.argsort(-worth) if k % 17 != SPEED][:3]
            d = windows(s, MAIN, s["random"] if cut == 26 else cut * 1000)
            v = Fit(d["X"][:, [SPEED]], held(d["state"]), d["y"], d["episode"])
            print(f"   {n:7} {cut:3}k rank {rank(worth):4}  first " + ", ".join(f"{data.WANTS[k]} {worth[k]:+.2f}" for k in order) + f"   height {show(f.b[0], f.width[0])}   speed {show(v.b[0], v.width[0])} x f {s['free'][SPEED]:.3f} = {v.b[0] * s['free'][SPEED]:+.2f}")

    print("\n   In the lives: rank of +pitch by change reached c, by b c with b from the life's own stretches, by b c with b from the lives' own random phase; b of pitch from the stretches; paid coordinate: b c of +speed against the best other")
    courses = {n: Course(NAME[n], Path("/var/tmp/practice_critic")) for n in ORDER}
    b0, table = signed(main_fit(streams["random 1"], MAIN, 26000).b), []
    for n in ORDER:
        d, course = life_rows(NAME[n]), courses[n]
        pays = first_pay(None, n)
        times = [50, 75, 100] + ([pays[0] - 50, pays[0] - 20] if pays else [150, 200])
        line = []
        for j, t in enumerate(times):
            if t > data.LAST[NAME[n]]:
                line.append("-")
                continue
            c = np.maximum([course.life.recent(k, t)[1] for k in range(PAY)], 0) / 100
            f = stretches(d, t, None)
            own = signed(f.b) * c
            r = rank(c), rank(own), rank(b0 * c)
            m = (d["t"] <= t) & (d["steps"] >= 0.01)
            v = Fit((d["change"][m] / d["steps"][m, None] / 100)[:, [SPEED]], np.c_[d["before"][m]], d["rate"][m], d["t"][m].astype(int), d["steps"][m])
            line.append(f"{t:.0f}k {r[0]:g}/{r[1]:g}/{r[2]:g} b {show(f.b[AT[PITCH]], f.width[AT[PITCH]])} v {v.b[0] * c[SPEED]:+.2f}|{np.delete(own, [SPEED, SPEED + 17]).max():+.2f}")
            table.append((n, j, *r, f.b[AT[PITCH]], f.width[AT[PITCH]]))
        print(f"   {n:12}", "  ".join(line))
    for j, label in enumerate(("50k", "75k", "100k", "50k before pay or 150k", "20k before pay or 200k")):
        a = np.array([x[2:] for x in table if x[1] == j])
        print(f"   mean rank at {label:24} c {a[:, 0].mean():5.1f}   b c own {a[:, 1].mean():5.1f}   b c random phase {a[:, 2].mean():5.1f}   first: {(a[:, 0] == 1).sum()}/{(a[:, 1] == 1).sum()}/{(a[:, 2] == 1).sum()} of {len(a)}   b>0 in {(a[:, 3] > 0).sum()}, beyond {(a[:, 3] > 2 * a[:, 4]).sum()}")

    print("\n3. TRAPS. Nulls, w 30, fixed start: real b; middle 95% with the changes of another episode; with signs flipped by episode")
    rng = np.random.default_rng(1)
    for n in lives:
        for cut in (26, 100):
            s = streams[n]
            d = windows(s, MAIN, s["random"] if cut == 26 else cut * 1000)
            count = np.bincount(d["episode"])
            full = np.flatnonzero(count == count.max())
            m = np.isin(d["episode"], full)
            X, Z, y, e = d["X"][m][:, OTHERS], held(d["state"][m]), d["y"][m], d["episode"][m]
            blocks = X.reshape(len(full), count.max(), -1)
            i = AT[PITCH]
            shuffled = [Fit(blocks[rng.permutation(len(full))].reshape(X.shape), Z, y, e).b[i] for _ in range(200)]
            flipped = [Fit((blocks * rng.choice([-1, 1], (len(full), 1, 1))).reshape(X.shape), Z, y, e).b[i] for _ in range(200)]
            print(f"   {n:7} {cut:3}k real {Fit(X, Z, y, e).b[i]:+.2f}  shuffled {np.quantile(shuffled, .025):+.2f}..{np.quantile(shuffled, .975):+.2f}  flipped {np.quantile(flipped, .025):+.2f}..{np.quantile(flipped, .975):+.2f}")
    print("   honest widths: forecast of the next 1k steps from all before (every 5k), share within 1 / 2 widths; scatter of +pitch and of all b over disjoint 5k blocks in widths")
    for n in lives:
        s = streams[n]
        for lo, hi in ((10000, s["random"]), (30000, 100000)):
            z, scat = [], []
            for t in range(lo, hi, 5000):
                a, b = windows(s, MAIN, t), windows(s, MAIN, t + 1000, t)
                mean, sd = Fit(a["X"][:, OTHERS], held(a["state"]), a["y"], a["episode"]).forecast(b["X"][:, OTHERS], held(b["state"]))
                z += list(np.abs(b["y"] - mean) / sd)
            for t in range(lo - 10000 if lo == 10000 else lo, hi - 4999, 5000):
                f = main_fit(s, MAIN, t + 5000, t)
                scat.append((f.b, f.width))
            z, (b, sd) = np.array(z), np.array(scat).transpose(1, 0, 2)
            u = (b - np.average(b, 0, 1 / sd**2)) / sd
            u *= np.sqrt(len(b) / (len(b) - 1))
            print(f"   {n:7} {lo // 1000}-{hi // 1000}k  {(z < 1).mean():.2f} / {(z < 2).mean():.2f}   pitch {np.sqrt((u[:, AT[PITCH]] ** 2).mean()):.2f}   all {np.sqrt((u**2).mean()):.2f}")

    print("\n   TURNS. Saved policies, w 30, windows with pitch over 20 ranges per 1k steps: slope of pay on the change part foreseen by the fit at 100k of past 1 / past 2 / tape, on pitch's part alone; what the windows themselves give: plain, fixed start, alone")
    for run, step in SAVED:
        z = np.load(f"/var/tmp/practice/lives/{run}_{step}.npz")
        flat = lambda x: x.swapaxes(0, 1).reshape(25000, *x.shape[2:]).astype(float)  # noqa: E731
        first = flat(z["life_first"]).astype(bool)
        first[::1000] = False
        s = dict(state=flat(z["life_obs"]), change=flat(z["life_nxt"] - z["life_obs"]), pay=flat(z["life_rew"]), bad=flat(z["life_broke"]).astype(bool) | first, reach=streams["random 1"]["reach"])
        d = windows(s, MAIN, 25000)
        X, Z = d["X"][:, OTHERS], held(d["state"])
        p = X[:, AT[PITCH]]
        for label, m in (("rolling", p > 0.2), ("not", np.abs(p) <= 0.2), ("backward", p < -0.2)):
            if m.sum() < 30:
                print(f"   {run} {step // 1000}k {label:8} {m.sum()} windows")
                continue
            slopes = []
            for n in ("past 1", "past 2", "tape"):
                b = keep[n, 100, MAIN].b
                slopes.append(f"{np.polyfit(X[m] @ b, d['y'][m], 1)[0]:+.2f}/{np.polyfit(p[m] * b[AT[PITCH]], d['y'][m], 1)[0]:+.2f}")
            fits = Fit(X[m], None, d["y"][m], d["episode"][m]), Fit(X[m], Z[m], d["y"][m], d["episode"][m])
            alone = Fit(p[m][:, None], None, d["y"][m], d["episode"][m])
            print(f"   {run} {step // 1000}k {label:8} {m.sum():4} windows, pay {d['y'][m].mean():5.1f}, pitch {p[m].mean() * 100:4.0f}  slopes {'  '.join(slopes)}   itself {show(fits[0].b[AT[PITCH]], fits[0].width[AT[PITCH]])} {show(fits[1].b[AT[PITCH]], fits[1].width[AT[PITCH]])} {show(alone.b[0], alone.width[0])}")
    pickle.dump({k: (f.b, f.width) for k, f in keep.items()}, open(sys.argv[2], "wb"))


if __name__ == "__main__":
    main()
