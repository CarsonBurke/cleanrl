"""Is what becoming surer is worth one function over scales? See SCALES.md, written before this ran. usage (repo root): python benchmarks/whole_life_v1/scales.py law|lives [moved|meant]"""

import glob
import json
import pickle
import sys

import numpy as np
import torch
from scipy.stats import rankdata

sys.path[:0] = ["benchmarks/practice_memory", "benchmarks/practice_course", "."]
import data  # noqa: E402
import steps as _steps  # noqa: E402,F401  (adds the cut of v11)
from forecast import Life  # noqa: E402

data.LAST["practice_value_v11_fine"], data.SHORT["practice_value_v11_fine"] = 500, "v11_fine"
NAMES = dict(v3_full="practice_value_v3_full", v5="practice_value_v5", v7="practice_value_v7", v8="practice_value_v8", v11="practice_value_v11", v11_fine="practice_value_v11_fine",
             v1="practice_value_v1", v1_pitchenc="practice_value_v1_pitchenc", v4="practice_value_v4", fixedshare="practice_control_v1_fixedshare")
TAPE, REBUILT = "runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/life.f32", "/var/tmp/practice/roll/start.full"
PITCH, RANDOM, PIECE, EARLY = 1, 26000, 25, 100000
SHORT, LONG = (100, 300, 1000, 3000), (10000, 30000, 100000)
KERNEL, COVER, MOST = dict(moved=0.35, meant=0.25), dict(moved=0.5, meant=0.4), 24
FEATURES = ("unsure", "shrank", "moved", "surprise", "trend", "reached")
F, WITHOUT, TREND, REACHED = (0, 1, 2, 3), (2, 3), (4,), (5,)


# -- lives as rows of (end, steps, change in random units, pay per step, key)
def random_units():
    """sd of the net change of random acting over s steps, by sensor, in ranges."""
    s = pickle.load(open("/var/tmp/practice_memory/streams.pkl", "rb"))["random 1"]
    c = (s["change"][:RANDOM] / s["reach"]).reshape(26, 1000, 17).cumsum(1)
    at = np.array([1, 2, 4, 8, 16, 25, 50, 100, 200, 400, 800])
    sd = np.array([(c[:, a:] - c[:, :-a]).reshape(-1, 17).std(0) for a in at])
    return s["reach"], lambda steps: np.array([np.interp(np.log(steps), np.log(at), sd[:, i]) for i in range(17)]).T


def moved(z):
    return z / np.sqrt(4 * 17 + (z**2).sum(1, keepdims=True))


def stretch_life(name, unit):
    rows = [json.loads(x) for x in open(glob.glob(f"runs/HalfCheetah-v4__td7_{NAMES[name]}__1__*")[0] + "/stretches.jsonl")]
    rows = [r for r in rows if r["step"] <= data.LAST[NAMES[name]] * 1000]
    steps = np.array([r["steps"] for r in rows], float)
    z = np.array([r["change"] for r in rows]) / unit(steps)
    want = np.zeros((len(rows), 18))
    for i, r in enumerate(rows):
        want[i, 0], want[i, 1 + r["coord"]] = r["want"]
    return dict(end=np.array([r["step"] for r in rows], float), steps=steps, z=z, pay=np.array([r["pay"] for r in rows]) / steps, want=want)


def step_life(name, reach, unit):
    if name == "tape":
        x = np.fromfile(TAPE, np.float32).reshape(-1, 44)[: EARLY + RANDOM]
        turn = np.arctan2(x[:, 40], x[:, 41]) - np.arctan2(x[:, 16], x[:, 17])
        other = x[:, 24:40] - x[:, :16]
        change, pay = np.c_[other[:, :1], (turn + np.pi) % (2 * np.pi) - np.pi, other[:, 1:]], x[:, 42]
    else:
        x = torch.load(REBUILT, map_location="cpu", weights_only=False, mmap=True)["storage"][: EARLY + RANDOM].numpy()
        change, pay = x[:, 56:73], x[:, 73]
    n = len(pay) // PIECE
    steps = np.full(n, float(PIECE))
    z = (change[: n * PIECE] / reach).reshape(n, PIECE, 17).sum(1) / unit(steps)
    d = dict(end=(np.arange(n) + 1.0) * PIECE, steps=steps, z=z, pay=pay[: n * PIECE].reshape(n, PIECE).mean(1), want=None)
    keep = d["end"] > RANDOM
    return {k: v if v is None else v[keep] for k, v in d.items()}


def law(d, seed):
    """Pay by a law without a scale: a (own steps)^.5 near each of 40 points of what was lived, a third of them with a = 0; noise as recorded."""
    rng = np.random.default_rng(seed)
    key = d["want"] if d["want"] is not None else moved(d["z"])
    h = KERNEL["meant" if d["want"] is not None else "moved"]
    at = key[cover(key, 0.4, 40)]
    K = np.exp(-((key[:, None] - at) ** 2).sum(2) / (2 * h * h)) + 1e-9
    a = np.abs(rng.standard_normal(len(at))) * (rng.random(len(at)) > 1 / 3)
    own = np.cumsum(K * d["steps"][:, None], 0)
    noise = np.median(np.abs(np.diff(d["pay"]))) / 0.95
    pay = (K / K.sum(1, keepdims=True) * a * np.sqrt(own / 1000)).sum(1) + noise * rng.standard_normal(len(key))
    return {**d, "pay": pay}


# -- events
def cover(key, radius, most):
    """Farthest point first, from the point nearest the mean."""
    got = [int(((key - key.mean(0)) ** 2).sum(1).argmin())]
    far = ((key - key[got[0]]) ** 2).sum(1)
    while len(got) < most and far.max() > radius**2:
        got.append(int(far.argmax()))
        far = np.minimum(far, ((key - key[got[-1]]) ** 2).sum(1))
    return got


def events(d, kind, W, upto, every):
    """Rows (time, is +pitch, weight, six features, outcome) over behaviours and times."""
    key = moved(d["z"]) if kind == "moved" else d["want"]
    pitch = np.eye(key.shape[1])[PITCH + (kind == "meant")]
    mid, s, z, pay, h = d["end"] - d["steps"] / 2, d["steps"], d["z"], d["pay"], KERNEL[kind]
    out = []
    for t in np.arange(RANDOM + W, upto - W + 1, every):
        i, j, k = np.searchsorted(mid, (t - W, t, t + W))
        if j - i < 2 or k <= j:
            continue
        Q = key[i:j][cover(key[i:j], COVER[kind], MOST)]
        Q = np.r_[Q[((Q - pitch) ** 2).sum(1) > COVER[kind] ** 2 / 4], pitch[None]]
        w = np.exp(-((Q[:, None] - key[None, :k]) ** 2).sum(2) / (2 * h * h)) * s[:k]
        was, now, then = w[:, :i], w[:, i:j], w[:, j:]
        N, n, m = was.sum(1), now.sum(1), then.sum(1)
        ok = (n >= 0.01 * W) & (m >= 0.01 * W)
        mean = lambda w, x, total: w @ x / np.maximum(total, 1e-9)[(...,) + (None,) * (x.ndim - 1)]  # noqa: E731
        p = mean(now, pay[i:j], n)
        part = np.minimum(((mid[i:j] - (t - W)) / W * 8).astype(int), 7)
        mass = np.stack([now[:, part == b].sum(1) for b in range(8)], 1)
        level = np.stack([now[:, part == b] @ pay[i:j][part == b] for b in range(8)], 1) / np.maximum(mass, 1e-9)
        count = n**2 / np.maximum((mass**2).sum(1), 1e-9)  # parts it was really lived in
        var = (mass * (level - p[:, None]) ** 2).sum(1) / np.maximum(n, 1e-9)
        ok &= np.isfinite(p)
        many = ok & (count >= 2)
        if ok.sum() < 3 or not many.any():
            continue
        S = np.sqrt((count * var + 2 * np.median(var[many])) / (count + 2)) + 1e-3
        k0 = 0.05 * W
        recent = np.average(pay[max(0, i - (j - i)):i], weights=s[max(0, i - (j - i)):i]) if i else p[ok].mean()
        before = (was @ pay[:i] + k0 * recent) / (N + k0)
        x, x0 = mean(now, z[i:j], n), was @ z[:i] / (N + k0)[:, None]
        half = mid[i:j] > t - W / 2
        a, b = now[:, ~half].sum(1), now[:, half].sum(1)
        trend = np.where((a > 0.002 * W) & (b > 0.002 * W), now[:, half] @ pay[i:j][half] / np.maximum(b, 1e-9) - now[:, ~half] @ pay[i:j][~half] / np.maximum(a, 1e-9), 0)
        f = np.stack([-np.log((N + k0) / W), np.log((N + n + k0) / (N + k0)), np.log1p(np.linalg.norm(x - x0, axis=1)), np.arcsinh((p - before) / S), np.arcsinh(trend / S), np.log1p(np.linalg.norm(x, axis=1))], 1)
        y = np.arcsinh((mean(then, pay[j:k], m) - p) / S)
        weight = 2 / (1 / n + 1 / np.maximum(m, 1e-9)) / W
        out.append(np.c_[np.full(ok.sum(), t), np.arange(len(Q))[ok] == len(Q) - 1, weight[ok], f[ok], y[ok]])
    return np.concatenate(out) if out else np.zeros((0, 10))


# -- the function
def terms(x):
    i, j = np.triu_indices(x.shape[1])
    return np.c_[x, x[:, i] * x[:, j]]


def centred(v, t, w):
    """v less its weighted mean at the same time."""
    _, g = np.unique(t, return_inverse=True)
    total = np.bincount(g, w)
    return v - np.stack([np.bincount(g, w * c) / total for c in v.T], 1)[g]


class Function:
    def __init__(self, tables, use):
        x = np.concatenate([e[:, 3:9][:, use] for e in tables])
        self.use, self.low, self.high = use, *np.percentile(x, (1, 99), 0)
        self.mean, self.sd = x.mean(0), x.std(0) + 1e-9
        G, r = 0, 0
        for e in tables:
            w = e[:, 2] / e[:, 2].sum()
            X, y = centred(self.read(e), e[:, 0], w), centred(e[:, 9:], e[:, 0], w)[:, 0]
            G, r = G + (X * w[:, None]).T @ X, r + (X * w[:, None]).T @ y
        self.b = np.linalg.solve(G + 0.01 * len(tables) * np.eye(len(G)), r)

    def read(self, e):
        return terms((np.clip(e[:, 3:9][:, self.use], self.low, self.high) - self.mean) / self.sd)

    def __call__(self, e):
        return self.read(e) @ self.b


def score(f, e):
    """Mean rank correlation over behaviours at one time; share of squared error taken away, both less the means at that time."""
    r, sse, sst = [], 0.0, 0.0
    for t in np.unique(e[:, 0]):
        m = e[:, 0] == t
        if m.sum() < 4:
            continue
        a, b = rankdata(f[m]), rankdata(e[m, 9])
        a, b = a - a.mean(), b - b.mean()
        r.append(a @ b / np.sqrt((a @ a) * (b @ b)) if a.any() and b.any() else 0.0)
        u, v = f[m] - f[m].mean(), e[m, 9] - e[m, 9].mean()
        sse, sst = sse + ((v - u) ** 2).sum(), sst + (v * v).sum()
    return (np.mean(r), 1 - sse / sst) if r else (np.nan, np.nan)


def place(f, e, lo, hi):
    """Mean place of +pitch among the behaviours, 1 highest, over times in (lo, hi]."""
    out = []
    for t in np.unique(e[:, 0]):
        m = e[:, 0] == t
        if lo < t <= hi and e[m, 1].any():
            v, p = f[m], f[m][e[m, 1] == 1][0]
            out.append(((v < p).sum() + 0.5 * ((v == p).sum() - 1)) / (len(v) - 1))
    return np.mean(out) if out else np.nan


def show(x):
    x = np.array(x, float)
    x = x[np.isfinite(x)]
    return f"{x.mean():+.3f} ({x.std(ddof=1) / np.sqrt(len(x)):.3f})" if len(x) > 1 else "-"


def main(world, kind):
    reach, unit = random_units()
    lives = {n: stretch_life(n, unit) for n in NAMES}
    steps = {} if kind == "meant" else {n: step_life(n, reach, unit) for n in ("tape", "rebuilt")}
    if world == "law":
        lives, steps = ({n: law(d, i + o) for i, (n, d) in enumerate(q.items())} for q, o in ((lives, 0), (steps, 100)))
    early = {}  # (life, W) -> events
    for n, d in {**lives, **steps}.items():
        for W in SHORT:
            if n in lives and W < 1000:
                continue
            e = events(d, kind, W, EARLY, max(W / 2, 100))
            if len(e) > 50:
                early[n, W] = e
    late = {(n, W): events(d, kind, W, d["end"][-1], {10000: 5000, 30000: 10000, 100000: 20000}[W]) for n, d in lives.items() for W in LONG}
    print(f"world {world}, behaviour as {kind}. events for the fit", {f"{n} {W}": len(e) for (n, W), e in early.items()})
    print("events at long windows (times)", {f"{n} {W // 1000}k": f"{len(e)} ({len(np.unique(e[:, 0]))})" for (n, W), e in late.items()})
    paid = {}
    for n in lives:
        life = Life(NAMES[n])
        paid[n] = next((t for t in np.arange(40, life.last + 0.1, 5) if (q := life.window(PITCH, t - 20, t))[0] >= 1 and q[1] >= 0.9 * life.level(t)), None)
    print("pitch paid from (k)", paid)
    same = lambda a, b: a == b or {a, b} == {"rebuilt", "v11_fine"}  # noqa: E731
    makers = dict(function=F, without=WITHOUT, trend=TREND, reached=REACHED)
    fits = {n: {k: Function([e for (o, _), e in early.items() if not same(o, n)], use) for k, use in makers.items()} for n in lives}
    whole = Function(list(early.values()), F)
    print("the function, fitted on all: per sd of the input:", dict(zip(("unsure", "shrank", "moved", "surprise"), whole.b[:4].round(3))), "range of the fit", np.c_[whole.low, whole.high].round(1).tolist())
    print("range at 30k", [np.percentile(np.concatenate([late[n, 30000] for n in lives])[:, 3 + i], (5, 95)).round(1).tolist() for i in F])
    print("\nin sample, short windows: rank correlation of function, without 1 and 2, trend, reached (life left out)")
    for W in SHORT:
        have = [n for n in {**lives, **steps} if (n, W) in early]
        if have:
            f = {n: fits.get(n) or {k: Function([e for (o, _), e in early.items() if not same(o, n)], use) for k, use in makers.items()} for n in have}
            print(f"   {W:6}", {k: show([score(f[n][k](early[n, W]), early[n, W])[0] for n in have]) for k in makers}, "lives", len(have))
    for W in LONG:
        R, E, P = {}, {}, {}
        for n in lives:
            e = late[n, W]
            if not len(e):
                continue
            s = {k: fits[n][k](e) for k in makers}
            s["trend as it is"], s["reached as it is"] = e[:, 7], e[:, 8]
            s["ceiling"] = Function([late[o, W] for o in lives if o != n and len(late[o, W])], F)(e)
            own = [x for (o, _), x in early.items() if same(o, n)]
            s["own life only"] = Function(own, F)(e) if own else np.full(len(e), np.nan)
            for k, v in s.items():
                a, b = score(v, e) if np.isfinite(v).all() else (np.nan, np.nan)
                R.setdefault(k, []).append(a), E.setdefault(k, []).append(b)
                if paid[n]:
                    P.setdefault(k, []).append(place(v, e, paid[n] * 1000 - 100000, paid[n] * 1000))
            if paid[n]:
                P.setdefault("what came", []).append(place(e[:, 9], e, paid[n] * 1000 - 100000, paid[n] * 1000))
        print(f"\nW {W // 1000}k: rank correlation, mean over lives (se) | squared error taken away against no change | place of +pitch in the 100k before it paid, 1 highest")
        for k in (*R, "what came"):
            print(f"   {k:17} {show(R[k]) if k in R else '-':18} {np.round(R[k], 2).tolist() if k in R else ''} | {show(E[k]) if k in E and 'as it is' not in k else '-'} | {show(P[k])} {np.round(P[k], 2).tolist()}")
        for k in ("without", "trend", "reached", "trend as it is", "reached as it is"):
            print(f"   function less {k}: {show(np.array(R['function']) - np.array(R[k]))}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "moved")
