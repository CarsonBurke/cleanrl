"""The want as a direction out of one linear memory. See WANT.md. usage (repo root): python benchmarks/td7_selves/want.py STREAMS.pkl

Recorded steps only; no model of the moves."""

import pickle
import sys

import numpy as np
import torch
from scipy.optimize import brentq

sys.path[:0] = ["benchmarks/practice_memory", "."]
from steps import MAIN, NAME, ORDER, PITCH, SPEED, Fit, held, life_rows, windows  # noqa: E402

BETAS = (0, 1, 2, 4, 8, 16, 32, 100)
N = 17


def posterior(X, Z, y, episode):
    f = Fit(X, Z, y, episode)
    unit = f.sy / f.scale[: f.n]
    return f.b, f.noise * f.P[: f.n, : f.n] * np.outer(unit, unit), f


def root(M):
    w, V = np.linalg.eigh(M)
    return V * np.sqrt(np.maximum(w, 0)) @ V.T


def pick(m, P, A, beta):
    """The movement on the edge of the body with the largest m.x + beta sqrt(x'Px), as a unit vector, and its coefficients."""
    t = m
    if beta:
        R = root(P)
        l, U = np.linalg.eigh(R @ A @ R)
        g = U.T @ R @ A @ m
        size = lambda k: np.linalg.norm(g / (k - l)) - beta  # noqa: E731
        lo = l[-1] + np.abs(g[-1]) / beta * 0.999 + 1e-15
        k = brentq(size, lo, l[-1] + np.linalg.norm(g) / beta + 1e-12, xtol=1e-16)
        t = m + R @ U @ (g / (k - l))
    x = A @ t
    return x / np.linalg.norm(x), t


def body(s, kind, X):
    F = np.diag(s["free"])
    if kind == "shown":
        return np.cov(X.T)
    if kind == "free":
        return F @ np.cov(X.T) @ F
    a = s["state"][: s["random"]].reshape(-1, 1000, N)[:, 100:]  # net change over 400 steps
    return np.cov(((a[:, 400:] - a[:, :-400]) / s["reach"]).reshape(-1, N).T)


def code(path):
    c = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["nets"]["fixed_encoder"]

    def f(state):
        x = torch.tensor(np.c_[np.sin(state[:, :8]), np.cos(state[:, :8]), state[:, 8:]], dtype=torch.float32)
        for i in (1, 2, 3):
            x = x @ c[f"zs{i}.weight"].T + c[f"zs{i}.bias"]
            x = torch.nn.functional.elu(x) if i < 3 else x / x.abs().mean(-1, keepdim=True)
        return x.double().numpy()

    return f


def context(kind, encoder, state, at):
    """What the coefficient may depend on, centred on the states ``at`` (random phase): the first block is then the coefficient there."""
    if kind == "x alone":
        return lambda s: np.zeros((len(s), 0))
    if kind == "speed":
        g = lambda s: s[:, [SPEED]]  # noqa: E731
    elif kind == "17 levels":
        g = lambda s: np.c_[np.delete(s, PITCH, 1), np.sin(s[:, PITCH])]  # noqa: E731
    else:
        z = encoder(state)
        V = np.linalg.svd(z - z.mean(0), full_matrices=False)[2][:8]
        g = lambda s: encoder(s) @ V.T  # noqa: E731
    c, sd = g(at).mean(0), g(state).std(0)
    return lambda s: (g(s) - c) / sd


def cross(X, C):
    return np.c_[X, (X[:, :, None] * C[:, None, :]).reshape(len(X), -1)]


def cosine(a, b):
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b)


def top_tenth(score, pay, steps):
    o = np.argsort(-score)
    o = o[np.cumsum(steps[o]) <= 0.1 * steps.sum()]
    return np.average(pay[o], weights=steps[o])


def main():
    S = pickle.load(open(sys.argv[1], "rb"))
    phases = [S[f"random {i}"] for i in range(1, 21)]
    W = [windows(s, MAIN, s["random"]) for s in phases]
    fits = [posterior(d["X"], held(d["state"]), d["y"], d["episode"]) for d in W]
    e = np.eye(N)

    print("1. PICKS over 20 random phases. pitch: share of the squared length and in how many phases above .8; sign +; cosine between phases, mean and least; height's share")
    for kind in ("shown", "free", "long"):
        A = [body(s, kind, d["X"]) for s, d in zip(phases, W)]
        for beta in BETAS:
            x = np.array([pick(m, P, a, beta)[0] for (m, P, _), a in zip(fits, A)])
            c = (x @ x.T)[np.triu_indices(20, 1)]
            print(f"   body {kind:5} beta {beta:3}  pitch {(x[:, 1] ** 2).mean():.2f}, {(x[:, 1] ** 2 > 0.8).sum():2} of 20, plus {(x[:, 1] > 0).sum():2}, cosine .7 in {(x[:, 1] > 0.7).sum():2}; between {c.mean():+.2f} {c.min():+.2f}; height {(x[:, 0] ** 2).mean():.2f}; speed {(x[:, 8] ** 2).mean():.2f}")
    m, P, _ = fits[0]
    A = body(phases[0], "free", W[0]["X"])
    print("   phase 1: m", m.round(1), "\n   width", np.sqrt(np.diag(P)).round(2), "\n   pick x", pick(m, P, A, 1)[0].round(2), "\n   freedom", phases[0]["free"].round(2))
    edge = lambda k: np.sqrt(A[k, k])  # noqa: E731
    print("   claim of a pure want at the edge of the body, beta 1:", {n: round(float(s * m[k] * edge(k) + np.sqrt(P[k, k]) * edge(k)), 3) for n, k, s in (("+pitch", 1, 1), ("-pitch", 1, -1), ("+height", 0, 1), ("-height", 0, -1), ("+speed", 8, 1))})
    b0, covariance = m, pick(m, P, body(phases[0], "shown", W[0]["X"]), 0)[0]

    print("\n   LATER PAY in the lives, 100k to 270k: pay per step of the tenth of the stretches that goes furthest, above the mean of all")
    t = pick(m, P, A, 1)[1]
    ways = {"+pitch": e[1], "want t (reward)": t, "t without speed": t * (np.arange(N) != SPEED), "pick x": pick(m, P, A, 1)[0], "covariance (body shown)": covariance, "-pitch": -e[1], "+height": e[0], "-height": -e[0], "+speed": e[8]}
    table, single = [], []
    for n in ORDER:
        d = life_rows(NAME[n])
        k = (d["t"] > 100) & (d["t"] <= 270) & (d["steps"] >= 0.05)
        if d["steps"][k].sum() < 50:
            continue
        x, y, w = d["change"][k] / d["steps"][k, None], d["rate"][k], d["steps"][k]
        mean = np.average(y, weights=w)
        table.append([top_tenth(x @ v, y, w) - mean for v in ways.values()])
        single.append([top_tenth(x @ v, y, w) - mean for v in np.r_[e, -e]])
        print(f"   {n:12} {k.sum():5} stretches, mean {mean:5.2f} ", " ".join(f"{q:+6.2f}" for q in table[-1]))
    T = np.array(table)
    for j, n in enumerate(ways):
        gap = T[:, j] - T[:, 0]
        print(f"   {n:24} {T[:, j].mean():+6.2f}   against +pitch {gap.mean():+.2f} (se {gap.std(ddof=1) / np.sqrt(len(T)):.2f})")
    q = np.array(single).mean(0)
    print("   best single wants, chosen afterwards:", [("+-"[i // N] + str(i % N), round(q[i], 2)) for i in np.argsort(-q)[:5]])

    print("\n2. RICHER X without freezing. At the states of the random phase: coefficient of +pitch (width, the larger of own and by episode); cosine of the pick with that of 26k; at the states of the last 10k steps: coefficient; slope in rolling windows of saved policies")
    rolls = {}
    for run, step in (("v7", 200000), ("v7", 300000), ("v8", 200000), ("v8", 300000)):
        z = np.load(f"/var/tmp/practice/lives/{run}_{step}.npz")
        flat = lambda x: x.swapaxes(0, 1).reshape(25000, *x.shape[2:]).astype(float)  # noqa: E731
        first = flat(z["life_first"]).astype(bool)
        first[::1000] = False
        d = windows(dict(state=flat(z["life_obs"]), change=flat(z["life_nxt"] - z["life_obs"]), pay=flat(z["life_rew"]), bad=flat(z["life_broke"]).astype(bool) | first, reach=phases[0]["reach"]), MAIN, 25000)
        rolls[f"{run} {step // 1000}k"] = {k: v[d["X"][:, 1] > 0.2] for k, v in d.items()}
    encoders = {"tape": code("/var/tmp/infogain/own/fork.pt"), "past 1": code("/var/tmp/infogain/own/fork.pt"), "past 2": code("/var/tmp/infogain/own_p2/fork.pt")}
    for n in ("tape", "past 1", "past 2"):
        s = S[n]
        start = None
        for cut in (26, 50, 75, 100):
            upto = s["random"] if cut == 26 else cut * 1000
            d = windows(s, MAIN, upto)
            rand = d["first"] < s["random"]
            A = body(s, "free", d["X"][rand])
            for kind in ("x alone", "speed", "17 levels", "code"):
                C = context(kind, encoders[n], d["state"], d["state"][rand])
                m, P, f = posterior(cross(d["X"], C(d["state"])), held(d["state"]), d["y"], d["episode"])
                x = pick(m[:N], P[:N, :N], A, 1)[0]
                if kind == "x alone" and cut == 26:
                    start = x
                late = C(d["state"][d["first"] >= upto - 10000]).mean(0)
                there = m[1] + m[N:].reshape(N, -1)[1] @ late
                slopes = [np.polyfit(cross(r["X"], C(r["state"])) @ m, r["y"], 1)[0] for r in rolls.values()]
                print(f"   {n:7}{cut:4}k {kind:10} {m[1]:+6.2f} ({f.width[1]:.2f}){'*' if m[1] > 2 * f.width[1] else ' '} cosine {cosine(x, start):+.2f}   last 10k {there:+7.2f}   slopes", " ".join(f"{q:+.2f}" for q in slopes))

    print("\n3. BETA when the memory is noise (pay of another episode): first pick; within 15 picks +pitch is found, median pick; kinds of picks made before")
    rng = np.random.default_rng(1)
    for kind in ("free", "long", "shown"):
        for beta in BETAS:
            found, seen, firsts = [], [], []
            for i, (s, d) in enumerate(zip(phases, W)):
                turn_in = d["first"] % 1000 // MAIN  # 32 whole windows of every episode
                keep = turn_in < 32
                X, Z, ep = d["X"][keep], held(d["state"][keep]), d["episode"][keep]
                y = d["y"][keep].reshape(-1, 32)[rng.permutation(26)].ravel()
                A = body(s, kind, X)
                pool = [np.concatenate([(q["X"], held(q["state"]), q["y"])[j] for h, q in enumerate(W) if h != i]) for j in range(3)]
                free, hit = np.ones(len(pool[2]), bool), None
                for turn in range(1, 16):
                    m, P, _ = posterior(X, Z, y, ep)
                    x = pick(m, P, A, beta)[0]
                    top = int(np.abs(x).argmax())
                    seen.append("+-"[int(x[top] < 0)] + str(top))
                    if turn == 1:
                        firsts.append(seen[-1])
                    if x[1] > 0.7:
                        hit = turn
                        break
                    go = np.where(free, pool[0] @ x, -np.inf).argsort()[-33:]
                    free[go] = False
                    X, Z, y, ep = np.r_[X, pool[0][go]], np.r_[Z, pool[1][go]], np.r_[y, pool[2][go]], np.r_[ep, np.full(33, ep.max() + 1)]
                found.append(hit)
            got = [h for h in found if h]
            names, n = np.unique(seen, return_counts=True)
            print(f"   body {kind:5} beta {beta:3}  first pick +pitch {firsts.count('+1'):2}, -pitch {firsts.count('-1'):2}, height {sum(q[1:] == '0' for q in firsts):2}; found {len(got):2} of 20, median pick {np.median(got) if got else '-'}; picks", {names[j]: int(n[j]) for j in np.argsort(-n)[:5]})


if __name__ == "__main__":
    main()
