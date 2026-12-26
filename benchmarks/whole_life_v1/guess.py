"""Chance that one draw of a want is a direction that later paid. See DESIGN.md. usage (repo root): python benchmarks/whole_life_v1/guess.py STREAMS.pkl

Recorded steps only. 18 coordinates: 17 changes in ranges under random acting, then pay in its own random range."""

import json
import pickle
import sys
from glob import glob

import numpy as np

sys.path[:0] = ["benchmarks/practice_course", "benchmarks/practice_memory", "benchmarks/td7_selves", "."]
from forecast import Life  # noqa: E402
from steps import NAME, ORDER, PITCH, SPEED, data, held, life_rows, windows  # noqa: E402
from tables import first_pay  # noqa: E402
from want import posterior  # noqa: E402

PAYS, KAPPA, DRAWS = 17, (0, 1, 2, 2.8, 6), 4000
TAKERS = ("v3_full", "v5", "v7", "v8", "v11", "fixedshare")


def pay_reach(s):
    c = s["pay"][: s["random"]].reshape(-1, 1000).cumsum(1)
    return (np.maximum(c.max(1), 0) - np.minimum(c.min(1), 0)).max()


def spread(s, lag, skip=100):
    """Covariance of the change over ``lag`` steps of all 18 coordinates, past the fall from the start pose."""
    n = s["random"]
    state = s["state"][:n].reshape(-1, 1000, 17) / s["reach"]
    pay = s["pay"][:n].reshape(-1, 1000).cumsum(1) / pay_reach(s)
    before = np.c_[np.zeros(len(pay)), pay[:, :-1]]  # pay collected until this state
    a = np.concatenate([state, before[..., None]], -1)[:, skip:]
    return np.cov((a[:, lag:] - a[:, :-lag]).reshape(-1, 18).T)


def freedom(s, unit):
    pay = s["pay"][: s["random"]].reshape(-1, 1000).cumsum(1)[:, 100:]
    short, long = (((pay[:, k:] - pay[:, :-k]) ** 2).mean() for k in (50, 400))
    return np.diag(np.r_[s["free"], np.clip(1 - short / long, 1e-3, 0.999)])


def behaviours(short, unit):
    """What each kind of self did per 1000 steps after rolling first paid: change of 18 coordinates in ranges, pay per step."""
    name = NAME[short]
    d = life_rows(name)
    rows = [json.loads(x) for x in open(f"{glob(f'runs/HalfCheetah-v4__td7_{name}__1__*')[0]}/stretches.jsonl")]
    rows = [r for r in rows if r["step"] / 1000 <= data.LAST[name]]
    angle = np.array([np.arctan2(abs(r["want"][1]), r["want"][0]) if r["ray"] is None else 0 for r in rows])
    label = np.where(d["want"] >= 0, d["want"].astype(float), 100 + d["ray"] + 0.1 * np.clip(angle // (np.pi / 6), 0, 2))
    since, steps, pay = first_pay(None, short)[0], d["steps"], d["steps"] * d["rate"] * 1000
    out = []
    for k in np.unique(label):
        m = (label == k) & (d["t"] > since)
        n = steps[m].sum()
        if n >= 1.5:
            out.append((k, n, np.r_[d["change"][m].sum(0), pay[m].sum() / unit] / n, pay[m].sum() / n / 1000))
    return out


def growing(short, unit):
    """Selves recorded between the first sustained turning of bare +pitch and the time it paid; those that do not turn from all lives in the same span."""
    pays, life = first_pay(None, short)[0], Life(NAME[short])
    moves = next(t for t in np.arange(40, pays, 1) if life.own(PITCH, t) >= 1 and life.recent(PITCH, t)[1] > 20)
    X, y = [], []
    for n in ORDER:
        d = life_rows(NAME[n])
        for k in np.unique(d["want"][d["want"] >= 0]):
            m = (d["want"] == k) & (d["t"] > moves) & (d["t"] <= pays)
            s = d["steps"][m].sum()
            if s >= 1.0:
                x = np.r_[d["change"][m].sum(0), (d["rate"] * d["steps"])[m].sum() * 1000 / unit] / s
                if n == short or abs(x[PITCH]) <= 20:
                    X.append(x), y.append(x[PAYS] * unit / 1000)
    X = np.array(X)
    return X, X[:, PITCH] > 20, moves, pays, np.array(y)


def draws(rng, S, theta, kappa):
    w, V = np.linalg.eigh(S)
    z = rng.standard_normal((DRAWS, len(S))) * np.sqrt(np.maximum(w, 0)) @ V.T
    return z + kappa * S @ theta / np.sqrt(theta @ S @ theta)


def main():
    streams = pickle.load(open(sys.argv[1], "rb"))
    phases = [streams[f"random {i}"] for i in range(1, 21)]
    unit = pay_reach(phases[0])
    print("range of pay under random acting", unit.round(1), " reach of pitch (rad)", phases[0]["reach"][PITCH].round(2), " freedom of pay by phase", [freedom(s, unit)[17, 17].round(2) for s in phases[:5]])

    lives = {}
    print("\nBEHAVIOURS after rolling first paid: per life, how many kinds; the pay self and the kinds that turn (over 20 ranges per 1k); 100+k.a: a mixture of want k with pay, a = 0 mostly pay, 2 mostly the want")
    for n in TAKERS:
        b = behaviours(n, unit)
        level = next(x[3] for x in b if x[0] == data.PAY)
        X, y = np.array([x[2] for x in b]), np.array([x[3] for x in b])
        rolls = (X[:, PITCH] > 20) & (y >= 0.9 * level)
        lives[n] = X, rolls
        print(f"   {n:11} {len(b)} kinds, pay self {level:.1f} per step at {next(x[2][PITCH] for x in b if x[0] == data.PAY):.0f} ranges of pitch; pays and rolls {rolls.sum()}; rolls {(X[:, PITCH] > 20).sum()}; backward {(X[:, PITCH] < -20).sum()}")
        print("      " + ", ".join(f"{x[0]:g}:{x[2][PITCH]:.0f}/{x[3]:.1f}" for x in b if x[2][PITCH] > 20 or x[0] in (1, 18)))
        other = np.delete(X, [PITCH, PAYS], 1)
        print(f"      largest change of any other coordinate {np.abs(other).max():.1f} ranges per 1k steps (median over kinds of the largest {np.median(np.abs(other).max(1)):.1f}); pay {X[:, PAYS].max():.0f}")

    young = {}
    print("\nBEHAVIOURS while rolling grew: span, selves, those that turn: pitch/pay; best pay of one that does not")
    for n in TAKERS:
        X, rolls, moves, pays, y = growing(n, unit)
        young[n] = X, rolls
        print(f"   {n:11} {moves:.0f} to {pays:.0f}k  {len(X)} selves, turning " + ", ".join(f"{p:.0f}/{q:.1f}" for p, q in zip(X[rolls, PITCH], y[rolls])) + f"; best other {y[~rolls].max():.1f}; price per 100 ranges at which turning is worth as much as that: " + ", ".join(f"{(y[~rolls].max() - q) / p * 100:.1f}" for p, q in zip(X[rolls, PITCH], y[rolls])) + f"; most backward {X[:, PITCH].min():.0f}")

    rng = np.random.default_rng(1)
    e = np.eye(18)
    step = np.sqrt(np.mean([np.r_[((s["change"][: s["random"]] / s["reach"]) ** 2).mean(0), (s["pay"][: s["random"]] ** 2).mean() / pay_reach(s) ** 2] for s in phases], 0))
    print("\nCHANCE THAT A DRAW PAID, mean over 20 phases (least phase). P1 cosine .7 with +pitch among the 17; P1p the same and pay not weighted below 0; P2 largest movement is +pitch; P3 its answer rolls and pays (mean over lives; least life), in ranges / with z as a weight per typical step, as v8 reads wants")
    for base in ("even, ranges", "even, steps", "S30", "S400", "F S30 F", "S400, step units"):
        for tilt in ("theta", "theta without speed", "pay"):
            for kappa in KAPPA if tilt == "theta" else (2.8, 6):
                got = []
                for s in phases:
                    d = windows(s, 30, s["random"])
                    m = posterior(d["X"], held(d["state"]), d["y"], d["episode"])[0]
                    theta = np.r_[m, 0.0]
                    if tilt == "theta without speed":
                        theta[SPEED] = 0
                    if tilt == "pay":
                        theta = e[PAYS]
                    S = {"even, ranges": np.eye(18), "even, steps": np.diag(step**2), "S30": spread(s, 30, 0), "S400": spread(s, 400), "S400, step units": spread(s, 400), "F S30 F": None}[base]
                    if S is None:
                        F = freedom(s, unit)
                        S = F @ spread(s, 30, 0) @ F
                    z = draws(rng, S, theta, kappa)
                    if base == "S400, step units":
                        z = z / step
                    move = z[:, :17]
                    near = move[:, PITCH] / np.linalg.norm(move, axis=1) >= 0.7
                    first = (np.abs(move).argmax(1) == PITCH) & (move[:, PITCH] > 0)
                    p3 = [[rolls[(w @ X.T).argmax(1)].mean() for X, rolls in lives.values()] for w in (z, z / step)]
                    p4 = [[rolls[(w @ X.T).argmax(1)].mean() for X, rolls in young.values()] for w in (z, z / step)]
                    got.append(np.r_[near.mean(), (near & (z[:, PAYS] >= 0)).mean(), first.mean(), p3[0], p3[1], p4[0], p4[1]])
                g, L = np.array(got), len(lives)
                a, b = g[:, 3 : 3 + L].mean(0), g[:, 3 + L : 3 + 2 * L].mean(0)
                c, h = g[:, 3 + 2 * L : 3 + 3 * L].mean(0), g[:, 3 + 3 * L :].mean(0)
                print(f"   {base:17} {tilt:20} {kappa:3}  P1 {g[:, 0].mean():.3f} ({g[:, 0].min():.3f}; over .03 in {(g[:, 0] > 0.03).sum():2})  P1p {g[:, 1].mean():.3f}  P2 {g[:, 2].mean():.3f}  P3 {a.mean():.2f} ({a.min():.2f}) / {b.mean():.2f} ({b.min():.2f})  P4 {c.mean():.2f} ({c.min():.2f}) / {h.mean():.2f} ({h.min():.2f})")

    print("\nHOW MUCH IS KNOWN about each want: lives (of 6) in which it got 1.5k / 10k own bare steps before the cut")
    own = np.array([[data.load(NAME[n])["steps"][data.load(NAME[n])["want"] == k].sum() for k in range(34)] for n in TAKERS])
    print("   10k or more:", {data.WANTS[k]: int((own[:, k] >= 10).sum()) for k in range(34) if (own[:, k] >= 10).any()})
    print("   never 1.5k in any life:", [data.WANTS[k] for k in range(34) if not (own[:, k] >= 1.5).any()], " never 5k:", sum(not (own[:, k] >= 5).any() for k in range(34)))
    print("   if 'unknown' = never 10k in any life: share of the 34 that paid is between", 1 / 34, "and", (1 + sum(not (own[:, k] >= 10).any() for k in range(34))) / 34)


if __name__ == "__main__":
    main()
