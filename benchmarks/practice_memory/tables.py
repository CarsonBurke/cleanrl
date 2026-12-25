"""Tables of memory.py. usage (repo root): python benchmarks/practice_memory/tables.py OUT.pkl"""

import pickle
import sys

import numpy as np

sys.path.insert(0, "benchmarks/practice_memory")
from memory import CENTRE, NAMES, PAY, SD, START, VARIANTS, score  # noqa: E402

MODELS = ["held", "held and entry", "separate", "shared", "no change", "no freedom", "pay alone", "with claim", "fresh write"]
ORDER = ["v3", "v3_full", "v3_pitchenc", "v5", "v7", "v8", "v11", "fixedshare", "v1", "v1_pitchenc", "v4"]
PITCH, FIRST = 1, {}


def table(out, key, keep, title):
    print(f"\n{title}\n{'model':15} {'nats':>7} {'over held':>9} {'lives':>6} {'over sep.':>9} {'lives':>6} {'1 width':>8} {'2 widths':>8} {'abs err':>8} {'bias':>7}")
    res = {}
    for name in ORDER:
        rows = [r for r in out[name][key] if keep(r)]
        for v in MODELS:
            if rows and v in rows[0][5]:
                m, sd, df = np.array([r[5][v] for r in rows]).T
                y = np.array([r[4] for r in rows])
                z = np.abs(y - m) / sd
                res.setdefault(v, {})[name] = score(m, sd, df, y)[0].mean(), (z < 1).mean(), (z < 2).mean(), np.abs(y - m).mean(), (y - m).mean()
    for v, by in res.items():
        a = np.array([by[n] for n in by])
        h, s = (np.array([res[o][n][0] for n in by]) for o in ("held", "separate"))
        print(f"{v:15} {a[:, 0].mean():7.2f} {(a[:, 0] - h).mean():9.2f} {(a[:, 0] > h).sum():3}/{len(a):<2} {(a[:, 0] - s).mean():9.2f} {(a[:, 0] > s).sum():3}/{len(a):<2} {a[:, 1].mean():8.2f} {a[:, 2].mean():8.2f} {a[:, 3].mean():8.2f} {a[:, 4].mean():7.2f}")
    print("per life, shared less held / less separate:", ", ".join(f"{n} {res['shared'][n][0] - res['held'][n][0]:+.2f}/{res['shared'][n][0] - res['separate'][n][0]:+.2f}" for n in res["shared"]))


def first_pay(out, name):
    """Life time from which some want's pay over 20k steps on 1k own steps reaches 0.9 of the pay self's best level, as in practice_course."""
    from data import SHORT
    from forecast import Life

    life = Life({s: n for n, s in SHORT.items()}[name])
    for t in np.arange(40, life.last + 0.1, 5):
        for k in range(PAY):
            s, mean, _ = life.window(k, t - 20, t)
            if s >= 1 and mean >= 0.9 * life.level(t):
                return float(t), k
    return None


def ranks(x):
    x = np.asarray(x)[:PAY]
    return 1 + (x > x[PITCH]).sum() + ((x == x[PITCH]).sum() - 1) / 2


def replay(out):
    print("\nREPLAY. claims for the rest of the life, pay per step. beta in widths. 'for good' = from then on at every look")
    for beta in (0, 1, 2):
        for v in ("shared", "with claim", "no change", "no freedom", "pay alone", "separate"):
            line = []
            for name in ORDER:
                looks = out[name]["replay"]
                T = np.array([r[0] for r in looks])
                claim = np.array([r[2][v][0] + beta * r[2][v][1] for r in looks])
                top = claim[:, :PAY].argmax(1) == PITCH
                over = claim[:, :PAY] > claim[:, [PAY]]
                good = next((T[i] for i in range(len(T)) if top[i:].all()), np.nan)
                turn = T[top & over[:, PITCH]]
                dead = [k for k in range(PAY) if k != PITCH]
                gone = np.nan if over[-1, dead].any() else T[max(np.flatnonzero(over[:, dead].any(1)), default=-1) + 1]
                line.append(f"{turn[0] if len(turn) else np.nan:.0f}/{good:.0f}/{gone:.0f}/{over[:, dead].sum(1).mean():.0f}")
            print(f"beta {beta} {v:11}", "  ".join(x.rjust(17) for x in line))
    print("columns:", ORDER, "\nentries: first look with pitch on top and above the pay self / pitch on top of the wants for good / all other wants below the pay self for good / how many of 33 are above it on average")
    print("\nRank of forward pitch at 100k, 50k, 20k before it pays")
    for name in ORDER:
        first = FIRST[name]
        print(f"{name:12} first want that pays {first}")
        if first and first[1] == PITCH:
            looks = {r[0]: r for r in out[name]["replay"]}
            for label, get in {**{f"{v}, beta {b}": (lambda r, v=v, b=b: r[2][v][0] + b * r[2][v][1]) for v in ("shared", "with claim", "no change", "no freedom", "pay alone", "separate") for b in (0, 1)},
                               "pay so far": lambda r: r[1][:, 1], "change so far": lambda r: r[1][:, 2]}.items():
                print("   ", label.ljust(20), " / ".join(f"{ranks(get(looks[t])):g}" if (t := max(first[0] - b, 40)) in looks else "-" for b in (100, 50, 20)))


def coefficients(out):
    print("\nTHETA at the end of the life (shared): mean and width, pay per step")
    names = np.array(NAMES)[VARIANTS["shared"]]
    for name in ORDER:
        S, P, a, b = out[name]["final"]["shared"]
        sd = np.sqrt(b / a * np.diag(P))
        print(name.ljust(12), f"noise {np.sqrt(b / a):.2f} ", " ".join(f"{n}:{S[i]:+.1f}({sd[i]:.1f})" for i, n in enumerate(names[:18])))
    print("\ncoefficient of change (per 100 ranges per 1k steps), as learned by t")
    for name in ORDER:
        print(name.ljust(12), " ".join(f"{r[0]:.0f}:{r[3]:+.2f}({r[4]:.2f})" for r in out[name]["replay"] if r[0] % 40 == 0 and r[0] <= 400))


def bound(out):
    print("\nBOUND, theta fitted on the whole life. In pay per step (times 1000 = pay per 1000 steps)")
    use = VARIANTS["shared"]
    head = ["steps left k", "best pay", "noise sd", "eta rms", "eta max", "jump med", "jump p90", "jump max", "sum jumps", "zeta med", "zeta max", "J", "beta", "own path", "jumps w", "bias", "D cap"]
    print("life".ljust(12), " ".join(h.rjust(12) for h in head))
    from data import SHORT
    from memory import Course, clocks, features, rest
    from pathlib import Path

    for name in ORDER:
        o = out[name]
        S, P, a, b = o["final"]["shared"]
        v = b / a
        N = o["last"] - START
        rows = o["rows"]
        # bias of episodes: residual means over 2k own steps
        blocks, noise_floor = [], []
        for k in range(PAY + 1):
            acc = np.zeros(2)
            for r in rows:
                if r[1] == k:
                    acc += r[3], r[3] * (r[4] - r[5][use] @ S)
                    if acc[0] >= 2:
                        blocks.append(acc[1] / acc[0])
                        acc[:] = 0
        eta = np.array(blocks)
        # jumps: at every doubling of own practice, value of the rest of the life by the new state less by the old one
        course = Course({s: n for n, s in SHORT.items()}[name], Path("/var/tmp/practice_critic"))
        jumps, widths, zeta, seen = [], [], [], {}
        for r in rows:
            t, k, n = r[:3]
            level, state, n0, t0 = r[7]
            if seen.get(k, (None,))[0] != level:
                H = o["last"] - t
                if k in seen:
                    _, s1, n1, t1 = seen[k]
                    j = (np.arange(200) + 0.5) / 200 * H
                    psi0 = features(s1, k, *clocks(n1, t1, n + j, t + j)).mean(0)
                    dx = (psi0 - rest(course, k, state, n, t, H))[use]
                    jumps.append(dx @ S * H)
                    widths.append(np.sqrt(v * dx @ P @ dx) * H)
                seen[k] = r[7]
                # zeta: what this want's own stretches left really paid, less what theta says of them from this state
                T, Q, R, _ = course.life.runs[k]
                i = np.searchsorted(T, t, side="right") - 1
                if Q[-1] - Q[i] >= 1:
                    s = np.diff(Q[i:])
                    x = (s / s.sum()) @ features(state, k, *clocks(n, t, (Q[i:-1] + Q[i + 1 :]) / 2, T[i + 1 :] - s / 2))
                    zeta.append((R[-1] - R[i]) / s.sum() - x[use] @ S)
        jumps, zeta = np.array(jumps), np.array(zeta)
        # the theorem, one episode = 1000 steps, noise of one episode v1 = 1.5 v
        v1, prior = 1.5 * v, SD[use] ** 2 * v
        J = np.log(prior).sum() - np.linalg.slogdet(P * v)[1]
        X = max((r[5][use] ** 2 * prior).sum() for r in rows)
        beta = np.sqrt((((S - CENTRE[use]) ** 2) / prior).sum() + J + 2 * np.log(20)) 
        rms = np.sqrt((eta**2).mean())
        leak = rms * np.sqrt(N / v1)
        path = 2 * (beta + leak) * np.sqrt(N * np.e * (v1 + X) * J) / N
        best = max(course.life.window(k, o["last"] - 50, o["last"])[1] for k in range(PAY + 1))
        nums = [N, best, np.sqrt(v), rms, np.abs(eta).max(), np.median(np.abs(jumps)) / N, np.quantile(np.abs(jumps), 0.9) / N, np.abs(jumps).max() / N, np.abs(jumps).sum() / N,
                np.median(np.abs(zeta)), np.abs(zeta).max(), J, beta, path, 2 * beta * np.sum(widths) / N, rms, best]
        print(name.ljust(12), " ".join(f"{x:12.2f}" for x in nums), f"  leak {leak:.1f} X {X:.1f} own path without bias {2 * beta * np.sqrt(N * np.e * (v1 + X) * J) / N:.1f}")


if __name__ == "__main__":
    out = pickle.load(open(sys.argv[1], "rb"))
    for name in ORDER:
        FIRST[name] = first_pay(out, name)
    table(out, "one", lambda r: r[1] < PAY, "ONE STRETCH, the 34 wants")
    table(out, "one", lambda r: r[1] == PITCH, "ONE STRETCH, forward pitch")
    table(out, "one", lambda r: r[1] == PAY, "ONE STRETCH, pay self")
    table(out, "end", lambda r: r[1] < PAY, "TO THE END, the 34 wants")
    table(out, "end", lambda r: r[1] == PITCH, "TO THE END, forward pitch")
    table(out, "end", lambda r: r[1] not in (PITCH, PAY), "TO THE END, the other wants")
    table(out, "end", lambda r: r[1] == PAY, "TO THE END, pay self")
    replay(out)
    coefficients(out)
    bound(out)
