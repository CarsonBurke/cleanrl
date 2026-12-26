"""p0 and rho of BamdpBodyKnown with bounds for wants never practised enough. See DESIGN.md. usage (repo root): python benchmarks/whole_life_v1/rho.py STREAMS.pkl"""

import pickle
import sys

import numpy as np
from scipy.stats import rankdata

sys.path[:0] = ["benchmarks/practice_memory", "benchmarks/practice_course", "benchmarks/td7_selves", "benchmarks/whole_life_v1", "."]
from forecast import Life  # noqa: E402
from guess import draws, freedom, spread  # noqa: E402
from steps import NAME, ORDER, PITCH, data, held, windows  # noqa: E402
from want import posterior  # noqa: E402

FULL = 3.0


def corr(x, y):
    return np.corrcoef(x, y)[0, 1] if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else np.nan


def extremes(x, y, known, rank):
    """Largest and smallest correlation when the unknown y lie anywhere between the least and the largest known one."""
    lo, hi, order, out = y[known].min(), y[known].max(), np.flatnonzero(~known), []
    order = order[np.argsort(x[order])]
    for up in (True, False):
        best = []
        for j in range(len(order) + 1):
            z = y.copy()
            z[order[:j]], z[order[j:]] = (lo, hi) if up else (hi, lo)
            best.append(corr(rankdata(x), rankdata(z)) if rank else corr(x, z))
        out.append(max(best) if up else min(best))
    return out[1], out[0]


def main():
    streams = pickle.load(open(sys.argv[1], "rb"))
    s = streams["random 1"]
    w = windows(s, 30, s["random"])
    b = posterior(w["X"], held(w["state"]), w["y"], w["episode"])[0]
    b0, free = np.r_[b, -b], np.r_[s["free"], s["free"]]
    lives = {n: Life(NAME[n]) for n in ORDER}
    own = np.array([[lives[n].runs[k][1][-1] for k in range(34)] for n in ORDER])

    print("p0 BY THE LIST: a draw is called by its largest movement; between 'all unknown wants fail' and 'all pay'")
    for need in (5, 10):
        failed = (own >= need).any(0)
        failed[PITCH] = False
        unknown = ~failed
        unknown[PITCH] = False
        print(f"   own steps asked {need}k: failed {[data.WANTS[k] for k in np.flatnonzero(failed)]}, unknown {unknown.sum()}: {[data.WANTS[k] for k in np.flatnonzero(unknown)]}")
        rng = np.random.default_rng(1)
        for base in ("even", "S30", "S400", "F S30 F"):
            called = np.zeros(34)
            for i in range(1, 21):
                q = streams[f"random {i}"]
                F = freedom(q, 1)
                S = {"even": lambda: np.eye(18), "S30": lambda: spread(q, 30, 0), "S400": lambda: spread(q, 400), "F S30 F": lambda: F @ spread(q, 30, 0) @ F}[base]()
                z = draws(rng, S, np.eye(18)[0], 0)[:, :17]
                top = np.abs(z).argmax(1)
                called += np.bincount(top + 17 * (z[np.arange(len(z)), top] < 0), minlength=34) / len(z) / 20
            print(f"      {base:8} p0 between {called[PITCH]:.4f} and {called[PITCH] + called[unknown].sum():.3f}; largest: " + ", ".join(f"{data.WANTS[k]} {called[k]:.2f}" for k in np.argsort(-called)[:5]))

    print(f"\nRHO within a life: movement in the first stretches against pay over the last 1k own steps; wants with {FULL:g}k own steps or more are known")
    for first in (3, 5, 10):
        rows = {q: [] for q in ("movement", "b0 x movement", "b0 f")}
        for i, n in enumerate(ORDER):
            life = lives[n]
            move, late, seen = np.full(34, np.nan), np.full(34, np.nan), np.zeros(34)
            for k in range(34):
                _, S, _, C = life.runs[k]
                j = min(first, len(S) - 1)
                seen[k] = j
                if j:
                    move[k] = C[j] / S[j]
                late[k] = life.recent(k, life.last)[0] if own[i, k] > 0 else np.nan
            known = own[i] >= FULL
            has = np.isfinite(move)
            for q, x in (("movement", move), ("b0 x movement", b0 * move), ("b0 f", b0 * free)):
                m, r = known & has, known & has & (np.arange(34) != PITCH)
                e = [extremes(x[has], np.where(known, late, 0.0)[has], known[has], rank) for rank in (False, True)] if m.sum() >= 2 else [(np.nan,) * 2] * 2
                rows[q].append((n, m.sum(), corr(x[m], late[m]), corr(rankdata(x[m]), rankdata(late[m])), corr(x[r], late[r]), corr(rankdata(x[r]), rankdata(late[r])), *e[0], *e[1]))
        for q, R in rows.items():
            print(f"\n   first {first} stretches, {q}")
            for r in R:
                print(f"      {r[0]:12} known {r[1]:2}  rho {r[2]:+.2f}  rank {r[3]:+.2f}  without pitch {r[4]:+.2f} {r[5]:+.2f}  fillings {r[6]:+.2f} to {r[7]:+.2f}, rank {r[8]:+.2f} to {r[9]:+.2f}")
            a = np.array([r[2:] for r in R if r[1] >= 8], float)
            se = np.nanstd(a, 0, ddof=1) / np.sqrt(len(a))
            print(f"      mean of {len(a)} lives with 8 known or more: rho {a[:, 0].mean():+.2f} ({se[0]:.2f}), rank {a[:, 1].mean():+.2f} ({se[1]:.2f}); without pitch {a[:, 2].mean():+.2f} ({se[2]:.2f}), rank {a[:, 3].mean():+.2f} ({se[3]:.2f})")


if __name__ == "__main__":
    main()
