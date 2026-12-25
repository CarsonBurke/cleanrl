"""Jumps charged by width or by luck, and how much own practice a want needs before it pays. usage (repo root): python benchmarks/practice_memory/moved.py OUT.pkl"""

import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "benchmarks/practice_memory")
from memory import CENTRE, PAY, SD, START, VARIANTS, Course, Memory, carried, clocks, data, features, rest  # noqa: E402
from tables import ORDER, PITCH  # noqa: E402

USE = VARIANTS["shared"]
NAME = {s: n for n, s in data.SHORT.items()}


def luck(o, course):
    """Per life: the terms of `jumps` (life_rate) and of `luck` and `unlucky` (life_luck), pay per step of the practising life, for beta = 1 and the theorem's."""
    S, P, a, b = o["final"]["shared"]
    v, N = b / a, o["last"] - START
    J = 2 * np.log(SD[USE]).sum() - np.linalg.slogdet(P)[1]
    beta = np.sqrt((((S - CENTRE[USE]) ** 2) / (SD[USE] ** 2 * v)).sum() + J + 2 * np.log(20))
    m, seen, events, phase = Memory(USE), {}, [], 0
    used, logdet = (m.S.copy(), m.P.copy()), np.linalg.slogdet(m.P)[1]
    for r in o["rows"]:
        t, k, n = r[:3]
        anchor = r[7]
        if k in seen and seen[k][0] != anchor[0]:
            H = o["last"] - t
            _, state, n0, t0 = seen[k]
            j = (np.arange(200) + 0.5) / 200 * H
            old = features(state, k, *clocks(n0, t0, n + j, t + j)).mean(0)[USE] * H
            held = rest(course, k, state, n, t, H)[USE] * H  # the old state, clocks set back
            jump = old - rest(course, k, anchor[1], n, t, H)[USE] * H
            s, p = used
            events.append((phase, k, jump @ S, np.sqrt(v * jump @ p @ jump), jump @ s, *(np.sqrt(v) * (old @ p @ j) / np.sqrt(old @ p @ old) for j in (jump, old - held)), (old - held) @ s))
        seen[k] = anchor
        m.write(r[5], r[4], (r[3] + 0.5) / r[3])
        if logdet - (now := np.linalg.slogdet(m.P)[1]) >= 1:
            used, logdet, phase = (m.S.copy(), m.P.copy()), now, phase + 1
    e = np.array(events)
    e[:, 2:] /= N
    out = [len(e), phase, beta]
    for b in (1.0, beta):
        each = e[:, 4] + b * e[:, 5]
        lost = np.bincount(e[:, 0].astype(int), each)
        out += [e[:, 2].sum(), 2 * b * e[:, 3].sum(), each.sum(), np.maximum(0, -lost).sum(), np.abs(each).sum(), np.sqrt((each**2).sum()), (each < 0).mean(), (e[:, 7] + b * e[:, 6]).sum()]
    return out


def until_it_pays(course, k, share, stay, own_speed=False):
    """Own practice (k, bare stretches; with mixed ones led by this want) and life time at which its last 1k own steps first pay ``share`` of the pay self's
    last 20k life steps. ``stay``: and its next 1k own steps do too. ``own_speed``: pay less the speed carried over from the stretch before. Without such a time: what it had by the end."""
    life = course.life
    d = course.d
    left = 1 - carried(1.0, 0.0, d["steps"]) if own_speed else np.ones(len(d["t"]))  # share of a stretch's pay that is its own
    paid, counted = d["steps"] * (d["rate"] - (1 - left) * d["before"]), d["steps"] * left
    own = {j: [np.r_[0, x[d["want"] == j].cumsum()] for x in (paid, counted)] for j in (k, PAY)}
    T, S = life.runs[k][:2]

    def mean(j, lo, hi):
        return (own[j][0][hi] - own[j][0][lo]) / max(own[j][1][hi] - own[j][1][lo], 1e-9)

    def self_pays(t):
        return mean(PAY, *(np.searchsorted(life.runs[PAY][0], [max(t - 20, START - 1), t], side="right") - 1))

    mixed = (d["want"] < 0) & (d["ray"] == k)
    with_mixed = lambda t: d["steps"][mixed & (d["t"] <= t)].sum()  # noqa: E731
    for i in range(1, len(T)):
        if S[i] < 1:
            continue
        level = self_pays(T[i])
        h = np.searchsorted(S, S[i] - 1, side="right") - 1
        ok = mean(k, h, i) > share * level
        if ok and stay:
            j = np.searchsorted(S, S[i] + 1)
            ok = j < len(S) and mean(k, i, j) > share * self_pays(T[j])
        if ok:
            return True, S[i], S[i] + with_mixed(T[i]), T[i], level
    return False, S[-1], S[-1] + with_mixed(np.inf), course.last, np.nan


def main():
    out = pickle.load(open(sys.argv[1], "rb"))
    courses = {n: Course(NAME[n], Path("/var/tmp/practice_critic")) for n in ORDER}
    print("JUMPS OR LUCK, pay per step. For beta 1, then the theorem's: jumps' worth, jumps' widths, luck, unlucky, sum of |luck|, root of sum of luck^2, share of jumps with luck < 0 (the want got better than promised), part of luck from setting the clocks back")
    print("life".ljust(12), "jumps phases beta |", "  worth  widths    luck unlucky   |luck|    rss   <0  clocks |" * 2)
    for name in ORDER:
        x = luck(out[name], courses[name])
        print(name.ljust(12), f"{x[0]:5} {x[1]:6} {x[2]:5.1f}|", " | ".join(" ".join(f"{y:7.2f}" for y in x[i : i + 8]) for i in (3, 11)))
    for share, stay, own_speed in ((1.0, False, False), (1.0, True, False), (0.9, True, False), (0.5, True, False), (1.0, True, True), (0.9, True, True), (0.5, True, True)):
        print(f"\nM: own k steps until a want pays {share} of the pay self{', and for 1k more' if stay else ''}{', without the speed carried over' if own_speed else ''}. own (with mixed) @ life time")
        came, never, most = [], [], []
        for name in ORDER:
            got = {k: until_it_pays(courses[name], k, share, stay, own_speed) for k in range(PAY)}
            yes = sorted((g[3], k) for k, g in got.items() if g[0])
            no = np.array([g[1] for g in got.values() if not g[0]])
            no_mixed = np.array([g[2] for g in got.values() if not g[0]])
            most += [(name, k, g) for k, g in got.items() if not g[0]]
            came += [got[k][1] for _, k in yes]
            never += list(no)
            print(name.ljust(12), f"{len(yes):2} came:", " ".join(f"{data.WANTS[k]} {got[k][1]:.1f}({got[k][2]:.1f})@{t:.0f}" for t, k in yes) or "-")
            print(" " * 12, f"{len(no):2} not after own median {np.median(no):.1f}, 10-90% {np.quantile(no, 0.1):.1f}-{np.quantile(no, 0.9):.1f}, max {no.max():.1f} (with mixed {np.median(no_mixed):.1f}, {no_mixed.max():.1f}); in all {no.sum():.0f}")
        long = [f"{name} {data.WANTS[k]} {g[1]:.0f}" for name, k, g in most if g[1] > 10 or k == PITCH]
        print("forward pitch, and wants with over 10k own steps, that did not come:", ", ".join(long))
        print("all lives: came", len(came), "median", np.round(np.median(came), 1), "10-90%", np.round(np.quantile(came, [0.1, 0.9]), 1), "; not", len(never), "median", np.round(np.median(never), 1), "max", np.round(max(never), 1))
        # product limit over wants and lives: share that has come by n own steps, wants that had not yet counted only while they practised
        came, never = np.sort(came), np.array(never)
        alive, line = 1.0, {}
        for c in came:
            alive *= 1 - 1 / ((came >= c).sum() + (never >= c).sum())
            line[c] = 1 - alive
        print("share come by own k steps (product limit):", " ".join(f"{q}:{max([s for c, s in line.items() if c <= q], default=0):.2f}" for q in (1, 2, 3, 5, 8, 12, 20, 40, 80)))


if __name__ == "__main__":
    main()
