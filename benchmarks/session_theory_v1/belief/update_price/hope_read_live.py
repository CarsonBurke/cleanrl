"""Hope along a lived chain, each chance read AFTER the earlier misses are written.

Links j = 1..h; the response at j is good or not under ANY joint law.  The first good one pays 1 a
turn to the end.  Claim: H_j = q_j (h-j+1) + (1-q_j) H_(j+1), with q_j the chance of good at j given
misses at all earlier links, is the exact worth, whatever the ties.  With the q_j read before
anything is written it is not.  Exact fractions; every case listed out (Astra's S_j identity).
"""
import random
from fractions import Fraction as F
from itertools import product


def truth(law, h):
    return sum(p * (h - g.index(1)) for g, p in law.items() if 1 in g)


def chances(law, h, live):
    qs = []
    for j in range(h):
        seen = {g: p for g, p in law.items() if not live or not any(g[:j])}
        z = sum(seen.values())
        qs.append(sum(p for g, p in seen.items() if g[j]) / z if z else F(0))
    return qs


def back(qs):
    H, h = F(0), len(qs)
    for j in reversed(range(h)):
        H = qs[j] * (h - j) + (1 - qs[j]) * H
    return H


rng = random.Random(1)
off = []
for _ in range(2000):
    h = rng.randint(1, 5)
    ws = {g: rng.choice((0, 0, 1, 2, 7)) for g in product((0, 1), repeat=h)}
    z = sum(ws.values())
    if not z:
        continue
    law = {g: F(w, z) for g, w in ws.items() if w}
    assert back(chances(law, h, True)) == truth(law, h)
    off.append(abs(float(back(chances(law, h, False)) - truth(law, h))))
print(f"{len(off)} random laws: live readings exact in all; unwritten readings off in {sum(o > 0 for o in off)}, worst {max(off):.2f} turns")

even = {g: F(1, 4) for g in product((0, 1), repeat=3) if sum(g) % 2 == 0}
odd = {g: F(1, 4) for g in product((0, 1), repeat=3) if sum(g) % 2 == 1}
for n, law in (("even", even), ("odd", odd)):
    print(n, "truth", truth(law, 3), "live", back(chances(law, 3, True)), "unwritten", back(chances(law, 3, False)))
assert (truth(even, 3), truth(odd, 3)) == (2, F(9, 4))
for i, k in ((0, 1), (0, 2), (1, 2)):  # every pair looks the same in both
    f = lambda law: sorted((g[i], g[k]) for g in law)
    assert f(even) == f(odd)
