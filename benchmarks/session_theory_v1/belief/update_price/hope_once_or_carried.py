"""Where may a prior claim be mixed into a critic?  Exact fractions, no learning.

Extra pay over a secure fallback; the claim is worth 1 a turn, prior mass 1.
"outside": V_h = v_h + w [h - v_h]+ with v_h backed up from v (hope added once, at the query).
"inside" : the same clamp applied to r + V_(h-1) (hope added at every link).
Every recorded extra pay is zero, so v = 0.
"""
from fractions import Fraction as F


def outside(ws):  # ws: weights from the query place to the last
    return ws[0] * len(ws)


def inside(ws):
    V = F(0)
    for h, w in enumerate(reversed(ws), 1):
        V = V + w * max(F(h) - V, F(0))
    return V


h2, q = F(1, 2), F(1, 4)
# 1. A forced bridge, then one paying turn whose chance is its own weight.
cost = F(1, 16)
A, B = [h2, h2], [h2, q]
print("delay  : true", h2 - q - cost, "outside", outside(A) - outside(B) - cost, "inside", inside(A) - inside(B) - cost)
assert (h2 - q - cost, outside(A) - outside(B) - cost, inside(A) - inside(B) - cost) == (F(3, 16), F(-1, 16), F(1, 16))
# 2. One fixed response, right with chance w, pays 1 on each of two turns.
cost = F(17, 32)
A, B = [h2, h2], [q, q]
print("repeat : true", 2 * h2 - 2 * q - cost, "outside", outside(A) - outside(B) - cost, "inside", inside(A) - inside(B) - cost)
assert (2 * h2 - 2 * q - cost, outside(A) - outside(B) - cost, inside(A) - inside(B) - cost) == (F(-1, 32), F(-1, 32), F(1, 32))
# 3. The same single possibility counted along h links.
for w in (h2, q, F(1, 20)):
    for h in (1, 2, 8, 50):
        c = h - (1 - w) * (1 - (1 - w) ** h) / w
        assert c == inside([w] * h)
        print(f"w {float(w):.2f} links {h:3d}: worth {float(h * w):6.2f}  inside says {float(c):6.2f}")
# 4. Refitting on a row before reading its own parent turns the right push round.
for p in (F(1, 10), h2):
    e, w = F(1, 10), h2
    push = sum(pr * (a - p) * (a - (1 + e * w) * a) for a, pr in ((1, p), (0, 1 - p)))
    assert push == -e * w * p * (1 - p)
# 5. Upper-only clamp against the posterior mean: uniform prior, one good reading, no secure repeat.
w, y, c0 = F(2, 3), F(1), F(1, 2)
print("one good reading: truth", (1 - w) * y + w * c0, "clamp", y + w * max(c0 - y, F(0)))

# 6. Same rows, same weights, three laws.  A forced chain, a free try at each link that has one;
#    a response found good pays 1 a turn from then to the end.  Truth by listing every case.
from itertools import product


def truth(w, h, law):
    total = F(0)
    for good in product((0, 1), repeat=h):
        if law == "own":            # each link has its own response
            pr, g = F(1), good
            for x in good:
                pr *= w if x else 1 - w
        elif law == "shared":       # one response, the same at every link
            if len(set(good)) > 1:
                continue
            pr, g = (w if good[0] else 1 - w), good
        else:                       # "last": only the last link has one
            if any(good[:-1]):
                continue
            pr, g = (w if good[-1] else 1 - w), good
        total += pr * (h - g.index(1) if 1 in g else 0)
    return total


for w in (h2, q, F(1, 20)):
    for h in (1, 2, 3, 8):
        assert truth(w, h, "own") == inside([w] * h)
        assert truth(w, h, "shared") == outside([w] * h) == h * w
        assert truth(w, h, "last") == w
gain = {law: truth(h2, 2, law) - truth(q, 2, law) for law in ("own", "shared", "last")}
print("worth of the w=1/2 branch over the w=1/4 branch:", {k: str(v) for k, v in gain.items()})
assert gain == {"own": F(9, 16), "shared": F(1, 2), "last": F(1, 4)}
