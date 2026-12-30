"""Exact rational checks for the regular limits of 352. No simulation or fitting."""

from fractions import Fraction as F
from itertools import combinations_with_replacement, permutations, product
from math import comb

COST = F(2, 5)
ONE, MEAN, UNCERTAINTY = (1,), (0, 1), (0, 1, -1)
PHI = (ONE, MEAN, UNCERTAINTY)


def multiply(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return out


def control(p, law, box, index, active=False):
    """Degree-4 Bernstein coefficient for the occupation integral of p(m).

    active means integrate only over rows issuing 1. The active endpoint
    is m=1. The other endpoint m=0 contributes to the total law only.
    """
    lo, hi = law
    left, right = box

    def integral(f, point):
        return sum(F(a, j + 1) * point ** (j + 1) for j, a in enumerate(f))

    def varying(f):
        # Integral from zero to left+(right-left)*z, in the Bernstein basis.
        assert len(f) <= 4
        return sum(
            F(a, j + 1)
            * comb(j + 1, k)
            * left ** (j + 1 - k)
            * (right - left) ** k
            * F(comb(index, k), comb(4, k))
            for j, a in enumerate(f)
            for k in range(j + 2)
        )

    def upper(f):
        return integral(f, hi) - varying(f)

    result = (upper(p) + sum(p) * upper(MEAN)) / 2
    if not active:
        result += varying(p) - integral(p, lo) + p[0] * upper((1, -1)) / 2
    return result / (hi - lo)


def det(a, b, c):
    return sum(
        a[i] * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3])
        for i in range(3)
    )


def coefficients(law, box):
    def column(p, active=False):
        return [
            [control(multiply(f, p), law, box, i, active) for f in PHI]
            for i in range(5)
        ]

    a, b, negative_pay = column(ONE), column(MEAN), column((COST, -1), True)
    # The last column is the unconditional fresh integral of phi*u.
    lo, hi = law
    c = [
        sum(
            F(x, j + 1) * (hi ** (j + 1) - lo ** (j + 1))
            for j, x in enumerate(multiply(f, UNCERTAINTY))
        )
        / (hi - lo)
        for f in PHI
    ]
    table = {}
    for key in combinations_with_replacement(range(5), 3):
        n = d = 0
        for i, j, k in permutations(key):
            n += det(a[i], b[j], negative_pay[k])
            d += det(a[i], b[j], c)
        assert d > 0
        for p in permutations(key):
            table[p] = n / 6, d / 6
    return table


def score(q, g):
    return q - COST + g * q * (1 - q)


def enclosure(law, box, target):
    table = coefficients(law, box)
    ratios = [n / d for n, d in table.values()]
    low, high = min(ratios), max(ratios)
    left, right = target
    assert left == law[0] or score(left, high) <= 0
    assert right == law[1] or score(right, low) >= 0
    print("box", box, "gain bounds", float(low), float(high))
    return table


def certificate(law, middle, small, root, bound):
    full = (F(1, 4), F(1, 3))
    enclosure(law, law, middle)
    enclosure(law, middle, full)
    enclosure(law, full, small)
    table = enclosure(law, small, small)

    # On the diagonal find a crossing of the actual fixed equation.
    def diagonal_sign(t):
        n, d = coefficients(law, (t, t))[0, 0, 0]
        return score(t, n / d)

    assert diagonal_sign(root) < 0 < diagonal_sign(root + F(1, 10**9))
    ratios = [n / d for n, d in table.values()]
    slope = 0
    for i, j, k in product(range(4), range(5), range(5)):
        n0, d0 = table[i, j, k]
        n1, d1 = table[i + 1, j, k]
        for g in (min(ratios), max(ratios)):
            slope = max(
                slope, abs((n1 - n0) - g * (d1 - d0)) * 4 / (small[1] - small[0])
            )
    # Three arguments, followed by the threshold derivative at most 1/4.
    contraction = 3 * slope / (4 * min(d for n, d in table.values()))
    assert contraction < bound < 1
    print(
        "contraction <=",
        float(contraction),
        "root between",
        root,
        "and",
        root + F(1, 10**9),
    )


if __name__ == "__main__":
    certificate(
        (F(0), F(4, 5)),
        (F(0), F(9, 20)),
        (F(3, 10), F(31, 100)),
        F(305350848, 10**9),
        F(1, 5),
    )
    certificate(
        (F(1, 5), F(9, 20)),
        (F(1, 5), F(2, 5)),
        (F(27, 100), F(3, 10)),
        F(282246839, 10**9),
        F(1, 3),
    )
