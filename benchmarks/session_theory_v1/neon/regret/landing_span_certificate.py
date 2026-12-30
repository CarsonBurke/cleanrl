"""Exact occupation moments under the 353 immediate-pay way. No simulation."""

from fractions import Fraction as F
from functools import cache
from itertools import product

LOW, HIGH, TOP = F(1, 5), F(7, 10), F(4, 5)
TYPES = (
    (F(1, 10), F(1), F(2, 5)),
    (F(3, 10), F(1, 10), F(3, 5)),
    (F(3, 10), F(1), F(2, 5)),
    (F(3, 5), F(1), F(2, 5)),
)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def reduce_rows(rows):
    """Return nonzero pivot rows, optionally with an augmented last column."""
    a = [list(row) for row in rows]
    rank = 0
    for j in range(len(a[0])):
        pivot = next((i for i in range(rank, len(a)) if a[i][j]), None)
        if pivot is None:
            continue
        a[pivot], a[rank] = a[rank], a[pivot]
        a[rank] = [x / a[rank][j] for x in a[rank]]
        for i, row in enumerate(a):
            if i != rank:
                a[i] = [x - row[j] * y for x, y in zip(row, a[rank], strict=True)]
        rank += 1
    return a[:rank]


def solve(gram, x):
    rows = reduce_rows([row + [v] for row, v in zip(gram, x, strict=True)])
    assert len(rows) == len(x)
    w = [row[-1] for row in rows]
    assert [dot(row, w) for row in gram] == x
    return w


def powers(degree):
    return list(product(range(2), range(2), range(degree + 1)))


def features(q, s, k, degree):
    return [s**i * k**j * q**p for i, j, p in powers(degree)]


def four():
    passive = [features(*t, 2) for t in TYPES[:3]] + [features(F(0), F(1), F(2, 5), 2)]
    active = [features(*TYPES[-1], 2), features(F(1), F(1), F(2, 5), 2)]
    ask = features(*TYPES[2], 2)
    ranks = [
        len(reduce_rows(r)) for r in (passive, active, passive + active, active + [ask])
    ]
    assert ranks == [4, 2, 4, 3]
    print("four ranks (passive, active, union, active plus C)", ranks)


@cache
def cost_moment(j):
    return (HIGH ** (j + 1) - LOW ** (j + 1)) / ((j + 1) * (HIGH - LOW))


@cache
def fresh(i, j, p):
    """Half of E[s^i k^j q^p on q>k], per physical turn."""
    return (
        F(2**i, i + 1)
        * (TOP ** (p + 1) * cost_moment(j) - cost_moment(j + p + 1))
        / (2 * TOP * (p + 1))
    )


def active(i, j, p):
    return fresh(i, j, p) + fresh(i, j, 1)


def passive(i, j, p):
    denied = F(2**i, i + 1) * cost_moment(j + p + 1) / (TOP * (p + 1))
    return denied if p else denied + fresh(i, j, 0) - fresh(i, j, 1)


def high(i, j, p):
    return fresh(i, j, 1)


def high_noise(i, j, p):
    # Conditional variance of actual future pay after the first row and before renewal.
    return high(i, j, p) + 2 * (
        high(i + 2, j, p) - 2 * high(i + 2, j + 1, p) + high(i + 2, j + 2, p)
    )


def gram(fn, degree):
    idx = powers(degree)
    return [[fn(i + a, j + b, p + c) for i, j, p in idx] for a, b, c in idx]


def mix(t):
    q, s, k = t
    print("mix at", t)
    for degree in (1, 2):
        x = features(q, s, k, degree)
        amounts = [dot(x, solve(gram(fn, degree), x)) for fn in (active, passive)]
        print(
            "degree",
            degree,
            "active and passive leverage",
            *[float(x) for x in amounts],
        )
    x = [q * v for v in features(q, s, k, 0)]
    w = solve(gram(high, 0), x)
    risk = dot(w, [dot(row, w) for row in gram(high_noise, 0)])
    print("remaining-pay coefficient", risk, float(risk))


if __name__ == "__main__":
    four()
    assert fresh(0, 0, 0) == F(7, 32)
    assert high(0, 0, 0) == F(25, 192)
    assert active(0, 0, 0) == F(67, 192)
    for t in (TYPES[2], TYPES[1]):
        mix(t)
