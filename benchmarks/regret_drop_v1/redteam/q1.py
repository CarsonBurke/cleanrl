"""Independent check of FACTS/CANDIDATE numbers: forward occupancy, Polya-urn predictive, integer ties; plus a literal Monte Carlo."""
import sys
from fractions import Fraction as F
from functools import lru_cache
import numpy as np


@lru_cache(None)
def urn(s, n, k):
    """Distribution of successes among k further pulls, by adding one pull at a time."""
    p = np.ones(1)
    for i in range(k):
        x = np.arange(i + 1); up = (s + 1 + x) / (n + 2 + i)
        q = np.zeros(i + 2); q[1:] += p * up; q[:-1] += p * (1 - up); p = q
    return p


def imagined_p(s1, n1, s2, n2, k, c=None):
    a, x = urn(s1, n1, k), np.arange(k + 1)
    if c is not None:
        d = np.array([int(np.sign((s1 + int(i) + 1) * c.denominator - c.numerator * (n1 + k + 2))) for i in x])
        return a @ (0.5 * (d + 1))
    b = urn(s2, n2, k)
    d = np.sign((s1 + x + 1)[:, None] * (n2 + k + 2) - (s2 + x + 1)[None] * (n1 + k + 2))
    return a @ (0.5 * (d + 1)) @ b


def forward(H, policy, c=None):
    """Push probability forward from the empty history; returns expected score."""
    occ, score = {(0, 0, 0): 1.0}, 0.0
    for t in range(H):
        nxt = {}
        for (n1, s1, s2), w in occ.items():
            n2 = t - n1; p = policy(t, n1, s1, s2)
            m1, m2 = (s1 + 1) / (n1 + 2), float(c) if c is not None else (s2 + 1) / (n2 + 2)
            score += w * (p * m1 + (1 - p) * m2)
            ch = [((n1 + 1, s1 + 1, s2), p * m1), ((n1 + 1, s1, s2), p * (1 - m1))]
            ch += [((n1, s1, s2), 1 - p)] if c is not None else [((n1, s1, s2 + 1), (1 - p) * m2), ((n1, s1, s2), (1 - p) * (1 - m2))]
            for k, v in ch:
                if v > 0: nxt[k] = nxt.get(k, 0) + w * v
        occ = nxt
    return score


def premise(H, c=None, num=F):
    """Exact rationals: p_t(b) = E[p_{t+1}(b')] under p_t itself, final self greedy.  Returns first-pull p and a lookup."""
    exact = c is not None
    @lru_cache(None)
    def p(t, n1, s1, s2):
        m1 = F(s1 + 1, n1 + 2); m2 = c if exact else F(s2 + 1, t - n1 + 2)
        if num is float and t < H: m1, m2 = float(m1), float(m2)
        if t == H: return F(1, 2) if m1 == m2 else F(int(m1 > m2))
        x1 = m1 * p(t + 1, n1 + 1, s1 + 1, s2) + (1 - m1) * p(t + 1, n1 + 1, s1, s2)
        x2 = p(t + 1, n1, s1, s2) if exact else m2 * p(t + 1, n1, s1, s2 + 1) + (1 - m2) * p(t + 1, n1, s1, s2)
        d = 1 - x1 + x2
        return num(F(1, 2)) if abs(d) < 1e-13 else x2 / d
    return p


def literal(H, share, c, lives, seed):
    """Actually sample the imagined outcomes one by one and act greedily."""
    g = np.random.default_rng(seed); th = g.random((lives, 2)); n = np.zeros((lives, 2)); s = np.zeros((lives, 2)); reg = np.zeros(lives); L = np.arange(lives)
    if c is not None: th[:, 1] = float(c)
    for t in range(H):
        k = int(np.ceil(share * (H - t - 1))); u, m = s.copy(), n.copy()
        for _ in range(k): u += g.random(u.shape) < (u + 1) / (m + 2); m += 1
        mu = (u + 1) / (m + 2)
        if c is not None: mu[:, 1] = float(c)
        d = mu[:, 0] - mu[:, 1]; a = np.where(np.abs(d) < 1e-12, g.random(lives) < .5, d < 0).astype(int)
        reg += th.max(1) - th[L, a]; r = g.random(lives) < th[L, a]; n[L, a] += 1; s[L, a] += r
    return reg.mean(), reg.std() / lives**.5


if sys.argv[1] == "known":
    H = 60
    for c in (F(3, 10), F(2, 5), F(1, 2), F(6, 10), F(7, 10), F(9, 10)):
        best = H * float(c + (1 - c)**2 / 2); p = premise(H, c, float); e = premise(12, c)(0, 0, 0, 0)
        greedy = lambda t, n, s, _: .5 if F(s + 1, n + 2) == c else float(F(s + 1, n + 2) > c)
        print(f"known {float(c)}: first-pull p(unknown): rational H=12 {e if e.denominator < 1000 else float(e)}, H=60 {float(p(0,0,0,0)):.4f}; agree regret {best-forward(H, lambda *b: float(p(*b)), c):.4f}  greedy {best-forward(H, greedy, c):.4f}")
    c = F(6, 10); best = H * float(c + (1 - c)**2 / 2)
    for sh in (1, .5, .25, .1, .03):
        r = best - forward(H, lambda t, n1, s1, s2: imagined_p(s1, n1, 0, 0, int(np.ceil(sh * (H - t - 1))), c), c)
        mc = literal(H, sh, c, 100_000, 1); print(f"known 0.6 imagine {sh}: exact {r:.4f}   literal MC {mc[0]:.3f}+-{mc[1]:.3f}", flush=True)
else:
    H, sh = 60, sys.argv[2]
    if sh == "premise":
        # floats are enough here; rational recursion only for a short horizon
        q = premise(12); print("H=12 agree, two unknown", 12 * 2 / 3 - forward(12, lambda *b: float(q(*b))), flush=True)
        P = {}
        for t in range(H, -1, -1):
            for n1 in range(t + 1):
                n2 = t - n1; s1, s2 = np.meshgrid(np.arange(n1 + 1), np.arange(n2 + 1), indexing="ij")
                if t == H: P[t, n1] = .5 + .5 * np.sign((s1 + 1) * (n2 + 2) - (s2 + 1) * (n1 + 2)); continue
                m1, m2 = (s1 + 1) / (n1 + 2), (s2 + 1) / (n2 + 2); A, B = P[t + 1, n1 + 1], P[t + 1, n1]
                x1 = m1 * A[1:] + (1 - m1) * A[:-1]; x2 = m2 * B[:, 1:] + (1 - m2) * B[:, :-1]
                P[t, n1] = x2 / (1 - x1 + x2)
        print(f"two unknown agree H=60: {40 - forward(H, lambda t, n1, s1, s2: P[t, n1][s1, s2]):.4f}")
    else:
        sh = float(sh); mc = literal(H, sh, None, 200_000, 2); print(f"two unknown imagine {sh}: literal MC {mc[0]:.3f}+-{mc[1]:.3f}", flush=True)
        print(f"two unknown imagine {sh}: exact {40 - forward(H, lambda t, n1, s1, s2: imagined_p(s1, n1, s2, t - n1, int(np.ceil(sh * (H - t - 1))))):.4f}")
