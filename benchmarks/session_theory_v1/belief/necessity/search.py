"""Counterexample search before proving. CPU, seconds. Run: /home/marvin/Documents/repositories/cleanrl/.venv/bin/python search.py

A. Exact (rational) needle game: fresh arm hidden among d covered ones, theta = +-1 on the fresh arm, 0 elsewhere,
   noiseless. Optimal value WITHOUT coverage (J unknown, perfect memory afterwards) against WITH coverage.
B. Enumerate all multisets of keys on a small linear bandit with zero reward sums (so S = 0 exactly), group them by a
   candidate summary of P, and find the pair in one group with the largest loss when both must take the same first pull.
C. Interference: LMS against the Bayes gain when a second behaviour with overlapping features is practised.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement, combinations
import math, numpy as np

def needle(d, H):
    @lru_cache(None)
    def V(tested, left):                       # coverage unknown, `tested` arms already ruled out
        if left == 0 or tested == d: return F(0)
        hit = F(1, d - tested)                 # pull an untested arm: hit w.p. 1/(d - tested), then commit to the sign
        return hit * F(left - 1, 2) + (1 - hit) * V(tested + 1, left - 1)
    return V(0, H), F(H - 1, 2)

def fmt(M): return "[" + "; ".join(" ".join(f"{x:.3g}" for x in r) for r in M) + "]"

def pairs(arms, nmax, H, s2=1.0, lam=1.0):
    arms = np.array(arms, float); d = arms.shape[1]; hist = []
    for n in range(nmax + 1):
        for c in combinations_with_replacement(range(len(arms)), n):
            X = arms[list(c)] if n else np.zeros((0, d))
            hist.append((c, X, np.linalg.inv(lam * np.eye(d) + X.T @ X / s2)))
    def gain(P):                               # pull a once, then commit to the best arm: (H-1) E max_b E[theta_b | y]
        C = arms @ P @ arms.T; sd = np.sqrt(np.diag(C) + s2)
        M = C / sd[None, :]                    # M[b, a] = loading of arm b on the standardised outcome of pulling a
        return (H - 1) * (M.max(0) - M.min(0)) / math.sqrt(2 * math.pi)
    def top1(P):
        w, U = np.linalg.eigh(P); return np.round(w[-1] * np.outer(U[:, -1], U[:, -1]), 6)
    summ = {
        "nothing (S only)":    lambda X, P: (),
        "visit total":         lambda X, P: (len(X),),
        "v=1 readout P X'1":   lambda X, P: np.round(P @ X.sum(0) / s2, 6),
        "v=1 + diag P":        lambda X, P: np.concatenate([np.round(P @ X.sum(0) / s2, 6), np.round(np.diag(P), 6)]),
        "diag P":              lambda X, P: np.round(np.diag(P), 6),
        "eigenvalues of P":    lambda X, P: np.round(np.linalg.eigvalsh(P), 6),
        "best rank-1 of P":    lambda X, P: top1(P),
        "full P":              lambda X, P: np.round(P, 6)}
    G = [gain(P) for _, _, P in hist]
    for name, f in summ.items():
        groups = {}
        for i, (c, X, P) in enumerate(hist):
            groups.setdefault(tuple((np.asarray(f(X, P), float).ravel() + 0.0).tolist()), []).append(i)
        best = (0, None)
        for g in groups.values():
            for i, j in combinations(g, 2):    # best shared mixed first pull: solved on a 2-point grid of vertices
                li, lj = G[i].max() - G[i], G[j].max() - G[j]
                p = np.linspace(0, 1, 21)
                L = np.maximum(p[:, None, None] * li[:, None] + (1 - p)[:, None, None] * li[None],
                               p[:, None, None] * lj[:, None] + (1 - p)[:, None, None] * lj[None]).min()
                if L > best[0] + 1e-9: best = (L, (hist[i][0], hist[j][0]))
        print(f"  {name:20s} groups {len(groups):4d}  worst shared loss {best[0]:7.3f}  histories {best[1]}")

print("A. needle, exact:  d, H: value without coverage, with, loss")
for d in (2, 4, 8, 16, 64):
    for H in (d, 4 * d):
        a, b = needle(d, H); print(f"  d={d:3d} H={H:4d}  {float(a):8.3f} {float(b):8.3f}  loss {b-a} = {float(b-a):.3f}  per min(H,d) {float((b-a)/min(H,d)):.3f}")
H = 101
print(f"B. first-pull loss at H={H}; arms e1,e2 (orthogonal)"); pairs([[1, 0], [0, 1]], 6, H)
print("   arms e1,e2,e1+e2,e1-e2"); pairs([[1, 0], [0, 1], [1, 1], [1, -1]], 5, H)
print("   Hadamard arms, 4 features"); pairs([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], 5, H)
print("   decoy: a third arm of variance 1 whose P matters to nobody is modelled in Lean (Needle.lean, top-r)")
print("C. old key e1, practised key (c, sqrt(1-c^2)), world consistent and noiseless, S exact on the old key")
for c in (0.1, 0.3, 0.7):
    k0 = np.array([1., 0]); k = np.array([c, math.sqrt(1 - c * c)]); W = np.array([1., 5.])
    S = np.array([1., 0.]); R = S.copy(); P = np.diag([1e-4, 1.])   # old skill well covered
    for _ in range(2000):
        S = S + 0.05 * k * (k @ W - k @ S)
        g = P @ k / (0.01 + k @ P @ k); R = R + g * (k @ W - k @ R); P = P - np.outer(g, k @ P)
    print(f"  overlap {c}: old readout true 1, LMS {k0@S:.3f}, Bayes gain {k0@R:.4f}")
