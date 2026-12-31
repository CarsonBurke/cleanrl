"""Carry the last m means; learn each row only off their span (522, Astra). No noise.

Same law, rows and loss as life_loss_check_v1.py. m=0 is the plain projection slope.
A numerically dependent mean is dropped from the span by the relative cutoff below.
"""
import sys
import numpy as np

K, LIVES, ROWS = 100, 40, 1000
a, keep = float(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(1)
s = np.arange(1, K + 1.0) ** -a
s /= s.sum()
w = rng.standard_normal((LIVES, K))
m = np.zeros((LIVES, K))
# Orthonormal basis of the span, oldest innovation first. Successive means differ by
# multiples of u, so the span is held as (current mean, last keep-1 correction directions).
U = np.zeros((LIVES, max(keep - 1, 0), K))
total = 0.
for n in range(1, ROWS + 1):
    x = rng.standard_normal((LIVES, K)) * np.sqrt(s)
    r = (x * (w - m)).sum(1)
    total += (r * r).mean()
    u = x.copy()
    if keep:
        S = np.concatenate([U, m[:, None]], 1)
        _, sv, Vt = np.linalg.svd(S, full_matrices=False)
        Vt = Vt * (sv > 1e-9 * np.maximum(sv[:, :1], 1e-300))[..., None]
        for _ in range(2):
            u -= np.einsum("lij,li->lj", Vt, np.einsum("lij,lj->li", Vt, u))
    q = (u * u).sum(1)
    ok = q > 1e-18 * (x * x).sum(1)
    c = np.where(ok, r / np.where(ok, q, 1), 0)
    m = m + c[:, None] * u
    if keep > 1:
        U = np.concatenate([U[:, 1:], (u / np.sqrt(np.where(ok, q, 1))[:, None])[:, None]], 1)
    if n in (100, 400, ROWS):
        left = ((w - m) ** 2 * s).sum(1).mean()
        f = f" exact {(1-keep/K)*(1-1/(K-keep))**(n-keep):.4f}" if a == 0 else ""
        print(f"a={a:.0f} means={keep} rows={n}: total {total:.2f} next {left:.4f}{f}", flush=True)
