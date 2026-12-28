"""What of a row (17 landing numbers, 1 pay) moves later best acts (6 numbers)?

F = 1/2 tr K H S^-1 H', H = Cov(top, row), S = Cov(row). Checks against conditioning outright:
1. news through pay, then the rest through the landing, adds up;
2. six linear readings keep all of F for one use, fewer lose half the tail of squared
   singular values of Z = K^1/2 H S^-1/2;
3. covariances of a few outputs updated by themselves equal those from all weights;
4. pay = Z, landing = th + Z: pay alone says nothing, the landing alone half, both all.
"""
import numpy as np

rng = np.random.default_rng(1)


def root(M, p):
    lam, U = np.linalg.eigh(M)
    return (U * lam**p) @ U.T


n, ny, na = 60, 18, 6
L = rng.normal(size=(n, n)) / np.sqrt(n)
P, X, D = L @ L.T, rng.normal(size=(ny, n)), rng.normal(size=(na, n))
k = rng.normal(size=(na, na))
K, R = k @ k.T + np.eye(na), 0.1 * np.eye(ny)
S, H = X @ P @ X.T + R, D @ P @ X.T


def news(rows):
    Xr, Rr = rows @ X, rows @ R @ rows.T
    G = P @ Xr.T @ np.linalg.inv(Xr @ P @ Xr.T + Rr)
    return 0.5 * np.trace(K @ D @ (G @ Xr @ P) @ D.T)


full, I = news(np.eye(ny)), np.eye(ny)
pay = 0.5 * H[:, -1] @ K @ H[:, -1] / S[-1, -1]
Hl, Slr, Sll = H[:, :-1], S[:-1, -1:], S[:-1, :-1]
dH, dS = Hl - H[:, -1:] @ Slr.T / S[-1, -1], Sll - Slr @ Slr.T / S[-1, -1]
rest = 0.5 * np.trace(K @ dH @ np.linalg.solve(dS, dH.T))
assert np.isclose(pay, news(I[-1:])) and np.isclose(pay + rest, full)
Z = root(K, 0.5) @ H @ root(S, -0.5)
_, sv, Vt = np.linalg.svd(Z)
for r in (1, 3, 6):
    kept = news(Vt[:r] @ root(S, -0.5))
    print(f"{r} readings keep {kept/full:.4f} of the news")
    assert np.isclose(full - kept, 0.5 * (sv[r:] ** 2).sum())
O = np.vstack([D, X])
small = O @ P @ O.T
Cy = small[:, na:]
small = small - Cy @ np.linalg.solve(S, Cy.T)
assert np.allclose(small, O @ (P - P @ X.T @ np.linalg.solve(S, X @ P)) @ O.T)
for name, a in (("pay", [[0, 1.0]]), ("landing", [[1.0, 1]]), ("both", [[1.0, 1], [0, 1]])):
    a = np.array(a)
    h = a[:, :1]
    print(f"{name}: share of th resolved {float((h.T @ np.linalg.solve(a @ a.T, h)).item()):.2f}")
