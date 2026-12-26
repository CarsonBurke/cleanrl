"""Why does reading again with today's act judge a try .12 as -.182 (lessons3.py, job 47763), where +.48 was expected?
Guess, before the run: the sure act in a thing found bad and in a thing never practised share one key. Reading a bad thing's next act as the practised one lifts that key's claim, and with it the claim of not trying, which has more acts to go (19 against 12).
  as run      next act of today in practised things only (the script's act_again)
  apart       the same, but the sure act after practice has its own key: then +.48 at both pg
  everywhere  next act of today in all things, one key: not trying is claimed 1.8 an act: (21.6 - 34.8) / 20 = -.66 at both pg
Also: how often the choice of today's acts settled within 20 rounds, and the claimed rise per act left of the sure act (.6) and of the practised one (1.8)."""
import numpy as np
L, H = 20, 8
def life(rng, m, mode, pg, far):
    K = 2 * m; tr = rng.permutation(np.arange(K) < m); rows = []; sure = 4 if mode == "apart" else 2
    for i in range(K):
        good = rng.random() < pg
        for j in range(L):
            rows.append((*(((0, 0.) if j == 0 else (1, 0.) if j < H else ((3 if good else sure), 1.8 if good else .6)) if tr[i] else ((5, .6) if j == 0 else (2, .6))), L - j, i))
    Z, P, J, I = map(np.array, zip(*rows)); D = 13
    def key(z, j, i): x = np.zeros(D); x[2 * z] = 1; x[2 * z + 1] = j / L; x[12] = K - 1 - i; return x
    X = np.stack([key(*t) for t in zip(Z, J, I)]); base = X.copy(); open_ = []
    for t in range(len(Z) - 1):
        if I[t + 1] != I[t]: open_.append((t, key(0, L, I[t + 1]), key(5, L, I[t + 1]), True))
        elif mode != "lived" and ((tr[I[t]] and L - J[t + 1] >= H) or (mode == "everywhere" and not tr[I[t]])): open_.append((t, key(3, J[t + 1], I[t]), key(sure, J[t + 1], I[t]), Z[t + 1] == 3))
        else: base[t] -= X[t + 1]
    T, U, V, b = np.array([o[0] for o in open_]), np.stack([o[1] for o in open_]), np.stack([o[2] for o in open_]), np.array([bool(o[3]) for o in open_])
    for n in range(20):
        d = base.copy(); d[T] -= np.where(b[:, None], U, V); Y = X if far else d
        w = np.linalg.solve(Y.T @ d / 1e-2 + np.eye(D) / 100, Y.T @ (P / L) / 1e-2); new = (U - V) @ w > 0
        if n and (new == b).all(): break
        b = new
    return (key(0, L, K) - key(5, L, K)) @ w, n < 19, w[5], w[7]
for pg in (.5, .2):
    print("pg", pg, "truth", round(.6 * (1.8 * pg + .6 * (1 - pg)) - .6, 3))
    for far in (True, False):
        for mode in ("lived", "as run", "apart", "everywhere"):
            out = []
            for m in (16, 36, 144):
                g = np.array([life(np.random.default_rng(1000 * m + s), m, mode, pg, far) for s in range(100)]); ok = g[:, 1] > 0
                out.append(f"m{m}: median {np.median(g[:, 0]):+.3f} mean {g[:, 0].mean():+.3f} sd {g[:, 0].std():.3f} settled {ok.mean():.2f} rise sure {np.median(g[:, 2]):.2f} practised {np.median(g[:, 3]):.2f}")
            print(" ", "foretold" if far else "lived   ", f"{mode:10}", " | ".join(out), flush=True)
