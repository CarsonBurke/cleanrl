"""Which approximation makes settle_first_v1 sure while wrong? Same world, same rows, same start, first LIVES lives.

full: one Gaussian over ALL 384 weights with every dependence kept, settled per row (PASSES relinearisations at the
row's own peak). If it keeps learning where one spread per weight stopped, the lost dependence is the cause; if it
stops too, the cause is that evidence read at an old wrong place is still counted. Prints claimed against true
squared miss, the test of being rightly sure. The one-spread rule is rerun on the same lives with the same print.
Guess: full keeps learning (miss per row under .03 at the end), so lost dependence is the main cause.
"""
import sys
import numpy as np

r, ROWS, which, PASSES, KEEP = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
LIVES, k, h, o = 20, 20, 16, 4
rng = np.random.default_rng(1)
B, A = rng.standard_normal((LIVES, h, k)) / np.sqrt(k) * 1.5, rng.standard_normal((LIVES, o, h)) / np.sqrt(h)
v1, v2 = 1.5 ** 2 / k, 1 / h
B0, A0 = rng.standard_normal((LIVES, h, k)) * np.sqrt(v1 / 2), rng.standard_normal((LIVES, o, h)) * np.sqrt(v2 / 2)
n1 = h * k
mv = lambda W, x: np.einsum("...ji,...i->...j", W, x)
T = lambda W: np.swapaxes(W, -1, -2)
th = np.concatenate([B0.reshape(LIVES, -1), A0.reshape(LIVES, -1)], 1)[:KEEP]
p0 = np.concatenate([np.full(n1, v1 / 2), np.full(o * h, v2 / 2)])
P = np.broadcast_to(np.diag(p0), (KEEP, len(p0), len(p0))).copy()
w = np.broadcast_to(p0, (KEEP, len(p0))).copy()


def look(t, x):
    W1, W2 = t[:, :n1].reshape(-1, h, k), t[:, n1:].reshape(-1, o, h)
    a = np.tanh(mv(W1, x))
    J1 = (W2 * (1 - a * a)[:, None])[..., None] * x[:, None, None]
    J2 = np.eye(o)[None, :, :, None] * a[:, None, None]
    return mv(W2, a), np.concatenate([J1.reshape(-1, o, n1), J2.reshape(-1, o, o * h)], 2)


tot = np.zeros(KEEP)
part, said, prev, marks = np.zeros(KEEP), np.zeros(KEEP), 0, {ROWS // 27, ROWS // 9, ROWS // 3, ROWS}
for t in range(1, ROWS + 1):
    x = rng.standard_normal((LIVES, k))
    clean = mv(A, np.tanh(mv(B, x)))
    y = (clean + np.sqrt(r) * rng.standard_normal(clean.shape))[:KEEP]
    x, clean = x[:KEEP], clean[:KEEP]
    q = th
    for i in range(PASSES):
        f, J = look(q, x)
        PJ = P @ T(J) if which == "full" else w[..., None] * T(J)
        S = J @ PJ
        if i == 0:
            miss = ((f - clean) ** 2).sum(-1)
            tot, part, said = tot + miss, part + miss, said + np.trace(S, axis1=1, axis2=2)
        G = T(np.linalg.solve(S + r * np.eye(o), T(PJ)))
        q = th + mv(G, y - f + mv(J, q - th))
    th = q
    if which == "full":
        P -= G @ T(PJ)
        if t % 50 == 0:
            P = (P + T(P)) / 2
    else:
        w = w - (G * PJ).sum(-1)
    if t in marks:
        print(f"r={r} {which} passes={PASSES} rows={t}: summed {tot.mean():.1f}+-{tot.std() / KEEP ** .5:.1f}; per row "
              f"since last mark: true {part.mean() / (t - prev):.5f} claimed {said.mean() / (t - prev):.5f}; "
              f"lives {np.round(part / (t - prev), 4)[:8]}", flush=True)
        part, said, prev = 0 * part, 0 * said, t
