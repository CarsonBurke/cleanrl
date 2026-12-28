"""The writer that reads only its own coin times lived episode pay, with acts in [-1,1]^2 and no range given for the unknown theta.
Compared with the same writer that never departs. Baseline: running mean of past reads, by age.
Noise scale S: either 1 (far too small at H = 20) or the root mean square of the reads' past residuals, fixed before each episode.

turn: x+ = A x + B R(x) a + w, B unknown; R(x) is a quarter-turn that jumps with the signs of x. Pay c'x+ - |a|^2/2, so acts pay only by moving
      the place. The box is unchanged by quarter-turns, so the told worth is exact, and no sign changes what later errors cost: gamma = 0 here.
gain: pay = -(told loss) + noise, best act g = s(x) R(x) M f(x) with M unknown; s jumps between .3 and 1.7, and x+ = .8x + G a + w with G unknown
      to the writer. Now a sign does change what later errors cost, so gamma is really tested.
own:  the same writer, but each read first takes out what the writer's own held weights m say its random departures did (Astra): the told gain
      a'Lm - |a|^2/2 less its mean over the coin, for this turn (mean put back) and for every later one. Mean 0 whatever m is, so no bias.
Printed gamma: E sum om z d / E sum om z^2, signed, over whole lives (this sum is what enters the recursion of W).
Argument `long`: 200 lives of 100,000 turns instead (40 s), where gamma passes 1/2, W grows and the loss still grows about like the root."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
n, k, sw = 3, 2, .3; d = n * k
A = .8 * np.array([[.8, .6, 0], [-.6, .8, 0], [.1, .2, .7]]); c = np.array([1., .5, -.5])
G0 = np.array([[1., 0], [0, 1.], [.5, -.5]])
QT = np.stack([np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]]).round() for q in np.pi / 2 * np.arange(4)])
f = lambda a, g: (a * g).sum(1) - (a * a).sum(1) / 2
turn = lambda x: QT[(x[:, 0] > 0) + 2 * (x[:, 1] > 0)]

def run(kind, H, b0, spend, steer=1., own=False, scale=False, eps=None, N=400, seed=0):
    eps = eps or 10000 // H; r = np.random.default_rng(seed); I = np.arange(N)
    th = b0 * r.normal(size=(N, d)) / d ** .5; m = np.zeros((N, d)); Lam = np.tile(np.eye(d) * d, (N, 1, 1)); p = [np.zeros(n), c]
    for h in range(H - 1): p.append(c + A.T @ p[-1])
    Bm = th.reshape(N, n, k); lost = np.zeros(N); zz = np.zeros(N); zd = np.zeros(N); mb = np.zeros((N, H)); Wm = np.zeros(N); big = 0.; S2 = np.ones(N); rs = np.zeros(N); out = {}
    for ep in range(eps):
        C = np.linalg.inv(Lam); x = .5 * r.normal(size=(N, n)); X = np.zeros((N, H, d)); xi, pay, add, vs, kn, cv, sl = np.zeros((7, N, H))
        for i in range(H):
            R = turn(x)
            if kind == 'turn': fe = np.tile(p[H - i], (N, 1)); kn[:, i] = x @ (A.T @ p[H - i])
            else: fe = np.stack([np.ones(N), np.tanh(2 * x[:, 0]), np.tanh(2 * x[:, 1])], 1) * np.where(x[:, 2] > 0, 1.7, .3)[:, None]
            L = np.einsum('nab,nj->nbja', R, fe).reshape(N, k, d); g = np.einsum('nkd,nd->nk', L, th)
            P = np.einsum('nkd,nde,nke->nk', L, C, L); a = np.clip(np.einsum('nkd,nd->nk', L, m), -1, 1)
            if spend:
                j = P.argmax(1); v = np.minimum(P.sum(1), 1.); lim = np.sqrt(1 - v); cj = np.clip(a[I, j], -lim, lim); s = np.where(cj < 0, -1., 1.)
                up = np.maximum(np.minimum(np.sqrt(v), 1 - np.abs(cj)), 1e-12); dn = v / up; de = np.where(r.random(N) < dn / (up + dn), up, -dn) * s
                a[I, j] = np.clip(cj + de, -1, 1); gm = np.einsum('nd,nd->n', L[I, j], m); sl[:, i] = np.sqrt(v) * gm; cv[:, i] = de * gm - (a[I, j] ** 2 - cj ** 2 - v) / 2; xi[:, i] = de / np.sqrt(v); X[:, i] = np.sqrt(v)[:, None] * L[I, j]; vs[:, i] = v; add[:, i] = (a * a).sum(1) / 2
            l = f(np.clip(g, -1, 1), g) - f(a, g); lost += l; w = sw * r.normal(size=(N, n))
            if kind == 'turn': x = x @ A.T + np.einsum('nja,nab,nb->nj', Bm, R, a) + w; pay[:, i] = x @ c - (a * a).sum(1) / 2
            else: x = .8 * x + steer * a @ G0.T + w; pay[:, i] = sw * r.normal(size=N) - l
        G = np.cumsum(pay[:, ::-1], 1)[:, ::-1] - kn; later = np.cumsum(vs[:, ::-1], 1)[:, ::-1] - vs
        if spend:
            if own: q = np.cumsum(cv[:, ::-1], 1)[:, ::-1] - cv; U = G + add + later / 2 - q - xi * sl
            else: U = G + add + later / 2
            Y = xi * (U - mb) + (sl if own else 0); sc = np.sqrt(S2)[:, None]; rs += ((Y - np.einsum('nhd,nd->nh', X, m)) ** 2).mean(1)
            if scale: S2 = rs / (ep + 1)  # from past reads only; the first episode sets the scale and teaches nothing else
            if scale and ep == 0: X = 0 * X; Y = 0 * Y
            X = X / sc[:, :, None]; Y = Y / sc; z = np.einsum('nhd,nd->nh', X, m - th); om = 1 / (1 + H * np.einsum('nhd,nde,nhe->nh', X, C, X))
            zz += (om * z * z).sum(1); zd += (om * z * (Y - np.einsum('nhd,nd->nh', X, th))).sum(1); Lam = Lam + X.transpose(0, 2, 1) @ X
            m = m + np.linalg.solve(Lam, np.einsum('nhd,nh->nd', X, Y - np.einsum('nhd,nd->nh', X, m))[:, :, None])[:, :, 0]
            e = m - th; Wm = np.maximum(Wm, np.einsum('nd,nde,ne->n', e, Lam, e)); big = max(big, np.linalg.norm(m, axis=1).max())
        mb += ((U if spend else G) - mb) / (ep + 1)
        if (ep + 1) * H in (100, 1000, 10000, 30000, 100000):
            out[(ep + 1) * H] = (lost.mean(), lost.std() / N ** .5, zd.mean() / max(zz.mean(), 1e-9), 2 * (zd - zz * zd.mean() / max(zz.mean(), 1e-9)).std() / N ** .5 / max(zz.mean(), 1e-9), Wm.mean(), big, np.einsum('nd,nde,ne->n', m - th, Lam, m - th).mean() if spend else 0.)
    return out

def long():
    cs = [('gain', b, st, sc) for b, st in ((3., 1.), (3., 3.), (3., 10.), (1., 3.)) for sc in (False, True)] + [('turn', 3., 1., sc) for sc in (False, True)]
    with ProcessPoolExecutor(10) as ex:
        for (kd, b, st, sc), q in zip(cs, [ex.submit(run, kd, 20, b, True, st, False, sc, 5000, 200) for kd, b, st, sc in cs]):
            o = q.result(); e = o[100000]; print(f'{kd} |theta| {b:.0f} steer {st:2.0f} S {"past" if sc else "1   "}: lost ' + ' / '.join(f'{v[0]:.0f}' for v in o.values()) + f' +-{e[1]:.0f}, last power {np.log(e[0] / o[30000][0]) / np.log(10 / 3):.2f}; gamma ' + ' / '.join(f'{v[2]:.2f}' for v in o.values()) + '; W ' + ' / '.join(f'{v[6]:.0f}' for v in o.values()))
            assert np.isfinite(e[0]) and e[0] < 10 * o[10000][0] * .7

if __name__ == '__main__':
    if 'long' in sys.argv: long(); sys.exit()
    cases = [('turn', 5, 1., 1.), ('turn', 20, 1., 1.), ('turn', 20, 3., 1.), ('turn', 20, 10., 1.), ('gain', 5, 1., 1.), ('gain', 20, 1., 1.), ('gain', 20, 3., 1.), ('gain', 20, 10., 1.), ('gain', 20, 3., 3.), ('gain', 20, 1., .3)]
    ws = (('plain, S = 1', (False, False)), ('own, S = 1', (True, False)), ('plain, S from past reads', (False, True)), ('own, S from past reads', (True, True)))
    with ProcessPoolExecutor(14) as ex: fs = [[ex.submit(run, kd, H, b, True, st, *q) for _, q in ws] + [ex.submit(run, kd, H, b, False, st)] for kd, H, b, st in cases]; res = [[q.result() for q in pr] for pr in fs]
    for (kd, H, b, st), (*us, o) in zip(cases, res):
        print(f'{kd} H {H:2d} |theta| {b:3.0f} steer {st:.1f}: no departing ' + ' / '.join(f'{o[t][0]:.0f}' for t in o))
        for (nm, _), q in zip(ws, us):
            L, se, g, gs, W, big, _ = q[10000]
            print(f'    {nm:25s} lost ' + ' / '.join(f'{q[t][0]:.0f}' for t in q) + f' +-{se:.0f}; gamma {g:+.3f}+-{gs:.3f}, max W {W:.0f}, largest |m| {big:.0f}')
            assert np.isfinite(big) and L + 3 * se < o[10000][0] and g + gs < .5
            if kd == 'turn': assert abs(g) < 1.5 * gs + .02
