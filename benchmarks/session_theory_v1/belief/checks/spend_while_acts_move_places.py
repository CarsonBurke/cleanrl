"""Rule: mean act L m, departure +-sqrt(r) v, r = tr L C L', v = top eigenvector. Pay lost at a place = |a - L th|^2/2, a level of its own at every turn.
Places are moved by the acts themselves ('steered') or picked from the belief to be the least known ('awkward').
Claim (Astra): lost pay <= sum E r <= 2k M^2 tr C0 + 2 k lam M^2 T + 2 sqrt(k logdet(I + C0/lam) sum E S^2), any lam > 0."""
import numpy as np
k, sl, s = 2, 1., .5; S2 = sl ** 2 + s ** 2
def run(kind, p, T, N=150, seed=0, spend=1.):
    r = np.random.default_rng(seed); th = r.normal(size=(N, p)); m = np.zeros((N, p)); C = np.tile(np.eye(p), (N, 1, 1)); x = np.zeros((N, k)); W = r.normal(size=(p, k)) * 1.5; ph = r.uniform(0, 6.28, p)
    lost = np.zeros(N); R = np.zeros(N); marks = {}
    for i in range(T):
        if kind == 'steered':
            f = np.cos(x @ W.T + ph) * (2 / p) ** .5; L = np.stack([f * (np.arange(p) % k == j) for j in range(k)], 1)
        else: w, V = np.linalg.eigh(C); L = V[:, :, -k:].transpose(0, 2, 1)
        CL = C @ L.transpose(0, 2, 1); Q = L @ CL; rk = np.trace(Q, axis1=1, axis2=2); v = np.linalg.eigh(Q)[1][:, :, -1]
        sg = r.choice([-1., 1.], N); a = np.einsum('nkp,np->nk', L, m) + spend * (sg * np.sqrt(rk))[:, None] * v; top = np.einsum('nkp,np->nk', L, th)
        lost += ((a - top) ** 2).sum(1) / 2; R += rk
        y = (a * top).sum(1) + sl * r.normal(size=N) + s * r.normal(size=N)             # pay with its known bend added back, level drawn afresh
        h = np.einsum('nk,nkp->np', a, L); Ch = np.einsum('npq,nq->np', C, h); q = S2 + (h * Ch).sum(1)
        m += Ch * ((y - (h * m).sum(1)) / q)[:, None]; C -= Ch[:, :, None] * Ch[:, None, :] / q[:, None, None]
        x = .9 * x + .3 * a + .1 * r.normal(size=(N, k))
        if i + 1 in (100, 1000, 10000): marks[i + 1] = (lost.mean(), R.mean())
    return marks
def bound(p, T): return min(2 * k * p + 2 * k * l * T + 2 * np.sqrt(k * p * np.log(1 + 1 / l) * T * S2) for l in np.geomspace(1e-5, 1, 60))
for kind in ('steered', 'awkward'):
    for p in (4, 16):
        for sp in (1., 0.):
            o = run(kind, p, 10000 if p == 4 or kind == 'steered' else 10000, spend=sp)
            print(f'{kind:8s} p {p:3d} {"rule      " if sp else "no spend  "}: ' + ', '.join(f'T {T}: lost {l:7.1f}' + (f' <= sum r {q:7.1f} <= {bound(p, T):7.0f}' if sp else '') for T, (l, q) in o.items()))
            if sp:
                for T, (l, q) in o.items(): assert l < q * 1.1 and q < bound(p, T)
