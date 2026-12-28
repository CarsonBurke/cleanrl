"""No belief over bodies: ridge on signed readings only. Lam += r b b'/S^2, m = Lam^-1 (Lam0 m0 + sum b sqrt(r) y/S^2), y = sign*(pay - baseline).
Given the body, y = sqrt(r) b'th + noise with mean 0 by the coin, whatever chose the place. Self-normalised bound (as for linear bandits):
|th - m|^2_Lam <= beta (all turns, prob 1-dl), so lost pay <= (1 + beta) sum r / 2, and sum r is bounded for any places.
Body made to be nasty: fixed th, level = a function of place and of all past errors, places aimed where the TRUE error is largest."""
import numpy as np
k, s, H0 = 2, .5, 1.
def run(p, T, kind, N=60, seed=0, dl=.05):
    r = np.random.default_rng(seed); th = r.normal(size=(N, p)); th /= np.linalg.norm(th, axis=1, keepdims=True); m = np.zeros((N, p)); C = np.tile(np.eye(p) * 1., (N, 1, 1)); z = np.zeros((N, p))
    lost = np.zeros(N); R = np.zeros(N); worst = np.zeros(N); ld = np.zeros(N); S2 = s * s + H0 ** 2; out = {}; ok = np.ones(N, bool)
    for i in range(T):
        e = th - m
        if kind == 'aimed': d = e / np.linalg.norm(e, axis=1, keepdims=True); g = r.normal(size=(N, p)); g -= (g * d).sum(1, keepdims=True) * d; L = np.stack([d, g / np.linalg.norm(g, axis=1, keepdims=True)], 1)
        else: w, V = np.linalg.eigh(C); L = V[:, :, -k:].transpose(0, 2, 1)
        CL = C @ L.transpose(0, 2, 1); Q = L @ CL; q = np.trace(Q, axis1=1, axis2=2); v = np.linalg.eigh(Q)[1][:, :, -1]; b = np.einsum('nkp,nk->np', L, v)
        sg = r.choice([-1., 1.], N); a = np.einsum('nkp,np->nk', L, m) + (sg * np.sqrt(q))[:, None] * v; top = np.einsum('nkp,np->nk', L, th)
        loss = ((a - top) ** 2).sum(1) / 2; lost += loss; R += q
        level = H0 * np.sign(e[:, 0])                                                # adaptive, correlated with the error, bounded by H0
        am = np.einsum('nkp,np->nk', L, m); pay = level + (a * top).sum(1) - (am * top).sum(1) + s * r.normal(size=N)
        y = sg * pay                                                                  # baseline 0: the level is noise for the coin
        Cb = np.einsum('npq,nq->np', C, b); den = S2 / q + (b * Cb).sum(1); ld += np.log(1 + q * (b * Cb).sum(1) / S2)
        z += b * (np.sqrt(q) * y / S2)[:, None]; C -= Cb[:, :, None] * Cb[:, None, :] / den[:, None, None]; m = np.einsum('npq,nq->np', C, z)
        e = th - m; dist = np.einsum('np,npq,nq->n', e, np.linalg.inv(C), e) if i % 50 == 0 else None
        if dist is not None: beta = (1 + np.sqrt(ld + 2 * np.log(1 / dl))) ** 2; ok &= dist <= beta; worst = np.maximum(worst, dist)
        if i + 1 in (100, 1000, 10000): out[i + 1] = (lost.mean(), R.mean(), ((1 + beta) * R / 2).mean(), worst.max(), beta.mean())
    return out, ok.mean()
for kind in ('aimed', 'awkward'):
    for p in (4, 12):
        o, ok = run(p, 10000, kind); print(f'{kind:8s} p {p:2d} bound held in {ok:.2f} of lives: ' + '; '.join(f'T {T}: lost {l:.0f}, sum r {q:.0f}, proved <= {c:.0f} (|err|^2 worst {w:.1f}, beta {bb:.0f})' for T, (l, q, c, w, bb) in o.items())); assert ok >= .95
