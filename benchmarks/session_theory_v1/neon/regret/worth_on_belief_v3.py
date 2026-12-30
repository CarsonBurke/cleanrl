"""worth_on_belief_v2 plus one change of read. `past` = v2: worth is that of the acts really taken so far.
`now`: worth is that of the present way (take when the price is below today's threshold), solved from the
same learnt pay and landing means at the same three beliefs. Nothing is drawn or rolled out; the threshold
comes from the previous row's worth, so it is one improvement per row. The price law U(0,1) and the forced
rate are told to `now` (a simplification: both are seen on every row whatever the act).
Usage: worth_on_belief_v3.py ARM [REPpass REPtake [BIRTH]]   ARM = {full,noforce}_{cell,pool}_{past,now}; defaults .02 .03 .5"""
import sys
import numpy as np

arm = sys.argv[1]; birth = np.array([0., float(sys.argv[4]) if len(sys.argv) > 4 else .5])
L, T = 400, 100_000
land = 'unknown'
B0 = {'unknown': np.eye(3)[[0, 0, 0]], 'stay': np.eye(3), 'even': np.full((3, 3), 1 / 3)}[land]
forced = 0. if arm.startswith('noforce') else .1
QH, SHOW, REP = .3, .3, np.array([float(x) for x in sys.argv[2:4]] or [.02, .03])
rng = np.random.default_rng(1)
b = np.array([QH, 1., 0.])                                  # chance the bit is high at each belief
r = np.zeros((3, 2)); r[:, 1] = .1 + .8 * b                 # mean pay with the price removed
P = np.zeros((3, 2, 3))
for a in (0, 1):
    P[:, a] = (1 - REP[a]) * np.eye(3)
P[0, 1] = (1 - REP[1]) * np.array([1 - SHOW, SHOW * QH, SHOW * (1 - QH)])
P[:, 0, 0] += REP[0]; P[:, 1, 0] += REP[1]


shared = True; pool = '_pool' in arm; now = arm.endswith('now')
K = np.zeros((L, 2)); Kc = np.zeros((L, 3, 2)); G = np.zeros((L, 3, 2, 3))            # replacements per act; landings when not replaced


def landing(F, n, st):
    if not shared:
        return (F + B0[st][..., None, :]) / (n + 1)[..., None]
    one = n.ndim == 2                                       # even birth guess for a yes/no fact
    if pool:
        k = (K + .5) / (Nact + 1); k = k if one else k[:, None]
    else:
        k = ((Kc[I, st] if one else Kc) + .5) / (n + 1)
    g = G[I, st] if n.ndim == 2 else G
    g = (g + np.eye(3)[st][..., None, :]) / (g.sum(-1) + 1)[..., None]
    return (1 - k)[..., None] * g + k[..., None] * np.eye(3)[0]


def emax(d):                                                # E max(0, d - c), c ~ U(0,1)
    return np.where(d <= 0, 0., np.where(d >= 1, d - .5, .5 * d * d))


h = np.zeros(3)
for _ in range(200_000):                                    # exact optimum of the known small body
    q = r + P @ h
    v = (1 - forced) * (q[:, 0] + emax(q[:, 1] - q[:, 0])) + forced / 2 * (q[:, 0] + q[:, 1] - .5)
    d = v - h; h = .5 * h + .5 * (v - v[0])
    if np.ptp(d) < 1e-13:
        break
qs = r + P @ h; ds = qs[:, 1] - qs[:, 0]

I = np.arange(L); Nact = np.zeros((L, 2)); s = np.zeros(L, int); bit = rng.random(L) < QH
n = np.zeros((L, 3, 2)); R = np.zeros((L, 3, 2)); F = np.zeros((L, 3, 2, 3)); tot = np.zeros((L, 3))
loss = np.zeros(L); paid = np.zeros(L); marks = [100, 300, 1000, 3000, 10_000, 30_000, 100_000]; out = []
eye = np.eye(3); hh = np.zeros((L, 3)); allb = np.arange(3); closed_at = np.full(L, -1)
for t in range(1, T + 1):
    ns = n.sum(2)
    if now:
        rh = (R + birth) / (n + 1); Pl = landing(F, n, allb)
        d = np.diff(rh + (Pl * hh[:, None, None]).sum(3), axis=2)[:, :, 0]; d = np.clip(d, 0, 1)
        tk = (1 - forced) * d + forced / 2                  # chance of taking at each belief under today's way
        A = (1 - tk)[..., None] * Pl[:, :, 0] + tk[..., None] * Pl[:, :, 1]
        pay = (1 - tk) * rh[:, :, 0] + tk * rh[:, :, 1] - (1 - forced) * d * d / 2 - forced / 4
    else:
        A = (F.sum(2) + B0) / (ns + 1)[:, :, None]; pay = tot / (ns + 1)
    M = eye - A; M[:, :, 0] = 1.                            # h[unknown] = 0, so its column carries the average pay
    hh = np.linalg.solve(M, pay[:, :, None])[:, :, 0]; hh[:, 0] = 0.
    nn = n[I, s] + 1; Fs = landing(F[I, s], n[I, s], s)
    q = (R[I, s] + birth) / nn + (Fs * hh[:, None]).sum(2)
    c = rng.random(L); u = rng.random(L)
    a = (q[:, 1] - c > q[:, 0]).astype(int)
    fr = u < forced; a = np.where(fr, (u < forced / 2).astype(int), a)
    g = ds[s] - c
    loss += np.where(fr, 0., np.where(a == 1, np.maximum(-g, 0), np.maximum(g, 0)))
    show = (a == 1) & (s == 0) & (rng.random(L) < SHOW)
    y = a * (rng.random(L) < np.where(bit, .9, .1)) * np.where(s == 0, show / SHOW, 1.)
    s2 = np.where(show, np.where(bit, 1, 2), s)
    new = rng.random(L) < REP[a]; s2 = np.where(new, 0, s2); bit = np.where(new, rng.random(L) < QH, bit)
    Nact[I, a] += 1; K[I, a] += new; Kc[I, s, a] += new; G[I[~new], s[~new], a[~new], s2[~new]] += 1
    n[I, s, a] += 1; R[I, s, a] += y; F[I, s, a, s2] += 1; tot[I, s] += y - a * c; paid += y - a * c
    s = s2
    if t in marks:
        out.append((t, loss.mean(), loss.std() / L ** .5, np.quantile(loss, .95), loss.max()))
print(f'{arm} birth={birth[1]} land={land}: optimal take-below-price at unknown/high/low = {np.round(ds, 3)}; myopic would use {np.round(r[:, 1], 3)}')
for o in out:
    print('  T=%6d  loss %.2f +- %.2f  95%% %.1f  max %.1f' % o)
# tries of each belief's take act, and who is stuck: a belief whose best threshold is positive but fitted one is not
nn = n + 1; fit = (R + birth) / nn; Fs = landing(F, n, np.arange(3))
fit = fit + (Fs * hh[:, None, None]).sum(3); gapf = fit[:, :, 1] - fit[:, :, 0]
shut = gapf <= 0; never = gapf >= 1                          # never passes at any price
print('  median loss %.1f | lives with take shut at unknown/high/low: %s of %d | loss of lives shut nowhere %.1f, shut somewhere %.1f' % (
    np.median(loss), shut.sum(0), L, loss[~shut.any(1)].mean(), loss[shut.any(1)].mean() if shut.any() else 0))
print('  lives never passing at unknown/high/low: %s | loss with no act shut %.1f in %d lives' % (never.sum(0), loss[~(shut | never).any(1)].mean() if (~(shut | never).any(1)).any() else np.nan, (~(shut | never).any(1)).sum()))
