"""Every-turn step from lived pay, h any number known before the act (Astra). Pathwise identity, then
the charge sum w_i (D_i^2-D_{i+1}^2)/2 <= sum D_i^2 s_i'A_i^-1 s_i /2 + sum D_i^2 L_{i-1}'A_i^-1 s_i (by parts, A growing),
and its size on a real changing life: scalar linear body, episodes of H turns, h = 0 / about the worth of today's way / the same with its level off by .13 a turn left."""
import numpy as np
r = np.random.default_rng(0)
for _ in range(20):                                                     # any numbers at all, one episode
    p, H = 4, 30; A = np.eye(p) * r.uniform(.5, 5); u = r.normal(size=p); us = r.normal(size=p); al = .5
    s = r.normal(size=(H, p)); pay = r.normal(size=H); h = np.append(r.normal(size=H), 0.); D = np.append(np.cumsum(pay[::-1])[::-1] - h[:-1], 0.)
    L = np.zeros(p); left = 0.; charge = 0.; parts = 0.; n0 = (us - u) @ A @ (us - u)
    for i in range(H):
        J = r.normal(size=(2, p)); B = J.T @ J; A = A + al * B; d = us - u
        left += s[i] @ d * D[i] - al * d @ B @ d / 2; Lp = L; L = L + s[i]; G = np.linalg.inv(A)
        w = L @ G @ L; charge += w * (D[i] ** 2 - D[i + 1] ** 2) / 2
        parts += D[i] ** 2 * (s[i] @ G @ s[i] / 2 + Lp @ G @ s[i]); u = u + G @ L * (pay[i] + h[i + 1] - h[i])
    right = (n0 - (us - u) @ A @ (us - u)) / 2 + charge
    assert abs(left - right) < 1e-8 * (1 + abs(left)) and charge <= parts + 1e-9
for _ in range(20):                                                     # any retained trace c, any numbers
    p, H = 4, 30; A = np.eye(p) * r.uniform(.5, 5); u = r.normal(size=p); us = r.normal(size=p); al = .5; c0 = np.zeros(p)
    s = r.normal(size=(H, p)); pay = r.normal(size=H); h = np.append(r.normal(size=H), 0.); D = np.append(np.cumsum(pay[::-1])[::-1] - h[:-1], 0.)
    left = 0.; charge = 0.; n0 = (us - u) @ A @ (us - u)
    for i in range(H):
        J = r.normal(size=(2, p)); B = J.T @ J; A = A + al * B; d = us - u; left += s[i] @ d * D[i] - al * d @ B @ d / 2
        t = c0 + s[i]; g = np.linalg.solve(A, t); charge += t @ g * (D[i] ** 2 - D[i + 1] ** 2) / 2
        u = u + g * (pay[i] + h[i + 1] - h[i]); c0 = r.uniform(-1, 1) * t + .3 * r.normal(size=p); charge += (t - c0) @ (us - u) * D[i + 1]
    assert abs(left - (n0 - (us - u) @ A @ (us - u)) / 2 - charge) < 1e-8 * (1 + abs(left))
print('identity, by-parts bound and the identity with any retained trace hold on 20 random paths each')
al, be, c, sw, sig = .9, .5, .1, .3, .3
def life(H, mode, eps, N=4000, u0=-.2):
    r = np.random.default_rng(1); u = np.full(N, u0); K = 2 * (c + be * be * 1.2)
    A = np.full(N, 60.); own = np.zeros(N); cross = np.zeros(N); crude = np.zeros(N); moved = np.zeros(N); true = np.zeros(N); pays = []
    for ep in range(eps):
        x = r.normal(size=N) * .3; L = np.zeros(N); S = []; back = []; W = []; I = []; R = []; hs = []
        val = lambda x, i: 0 * x if i == H or mode == 'none' else -(1 + c * u * u) / (1 - (al + be * u) ** 2) * (x * x) - (H - i - 1) * (.27 if mode == 'level off' else .14)
        h = val(x, 0)
        for i in range(H):
            Z = r.normal(size=N); a = u * x + sig * Z; pay = -(x * x + c * a * a); s = x * Z / sig
            A = A + .5 * K * x * x; Lp = L; L = L + s; x = al * x + be * a + sw * r.normal(size=N); hn = val(x, i + 1)
            free = u + L * (pay + hn - h) / A; u = np.clip(free, -3., 0.); back.append(L * (u - free))
            S.append(s * s / A / 2); I.append(Lp * s / A); W.append(L * L / A); R.append(pay); hs.append(h); h = hn
        D = np.cumsum(np.array(R)[::-1], 0)[::-1] - np.array(hs); D2 = np.vstack([D, np.zeros((1, N))]) ** 2
        true += (np.array(W) * (D2[:-1] - D2[1:]) / 2).sum(0); own += (np.array(S) * D2[:-1]).sum(0); cross += (np.array(I) * D2[:-1]).sum(0); crude += (np.array(W) * D2[:-1]).sum(0) / 2
        moved += (np.array(back) * np.vstack([D[1:], np.zeros((1, N))])).sum(0)          # moving u back into its range inside an episode adds this to the charge
        pays.append(np.mean(np.sum(R, 0)))
    m = lambda v: f'{v.mean():9.2f} (+-{v.std() / N ** .5:.2f})'
    print(f'H {H:4d} h {mode:11s}: charge {m(true)} | own rows {m(own)} cross {m(cross)} | crude (drop next) {crude.mean():9.1f} | added by the range {m(moved)} | pay/turn first {pays[0]/H:.3f} last {np.mean(pays[-3:])/H:.3f}')
for H in (10, 40, 160):
    for mode in ('none', 'about right', 'level off'): life(H, mode, 3200 // H)
