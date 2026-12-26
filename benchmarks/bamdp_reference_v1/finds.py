"""Build and live: the rule of BamdpFinds.lean on the K=2 worlds of plans.py. Seed 1."""
import numpy as np, math
K = 2; d = K * K + K; NOISE = .1; ELL = .7; BETA = 1.0; V = NOISE ** 2
def world(i): return np.array([[.1, 1.], [0, .1]]) if i % 2 else np.array([[.1, 0], [1., .1]])
def life(N, scale, M, G, rule, seed):
    rng = np.random.default_rng([1, seed, N, M]); L = N if scale == 0 else scale
    C = np.array([(i, j) for i in range(M + 1) for j in range(M + 1 - i)]); n = len(C)
    F = np.zeros((n * K, d)); a = np.tile(np.arange(K), n); c = np.repeat(C, K, 0); r = np.arange(n * K)
    F[r, a] = 1
    for b in range(K): F[r, K + b * K + a] = np.minimum(c[:, b] / L, 1)
    th = np.concatenate([np.zeros(K), G.ravel()]); mean = F @ th; m = c.sum(1)
    P = np.eye(d); S = np.zeros(d); det = det0 = 0.; t = 0; got = real = 0.; wid = 0.; build = 0; phases = 0; saved = [np.zeros(2, int)]
    J = d * math.log(1 + N / (d * V)); price = math.sqrt(d / N) if rule == "priced" else 0
    while t < N:
        phases += 1; det0 = det
        w = np.sqrt(np.einsum("ij,jk,ik->i", F, P, F)); q = np.minimum(1, F @ S + BETA * w)
        Z = np.array(saved); ok = (Z[None] <= c[:, None]).all(-1); left = np.where(ok, (c[:, None] - Z[None]).sum(-1), 10 ** 9); src = left.argmin(1); b = left[r, src]
        val = q * np.maximum(N - t - b, 0) if rule == "weighed" else q - price * m
        best = np.flatnonzero(val >= val.max() - 1e-9); x = best[b[best].argmin()]
        z = Z[src[x]].copy(); need = c[x] - z
        for e in [i for i in np.argsort(-G[:, a[x]] * 0) for _ in range(need[i])]:  # building; the pay it brings is counted apart
            if t >= N: break
            z = z.copy(); real += G[:, e] @ np.minimum(z / L, 1); z[e] += 1; saved.append(z); build += 1; t += 1
        ww = w[x]
        while t < N:
            y = mean[x] + NOISE * rng.normal(); got += mean[x]; real += mean[x]; wid += 2 * BETA * ww; t += 1
            f = F[x]; g = P @ f; s = V + f @ g; det += math.log(s / V); S = S + g / s * (y - f @ S); P = P - np.outer(g, g) / s
            if det - det0 >= ELL: break
    top = mean.max(); live = max(((N - m) * mean).max(), 0)
    v = np.zeros((N + 2, N + 2))  # best plan that goes on improving, saves or not make no difference here (gains only add)
    for s in range(N - 1, -1, -1):
        i = np.arange(s + 1); j = s - i; p = np.minimum(np.stack([i, j], 1) / L, 1) @ G
        v[i, j] = np.maximum(p[:, 0] + v[i + 1, j], p[:, 1] + v[i, j + 1])
    formula = 2 * BETA * math.sqrt(N * math.exp(ELL) * (V + 2) * J) + M * (J / ELL + 1)
    return dict(best=v[0, 0], live=live, top=N * top, got=got, real=real, wid=wid, build=build, phases=phases, formula=formula, own=wid + M * phases, viol=rule == 'weighed' and N * top > got + wid + M * phases + 1e-6)
def table(title, rows):
    print(title); print("  N    M   rule     best plan  build+live  N*top |  real pay  finds only | building phases | shares of N*top: loss  widths  building  own bound  formula | violations of the weighed rule's bound (widths + M per phase)")
    for N, scale, M, rule in rows:
        R = [life(N, scale, M, world(i), rule, i) for i in range(6)]; z = {k: np.mean([r[k] for r in R]) for k in R[0]}; T = z["top"]
        print(f"{N:5d} {M:4d} {rule:8s} {z['best']:9.1f} {z['live']:10.1f} {T:8.1f} | {z['real']:8.1f} {z['got']:9.1f} | {z['build']:7.1f} {z['phases']:5.1f} | {1 - z['got'] / T:6.2f} {z['wid'] / T:6.2f} {z['build'] / T:6.2f} {z['own'] / T:7.2f} {z['formula'] / T:8.1f} | {sum(r['viol'] for r in R)}", flush=True)
table("same worlds as before: a practice is worth 1/N, so the useful building time is a share of the life", [(N, 0, N // 2, r) for N in (10, 20, 40, 80) for r in ("plain", "weighed", "priced")])
table("building takes 10 practices whatever N is", [(N, 10, 10, r) for N in (20, 80, 320, 1280, 5120, 20480) for r in ("plain", "weighed", "priced")])
