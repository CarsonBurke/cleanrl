"""Route A in the noisy linear worlds of finds.py: price of a plan = expected loss (against one told the world who must still build, from here) / log det gained. Beliefs exact, the expectation by 256 draws. Seed 1."""
import numpy as np, math
K = 2; d = 6; V = .01
def world(i): return np.array([[.1, 1.], [0, .1]]) if i % 2 else np.array([[.1, 0], [1., .1]])
def life(N, L, M, G, rule, seed, probe=False):
    rng = np.random.default_rng([1, seed, N, M]); C = np.array([(i, j) for i in range(M + 1) for j in range(M + 1 - i)]); n = len(C); ix = {tuple(c): i for i, c in enumerate(C)}
    a = np.tile(np.arange(K), n); ci = np.repeat(np.arange(n), K); F = np.zeros((n * K, d)); F[np.arange(n * K), a] = 1
    for b in range(K): F[np.arange(n * K), K + b * K + a] = np.minimum(C[ci, b] / L, 1)
    mean = F @ np.concatenate([np.zeros(K), G.ravel()])
    dist = np.where((C[:, None] <= C[None]).all(-1), (C[None] - C[:, None]).sum(-1), 10 ** 6)  # from, to
    def path(z, c): return [ix[(i, C[z][1])] for i in range(C[z][0], C[c][0] + 1)] + [ix[(C[c][0], j)] for j in range(C[z][1], C[c][1] + 1)]
    P = np.eye(d); S = np.zeros(d); saved = {0}; t = 0; got = 0.; build = 0; last = None; acc = 0.; since = 0
    top = max(((N - C[ci].sum(1)) * mean).max(), 0)
    while t < N:
        r = N - t
        if last is None or acc > .1 or since > .1 * r:
            acc = 0.; since = 0; sv = np.array(sorted(saved)); D = dist[sv]; src = sv[D.argmin(0)]; need = D.min(0); g = F @ P; w2 = (g * F).sum(1); I = np.log1p(w2 / V)
            if rule == "finds": val = np.minimum(1, F @ S + np.sqrt(w2)) * np.maximum(r - need[ci], 0); x = int(np.flatnonzero(val >= val.max() - 1e-9)[0])
            else:
                Q = np.clip((S + rng.normal(size=(256, d)) @ np.linalg.cholesky(P + 1e-12 * np.eye(d)).T) @ F.T, -1, 1)
                V0 = np.maximum((Q * np.maximum(r - need[ci], 0)).max(1), 0); E = np.empty(n * K)
                for c in range(n):
                    T = need[c] + 1
                    if T > r: E[ci == c] = np.inf; continue
                    nd = np.minimum(need, dist[path(src[c], c)].min(0)); V1 = np.maximum((Q * np.maximum(r - T - nd[ci], 0)).max(1), 0)
                    for x in np.flatnonzero(ci == c): E[x] = (V0 - Q[:, x] - V1).mean()
                x = int((E / I).argmin()) if rule == "bits" else int((np.maximum(E, 0) ** 2 / I).argmin())
            last = x
        x = last; c = ci[x]
        sv = np.array(sorted(saved)); z = sv[dist[sv, c].argmin()]; b = dist[z, c]
        if b: saved |= set(path(z, c)); build += min(b, N - t); t += b
        if t >= N: break
        y = mean[x] + .1 * rng.normal(); got += mean[x]; t += 1; since += 1
        f = F[x]; g = P @ f; s = V + f @ g; acc += math.log(s / V); S = S + g / s * (y - f @ S); P = P - np.outer(g, g) / s
    return top, got, build
print("loss as a share of what one told the world makes who must also build: finds rule (width 1), cheapest expected loss per log det, squared loss per log det; building episodes")
for N, L, M in [(10, 10, 5), (20, 20, 10), (40, 40, 20), (80, 10, 10), (320, 10, 10), (1280, 10, 10)]:
    out = []
    for rule in ("finds", "bits", "squared"):
        R = np.array([life(N, L, M, world(i), rule, i) for i in range(8)]); out.append(f"{rule} {1 - R[:, 1].sum() / R[:, 0].sum():.3f} (building {R[:, 2].mean():.0f})")
    print(N, L, M, "; ".join(out), flush=True)
