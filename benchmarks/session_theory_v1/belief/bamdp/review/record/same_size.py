"""keys.py (jobs 47738, 47742) with key sets of one size: there the sets had 2 to 23 of 26 features and one had all, so a score could rank them by size alone.
Same bodies, record and solve (v .1, p 1). For each size 40 sets; rank correlation of three scores with life lost, and how much of the way from a set drawn blindly to the best of the 40 each choice goes. Last: all sizes mixed as there, with the size itself as score.
Also how many of the 36 place-acts the 80 random acts left unlived."""
import sys, numpy as np
sys.path.insert(0, "/var/tmp/practice_theory/num")
src = open("/var/tmp/practice_theory/num/keys.py").read().replace("\nmain()\n", "\n"); exec(src)
for H in (0., 1., 3.):
    for size in (4, 8, 13, 18, None):
        cor, way, gain, un = [], [], [], []
        for i in range(40):
            rng = np.random.default_rng(1000 + i); r, nx, pool = body(rng, H); V = best(r, nx)
            n = np.tile(np.arange(N, 0, -1), LIVES); s = []; a = rng.integers(A, size=N * LIVES)
            for l in range(LIVES):
                c = rng.integers(S)
                for t in range(N): s.append(c); c = nx[c, a[l * N + t]]
            s = np.array(s); rec = (n, s, a, r[s, a], nx[s, a]); y = rec[3]; un.append(36 - len(set(zip(s, a)))); F = pool.shape[-1]; row = []
            for _ in range(K):
                m = np.zeros(F, bool); m[rng.permutation(F)[:size]] = True
                if size is None: m = rng.random(F) < rng.uniform(.1, .9)
                X = keys(pool, m); w, D = solve(X, rec, .1, 1.); e, l = cost(D, y, .1, 1.); row.append((e + l, e, ((y - D @ w) ** 2).sum(), -m.sum(), loss(X, w, r, nx, V)))
            R = np.array(row); q = R[:, -1]; J = range(4 if size is None else 3)
            cor.append([np.corrcoef(rk(R[:, j]), rk(q))[0, 1] for j in J]); gain.append([q.mean() - q[R[:, j].argmin()] for j in J] + [q.mean() - q.min()])
        c, g = np.array(cor), np.array(gain); se = lambda v: f"{v.mean():.2f} ({v.std(ddof=1) / 40 ** .5:.2f})"
        print(f"H {H:g} size {size or 'mixed'} unlived {np.mean(un):.1f} of 36 | rank corr, L, first half, residual{', size' if size is None else ''}:", *[se(c[:, j]) for j in range(c.shape[1])], "| less lost than a blind draw:", *[se(g[:, j]) for j in range(g.shape[1] - 1)], "| best of 40:", se(g[:, -1]), flush=True)
