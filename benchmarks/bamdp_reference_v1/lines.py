"""The rule of BamdpBuild.lean: the same expected loss on the next practice of every line and on stopping. Seed 1.
q[w, i, k]: pay of practice k of line i in world w, shown when it is practised; the state is kept. Stopping with (i, k): build it and live by it.
Loss is against V[w], the best single state built at once and lived by to the end."""
import numpy as np
def course(q, N):  # pay of building each state at once and living by it; the best of them
    k = np.arange(q.shape[2]); Z = np.concatenate([np.zeros(q.shape[:2] + (1,)), q.cumsum(2)[:, :, :-1]], 2) + q * np.maximum(N - k, 0); return Z.max((1, 2)), Z
def life(q, prior, w, g, N):
    W, I, D = q.shape; p = prior.copy(); m = np.zeros(I, int); top = q.max((1, 2)); V, Z = course(q, N); made = 0.; ix = np.arange(I)
    rho = V[:, None] - Z.reshape(W, -1)
    st = None
    for t in range(N):
        if st is None: st = p @ rho; x = int(st.argmin()); R = max(st[x], 0.)
        c = np.minimum(m, D - 1); P = np.append(p @ (top[:, None] - q[:, ix, c]), R)
        if P.min() <= 1e-12: a = int(np.flatnonzero(P <= 1e-12)[-1])
        else: a = int(g.choice(I + 1, p=1 / P / (1 / P).sum()))
        if a == I:
            i, k = divmod(x, D); n = N - t - max(k - m[i], 0); return V[w] - made - q[w, i, m[i]:k].sum() - q[w, i, k] * max(n, 0), t
        o = q[w, a, c[a]]; made += o; keep = np.abs(q[:, a, c[a]] - o) < 1e-12; m[a] += 1
        if (keep | (p == 0)).all(): continue
        p = p * keep; p /= p.sum(); st = None
    return V[w] - made, N
def report(name, q, prior, N, test, reps=200):
    g = np.random.default_rng(1); ws = g.choice(len(q), reps, p=prior); R = np.array([life(q, prior, w, g, N) for w in ws]); V = course(q, N)[0]
    print(f"{name}: told {prior @ V:.1f} | rule loses {R[:, 0].mean():.2f} (error {R[:, 0].std() / reps ** .5:.2f}), practises {R[:, 1].mean():.0f} | test-then-live loses at most {test:.2f}, lines + 1 = {q.shape[1] + 1}, bound {test * (q.shape[1] + 1):.0f}", flush=True)
def lines(build, probe, M):  # build[w, i], probe[w, j]
    q = np.zeros((len(build), build.shape[1] + probe.shape[1], M + 1)); q[:, :build.shape[1], M] = build; q[:, build.shape[1]:, :] = probe[:, :, None]; return q
K = 10
for M, N in [(100, 1000), (100, 5000), (20, 200)]:
    for s in (0, 1): report(f"one good of 10, M={M} N={N}, probe tells of {'another' if s else 'its own'}", lines(np.eye(K), np.roll(np.eye(K), -s, 1) / 10, M), np.full(K, 1 / K), N, (K + 1) / 2 - 1 / K - .09)
K = 8; b = np.array([[w >> i & 1 for i in range(K)] for w in range(2 ** K)], float)
for p in (.1, .5):
    for M, N in [(100, 1000), (20, 200)]:
        for s in (0, 1):
            pr = (p ** b * (1 - p) ** (1 - b)).prod(1); T = sum(pr[w] * (np.flatnonzero(b[w])[0] + .9) for w in range(1, 2 ** K))
            report(f"8 independent, good with chance {p}, M={M} N={N}, probe tells of {'another' if s else 'its own'}", lines(b, np.roll(b, -s, 1) / 10, M), pr, N, T)
for n, m in [(90, 10), (900, 100), (100, 900)]:
    for p in (.5, .05):
        N = n + m; s = .9 * m / N; q = np.zeros((2, 2, n + 1)); q[:, 0] = s; q[0, 1, 1:] = .05; q[0, 1, n] = 1
        report(f"tests_skipped n={n} m={m} chance {p}", q, np.array([p, 1 - p]), N, p * 1.95 + (1 - p) * 2 * s)
# four lines, each dead or done after 10, 20 or 40 practices (chances .4 .2 .2 .2), and paying 1 or .6 when done; on the way a live line pays .2 of its progress
import itertools
kinds = [(0, 0, .4)] + [(b, v, .1) for b in (10, 20, 40) for v in (1., .6)]; D = 41
def path(b, v): return np.zeros(D) if b == 0 else np.where(np.arange(D) >= b, v, .2 * np.arange(D) / b)
C = np.array([path(b, v) for b, v, _ in kinds]); pr = np.array([k[2] for k in kinds])
ws = list(itertools.product(range(len(kinds)), repeat=3)); q = np.array([C[list(w)] for w in ws]); prior = np.array([pr[list(w)].prod() for w in ws])
for N in (100, 1000, 10000):
    V = course(q, N)[0]; top = q.max((1, 2))
    # one plan to compare with: two practices of every line show whether it lives and how fast; build the fastest; if it pays .6 build the next live one while worth it
    loss = 0.
    for w, P, W, v in zip(ws, prior, V, top):
        live = sorted([(kinds[c][0], kinds[c][1]) for c in w if c]); c = 6 * v
        best = (0, 0.)
        for j, (b, u) in enumerate(live):
            c += (b - 1) * v; best = max(best, (u * (N - b) + (.1 * (b - 1)), u), key=lambda z: z[0])
            if u == 1 or N < 200: break
        loss += P * (c + W - best[0])
    report(f"three lines, unknown building time, dead lines, unknown worth, N={N}", q, prior, N, loss)
