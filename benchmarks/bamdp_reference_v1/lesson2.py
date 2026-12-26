"""Route A. Loss of a plan in a world = what an agent told the world (who must still build) would make from here, less pay and what it would make after. Seed 1.
Finite classes of worlds, no noise, exact beliefs. A find x: b[x] episodes of building once, then q[w,x] per episode; prefix: way[x] = finds saved on the way."""
import numpy as np, math, functools
rng = np.random.default_rng(1)
class World:
    def __init__(s, q, b, src, N, way=None): s.q, s.b, s.src, s.N = q, np.asarray(b), np.asarray(src), N; s.way = way  # way(x, built) -> episodes needed
    def need(s, built): return np.where(built, 0, s.b) if s.way is None else s.way(built)
def told(W, r, need): return np.maximum(W.q * np.maximum(r - need, 0), 0).max(1)   # per world
def after(W, built, x):
    b = built.copy(); b[x] = True
    if W.way is not None: b[1:x + 1] = True
    return b
def losses(W, r, built, X):
    need = W.need(built); V = told(W, r, need); L = np.empty((len(W.q), len(X)))
    for i, x in enumerate(X):
        T = need[x] + 1
        L[:, i] = np.where(T <= r, V - W.q[:, x] - told(W, max(r - T, 0), W.need(after(W, built, x))), V)
    return L, need
def run(W, prior, w, rule, g):
    p = prior.copy(); built = np.zeros(len(W.b), bool); built[W.b == 0] = True; r = W.N; paid = 0; X = np.arange(len(W.b)); tests = 0
    while r > 0:
        need = W.need(built)
        if p.max() > 1 - 1e-12:  # world known: do what is best
            x = int((W.q[p.argmax()] * np.maximum(r - need, 0)).argmax()); paid += W.q[w, x] * max(r - need[x], 0); break
        # only finds that differ in outcome or in need matter: cheapest of each (source, saved)
        L, need = losses(W, r, built, X); E = p @ L
        if rule == "bits":
            I = np.array([entropy(p, W.q[:, x]) for x in X]); x = int(np.where(I > 1e-12, E / np.maximum(I, 1e-300), np.where(E <= 1e-12, 0, np.inf)).argmin())
        elif rule == "equal":
            S = np.unique(W.src); best = np.array([X[W.src == s][E[W.src == s].argmin()] for s in S]); P = E[best]
            x = int(best[P.argmin()]) if P.min() <= 1e-12 else int(g.choice(best, p=(1 / P) / (1 / P).sum()))
        elif rule == "greedy": x = int((p @ W.q * np.maximum(r - need, 0)).argmax())
        elif rule == "hopeful": x = int((np.where(p[:, None] > 0, W.q, 0).max(0) * np.maximum(r - need, 0)).argmax())
        elif rule == "aim":
            b = (W.q * np.maximum(r - need, 0)).argmax(1); I = np.array([mutual(p, W.q[:, x], b) for x in X]); x = int(np.where(I > 1e-12, E / np.maximum(I, 1e-300), np.where(E <= 1e-12, 0, np.inf)).argmin())
        k = need[x] + 1
        if k > r: break
        if need[x] == 0 and E[x] <= 1e-12 and np.ptp(W.q[p > 0, x]) < 1e-12: paid += W.q[w, x] * r; break  # nothing left to lose or to learn
        paid += W.q[w, x]; r -= k; built = after(W, built, x); p = p * (np.abs(W.q[:, x] - W.q[w, x]) < 1e-12); p /= p.sum()
    return paid
def mutual(p, o, b): return entropy(p, o) + entropy(p, b) - entropy(p, np.unique(np.round(o, 9), return_inverse=True)[1] * 1000. + b)
def entropy(p, o):
    _, i = np.unique(np.round(o, 12), return_inverse=True); m = np.bincount(i, p); m = m[m > 0]; return -(m * np.log(m)).sum()
def report(name, W, prior, careful=None, reps=20, worlds=None):
    V0 = told(W, W.N, W.need(W.b == 0)); ws = range(len(W.q)) if worlds is None else np.random.default_rng(1).choice(len(W.q), worlds, p=prior); pr = prior if worlds is None else np.full(worlds, 1 / worlds)
    v = V0[list(ws)]; print(f"{name}: told {pr @ v:.1f}" + (f", a careful agent loses {careful:.2f}" if careful is not None else ""), end=" | loss of ")
    for rule in ("equal", "bits", "aim", "hopeful", "greedy"):
        got = np.array([np.mean([run(W, prior, w, rule, np.random.default_rng([w, i])) for i in range(reps if rule == "equal" else 1)]) for w in ws])
        print(f"{rule} {pr @ (v - got):.2f}", end="; ")
    print(flush=True)
def skipped(n, m, eta, p):
    N = n + m; s = .9 * m / N; q = np.zeros((2, n + 1)); q[:, 0] = s; q[0, 1:] = eta; q[0, n:] = 1; idx = np.arange(n + 1)
    def way(built): return np.maximum(idx - np.flatnonzero(built).max(), 0) * (idx > 0)
    return World(q, idx, [0] + [1] * n, N, way), np.array([p, 1 - p])
for n, m in [(90, 10), (900, 100)]:
    for p in (.5, .05): W, pr = skipped(n, m, .05, p); report(f"tests_skipped n={n} m={m} chance {p}", W, pr, 2 * .9 * m / (n + m))
def probes(K, M, N, good, prior, shift=0, base=0.):  # probe i shows a tenth of skill i + shift
    q = np.hstack([good, np.roll(good, -shift, 1) / 10, np.full((len(good), 1), base)]); return World(q, [M] * K + [1] * K + [0], list(range(K)) + [K + i for i in range(K)] + [2 * K], N), prior
for K, M, N in [(10, 100, 1000), (10, 100, 5000), (10, 20, 200)]:
    for shift in (0, 1): W, pr = probes(K, M, N, np.eye(K), np.full(K, 1 / K), shift); report(f"one good of {K}, M={M} N={N}, probe tells of {'another' if shift else 'its own'}", W, pr, (K + 1) - .2)
K = 8; bits8 = np.array([[w >> i & 1 for i in range(K)] for w in range(2 ** K)], float)
for p in (.1, .5):
    for M, N in [(100, 1000), (20, 200)]:
        for shift in (0, 1): pr = (p ** bits8 * (1 - p) ** (1 - bits8)).prod(1); W, pr = probes(K, M, N, bits8, pr, shift); report(f"{K} independent, good with chance {p}, M={M} N={N}, probe tells of {'another' if shift else 'its own'}", W, pr, reps=5, worlds=60)
# junk: k facts that can never matter, each cheap to learn; one rare fact that does
for k in (2, 5, 8):
    for e in (.1, .01):
        rows = []; pr = []
        for rare in (0, 1):
            for j in range(2 ** k): rows.append([.5, rare * 1., rare * .1] + [.45 + .02 * (j >> i & 1) for i in range(k)]); pr.append((e if rare else 1 - e) / 2 ** k)
        N = 1000; W = World(np.array(rows), [0, 50, 1] + [0] * k, [0, 1, 2] + [3 + i for i in range(k)], N); report(f"{k} junk facts, rare fact e={e} N={N}", W, np.array(pr), 1.0, reps=3, worlds=40)
