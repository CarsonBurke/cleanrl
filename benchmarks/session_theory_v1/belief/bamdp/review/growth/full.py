"""The world of growth.py at its size: 1,000 units, growth time 10 to 50, good ways pay 1 with chance p, others up to .3.
Part 1: exact optimum if growth is flat, then steep. Part 2: rules simulated, settings picked on other lives than those reported."""
import numpy as np, itertools
N = 1000

def best_step(p, b=.025, low=.3, G=31, lo=10, hi=50):
    """Every unfinished way is equally likely good and has a rising chance to end, so changing before the end never pays: one way at a time is no loss.
    State: time left t, best finished level f, own acts j. b: pay before growth, in the mean. Returns value, share of life before it settles, chance to hold a good way."""
    f = np.linspace(0, low, G); w = np.full(G, 1 / G)
    Z = lambda: np.zeros((N + 1, G))
    V, B, P = Z(), Z(), Z()
    H, HB, HP = (np.zeros((hi + 2, G)) for _ in range(3))
    M = np.maximum.outer(np.arange(G), np.arange(G))
    for t in range(1, N + 1):
        nH, nB, nP = H.copy(), HB.copy(), HP.copy()
        base = f * t
        for j in range(hi + 1):
            h = 0. if j < lo else 1 / (hi + 1 - j)
            low_v, low_b, low_p = ((w * (f + V[t - 1][M])).sum(1), (w * B[t - 1][M]).sum(1), (w * P[t - 1][M]).sum(1))
            j2 = min(j + 1, hi)
            v = h * (p * t + (1 - p) * low_v) + (1 - h) * (b + H[j2]); q = 1 + h * (1 - p) * low_b + (1 - h) * HB[j2]; g = h * (p + (1 - p) * low_p) + (1 - h) * HP[j2]
            s = v > base
            nH[j], nB[j], nP[j] = np.where(s, v, base), np.where(s, q, 0), np.where(s, g, 0)
        H, HB, HP = nH, nB, nP
        V[t], B[t], P[t] = H[0], HB[0], HP[0]
    return V[N][0] / N, B[N][0] / N, P[N][0]

def lives(p, shape, rule, L, seed, noise=0., help=0., fade=0.):
    """rule: dict(n acts per try, m tries at most, g keep the first that pays at least g, over: settle once the best pays `over` times the second of 3 or more,
    end: drop when its growth has ended low, look/thr: drop if after `look` acts it has gained less than thr). help: share of an act that also practises all other ways.
    fade: practice lost by a way for each act elsewhere."""
    r = np.random.default_rng(seed); w5 = 5 if noise else 1
    def new(k):
        c = np.where(r.random(k) < p, 1., .3 * r.random(k)); return np.stack([c, r.uniform(10, 50, k), .05 * r.random(k)], 1)
    def pay(w, j):
        x = np.minimum(1, np.maximum(j, 0) / w[:, 1]); return w[:, 2] + (w[:, 0] - w[:, 2]) * (x ** 2 if shape == 'rise' else (x >= 1))
    n, m, g, over, end, look, thr = (rule.get(k) for k in ('n', 'm', 'g', 'over', 'end', 'look', 'thr'))
    cur = new(L); own = np.zeros(L); since = np.zeros(L); bw = new(L); bown = np.zeros(L); blast = np.zeros(L); bl = np.full(L, -1.); b2 = np.full(L, -1.)
    k = np.zeros(L, int); done = np.zeros(L, bool); tot = np.zeros(L); hist = np.zeros((w5, L)); first = np.zeros(L); search = np.zeros(L)
    for t in range(N):
        e = own + help * (t - own)      # a new array: own is changed below
        x = pay(cur, e); tot += x; search += ~done
        o = x + noise * r.normal(size=L) if noise else x
        hist = np.roll(hist, 1, 0); hist[0] = o; own += 1; since += 1
        s = hist[:min(w5, 99)].mean(0)
        first = np.where(since == w5, s, first)
        a = ~done; fin = a & (since >= n); drop = np.zeros(L, bool)
        if g: 
            hit = a & (s >= g) & (since >= w5); done |= hit; fin &= ~hit
        if end: drop |= a & ~done & (since > 1) & (since >= w5) & (x >= cur[:, 0] - 1e-9)
        if look: drop |= a & ~done & (since == look) & (s - first < thr)
        z = fin | (drop & ~done)
        if z.any():
            up = z & (s > bl); b2 = np.where(up, bl, np.where(z & (s > b2), s, b2)); bw[up] = cur[up]; bown[up] = own[up]; blast[up] = t; bl = np.where(up, s, bl); k += z
            back = z & (k >= m)
            if over: back |= z & (k >= 3) & (bl > over * np.maximum(b2, .02))
            cur[back] = bw[back]; own[back] = np.maximum(0, bown[back] - fade * (t - blast[back])); done |= back
            go = z & ~back; q = new(L); cur[go] = q[go]; own[go] = 0; since[z] = 0
    return tot.mean() / N, search.mean() / N, (done & (cur[:, 0] == 1)).mean()

def pick(p, shape, grid, **kw):
    v = [(lives(p, shape, r, 1500, 7, **kw)[0], i) for i, r in enumerate(grid)]
    r = grid[max(v)[1]]; return lives(p, shape, r, 6000, 11, **kw), r
prod = lambda **k: [dict(zip(k, v)) for v in itertools.product(*k.values())]
ns, ms = (10, 15, 20, 25, 35, 50), (3, 5, 7, 10, 14, 20, 28, 40)
two = [r for r in prod(n=ns, m=ms) if r['n'] * r['m'] < N]
half = [dict(n=n, m=N // 2 // n) for n in ns]
one = prod(n=(25, 35, 50), m=(10, 14, 20, 28, 40), g=(.5,))
low = prod(n=(50,), m=(14, 20, 28, 40, 60), g=(.5,), end=(True,))
rat = prod(n=(25, 35, 50), m=(10, 14, 20, 28), over=(2., 3.))
early = prod(n=(25, 35, 50), m=(20, 40, 80, 150), g=(.5,), look=(2, 3, 5, 10, 15), thr=(.002, .005, .01, .02, .05, .1))
sh = lambda x: f"{x[0][0]:.2f} (b {x[0][1]:.2f}, good {x[0][2]:.2f}; {' '.join(f'{k}={v}' for k, v in x[1].items())})"
if __name__ == '__main__':
    import sys
    part = sys.argv[1]
    if part == 'opt':
        for p in (.03, .1, .3): print('step, exact optimum p', p, 'value %.3f, share before settling %.2f, ends on a good way %.2f' % best_step(p), flush=True)
        for p in (.03,): print('  if other ways pay nothing, all at birth nothing: %.3f, %.2f, %.2f' % best_step(p, b=0, low=0., G=1), flush=True)
    if part == 'rules':
        for shape, p in itertools.product(('step', 'rise'), (.03, .1, .3)):
            print(shape, 'p', p, '\n  two parts', sh(pick(p, shape, two)), '\n  half', sh(pick(p, shape, half)), '\n  keep the first good', sh(pick(p, shape, one)), '\n  and drop what ended low', sh(pick(p, shape, low)), '\n  scale not known: settle at a clear lead', sh(pick(p, shape, rat)),
                  *(('\n  and drop at an early look', sh(pick(p, shape, early))) if shape == 'rise' else ()), flush=True)
    if part == 'noise':
        for s in (.02, .05, .1, .3):
            print('rise p .03 noise', s, '\n  two parts', sh(pick(.03, 'rise', two, noise=s)), '\n  keep the first good', sh(pick(.03, 'rise', one, noise=s)), '\n  early look', sh(pick(.03, 'rise', [r for r in early if r['look'] >= 5] + prod(n=(35, 50), m=(20, 40, 80), g=(.5,), look=(20,), thr=(.05, .1, .2)), noise=s)), flush=True)
    if part == 'share':
        for shape in ('step', 'rise'):
            for h in (0, .01, .03, .1, .3): print(shape, 'p .03 help', h, '\n  two parts', sh(pick(.03, shape, two, help=h)), '\n  keep the first good', sh(pick(.03, shape, one, help=h)), flush=True)
        for d in (0, .03, .1, .3, 1): print('step p .03 fade', d, '\n  two parts', sh(pick(.03, 'step', two, fade=d)), '\n  keep the first good', sh(pick(.03, 'step', one, fade=d)), flush=True)
