"""Rules for loops with gaps, exact, in the worlds of loops.py (same draws, plus rules it did not have). Loss in % of the best learner that knows the chances."""
import sys, itertools, numpy as np
src = open(''+__file__.rsplit('/',1)[0]+'/loops_sim.py').read().split("names = [")[0]; exec(src)
def seen(w, e, seed):                         # the chances as a learner with errors of sd e in the logit has them
    if not e: return w
    z = np.random.default_rng(seed).normal(0, e, 6); o = w[0] / (1 - w[0]) * np.exp(z); return (o / (1 + o),) + w[1:]
old = choose
def choose(name, w, st, n):
    if name.startswith('off'): return old('less its cost', seen(w, float(name[4:]), int(w[1].sum())), st, n)
    if name == 'single gap n(G-g)q':          # each gap by its own chance, the loop's gain, no other gap counted
        a = np.full(n.shape, -1); b = np.zeros(n.shape)
        for i, l in enumerate(w[3]):
            if any(st[k] == 2 for k in l): continue
            for k in l:
                if st[k] == 0:
                    v = n * (w[4][i] - rate(w, st)) * w[0][k]; t = v > b; a[t] = k; b[t] = v[t]
        return a
    if name == 'single gap less cost':
        a = np.full(n.shape, -1); b = np.zeros(n.shape)
        for i, l in enumerate(w[3]):
            if any(st[k] == 2 for k in l): continue
            for k in l:
                if st[k] == 0:
                    v = (n - w[1][k]) * (w[4][i] - rate(w, st)) * w[0][k] - w[1][k] * rate(w, st); t = v > b; a[t] = k; b[t] = v[t]
        return a
    if name == 'near_best, first listed':
        H = max(1, w[4].max()); a = np.full(n.shape, -1)
        for Q, C, m, d, k, left, now in plans(w, st)[::-1]: a[n * Q * max(d, 0) > C * H] = k
        return a
    return old(name, w, st, n)
names = ['gap alone', 'n(G-g)q', 'single gap n(G-g)q', 'single gap less cost', 'less its cost', 'near_best, first listed', 'off 0.5', 'off 1', 'off 2']
def bound(w):
    q, c, g, loops, G = w; H = max(1, G.max()); n = np.array([200, 500, 1000, 2000.])
    return sum(np.minimum(sum(c[k] for k in l) * H, n * np.prod([q[k] for k in l]) * max(G[i] - g, 0)) for i, l in enumerate(loops))
def told(w):
    q, c, g, loops, G = w; s = 0.
    for o in itertools.product((0, 1), repeat=6): s += np.prod([q[k] if o[k] else 1 - q[k] for k in range(6)]) * max([g] + [G[i] for i, l in enumerate(loops) if all(o[k] for k in l)])
    return s * np.array([200, 500, 1000, 2000])
if __name__ == '__main__':
    print('loss, mean (worst) of 40 worlds; acts 200, 500, 1000, 2000')
    for kind in ['one gap each', 'three gaps each', 'shared gaps', 'decoys']:
        W = [world(kind) for _ in range(40)]; B = np.array([value(w, 'best') for w in W])
        for nm in names:
            L = 100 * (1 - np.array([value(w, nm) for w in W]) / B); assert L.min() > -1e-9
            print(f'{kind:16s} {nm:24s}', '  '.join(f'{a:5.1f} ({b:5.1f})' for a, b in zip(L.mean(0), L.max(0))), flush=True)
        T = np.array([told(w) for w in W]); X = np.array([bound(w) for w in W]); assert (T >= B - 1e-6).all()
        print(f'{kind:16s} bound of near_best, % of best', *(f'{v:5.1f}' for v in (100 * X / B).mean(0)), '| told over best', *(f'{v:5.1f}' for v in (100 * (T / B - 1)).mean(0)), flush=True)
