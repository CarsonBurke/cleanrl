"""Item 198: one pool of learning programs, square loss in [0,1], labels d-1 turns late, rate eta = 1/(5d).
Claim on every tape: pooled loss - loss of program i <= log(1/prior_i)/eta. Tries to break it, then shows why d is needed."""
import numpy as np
r = np.random.default_rng(0)
def excess(f, Y, prior, d, eta):
    l = (f - Y[:, None])**2; L = np.vstack([np.zeros(len(prior)), np.cumsum(l, 0)])
    T = len(Y); seen = np.maximum(np.arange(T) - d + 1, 0)            # losses 0 .. t-d are in
    w = np.log(prior) - eta * L[seen]; p = np.exp(w - w.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    pooled = (((p * f).sum(1) - Y)**2).sum()
    return ((pooled - L[-1]) * eta / np.log(1 / prior)).max()        # claim: <= 1
worst = {}
for d in (1, 3, 10, 30):
    w = -9.
    for _ in range(3000):
        T, m = r.integers(5, 400), r.integers(2, 6); prior = r.dirichlet(np.ones(m)); prior = np.clip(prior, 1e-6, None); prior /= prior.sum()
        kind = r.integers(3); blk = np.repeat(np.arange(T), d)[:T]
        f = r.random((T, m)) if kind == 0 else (r.random((T, m)) > .5) * 1. if kind == 1 else (r.random((T, m)) > .5)[blk] * 1.
        Y = (r.random(T) > .5) * 1. if kind < 2 else (r.random(T) > .5)[blk] * 1.
        if r.random() < .5: Y = np.where(r.random(T) < .8, f[:, 0], Y)
        w = max(w, excess(f, Y, prior, d, 1 / (5 * d)))
    worst[d] = w
print('largest excess / promised, by d:', {k: round(v, 3) for k, v in worst.items()})
for d in (1, 10, 30):  # one hidden bit repeated through each block of d; two programs, one always right
    T = 200 * d; Y = np.repeat((r.random(200) > .5) * 1., d); f = np.stack([Y, 1 - Y], 1)
    e = excess(f, Y, np.array([.5, .5]), d, 1 / (5 * d)) * np.log(2) * 5 * d
    print(f'd {d}: total excess loss {e:.2f}, per d {e / d:.2f}')
