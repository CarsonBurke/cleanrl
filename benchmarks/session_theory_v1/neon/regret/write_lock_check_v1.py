"""Exact check of the one-bit write lock (NOTES_RULE after 380, WriteResponse.lean).
S = +-1 and J = 1,2 fresh and fair; one bit is written; then Q = 1,2 fair; answer a pays a S (3 if Q = J else 1).
All 16 writes x 16 readers are enumerated. Slope following uses exact expected pay, no sampling."""
import itertools
import numpy as np

types = [(S, J) for S in (1, -1) for J in (1, 2)]
G = np.array([[S * (3 if Q == J else 1) for Q in (1, 2)] for S, J in types], float)   # type x question


def pay(w, r):                       # w[type] = mean code in [-1,1]; r[code, question] = mean answer
    p = np.stack([(1 + w) / 2, (1 - w) / 2], 1)
    return np.einsum('tc,cq,tq->', p, r, G) / 8


W = [np.array(x, float) for x in itertools.product((1, -1), repeat=4)]
D = [np.array(x, float).reshape(2, 2) for x in itertools.product((1, -1), repeat=4)]
V = np.array([[pay(w, r) for r in D] for w in W])
print('best pay with one bit', V.max(), '| best with the whole record', np.abs(G).mean())
strict = []
for i, w in enumerate(W):
    for j, r in enumerate(D):
        nb = [V[k, j] for k in range(16) if (W[k] != w).sum() == 1] + [V[i, k] for k in range(16) if (D[k] != r).sum() == 1]
        if V[i, j] > max(nb) + 1e-12:
            strict.append(V[i, j])
print('pairs no single change improves (strict):', {v: strict.count(v) for v in sorted(set(strict))})
rng = np.random.default_rng(1); n = 20000
th = rng.normal(size=(n, 4)); ph = rng.normal(size=(n, 2, 2))
for _ in range(4000):                # slope of expected pay in both, tanh units
    w, r = np.tanh(th), np.tanh(ph); p = np.stack([(1 + w) / 2, (1 - w) / 2], 2)
    gr = np.einsum('ntc,tq->ncq', p, G) / 8
    gw = np.einsum('ncq,tq->ntc', r, G) / 8; gw = (gw[:, :, 0] - gw[:, :, 1]) / 2
    th += .5 * gw * (1 - w * w); ph += .5 * gr * (1 - r * r)
w, r = np.tanh(th), np.tanh(ph); p = np.stack([(1 + w) / 2, (1 - w) / 2], 2)
v = np.einsum('ntc,ncq,tq->n', p, r, G) / 8
print('slope on both together from 20000 random starts: ends near 2: %.3f, near 1: %.3f, other %.3f' % ((v > 1.9).mean(), (abs(v - 1) < .1).mean(), ((v <= 1.9) & (abs(v - 1) >= .1)).mean()))
# keep rows apart only when their best answers differ, judged on the full record, not through today's reader
prof = np.sign(G); codes = np.unique(prof, axis=0, return_inverse=True)[1].ravel()
wr = np.where(codes == codes[0], 1., -1.)
print('group by best answers: %d codes needed, pay %.1f' % (codes.max() + 1, max(pay(wr, r) for r in D)))
