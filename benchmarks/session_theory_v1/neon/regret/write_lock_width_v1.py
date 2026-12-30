"""How often slope following locks on the body of write_lock_check_v1 when the memory has more codes than needed,
and how many codes are left once codes with the same best answers are merged. Exact expected pay, no sampling.
Usage: write_lock_width_v1.py CODES [nq]   (nq > 2 gives a harder relative: more J and Q values)"""
import sys
import numpy as np

K = int(sys.argv[1]); m = int(sys.argv[2]) if len(sys.argv) > 2 else 2
types = [(S, J) for S in (1, -1) for J in range(m)]
G = np.array([[S * ((2 * m - 1) if Q == J else 1) for Q in range(m)] for S, J in types], float)   # J=Q outweighs the rest
c = 1 / (len(types) * m); best = np.abs(G).sum() * c
rng = np.random.default_rng(1); n = 4000
th = rng.normal(size=(n, len(types), K)); ph = rng.normal(size=(n, K, m))
for _ in range(6000):
    p = np.exp(th - th.max(2, keepdims=True)); p /= p.sum(2, keepdims=True); r = np.tanh(ph)
    gr = np.einsum('ntc,tq->ncq', p, G) * c; g = np.einsum('ncq,tq->ntc', r, G) * c
    th += 1. * p * (g - (p * g).sum(2, keepdims=True)); ph += 1. * gr * (1 - r * r)
v = np.einsum('ntc,ncq,tq->n', p, r, G) * c / best
used = np.array([len({tuple(np.sign(r[i][k]).astype(int)) for k in set(p[i].argmax(1))}) for i in range(n)])
ok = v > .97
print(f'codes={K} values of J,Q={m}: pay/best mean {v.mean():.3f}, stuck {1-ok.mean():.4f}, '
      f'distinct answers in use when solved {used[ok].mean() if ok.any() else np.nan:.2f} (2 needed)')
