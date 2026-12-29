"""Wrong comparisons of acts by a frozen critic, free of any level and of any reference pay (Astra's difference; reads claimed_rise.py's saved cells).

C(k) = pay of the episode k from the checkpoint less the leads q(s, a) - v(s) summed along it.  With Q the frozen rule's true worth in the episode,
C(k) = V(first place) + sum of [(Q - q) less its mean over the rule's acts] in a sure body, so a miss that is one for all acts of a place drops out,
and C(k) - C(j) needs no reference: starts are drawn alike.  Means over lives of life means over checkpoints.
Argument: natural or old.  Not guessed beforehand: Astra had worked out the means from the printed table.
"""
import sys

import numpy as np

z = np.load(f"/var/tmp/oab/lead/claimed_rise_{sys.argv[1]}.npz")
X, L = z["X"], list(z["lags"])
C = X[..., 3] - X[..., 0]
for k, j in ((5, 2), (10, 2), (20, 2), (40, 2), (-2, -10)):
    d = C[:, :, L.index(k)] - C[:, :, L.index(j)]
    d = d[:, np.isfinite(d[0])]
    m = d.mean(1)
    print(f"{sys.argv[1]}, {k:3d} against {j:3d}: {m.mean():6.0f} ± {m.std(ddof=1) / len(m) ** .5:4.0f} | above 0: lives {(m > 0).sum()}/{len(m)}, cells {(d > 0).sum()}/{d.size} | by checkpoint {d.mean(0).round().astype(int)}")

# One life, one checkpoint, exact (Astra): if q misses by a level only, C(k) = V(start k) whatever the later rules did, so with starts drawn alike and
# apart the later C are exchangeable: every order of the lags is equally likely.  Statistic: rank correlation of C with the lag, above nought.
from itertools import permutations  # noqa: E402

later = [L.index(k) for k in (1, 2, 3, 5, 10, 20, 40)]
P = np.array(list(permutations(range(len(later)))))
null = P @ np.arange(len(later))
for i, ep in enumerate(z["eps"]):
    s = np.array([c.argsort().argsort() @ np.arange(len(later)) for c in C[:, i][:, later]])
    p = np.array([(null >= x).mean() for x in s])
    print(f"{sys.argv[1]}, checkpoint {ep}: exact one-sided chance, by life: median {np.median(p):.4f}, largest {p.max():.4f}; at or under .05 in {(p <= .05).sum()}/{len(p)}, under .001 in {(p < .001).sum()}")

# A whole life at once (Astra): lags from 2 up to the next checkpoint, no episode used twice.  Under a level miss alone each block, given those
# before it, has every order equally likely though the checkpoint changes; the count of pairs in rising order then has an exact law.
eps = list(z["eps"])
blocks = [[L.index(k) for k in (2, 3, 5, 10, 20, 40) if k <= (eps[i + 1] - e if i + 1 < len(eps) else 40)] for i, e in enumerate(eps)]
law = np.ones(1)
for b in blocks:
    for m in range(1, len(b) + 1):
        law = np.convolve(law, np.ones(m) / m)
up = np.array([sum(c[i, b[y]] > c[i, b[x]] for i, b in enumerate(blocks) for y in range(len(b)) for x in range(y)) for c in C])
tail = np.array([law[u:].sum() for u in up])
print(f"{sys.argv[1]}, whole life, {sum(map(len, blocks))} episodes, {len(law) - 1} pairs, {np.arange(len(law)) @ law:.1f} by chance: rising {sorted(up.tolist())}, median {np.median(up)}; chance by life: median {np.median(tail):.1e}, largest {tail.max():.3f}, at or under .02 in {(tail <= .02).sum()}/{len(tail)}")
