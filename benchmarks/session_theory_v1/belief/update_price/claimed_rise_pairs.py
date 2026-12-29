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
