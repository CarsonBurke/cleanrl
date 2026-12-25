"""Block rules on the rows of clues of belief_only_blocks.py: worst ratio to the Bayes loss over all N up to 16,384. An idle episode loses .01 while clues are left, a dig costs .25,
and nothing is lost once all are dug. The best plan for h episodes digs all d at once if .25 d < .01 h and idles otherwise, so a block either ends the search or changes nothing."""
import numpy as np
from blocks import math
M, NMAX = 2 ** 15, 2 ** 14; n = np.arange(NMAX + 1); h = np.arange(1, M + 1)
F = 1 / (1 + np.log2(np.append(h, M + 1.0))); law = {"free": F[:-1] - F[1:]}; law["free"][-1] += F[-1]
for name in ("told", "slow", "spread"):
    law[name] = np.zeros(M)
    for k in range(200000): j = int(math.log2(k + 1)); law[name][2 ** min(k, 15) - 1] += (k <= 14) / 15 if name == "told" else 1 / ((k + 1) * (k + 2)) if name == "slow" else 1 / (2 ** j * (j + 1) * (j + 2))
    law[name][-1] += 1 - law[name].sum()
for K in (1, 2, 4, 8, 16, 32):
    l, c = .01, .25; cost = np.minimum(l * h, c * K); dig = c * K < l * h; out = []; best = np.minimum(l * n, c * K)[1:]
    for name, v in law.items():
        p = v / cost; p /= p.sum(); T = np.zeros(NMAX + 1); idle = np.where(dig, 0, p); m = idle.nonzero()[0]; b, q = h[m], idle[m]; P = p[dig].sum()
        for t in range(1, NMAX + 1): T[t] = P * c * min(K, t) + (q * (l * np.minimum(b, t) + T[np.maximum(t - b, 0)])).sum()
        x = T[1:] / best; i = int(x.argmax()); out.append(f"{name} {x[i]:.2f} at N={i + 1}")
    T, left, k = np.zeros(NMAX + 1), n.copy(), 0; open_ = True
    while 2 ** k <= 2 * NMAX and open_: T += c * np.minimum(K, left) if c * K < l * 2 ** k else l * np.minimum(2 ** k, left); open_ = c * K >= l * 2 ** k; left = np.maximum(left - 2 ** k, 0); k += 1
    x = T[1:] / best; i = int(x.argmax()); print(f"clues {K:2d}: " + "; ".join(out) + f"; doubling {x[i]:.2f} at N={i + 1}", flush=True)
