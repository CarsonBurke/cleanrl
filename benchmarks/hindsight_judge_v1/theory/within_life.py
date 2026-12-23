"""Claim 4 on random two-world MDPs: which form of the performance-difference lemma survives averaging over a belief."""
import numpy as np
from itertools import product

S, A, H, g = 3, 2, 4, .9
rng = np.random.default_rng(0); worst = np.zeros(4); gap = []
for trial in range(50):
    Pw, Rw = rng.dirichlet(np.ones(S) * .5, (2, S, A)), rng.random((2, S, A)); b = rng.dirichlet((1, 1))
    old, new = rng.dirichlet(np.ones(A), (H, S)), rng.dirichlet(np.ones(A), (H, S))
    def values(pi):
        V, Q = np.zeros((2, H + 1, S)), np.zeros((2, H, S, A))
        for t in reversed(range(H)):
            Q[:, t] = Rw + g * np.einsum("wsap,wp->wsa", Pw, V[:, t + 1]); V[:, t] = (pi[t] * Q[:, t]).sum(-1)
        return V, Q
    (V, Q), (Vo, _) = values(new), values(old)
    D = b @ (V[:, 0, 0] - Vo[:, 0, 0])
    per_world = mean_critic = filtered = ret = 0
    for acts in product(range(A), repeat=H):
        for path in product(range(S), repeat=H - 1):
            s = (0, *path); like = np.ones(2); pre = []
            for t in range(H):
                pre.append(like.copy()); like = like * old[t, s[t], acts[t]]
                if t < H - 1: like = like * Pw[:, s[t], acts[t], s[t + 1]]
            for w in (0, 1):
                m = b[w] * like[w]; ret += m * sum(g ** t * Rw[w, s[t], acts[t]] for t in range(H))
                for t in range(H):
                    adv = V[:, t, s[t]] - Q[:, t, s[t], acts[t]]
                    now = b * pre[t]; now = now / now.sum() if now.sum() else b
                    per_world += m * g ** t * adv[w]; mean_critic += m * g ** t * (b @ adv); filtered += m * g ** t * (now @ adv)
    worst = np.maximum(worst, np.abs([per_world - D, filtered - D, b @ V[:, 0, 0] - ret - D, mean_critic - D]))
    gap.append(abs(mean_critic - D) / abs(D))
print("largest |error| over 50 MDPs: world-specific critic %.0e, critic averaged over belief given the trajectory so far %.0e, V(s0)-return %.0e, critic averaged over b_u %.3f" % tuple(worst))
print("critic averaged over b_u: median relative error %.3f, 90th percentile %.3f" % tuple(np.quantile(gap, (.5, .9))))
