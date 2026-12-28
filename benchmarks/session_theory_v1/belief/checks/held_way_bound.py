"""Whole-life loss of an agent that writes its way every turn, against the told optimum.

Episodes of H turns from a common start. U_j the held way's worth at age j, A its advantage.
Each write moves chances a share lam towards the greedy act, spoilt by an error but never
below A = 0 (safe at every place and age). delta_t is its worst shortfall
lam A(best) - A(new). Claim: loss over E episodes <= (1 + 1/lam)(H R + sum delta), and
<= H R + sum delta for lam = 1. All sums exact, bodies of known law, writes supplied.
"""
import numpy as np

rng = np.random.default_rng(1)
S, A, H, E = 5, 4, 8, 60
tight = {1.0: 0.0, 0.3: 0.0, 0.05: 0.0}
for lam in tight:
    for trial in range(25):
        P = rng.dirichlet(0.3 * np.ones(S), size=(S, A))
        r = rng.random((S, A))
        noise = rng.choice([0.0, 0.05, 0.3])

        def worth(p):
            U = np.zeros((H + 1, S))
            for j in reversed(range(H)):
                U[j] = (p[j] * (r + P @ U[j + 1])).sum(1)
            return U

        best = np.zeros((H + 1, S))
        for j in reversed(range(H)):
            best[j] = (r + P @ best[j + 1]).max(1)
        p = rng.dirichlet(np.ones(A), size=(H, S))
        loss = total = 0.0
        for ep in range(E):
            mu = np.eye(S)[0]
            for j in range(H):
                loss -= mu @ (p[j] * r).sum(1)
                mu = np.einsum("s,sa,sat->t", mu, p[j], P)
                U = worth(p)
                Q = r[None] + np.einsum("sat,jt->jsa", P, U[1:])
                Adv = Q - U[:-1][..., None]
                read = Adv + noise / (1 + 0.1 * (ep * H + j)) * rng.normal(size=Adv.shape)
                pick = np.eye(A)[read.argmax(-1)]
                safe = (pick * Adv).sum(-1) >= 0
                new = np.where(safe[..., None], (1 - lam) * p + lam * pick, p)
                total += max(0.0, (lam * Adv.max(-1) - (new * Adv).sum(-1)).max())
                p = new
            loss += best[0, 0]
        bound = (H + total) * (1 if lam == 1 else 1 + 1 / lam)
        assert loss <= bound + 1e-9, (lam, loss, bound)
        tight[lam] = max(tight[lam], loss / bound)
    print(f"share moved {lam}: bound held in 25 bodies, largest loss/bound {tight[lam]:.3f}")
