"""A body that meets the whole-life bound, so a smaller constant would be caught.

"Stay" pays 1 and goes on; leaving at age j with c pays c in all over the turns left. The way
held leaves with U_j, sigma stays. A(sigma) = 1 + U_{j+1} - U_j; each write sets
U_j <- U_j + lam A(sigma) - delta. Then writes that may also do harm (referee's lemma):
loss <= H R + sum [delta_t + (H - 1) eta_t] for lam = 1, on random bodies of known law.
"""
import numpy as np


def life(H, lam, delta, episodes):
    U, loss, writes = np.zeros(H + 1), 0.0, 0
    for _ in range(episodes):
        loss += H - U[0]  # leaves at once; pay spread over the episode, later writes cannot touch it
        for _ in range(H):
            U[:-1] = U[:-1] + lam * (1 + U[1:] - U[:-1]) - delta
            writes += 1
    return loss, (H + delta * writes) * (1 if lam == 1 else 1 + 1 / lam)


for H, lam, delta, ep in ((8, 1, 0, 50), (8, 1, 0.05, 2000), (1, 0.05, 0, 2000), (8, 0.05, 0.002, 2000), (8, 0.05, 0, 2000)):
    loss, bound = life(H, lam, delta, ep)
    print(f"H {H} lam {lam} delta {delta}: loss {loss:.1f} bound {bound:.1f} ratio {loss/bound:.3f}")
    assert loss <= bound + 1e-9
assert life(8, 1, 0, 50)[0] == 8

rng, worst, S, A, H = np.random.default_rng(1), 0.0, 5, 4, 6
for _ in range(60):
    P, r = rng.dirichlet(0.3 * np.ones(S), size=(S, A)), rng.random((S, A))
    star = np.zeros((H + 1, S))
    for j in reversed(range(H)):
        star[j] = (r + P @ star[j + 1]).max(1)
    p, loss, charge = rng.integers(A, size=(H, S)), 0.0, 0.0
    at, s0 = np.arange(S), 0
    for _ in range(40):
        mu = np.eye(S)[s0]
        for j in range(H):
            loss -= mu @ r[at, p[j]]
            mu = mu @ P[at, p[j]]
            U = np.zeros((H + 1, S))
            for i in reversed(range(H)):
                U[i] = r[at, p[i]] + P[at, p[i]] @ U[i + 1]
            Adv = np.stack([r + P @ U[i + 1] - U[i][:, None] for i in range(H)])
            new = (Adv + 0.1 * rng.normal(size=Adv.shape)).argmax(-1)
            got = np.take_along_axis(Adv, new[..., None], -1)[..., 0]
            charge += max(0.0, (Adv.max(-1) - got).max()) + (H - 1) * max(0.0, (-got).max())
            p = new
        loss += star[0, s0]
    assert loss <= H + charge + 1e-9
    worst = max(worst, loss / (H + charge))
print(f"writes that may harm: held in 60 bodies, largest ratio {worst:.3f}")
