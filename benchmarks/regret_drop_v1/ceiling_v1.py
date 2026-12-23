"""Ceiling: with exact beliefs, how clear is reward-to-go - b_t*left*J_t for each judge? b_t is the best per-t coefficient.
corr is with the exact lifetime advantage; the ratio of squared corr is roughly the ratio of lives needed."""
import sys
import numpy as np
from exact import TwoUnknown, solve


def main(H=60, worlds=100_000, mix=0.3, seed=1):
    env = TwoUnknown(H); pol = [mix * 0.5 + (1 - mix) * g for g in solve(env, "greedy")]
    V = np.zeros(env.n1.shape); adv = [None] * H; Vs = [None] * H
    for t in reversed(range(H)):
        m1, m2 = env.mu(t); a, b = env.after(t, V); q1, q2 = m1 + a, m2 + b
        V = pol[t] * q1 + (1 - pol[t]) * q2; adv[t], Vs[t] = (q1 - V, q2 - V), V
    rng = np.random.default_rng(seed); th = np.tile(rng.random((worlds, 2)), (2, 1)); N = 2 * worlds; L = np.arange(N)
    n, s = np.zeros((N, 2), int), np.zeros((N, 2), int); R, E, B, G = (np.zeros((H, N)) for _ in range(4))
    for t in range(H):
        ix = (n[:, 0], s[:, 0], s[:, 1]); a = (rng.random(N) >= pol[t][ix]).astype(int); r = rng.random(N) < th[L, a]
        E[t] = np.where(a == 0, adv[t][0][ix], adv[t][1][ix]); B[t] = Vs[t][ix]; R[t] = r
        m1, m2 = (s[:, 0] + 1) / (n[:, 0] + 2), (s[:, 1] + 1) / (n[:, 1] + 2)
        G[t] = np.where(np.abs(m1 - m2) < 1e-12, 0.5, m1 > m2)          # self t's last-pull choice
        n[L, a] += 1; s[L, a] += r
    mu = (s + 1) / (n + 2); left = (H - np.arange(H))[:, None]
    togo = np.cumsum(R[::-1], 0)[::-1]; sib = lambda x: np.roll(x, worlds, axis=-1 if x.ndim == 1 else 0)
    J = lambda m: left * (G * m[:, 0] + (1 - G) * m[:, 1])
    judges = {"none": 0 * togo, "sibling's average score": left * sib(R.mean(0)), "sibling's exact beliefs": J(sib(mu)),
              "own exact beliefs": J(mu), "the true odds": J(th), "perfect critic V(b)": B}
    two = {"critic + sibling score": (B, judges["sibling's average score"]), "critic + sibling beliefs": (B, judges["sibling's exact beliefs"])}
    print(f"{'judge':<28}{'corr':>8}{'lives needed':>14}{'noise left':>12}")
    base = None; y = togo - togo.mean(1, keepdims=True)
    for k, xs in {**{k: (v,) for k, v in judges.items()}, **two}.items():
        c = np.empty_like(y)
        for t in range(H):
            X = np.stack([x[t] - x[t].mean() for x in xs], 1); c[t] = y[t] - X @ np.linalg.lstsq(X, y[t], rcond=None)[0]
        r = (c * E).mean() / np.sqrt((c**2).mean() * (E**2).mean()); base = base or r
        print(f"{k:<28}{r:>8.4f}{(base / r) ** 2:>13.3f}x{(c**2).mean() / (y**2).mean():>12.3f}", flush=True)


main()
