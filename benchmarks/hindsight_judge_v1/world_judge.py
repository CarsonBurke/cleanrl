"""Credit when the imagined world itself judges the previous self (two unknown Bernoulli arms).

    credit_t = [r_t - J_w(self_t)] + trace sum of (lives left) * [J_w(self_u) - J_w(self_{u-1})]

Scored against the exact lifetime advantage of the action taken, for a learner that still has
something to learn. "lives needed" is relative to raw reward-to-go; slope 1 means unbiased size.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regret_drop_v1"))
from exact import TwoUnknown, solve  # noqa: E402


def run(H=60, lives=200_000, seed=1, mix=0.3):
    env = TwoUnknown(H)
    pol = [mix * 0.5 + (1 - mix) * g for g in solve(env, "greedy")]
    V, adv, values = np.zeros(env.n1.shape), [None] * H, [None] * H + [np.zeros(env.n1.shape)]
    for t in reversed(range(H)):
        (m1, m2), (a, b) = env.mu(t), env.after(t, V)
        q1, q2 = m1 + a, m2 + b
        V = pol[t] * q1 + (1 - pol[t]) * q2
        adv[t], values[t] = (q1 - V, q2 - V), V
    rng = np.random.default_rng(seed)
    w, L = rng.random((lives, 2)), np.arange(lives)
    n, s = np.zeros((lives, 2), int), np.zeros((lives, 2), int)
    r, selfj, exact, mean, critic = (np.zeros((H, lives)) for _ in range(5))
    belief = np.zeros((H + 1, lives))
    first = np.zeros((H, lives))
    for t in range(H):
        ix = (n[:, 0], s[:, 0], s[:, 1])
        p = pol[t][ix]
        a = (rng.random(lives) >= p).astype(int)
        r[t], mean[t] = rng.random(lives) < w[L, a], w[L, a]
        selfj[t] = p * w[:, 0] + (1 - p) * w[:, 1]
        exact[t] = np.where(a == 0, adv[t][0][ix], adv[t][1][ix])
        belief[t], first[t] = values[t][ix], p
        n[L, a] += 1
        s[L, a] += r[t].astype(int)
    left = (H - np.arange(H))[:, None]
    # The last self has no successor, so its regret is never counted.
    drop = np.concatenate(((left[1:]) * (selfj[1:] - selfj[:-1]), np.zeros((1, lives))))

    def trace(x, decay):
        out, running = np.zeros_like(x), 0
        for t in reversed(range(H)):
            running = x[t] + decay * running
            out[t] = running
        return out

    signals = {"raw reward-to-go": trace(r, 1)}
    for decay in (0, 0.5, 0.9, 1.0):
        signals[f"world judges, trace {decay}"] = mean - selfj + trace(drop, decay)
    signals["  same, sampled reward"] = r - selfj + trace(drop, 1)
    signals["world baseline only"] = trace(r, 1) - left * selfj
    for decay in (0, 0.9, 1.0):
        signals[f"exact lifetime critic, trace {decay}"] = trace(r + belief[1:] - belief[:-1], decay)
    print(f"\nH={H}\n{'signal':<36}{'corr':>8}{'lives needed':>14}{'slope':>8}")
    base = None
    for name, x in signals.items():
        x = x - x.mean(1, keepdims=True)
        c = (x * exact).mean() / np.sqrt((x**2).mean() * (exact**2).mean())
        base = base or c
        print(f"{name:<36}{c:>8.4f}{(base / c) ** 2:>13.3f}x{(x * exact).mean() / (exact**2).mean():>8.3f}")


for horizon in (10, 60):
    run(horizon)
