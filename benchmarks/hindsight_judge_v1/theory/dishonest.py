"""Judges whose beliefs are wrong: exact bias of the credit, and corrections that use the real outcomes.  All by enumeration."""
import sys
import numpy as np
from paths import Paths, credit

T = int(sys.argv[1]) if len(sys.argv) > 1 else 7
P = Paths(T); R = np.stack([P.r[t:].sum(0) for t in range(T)])
JUDGES = {"honest": (1, 1), "overreacts": (1, 4), "underreacts": (1, .25), "opinionated": (.2, 1), "stubborn": (5, 1)}


def policy(m, th, t):                                              # learner acts on the judge's own belief
    z = th[0] + th[1] * (m[t, 0] - m[t, 1])
    return 1 / (1 + np.exp(-z)), np.stack([np.ones_like(z), m[t, 0] - m[t, 1]])


def q_hat(prior, k, m, t):
    """The judge's one-step value of each arm: mean + n * E_judge[max mean after].  Uses nothing from life t onward."""
    n, q = T - t - 1, []
    for a in (0, 1):
        up = [(prior + k * (P.s[t, a] + o)) / (2 * prior + k * (P.n[t, a] + 1)) for o in (0, 1)]
        q.append(m[t, a] + n * (m[t, a] * np.maximum(up[1], m[t, 1 - a]) + (1 - m[t, a]) * np.maximum(up[0], m[t, 1 - a])))
    return np.stack(q)


th = np.array([.3, 2.])
print(f"T={T}. bias = E[credit - return | first arm]; two exact formulas; then the parts: calibration, drift")
for name, (prior, k) in JUDGES.items():
    m = P.judge(prior, k); p = np.stack([policy(m, th, t)[0] for t in range(T)]); pr = P.prob(p)
    J = lambda j, i, u: P.at(j[u], P.a[i])                         # judge j at time u of the self of life i
    err = lambda i, u: J(m, i, u) - J(P.mu, i, u)
    f1 = T * err(0, 0) + sum((T - u) * (err(u, u) - err(u - 1, u)) for u in range(1, T))
    cal = sum(err(s, s) for s in range(T)); drift = sum((T - u) * (J(m, u - 1, u) - J(m, u - 1, u - 1)) for u in range(1, T))
    g = lambda x: P.given(x, pr, 0)[0][0]
    b = g(credit(P, p, 0, m) - R[0])
    print(f"{name:<12} bias {np.round(b, 4)}  max error of formulas {np.abs(b - g(f1)).max():.0e} {np.abs(b - g(cal - drift)).max():.0e}"
          f"  calibration {np.round(g(cal), 4)}  -drift {np.round(-g(drift), 4)}")

print("\nPolicy-gradient estimators, one lifetime each.  bias = |E g - true g| / |true g|, var = total variance, mse = bias^2 + var")
for name, (prior, k) in JUDGES.items():
    m = P.judge(prior, k)
    pg = [policy(m, th, t) for t in range(T)]; p = np.stack([x[0] for x in pg]); feat = [x[1] for x in pg]; pr = P.prob(p)
    score = [np.where(P.a[t] == 0, 1 - p[t], -p[t]) * feat[t] for t in range(T)]
    Q = [q_hat(prior, k, m, t) for t in range(T)]; base = [p[t] * Q[t][0] + (1 - p[t]) * Q[t][1] for t in range(T)]
    gap = [P.at(Q[t], P.a[t]) - base[t] for t in range(T)]
    true = np.array([((P.prob(np.stack([policy(m, th + 1j * h, t)[0] for t in range(T)])) * R[0]).sum()).imag / 1e-20 for h in 1e-20 * np.eye(2)])
    allact = [p[t] * (1 - p[t]) * feat[t] * (Q[t][0] - Q[t][1]) for t in range(T)]
    est = {"raw return": sum(score[t] * (R[t] - base[t]) for t in range(T)),
           "hindsight credit": sum(score[t] * (credit(P, p, t, m) - base[t]) for t in range(T)),
           "raw + action CV": sum(score[t] * (R[t] - base[t] - sum(gap[t:])) + allact[t] for t in range(T))}
    echo = [np.stack([(T - t) * m[t + 1, a] for a in (0, 1)]) for t in range(T)]
    est["CV, judge saw outcome"] = sum(score[t] * (R[t] - P.at(echo[t], P.a[t])) + p[t] * (1 - p[t]) * feat[t] * (echo[t][0] - echo[t][1]) for t in range(T))
    # Belief-free Rao-Blackwell: given final counts, the order of events does not depend on the world.
    key = (P.s[T, 0] + 50 * P.n[T, 0] + 2500 * P.s[T, 1]).astype(int); L = np.where(P.a == 0, p, 1 - p).prod(0); den = np.bincount(key, L)
    est["raw given counts"] = np.stack([(np.bincount(key, L * x) / np.maximum(den, 1e-300))[key] for x in est["raw return"]])
    for theta in ((.9, .2), (.35, .6)):                            # unbiased in every fixed world, not only on average over the prior
        w = P.prob(p, theta); assert np.abs((w * (est["raw given counts"] - est["raw return"])).sum(1)).max() < 1e-12
        assert np.abs((w * (est["raw + action CV"] - est["raw return"])).sum(1)).max() < 1e-12
    # Hindsight credit with its bias function removed exactly: what a perfect cross-fitted correction would reach.
    fix = 0
    for t in range(T):
        d, w = P.given(credit(P, p, t, m) - R[t], pr, t)
        fix = fix + score[t] * (credit(P, p, t, m) - base[t] - np.repeat(np.nan_to_num(d).reshape(-1), 2 * 4 ** (T - t - 1)))
    est["hindsight, bias known"] = fix
    print(name)
    for e, x in est.items():
        mean = (pr * x).sum(1); var = (pr * x * x).sum() - (mean ** 2).sum()
        print(f"   {e:<23} bias {np.linalg.norm(mean - true) / np.linalg.norm(true):7.1e}  var {var:8.3f}  mse {var + ((mean - true) ** 2).sum():8.3f}", end="")
        if e == "raw return": raw_var = var
        print(f"   beats raw below {(raw_var - var) / ((mean - true) ** 2).sum():.0f} lives" if e == "hindsight credit" and name != "honest" else "")

# If nothing is assumed about how outcomes arise, the only free (always mean-zero) corrections are those from the learner's own coin flips.
rng = np.random.default_rng(0)
for t in (2, 3):
    Z = Paths(t); p = np.stack([np.repeat(rng.random(4 ** i), 4 ** (t - i)) for i in range(t)]); L = np.where(Z.a == 0, p, 1 - p).prod(0)
    rows = []
    for _ in range(3 * 4 ** t):                                    # an arbitrary outcome law: a fresh bias for every (history, arm)
        q = np.stack([np.repeat(rng.random(2 * 4 ** i), 2 * 4 ** (t - i - 1)) for i in range(t)])
        rows.append(L * np.where(Z.r == 1, q, 1 - q).prod(0))
    print(f"T={t}: free corrections {4 ** t - np.linalg.matrix_rank(np.array(rows))}, from own coin flips {sum(4 ** i for i in range(t))}")
