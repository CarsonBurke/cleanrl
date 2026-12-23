"""Claims 1-3 by exact enumeration, and the variance of the claim-3 credit against raw lifetime return."""
import sys
import numpy as np
from paths import Paths, learners, credit

T = int(sys.argv[1]) if len(sys.argv) > 1 else 8
P = Paths(T); raw = lambda t: P.r[t:].sum(0)
print(f"T={T}, {4**T} lifetimes; largest absolute error of each identity")
print(f"{'learner':<11}{'claim1':>10}{'claim3 any t':>14}{'claim2':>12}{'D pays':>9}   Var given arm: {'raw':>7}{'credit':>9}{'mixture':>9}{'sum G':>8}{'lived':>9}")
for name, p in learners(P).items():
    pr = P.prob(p); assert abs(pr.sum() - 1) < 1e-12
    e1 = e3 = 0
    for realised in (True, False):
        J = lambda k, u: P.at(P.mu[u], P.a[k]) if realised else p[k] * P.mu[u, 0] + (1 - p[k]) * P.mu[u, 1]
        rhs = T * J(0, 0) + sum((T - u) * (J(u, u) - J(u - 1, u)) for u in range(1, T))
        e1 = max(e1, abs((pr * (rhs - raw(0))).sum()))
        for t in range(T):
            (x, w), (y, _) = P.given(credit(P, p, t, realised=realised), pr, t), P.given(raw(t), pr, t)
            e3 = max(e3, np.abs((x - y)[w > 0]).max())
    # claim 2: the self of life k burns d of its own score, same information.  Worst error of the net change being -d, and what D alone pays.
    d, net = 0.1, []
    def total(k, only_D=False):
        J = lambda i, u: P.at(P.mu[u], P.a[i]) - d * (i == k)
        x = sum((T - u) * (J(u, u) - J(u - 1, u)) for u in range(1, T))
        return (pr * (x if only_D else x + T * J(0, 0))).sum()
    net = max(abs(total(k) - total(-1) + d) for k in range(T)); alone = total(0, True) - total(-1, True)
    # discounting: weight c_s on life s, tail sums C_u in place of lives left
    c = .9 ** np.arange(T); C = c[::-1].cumsum()[::-1]
    J = lambda i, u: P.at(P.mu[u], P.a[i])
    e1 = max(e1, abs((pr * (C[0] * J(0, 0) + sum(C[u] * (J(u, u) - J(u - 1, u)) for u in range(1, T)) - c @ P.r)).sum()))
    var = []
    G = sum(P.at(P.mu[s], P.a[s]) for s in range(T))
    # claim 4 on the real life: the old self's actual return stands in for J_b'(old)
    lived = credit(P, p, 0) + sum((T - u) * (P.at(P.mu[u], P.a[u - 1]) - P.r[u - 1]) for u in range(1, T))
    (x, w), (y, _) = P.given(lived, pr, 0), P.given(raw(0), pr, 0); assert np.abs((x - y)[w > 0]).max() < 1e-12
    for x in (raw(0), credit(P, p, 0), credit(P, p, 0, realised=False), G, lived):
        m, w = P.given(x, pr, 0); v = P.given(x * x, pr, 0)[0] - m ** 2
        var.append((v * w)[w > 0].sum())
    print(f"{name:<11}{e1:>10.1e}{e3:>14.1e}{net:>12.1e}{alone:>9.3f}   {'':15}" + "".join(f"{v:>{n}.4f}" for v, n in zip(var, (7, 9, 9, 8, 9))))

# Raw return can have zero variance while the credit does not: arm X is a fair coin, then
# a win is followed by an arm known to pay 0 and a loss by an arm known to pay 1.
R, C = [1 + 0, 0 + 1], [2 * .5 + (0 - .5), 2 * .5 + (1 - .5)]
print("\nanti-luck learner, T=2: Var raw", np.var(R), " Var credit", np.var(C), " means", np.mean(R), np.mean(C))
