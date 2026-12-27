# A turn of learning is worth exactly the rest of the climb: with X = (weights, doubt) and V_T(x) = E Sum_{k<T} J(X_k),
#   E V_T(X_1) - V_T(X_0) = E J(X_T) - J(X_0)     (the sum telescopes; X only has to be a Markov chain).
# (1) checked on a chain of two climbs with a Gaussian memory, where the second act matters only as far as the first is learnt.
# (2) what the agent's own price (n x one-step gain in today's pay) sees of it.
import numpy as np
rng = np.random.default_rng(0)
M, T, n0, v = 1000000, 400, 20, 4.0
g1, g2 = 1.0, 3.0                       # true slopes; pay = g1 a - a^2/2 + (g2 b - b^2/2) * gate(a)
gate = lambda a: 1 / (1 + np.exp(-12 * (a - .7)))
def pay(w1, w2): return g1*w1 - w1**2/2 + (g2*w2 - w2**2/2) * gate(w1)
def step(w1, w2, n1, n2):               # each turn one row on each slope; the second tells only through the gate
    q = gate(w1)
    y1 = g1 + np.sqrt(v) * rng.standard_normal(M); y2 = g2*q + np.sqrt(v) * rng.standard_normal(M)
    k1 = 1/(n1+1); k2 = q/(n2+q*q)
    return w1 + k1*(y1-w1), w2 + k2*(y2-q*w2), n1+1, n2+q*q
def run(x, T):
    J, S = [], np.zeros(M)
    for _ in range(T): p = pay(x[0], x[1]); J.append(p.mean()); S += p; x = step(*x)
    return np.array(J + [pay(x[0], x[1]).mean()]), S
se = lambda *S: np.sqrt(sum(s.var() for s in S) / M)
x0 = (np.full(M, .3), np.full(M, .0), np.full(M, float(n0)), np.full(M, float(n0)))
x1 = step(*x0)
(a, A), (b, B) = run(x0, T), run(x1, T)
print("two climbs, the first opens the second: worth of one turn of learning %.3f +- %.3f | rest of the climb %.3f" % (B.mean() - A.mean(), se(A, B), a[-1] - a[0]))
print("  n x gain of one turn in today's pay %.3f" % (n0 * (a[1] - a[0])))
gate = lambda a: np.ones_like(a)
(a, A), (b, B) = run(x0, T), run(step(*x0), T)
print("the same with the second open from the start: %.3f +- %.3f | rest %.3f | n x gain now %.3f" % (B.mean() - A.mean(), se(A, B), a[-1] - a[0], n0 * (a[1] - a[0])))
