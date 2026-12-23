"""How close credit-driven self-improvement gets to the Bayes-adaptive optimum (exact, H lives, one pull each).

literal   maximise J_b(pi) + n E[D] with D measured against pi itself, as IDEA.md writes it (n = lives after this one)
one-step  maximise (n+1) J_b(pi) + n E[D] = J_b(pi) + n E max J_b'   (online knowledge gradient)
batch     one-step, but may commit to m repeats of the same arm, m re-chosen every life
PI k      k rounds of: evaluate the learner's own lifetime Q, then act greedily on it, starting from the greedy learner"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[2] / "regret_drop_v1"))
from exact import TwoUnknown, OneKnown, solve, evaluate, pick


def one_step(env, literal=False):
    out = []
    for t in range(env.H):
        n, mu = env.H - t - 1, env.mu(t)
        j = env.after(t, np.maximum(*env.mu(t + 1)))
        out.append(pick(*[(1 - n if literal else 1) * mu[a] + n * j[a] for a in (0, 1)]))
    return out


def batch(env):
    H, out, Y = env.H, [None] * env.H, [[], []]
    for t in reversed(range(H)):
        mu, q = env.mu(t), []
        J1 = np.maximum(*env.mu(t + 1))
        for a in (0, 1):
            Y[a] = [env.after(t, J1)[a]] + [env.after(t, y)[a] for y in Y[a]]
            q.append(np.max([m * mu[a] + (H - t - m) * y for m, y in enumerate(Y[a], 1)], 0))
        out[t] = pick(*q)
    return out


def improve(env, pol):
    V, out = 0 * env.mu(0)[0], [None] * env.H
    for t in reversed(range(env.H)):
        mu, x = env.mu(t), env.after(t, V)
        q = [mu[a] + x[a] for a in (0, 1)]
        out[t] = pick(*q); V = pol[t] * q[0] + (1 - pol[t]) * q[1]
    return out


def lock(H=40, eps=.1, K=1000, shares=3):
    """A safe arm pays eps.  One of K codes pays 1 every life.  Each of `shares` probes pays 0 and shows one share of the code;
    any smaller set of shares says nothing.  Opening an untested code pays 1 if right and rules it out if wrong."""
    def acts(i, j, solved):                                        # (reward, [(prob, next state)])
        if solved: return [(1., [(1., (0, 0, 1))])]
        out = [(eps, [(1., (i, j, 0))]), (0., [(1., (i + 1, j, 0) if i + 1 < shares else (0, 0, 1))])]
        s = 1 / (K - j)
        return out + [(s, [(s, (0, 0, 1)), (1 - s, (i, j + 1, 0))])]
    from functools import lru_cache
    J = lambda x: 1. if x[2] else max(eps, 1 / (K - x[1]))
    @lru_cache(None)
    def look(x, n, d):
        return n * J(x) if d == 0 or n == 0 else max(r + sum(p * look(y, n - 1, d - 1) for p, y in o) for r, o in acts(*x))
    def value_of(choose):
        @lru_cache(None)
        def V(x, n):
            if n == 0: return 0.
            r, o = acts(*x)[choose(x, n)]
            return r + sum(p * V(y, n - 1) for p, y in o)
        return V
    argmax = lambda q: max(range(len(q)), key=lambda i: (round(q[i], 12), -i))
    print(f"\nLock: H={H}, safe pay {eps}, {K} codes, {shares} shares.  optimum {look((0,0,0), H, H):.3f}")
    for d in range(1, shares + 2):
        V = value_of(lru_cache(None)(lambda x, n, d=d: argmax([r + sum(p * look(y, n - 1, d - 1) for p, y in o) for r, o in acts(*x)])))
        print(f"  look {d} lives ahead then commit: {V((0,0,0), H):.3f}")
    V = value_of(lambda x, n: 0)                                   # safe unless solved
    for k in range(1, shares + 2):
        V = value_of(lru_cache(None)(lambda x, n, V=V: argmax([r + sum(p * V(y, n - 1) for p, y in o) for r, o in acts(*x)])))
        print(f"  policy iteration round {k}: {V((0,0,0), H):.3f}")


sys.setrecursionlimit(10000)
H = 60
envs = {"two unknown": TwoUnknown(H), **{f"known {c}": OneKnown(H, c) for c in (.6, .7, .8, .9)}}
rows = {}
for e, env in envs.items():
    g = solve(env, "greedy"); pols = dict(optimal=solve(env, "optimal"), literal=one_step(env, True)); pols["one-step"] = one_step(env)
    pols["batch"] = batch(env); pols["greedy"] = p = g
    for k in range(1, 7): pols[f"PI {k}"] = p = improve(env, p)
    for k, q in pols.items(): rows.setdefault(k, []).append(evaluate(env, q)["regret"])
print("lifetime regret, H=60\n" + " " * 10 + "".join(f"{e:>13}" for e in envs))
for k, v in rows.items(): print(f"{k:<10}" + "".join(f"{x:>13.4f}" for x in v))
lock()
