"""How much action noise should a learner pay for while it is still improving? Derivation and check.

Setting. The best action parameters u* in R^d drift with covariance Q per step (the target keeps moving as everything else is learned). The
agent holds a Gaussian belief, mean m and covariance P, and acts with u = m + noise, noise covariance S. Reward is
-(u - u*)' H (u - u*) / 2 plus noise of variance V. Expected loss per step is tr H(S + P) / 2: noise costs as much as ignorance.
Regressing reward on its own noise shows H(u* - m) with information S / V, so P gains information H S H / V and loses Q:
    P' = Q - P H S H P / V.
Steady state needs P H S H P = V Q, so S = V H^-1 P^-1 Q P^-1 H^-1. Scaling P by c scales tr HP by c and tr HS by c^-2; at the best c = 1
the derivative vanishes, tr HP = 2 tr HS:
    noise should cost HALF of what the remaining ignorance costs, whatever d, H, Q and V are. Thompson sampling (S = P) costs the same as it.
Assumes: small steps, V does not grow with S, quadratic reward, long life. The checks below relax the first and last.
"""
import json
from pathlib import Path
import numpy as np
rng = np.random.default_rng(1); out = {}

# 1. matrix steady state: S = c P, iterate to rest, find the best c; and optimise S freely
def rest(S_of, H, Q, V, n=20000, dt=0.02):
    P = np.eye(len(H))
    for _ in range(n): S = S_of(P); P = P + dt * (Q - P @ H @ S @ H @ P / V); P = (P + P.T) / 2
    return np.trace(H @ S_of(P)) / 2, np.trace(H @ P) / 2
cs = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0])
for d in (1, 4, 8):
    A, B = rng.normal(size=(2, d, 2 * d)); H, Q = A @ A.T / (2 * d), 0.01 * B @ B.T / (2 * d); loss = [sum(rest(lambda P: c * P, H, Q, 1.0)) for c in cs]; out[f"steady_d{d}"] = dict(best_c=float(cs[np.argmin(loss)]), loss_relative=[float(x / min(loss)) for x in loss])
    print(f"steady state d={d}: best S = c P at c = {cs[np.argmin(loss)]}; loss relative to best:", " ".join(f"{c}:{x / min(loss):.3f}" for c, x in zip(cs, loss)))

# 2. one finite life, scalar, exact optimum by dynamic programming over P (deterministic given S), against S = c P
def life(T, p0, q, V=1.0, smax=None):
    grid = np.exp(np.linspace(np.log(1e-4), np.log(50), 1500)); s = np.concatenate([[0], np.exp(np.linspace(np.log(1e-5), np.log(smax), 300))]); J = np.zeros(len(grid)); lg = np.log(grid)
    nxt = np.log(np.clip(1 / (1 / grid[:, None] + s[None] / V) + q, grid[0], grid[-1])); first = []
    for t in range(T): Qv = (s[None] + grid[:, None]) / 2 + np.interp(nxt, lg, J); a = Qv.argmin(1); J = Qv[np.arange(len(grid)), a]; first.append(s[a])
    p, tot, track = p0, 0.0, []
    for t in range(T): x = np.interp(np.log(p), lg, first[T - 1 - t]); track.append((x, p)); p = 1 / (1 / p + x / V) + q
    def rule(f):
        p, c = p0, 0.0
        for t in range(T): x = min(f(p), smax); c += (x + p) / 2; p = 1 / (1 / p + x / V) + q
        return c
    return float(np.interp(np.log(p0), lg, J)), track, rule
for T, p0, q in ((500, 1.0, 1e-3), (500, 1.0, 1e-2), (500, 1.0, 0.0), (5000, 1.0, 1e-4)):
    opt, tr, rule = life(T, p0, q, smax=1.0); r = {c: rule(lambda p: c * p) / opt for c in cs}; fixed = min((rule(lambda p: s), s) for s in np.logspace(-4, 0, 41)); mid = tr[T // 4:3 * T // 4]
    print(f"life {T} drift {q}: loss / exact optimum for S = c P:", " ".join(f"{c}:{x:.3f}" for c, x in r.items()), f"| best fixed noise {fixed[0] / opt:.3f} (S={fixed[1]:.3g}) | no noise {rule(lambda p: 0) / opt:.1f} | optimal S/P at step 0, 1%, 10%, 50%, 90%:", " ".join(f"{tr[i][0] / tr[i][1]:.2f}" for i in (0, T // 100, T // 10, T // 2, 9 * T // 10)), f"| mean over middle half {np.mean([a / b for a, b in mid]):.2f}")
    out[f"life{T}_q{q}"] = dict(ratio={str(k): float(v) for k, v in r.items()}, fixed=float(fixed[0] / opt))
Path(__file__).with_name("law.json").write_text(json.dumps(out, indent=1))
