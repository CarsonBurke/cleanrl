"""Item 41 in two weights: cuts made from the rows as lived, the law never used, and ANY actor.
loss <= R d log+(J/delta)/log(1/q) + 5d [N delta + sum of the falls (-Z(m))+ that the agent itself sees].
Small sure bodies, true worth by exact sums, worths h = V + F(w - w*). Actors: blind draws; greedy on a wrong body; greedy on the true one;
greedy on a body learnt from its own rows. For that last one a fall is at most (own shortfall) + (own forecast error on the row):
shortfall = how far the held claim here exceeds the best act on the learnt body. The errors stop once every pair used is known."""
import math
import numpy as np

rng = np.random.default_rng(0)
q, d, n, k, T, E = 5 * (1 - 1 / math.e) / 4, 2, 4, 3, 4, 150


def clip(P, a, b):
    """convex polygon P kept where a.w <= b"""
    v = P @ a - b
    if v.max() <= 0: return P
    out = []
    for i in range(len(P)):
        j = (i + 1) % len(P)
        if v[i] <= 0: out.append(P[i])
        if v[i] * v[j] < 0: out.append(P[i] + (P[j] - P[i]) * v[i] / (v[i] - v[j]))
    return np.array(out)


def centre(P):
    o = P[0]; X = P - o; Y = np.roll(X, -1, 0); c = X[:, 0] * Y[:, 1] - X[:, 1] * Y[:, 0]
    return o + ((X + Y) * c[:, None]).sum(0) / (3 * c.sum()) if abs(c.sum()) > 1e-28 else P.mean(0)


res, split = {0: [], 1: [], 2: [], 3: []}, []
for trial in range(1200):
    kind, delta = trial % 4, 1 / (E * T)
    r, go = rng.uniform(0, 1, (n, k)), rng.integers(0, n, (n, k))
    rb, gob = np.where(rng.random((n, k)) < .4, rng.uniform(0, 1, (n, k)), r), np.where(rng.random((n, k)) < .4, rng.integers(0, n, (n, k)), go)
    if kind == 2: rb, gob = r, go
    V = np.zeros((T + 1, n))
    for t in range(T - 1, -1, -1): V[t] = (r + V[t + 1][go]).max(1)
    F = rng.normal(size=(T + 1, n, d)); F[T] = 0
    ws, P = rng.uniform(-1, 1, d), np.array([[-1., -1], [1, -1], [1, 1], [-1, 1]])
    Q0, coef = r[None] + V[1:][:, go] - V[:-1, :, None], F[1:][:, go] - F[:-1, :, None]
    R, J = (-Q0).max(), np.abs(coef).sum(-1).max() * 2
    loss = fall = short = err = 0.; wrong = 0
    for e in range(E):
        s = 0
        for t in range(T):
            m = centre(P)
            own = rb[s] + V[t + 1][gob[s]] + F[t + 1][gob[s]] @ (m - ws)
            a = int(rng.integers(k)) if kind == 0 else int(own.argmax())
            g, x = -Q0[t, s, a], coef[t, s, a]                    # Z(w) = -g + x.(w - w*), read off the row as pay + h' - h
            loss += g; fall += max(g - x @ (m - ws), 0)
            if kind == 3:
                Mh = own[a] - V[t, s] - F[t, s] @ (m - ws); eps = -g + x @ (m - ws) - Mh
                assert max(g - x @ (m - ws), 0) <= max(-Mh, 0) + max(-eps, 0) + 1e-9
                short += max(-Mh, 0); err += max(-eps, 0); wrong += abs(eps) > 1e-9; rb[s, a], gob[s, a] = r[s, a], go[s, a]
            P = clip(P, x, delta + g + x @ ws); s = go[s, a]
    bound = R * d * math.log(max(J / delta, 1)) / math.log(1 / q) + 5 * d * (E * T * delta + fall)
    if kind == 3: split.append((short, err, wrong))
    res[kind].append((loss / bound, loss, fall, loss / max(fall, 1e-9)))
for kind, name in enumerate(("blind", "greedy, wrong body", "greedy, true body", "greedy, learnt body")):
    x = np.array(res[kind]); print(f"{name:20s} 300 lives, loss/bound largest {x[:,0].max():.3f}; median loss {np.median(x[:,1]):.2f}, median own falls {np.median(x[:,2]):.2f}; loss > falls in {(x[:,1] > x[:,2] + 1e-9).mean():.2f}")
x = np.array(split); print(f"learnt body: median own shortfall {np.median(x[:,0]):.2f}, median forecast error {np.median(x[:,1]):.2f}, rows forecast wrong at most {x[:,2].max():.0f} of {E*T} (pairs {n*k})")
for name, i in (("shortfall under 1", x[:, 0] < 1), ("shortfall over 10", x[:, 0] > 10)):
    if i.any(): print(f"  {name}: {i.sum()} lives, median loss {np.median(np.array(res[3])[i, 1]):.2f}")
