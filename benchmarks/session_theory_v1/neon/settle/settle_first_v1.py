"""Settle first, then write, and grow sure only as far as the activity did. A nonlinear net, one row at a time.

Prospective configuration (Song et al. 2024): infer the activity that learning should lead to, then change the
weights to hold it. There weights have no uncertainty and a step size is chosen. Here both come from one belief:
weights W_ji ~ N(M_ji, w_ji), so a layer's input sum u_j ~ N(M_j.x, s_j), s_j = sum_i w_ji x_i^2, before the row.
  settle: u -> the peak of its posterior given y (prior above, y ~ N(W2 tanh(u), noise r + own spread)), with
          covariance C at the peak; the freedom of u is exactly how unsure its weights are.
  write:  given u the weights are a linear regression, so with no further choice
          M_ji += w_ji x_i (u_j - M_j.x)/s_j,   w_ji -= w_ji^2 x_i^2 (s_j - C_jj)/s_j^2.
          If the activity stayed as unsure as before (C_jj = s_j) no weight gets surer. No rate anywhere.
Approximations: one spread per weight, Gaussian peak for u, spreads of units independent. Near relatives are known
(probabilistic backprop, extended Kalman learning, Bayesian predictive coding); no novelty is claimed.

World: y = A tanh(B x) + noise, x ~ N(0, I_20), 16 hidden, 4 outputs, one pass, r told to our rule.
Learners, same start: settle (8 passes); once (1 pass: the same belief written along the slope at the old activity,
no settling); pc (prospective configuration, unit energies, rate tuned); adam, sgd (backprop, tuned).
Tuned = 9 rates, fixed or falling as 1/sqrt(t), best picked afterwards on the summed error.
Score: summed squared miss of the noise-free output, forecast before each row.
Guess: settle beats best Adam by 1.5 to 3 times on the sum; settle beats once clearly early and little late.
"""
import sys
import numpy as np

r, ROWS, LIVES = float(sys.argv[1]), int(sys.argv[2]), 20
k, h, o = 20, 16, 4
rng = np.random.default_rng(1)
B, A = rng.standard_normal((LIVES, h, k)) / np.sqrt(k) * 1.5, rng.standard_normal((LIVES, o, h)) / np.sqrt(h)
v1, v2 = 1.5 ** 2 / k, 1 / h
B0, A0 = rng.standard_normal((LIVES, h, k)) * np.sqrt(v1 / 2), rng.standard_normal((LIVES, o, h)) * np.sqrt(v2 / 2)
rates = np.logspace(-3.5, .5, 9)
mv = lambda W, x: np.einsum("...ji,...i->...j", W, x)
T = lambda W: np.swapaxes(W, -1, -2)


class Belief:
    def __init__(self, passes):
        self.n, self.M1, self.M2 = passes, B0.copy(), A0.copy()
        self.w1, self.w2 = np.full_like(B0, v1 / 2), np.full_like(A0, v2 / 2)

    def predict(self, x):
        self.mu, self.s = mv(self.M1, x), mv(self.w1, x * x)
        return mv(self.M2, np.tanh(self.mu))

    def learn(self, x, y):
        u = self.mu
        for _ in range(self.n):
            a = np.tanh(u)
            J = self.M2 * (1 - a * a)[:, None]
            v = r + mv(self.w2, a * a)
            e = y - mv(self.M2, a) + mv(J, u - self.mu)
            Js = J * self.s[:, None]
            G = T(np.linalg.solve(Js @ T(J) + v[..., None] * np.eye(o), Js))
            u = self.mu + mv(G, e)
        C = np.maximum(self.s - np.einsum("ljo,loj->lj", G, Js), 0)
        self.M1 = self.M1 + self.w1 * x[:, None] * ((u - self.mu) / self.s)[..., None]
        self.w1 = self.w1 - (self.w1 * x[:, None]) ** 2 * ((self.s - C) / self.s ** 2)[..., None]
        a = np.tanh(u)
        va = (1 - a * a) ** 2 * C
        a2 = (a * a + va)[:, None]
        tot = r + (self.w2 * a2).sum(-1) + mv(self.M2 ** 2, va)
        self.M2 = self.M2 + self.w2 * a[:, None] * ((y - mv(self.M2, a)) / tot)[..., None]
        self.w2 = self.w2 - self.w2 ** 2 * a2 / tot[..., None]


class Slope:
    def __init__(self, kind):
        self.kind, self.t = kind, 0
        R = len(rates)
        self.W = [np.broadcast_to(W, (2, R) + W.shape).copy() for W in (B0, A0)]
        self.m, self.q = [0 * W for W in self.W], [0 * W for W in self.W]

    def predict(self, x):
        self.u = mv(self.W[0], x[None, None])
        return mv(self.W[1], np.tanh(self.u))

    def learn(self, x, y):
        self.t += 1
        lr = np.stack([rates, rates / np.sqrt(self.t)])[:, :, None, None, None]
        W1, W2 = self.W
        if self.kind == "pc":
            u = self.u
            for _ in range(32):
                a = np.tanh(u)
                e = y - mv(W2, a)
                u = u + .1 * (self.u - u + (1 - a * a) * mv(T(W2), e))
            a = np.tanh(u)
            d2, d1 = y - mv(W2, a), u - self.u
        else:
            a = np.tanh(self.u)
            d2 = y - mv(W2, a)
            d1 = (1 - a * a) * mv(T(W2), d2)
        g = [d1[..., None] * x[None, None, :, None], d2[..., None] * a[..., None, :]]
        for i in range(2):
            if self.kind == "adam":
                self.m[i] = .9 * self.m[i] + .1 * g[i]
                self.q[i] = .999 * self.q[i] + .001 * g[i] ** 2
                g[i] = self.m[i] / (1 - .9 ** self.t) / (np.sqrt(self.q[i] / (1 - .999 ** self.t)) + 1e-8)
            self.W[i] = np.clip(self.W[i] + lr * g[i], -1e3, 1e3)


which = sys.argv[3]
agent = {"settle": lambda: Belief(8), "once": lambda: Belief(1)}.get(which, lambda: Slope(which))()
total, part, zero, marks = 0., 0., 0., {ROWS // 27, ROWS // 9, ROWS // 3, ROWS}
prev = 0
for t in range(1, ROWS + 1):
    x = rng.standard_normal((LIVES, k))
    clean = mv(A, np.tanh(mv(B, x)))
    y = clean + np.sqrt(r) * rng.standard_normal(clean.shape)
    miss = ((agent.predict(x) - clean) ** 2).sum(-1)
    total, part = total + miss, part + miss
    agent.learn(x, y)
    if t in marks:
        if isinstance(agent, Slope):
            i = np.unravel_index(np.argmin(np.nan_to_num(total, nan=1e30).mean(-1)), total.shape[:2])
            S, p, tag = total[i], part[i], f"rate {rates[i[1]]:.1e} {'fixed' if i[0] == 0 else 'falling'}"
        else:
            S, p, tag = total, part, f"spread left {agent.w1.mean() / (v1 / 2):.4f} {agent.w2.mean() / (v2 / 2):.4f}"
        print(f"r={r} {which:6s} rows={t}: summed {S.mean():.1f}+-{S.std() / LIVES ** .5:.1f}; per row since last mark "
              f"{p.mean() / (t - prev):.5f}; worst life {S.max():.0f}; {tag}", flush=True)
        part, prev = 0. * total, t
