"""Neural, non-oracle Deep-Sea BAMDP harness (falsifier ii of the "optimizer is the belief" thesis).

Every near-DP result so far handed the learner an exact conjugate posterior. Here the learners see
only (obs, action, reward, next_obs, done). Each owns one small Q-MLP per hidden world, trained with
a learned (bootstrapped) TD target, and is scored by its Bayesian regret gap against the exact
BAMDP DP on the same worlds with the same leaf draws.

Environment: Osband Deep-Sea grid, L=6, the same MDP as Neon's toys/bamdp_mdp_stopping.py MDP 1.
Obs is (depth, column), and the learner's input is their one-hot. Right costs `step_cost`, except
at the treasure (depth L-1, column L-1), where Right pays Bernoulli(theta). Left pays 0. The
Bayes-optimal plan is "all Right" or "all Left", so the BAMDP is Neon's chain DP over leaf counts:
easy  Beta(1,1), step 0.02, E=25, V*=10.03;  hard  Beta(1,9), step 0.03, E=30, V*=0.0951.
Leaf outcomes use common random numbers indexed by (world, k-th leaf visit). The gap to DP is
therefore paired, and its SE is small.

Plugin API ("Track A": one hidden world per learner slot, no cross-world training):
  env = DeepSeaEnv(prior, N, seed)   batched over N worlds. env.E is the episode budget, env.L the
      depth, env.v_star the exact DP value. obs = env.reset() returns (N, 2) long [depth, col], and
      env.step(actions[N]) returns (next_obs, reward, done). Underscore attributes (_theta, _u) and
      env.dp_go are oracle-only; learners must not read them (the BayesDP reference reads dp_go).
  class MyLearner(Learner): name, hp_name, grid (each value is run, and the best is reported)
      __init__(self, env, hp)          may read env.N, env.L, env.E only
      act(obs[N, 2]) -> actions[N]     long, 0 = Left, 1 = Right
      update(obs, act, rew, next_obs, done)   called after every step, batched over worlds
  `--plugins pkg.mod` appends pkg.mod.LEARNERS (run from repo root with -m toys.neural_bamdp_harness).
  Optional belief hooks, which enable the falsifier-(i) diagnostics: kernel, obs_noise, q_points,
  q_all, premium, observe, learn, clone (see BeliefLearner).

Learners (same 12 -> 32 -> 32 -> 2 tanh Q-MLP; none sees counts or a posterior):
  greedy        epsilon-greedy, Adam TD                              hp = epsilon
  rpf_ts        bootstrapped ensemble + randomized prior functions   hp = prior scale beta
  ll_bayes  (c) last-layer Gaussian; Lambda recomputed from replay features
  adam_v   (d0) diagonal Sigma = 1/(lambda0 + n^2 v_hat), where v_hat is Adam's EMA of squared
                full-batch gradients (control: v_hat is residual-driven and blind to zero-residual exposure)
  ggn_kalman(d) diagonal GGN precision, Lambda = lambda0 + sum J^2/sigma^2, accumulated online. The
                optimizer IS the filter: per transition, theta += Sigma g r / (sigma^2 + g'Sigma g). Replay
                refits are damped Gauss-Newton steps Lambda^-1 (J'r/sigma^2 - lambda0 (theta - theta0)).
  prop_kalman(d+) as (d), but each TD observation has noise sigma_t^2 = sigma_ale^2 + g(s',a*)'Sigma g(s',a*),
                so precision at s grows only as fast as its successor becomes certain.
  (c) through (d+) share hp = prior variance 1/lambda0 and the same premium: a one-step KG for the
  decision at the current state from an imagined TD observation at x = (s, a),
  dQ(s, b) = K((s, b), x) / sqrt(K(x, x) + sigma_ale^2) * Z, scaled by (episodes left - 1), acting
  greedily on Q + premium. Only the kernel K (the belief) differs.
"""

import argparse
import importlib
import math
import time
from functools import lru_cache

import torch

DEV = torch.device("cuda")
HID = 32
SIG2 = 0.25  # assumed aleatoric TD-observation variance (max Bernoulli variance); not an oracle
PRIORS = {
    "easy": dict(b0=1.0, step_cost=0.02, E=25, v_ref=10.03),
    "hard": dict(b0=9.0, step_cost=0.03, E=30, v_ref=0.0951),
}


def normal_ei(z):
    z = z.clamp_min(0.0)
    return (torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) - z * 0.5 * torch.erfc(z / math.sqrt(2))).clamp_min(0.0)


def bayes_dp(b0, trip_cost, E):
    """Exact BAMDP over leaf counts (Neon's dp_val with prior Beta(1, b0)); returns V* and go[s, f, rem]."""

    @lru_cache(None)
    def v(s, f, rem):
        if rem == 0:
            return 0.0
        p = (s + 1.0) / (s + f + 1.0 + b0)
        return max(v(s, f, rem - 1), -trip_cost + p * (1 + v(s + 1, f, rem - 1)) + (1 - p) * v(s, f + 1, rem - 1))

    go = torch.zeros(E + 2, E + 2, E + 1, dtype=torch.bool)
    for rem in range(1, E + 1):
        for s in range(E - rem + 1):
            for f in range(E - rem + 1 - s):
                p = (s + 1.0) / (s + f + 1.0 + b0)
                vr = -trip_cost + p * (1 + v(s + 1, f, rem - 1)) + (1 - p) * v(s, f + 1, rem - 1)
                go[s, f, rem] = vr > v(s, f, rem - 1)
    return v(0, 0, E), go.to(DEV)


class DeepSeaEnv:
    L = 6

    def __init__(self, prior="easy", N=4096, seed=1):
        cfg = PRIORS[prior]
        self.prior, self.N, self.E, self.step_cost = prior, N, cfg["E"], cfg["step_cost"]
        self.b0 = cfg["b0"]
        g = torch.Generator(device=DEV).manual_seed(seed)
        self._theta = 1 - torch.rand(N, device=DEV, generator=g) ** (1 / self.b0)  # Beta(1, b0)
        self._u = torch.rand(N, self.E + 1, device=DEV, generator=g)  # CRN: k-th leaf visit of world w
        self.v_star, self.dp_go = bayes_dp(self.b0, (self.L - 1) * self.step_cost, self.E)
        assert abs(self.v_star - cfg["v_ref"]) < 5e-3, (self.v_star, cfg["v_ref"])
        self._visits = torch.zeros(N, dtype=torch.long, device=DEV)
        self._succ = torch.zeros(N, dtype=torch.long, device=DEV)
        self.returns = torch.zeros(N, dtype=torch.float64, device=DEV)

    def reset(self):
        self._pos = torch.zeros(self.N, 2, dtype=torch.long, device=DEV)
        return self._pos.clone()

    def transition(self, obs, a):
        """Deterministic part (diagnostics only): next_obs, done, deterministic reward, is_leaf."""
        d, c = obs[..., 0], obs[..., 1]
        leaf = (d == self.L - 1) & (c == self.L - 1) & (a == 1)
        nxt = torch.stack([d + 1, (c + 2 * a - 1).clamp(0, self.L - 1)], -1)
        return nxt, d + 1 == self.L, -self.step_cost * a.float(), leaf

    def sample_reward(self, obs, a, gen):
        """Fresh reward draw at (obs, a), outside the CRN stream (diagnostics only)."""
        _, _, r, leaf = self.transition(obs, a)
        draw = (torch.rand(leaf.shape, device=DEV, generator=gen) < self._theta.view(-1, *[1] * (leaf.dim() - 1))).float()
        return torch.where(leaf, draw, r)

    def step(self, a):
        nxt, done, r, leaf = self.transition(self._pos, a)
        draw = self._u.gather(1, self._visits.clamp_max(self.E)[:, None]).squeeze(1) < self._theta
        r = torch.where(leaf, draw.float(), r)
        self._visits += leaf
        self._succ += leaf & draw
        self._pos = nxt
        self.returns += r.double()
        return nxt.clone(), r, done

    def reachable(self):
        """All (depth, col, action) with col <= depth, as a (P, 3) long tensor."""
        pts = [(d, c, a) for d in range(self.L) for c in range(d + 1) for a in (0, 1)]
        return torch.tensor(pts, device=DEV)


# ----------------------------------------------------------------------------- batched MLP utilities
def featurize(obs, L):
    d = obs[..., 0].clamp_max(L - 1)  # terminal next_obs (depth L) is masked by done anyway
    return torch.cat([torch.nn.functional.one_hot(d, L), torch.nn.functional.one_hot(obs[..., 1], L)], -1).float()


def init_net(B, L):
    D = 2 * L

    def u(*shape, fan):
        return ((torch.rand(*shape, device=DEV) * 2 - 1) / math.sqrt(fan)).requires_grad_()

    return {"W1": u(B, D, HID, fan=D), "b1": u(B, HID, fan=D), "W2": u(B, HID, HID, fan=HID),
            "b2": u(B, HID, fan=HID), "W3": u(B, HID, 2, fan=HID), "b3": u(B, 2, fan=HID)}


def forward(p, X):
    h1 = torch.tanh(X @ p["W1"] + p["b1"][:, None])
    h2 = torch.tanh(h1 @ p["W2"] + p["b2"][:, None])
    return h2 @ p["W3"] + p["b3"][:, None], h1, h2


def jac_factors(p, X, A, h1, h2):
    """dQ(x, a)/dtheta per block as outer-product factors (u, v); u=None for biases. Shapes (B, k, .)."""
    oh = torch.nn.functional.one_hot(A, 2).float()
    d2 = (p["W3"][:, None] * oh[:, :, None, :]).sum(-1) * (1 - h2**2)
    d1 = (d2 @ p["W2"].transpose(1, 2)) * (1 - h1**2)
    return {"W1": (X, d1), "b1": (None, d1), "W2": (h1, d2), "b2": (None, d2), "W3": (h2, oh), "b3": (None, oh)}


def diag_kernel(S, Fp, Fq):
    """Pairwise-aligned K(p_k, q_k) = g_p' diag(S) g_q, without materializing g."""
    out = 0.0
    for name, (up, vp) in Fp.items():
        uq, vq = Fq[name]
        vv = vp * vq
        out = out + ((vv * S[name][:, None]).sum(-1) if up is None else (((up * uq) @ S[name]) * vv).sum(-1))
    return out


def jt_weighted(F, w, square=False):
    """sum_k w_k J_k (or w_k J_k^2) in parameter shape, via bmm."""
    res = {}
    for name, (u, v) in F.items():
        if square:
            u, v = (None if u is None else u * u), v * v
        wv = v * w[..., None]
        res[name] = wv.sum(1) if u is None else u.transpose(1, 2) @ wv
    return res


def argmax2(q):
    gap = q[:, 1] - q[:, 0]
    coin = torch.rand(gap.shape, device=DEV) < 0.5
    return torch.where(gap.abs() < 1e-9, coin, gap > 0).long()


def _clone_val(v):
    if torch.is_tensor(v):
        return v.detach().clone().requires_grad_(v.requires_grad)
    if isinstance(v, dict):
        return {k: _clone_val(x) for k, x in v.items()}
    return v


# ----------------------------------------------------------------------------- learners
class Learner:
    """Plugin base. Subclasses set name / hp_name / grid and implement act and update."""

    name, hp_name, grid = "base", None, (None,)

    def __init__(self, env, hp):
        self.N, self.L, self.E, self.hp, self.ep = env.N, env.L, env.E, hp, 0

    def act(self, obs):
        raise NotImplementedError

    def update(self, obs, act, rew, next_obs, done):
        pass

    def clone(self):
        new = object.__new__(type(self))
        new.__dict__ = {k: _clone_val(v) for k, v in self.__dict__.items()}
        return new


class BayesDP(Learner):
    """Oracle reference: exact DP over its own leaf counts (reads env.dp_go)."""

    name = "bayes_dp(oracle)"

    def __init__(self, env, hp):
        super().__init__(env, hp)
        self.go_table = env.dp_go
        self.s = torch.zeros(self.N, dtype=torch.long, device=DEV)
        self.f = torch.zeros_like(self.s)

    def act(self, obs):
        if bool((obs[:, 0] == 0).all()):
            self.go = self.go_table[self.s, self.f, self.E - self.ep]
        return self.go.long()

    def update(self, obs, act, rew, next_obs, done):
        leaf = (obs[:, 0] == self.L - 1) & (obs[:, 1] == self.L - 1) & (act == 1)
        self.s += leaf & (rew > 0.5)
        self.f += leaf & (rew < 0.5)
        self.ep += int(done.all())


class QLearner(Learner):
    """Replay buffer + Q-MLP + full-batch semi-gradient TD (gamma = 1) with Adam at episode end."""

    lr, steps, members = 5e-3, 50, 1

    def __init__(self, env, hp):
        super().__init__(env, hp)
        self.B = self.N * self.members
        M = self.E * self.L + 16
        self.buf = {"o": torch.zeros(self.B, M, 2, dtype=torch.long, device=DEV),
                    "a": torch.zeros(self.B, M, dtype=torch.long, device=DEV),
                    "r": torch.zeros(self.B, M, device=DEV),
                    "o2": torch.zeros(self.B, M, 2, dtype=torch.long, device=DEV),
                    "d": torch.zeros(self.B, M, dtype=torch.bool, device=DEV),
                    "w": torch.ones(self.B, M, device=DEV)}
        self.n, self.t = 0, 0
        self.p = init_net(self.B, self.L)
        self.m = {k: torch.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: torch.zeros_like(v) for k, v in self.p.items()}

    def rep(self, x):
        return x if self.members == 1 else x.repeat_interleave(self.members, 0)

    def qfn(self, p, X):
        return forward(p, X)[0]

    def q_points(self, obs):  # (N, 2) at obs (N, 2)
        with torch.no_grad():
            return self.qfn(self.p, featurize(obs, self.L)[:, None])[:, 0]

    def q_all(self, pts):  # (N, P) at all (d, c, a) points
        with torch.no_grad():
            X = featurize(pts[None, :, :2], self.L).expand(self.B, -1, -1)
            return self.qfn(self.p, X).gather(-1, pts[None, :, 2:].expand(self.B, -1, -1)).squeeze(-1)

    def observe(self, obs, act, rew, next_obs, done):
        i = self.n
        for k, x in zip(("o", "a", "r", "o2", "d"), (obs, act, rew, next_obs, done)):
            self.buf[k][:, i] = self.rep(x)
        self.n += 1

    def update(self, obs, act, rew, next_obs, done):
        self.observe(obs, act, rew, next_obs, done)
        if bool(done.all()):
            self.learn()
            self.ep += 1

    def td(self, p):
        """Per-net residuals of the learned TD target on the buffer: (q, y, residual), each (B, n)."""
        b = {k: v[:, : self.n] for k, v in self.buf.items()}
        q = self.qfn(p, featurize(b["o"], self.L)).gather(-1, b["a"][..., None]).squeeze(-1)
        with torch.no_grad():
            y = b["r"] + (~b["d"]) * self.qfn(p, featurize(b["o2"], self.L)).amax(-1)
        return q, y, y - q

    def learn(self):
        w = self.buf["w"][:, : self.n]
        for _ in range(self.steps):
            _, _, res = self.td(self.p)
            loss = ((w * res**2).sum(1) / (2 * SIG2 * w.sum(1).clamp_min(1))).sum()
            grads = torch.autograd.grad(loss, list(self.p.values()))
            self.t += 1
            with torch.no_grad():
                for (k, P), g in zip(self.p.items(), grads):
                    self.m[k].mul_(0.9).add_(g, alpha=0.1)
                    self.v[k].mul_(0.999).addcmul_(g, g, value=0.001)
                    P.sub_(self.lr * (self.m[k] / (1 - 0.9**self.t)) / ((self.v[k] / (1 - 0.999**self.t)).sqrt() + 1e-8))


class Greedy(QLearner):
    name, hp_name, grid = "greedy", "epsilon", (0.0, 0.02, 0.05, 0.1, 0.2)

    def act(self, obs):
        a = argmax2(self.q_points(obs))
        explore = torch.rand(self.N, device=DEV) < self.hp
        return torch.where(explore, torch.randint(0, 2, (self.N,), device=DEV), a)


class RPFThompson(QLearner):
    """Osband et al. 2018: K members f_k + beta p_k with fixed random prior nets, Bernoulli(0.5)
    bootstrap masks, and one member sampled per episode."""

    name, hp_name, grid, members = "rpf_ts", "beta", (0.3, 1.0, 3.0, 10.0), 10

    def __init__(self, env, hp):
        super().__init__(env, hp)
        self.prior = {k: v.detach() for k, v in init_net(self.B, self.L).items()}
        self.k = torch.zeros(self.N, dtype=torch.long, device=DEV)

    def qfn(self, p, X):
        return forward(p, X)[0] + self.hp * forward(self.prior, X)[0]

    def observe(self, obs, act, rew, next_obs, done):
        self.buf["w"][:, self.n] = (torch.rand(self.B, device=DEV) < 0.5).float()
        super().observe(obs, act, rew, next_obs, done)

    def act(self, obs):
        if bool((obs[:, 0] == 0).all()):
            self.k = torch.randint(0, self.members, (self.N,), device=DEV)
        with torch.no_grad():
            q = self.qfn(self.p, featurize(self.rep(obs), self.L)[:, None])[:, 0].view(self.N, self.members, 2)
        return argmax2(q[torch.arange(self.N, device=DEV), self.k])


class BeliefLearner(QLearner):
    """Shared acting rule: Q + (episodes left - 1) * one-step KG from the belief kernel."""

    hp_name, grid = "prior_var", (0.003, 0.03, 0.3, 3.0, 30.0)

    def __init__(self, env, hp):
        super().__init__(env, hp)
        self.lam0 = 1.0 / hp

    def kernel(self, oP, aP, oQ, aQ):
        """Belief covariance K between aligned point batches: obs (N, k, 2), act (N, k) -> (N, k)."""
        raise NotImplementedError

    def obs_noise(self, next_obs, done):
        """Noise variance of a real TD observation whose successor is next_obs (N,)."""
        return torch.full(done.shape, SIG2, device=DEV)

    def premium(self, obs):
        o = obs[:, None].expand(-1, 2, -1)
        a = torch.arange(2, device=DEV).expand(self.N, 2)
        q = self.q_points(obs)
        Kd = self.kernel(o, a, o, a)
        K01 = self.kernel(o[:, :1], a[:, :1], o[:, 1:], a[:, 1:])[:, 0]
        c = torch.stack([(K01 - Kd[:, 0]) / (Kd[:, 0] + SIG2).sqrt(), (Kd[:, 1] - K01) / (Kd[:, 1] + SIG2).sqrt()], -1)
        D = (q[:, 1] - q[:, 0]).abs()[:, None]
        kg = c.abs() * normal_ei(D / c.abs().clamp_min(1e-12))
        return q, max(self.E - self.ep - 1, 0) * kg

    def act(self, obs):
        q, prem = self.premium(obs)
        return argmax2(q + prem)

    def factors(self, o, a):
        with torch.no_grad():
            X = featurize(o, self.L)
            _, h1, h2 = forward(self.p, X)
            return jac_factors(self.p, X, a, h1, h2)


class LastLayerBayes(BeliefLearner):
    """(c) Gaussian over each action head's last layer on features phi = (h2, 1); recomputed from replay."""

    name = "ll_bayes(c)"

    def observe(self, *args):
        super().observe(*args)
        self._sig = None

    def learn(self):
        super().learn()
        self._sig = None

    def phi(self, o):
        with torch.no_grad():
            h2 = forward(self.p, featurize(o, self.L))[2]
        return torch.cat([h2, torch.ones_like(h2[..., :1])], -1)

    def sigma(self):
        if getattr(self, "_sig", None) is None:
            ph = self.phi(self.buf["o"][:, : self.n])
            lam = []
            for a in (0, 1):
                pm = ph * (self.buf["a"][:, : self.n] == a)[..., None]
                lam.append(pm.transpose(1, 2) @ pm / SIG2)
            lam = torch.stack(lam, 1) + self.lam0 * torch.eye(HID + 1, device=DEV)
            self._sig = torch.linalg.inv(lam)
        return self._sig

    def kernel(self, oP, aP, oQ, aQ):
        left = torch.einsum("nki,naij->nkaj", self.phi(oP), self.sigma())  # phi_P' Sigma_a for both heads
        left = left.gather(2, aP[..., None, None].expand(-1, -1, 1, HID + 1)).squeeze(2)
        return (left * self.phi(oQ)).sum(-1) * (aP == aQ)


class AdamV(BeliefLearner):
    """(d0) control: Sigma = 1 / (lambda0 + n^2 v_hat). For full-batch gradients of the mean loss with
    noise-level residuals, E[g^2] = h / n, where h is the mean-loss GGN diagonal, so n^2 v_hat ~ n h
    is the data precision (the Vadam scaling). At zero residual, v_hat carries no exposure information."""

    name = "adam_v(d0)"

    def sigma(self):
        bc = 1 - 0.999 ** max(self.t, 1)
        return {k: 1.0 / (self.lam0 + self.n**2 * v / bc) for k, v in self.v.items()}

    def kernel(self, oP, aP, oQ, aQ):
        return diag_kernel(self.sigma(), self.factors(oP, aP), self.factors(oQ, aQ))


class GGNKalman(BeliefLearner):
    """(d) Online diagonal Gauss-Newton / Kalman critic. The optimizer state (precision) IS the belief.
    Per transition: theta += Sigma g r / (sigma_t^2 + g'Sigma g) and Lambda += g^2 / sigma_t^2, which is
    residual-independent, so Sigma contracts even at zero residual. At episode end the learned TD target
    has moved, so the MAP mean is refit with damped GN steps theta += eta Lambda^-1 (J'r/sigma^2 - lambda0
    (theta - theta0)), using a per-world trust region (eta halves on a rejected step and grows 1.5x on an
    accepted one, capped at 1) because the diagonal Lambda ignores parameter correlations and overshoots."""

    name, steps = "ggn_kalman(d)", 30

    def __init__(self, env, hp):
        super().__init__(env, hp)
        self.p0 = {k: v.detach().clone() for k, v in self.p.items()}
        self.prec = {k: torch.full_like(v, self.lam0).detach() for k, v in self.p.items()}
        self.eta = torch.full((self.N,), 0.5, device=DEV)

    def sigma(self):
        return {k: 1.0 / v for k, v in self.prec.items()}

    def kernel(self, oP, aP, oQ, aQ):
        return diag_kernel(self.sigma(), self.factors(oP, aP), self.factors(oQ, aQ))

    def obs_noise(self, next_obs, done):
        return torch.full(done.shape, SIG2, device=DEV)

    def observe(self, obs, act, rew, next_obs, done):
        with torch.no_grad():
            sig_t = self.obs_noise(next_obs, done)
            F = self.factors(obs[:, None], act[:, None])
            y = rew + (~done) * self.q_points(next_obs).amax(-1)
            res = y - self.q_points(obs).gather(1, act[:, None]).squeeze(1)
            S = self.sigma()
            gain = res / (sig_t + diag_kernel(S, F, F)[:, 0])
            step = jt_weighted(F, gain[:, None])
            info = jt_weighted(F, (1.0 / sig_t)[:, None], square=True)
            for k in self.p:
                self.p[k] += S[k] * step[k]
                self.prec[k] += info[k]
        super().observe(obs, act, rew, next_obs, done)

    def _loss(self, p, y, sig):
        with torch.no_grad():
            b = self.buf
            q = forward(p, featurize(b["o"][:, : self.n], self.L))[0].gather(-1, b["a"][:, : self.n, None]).squeeze(-1)
            prior = sum(((p[k] - self.p0[k]) ** 2).flatten(1).sum(1) for k in p)
            return 0.5 * ((y - q) ** 2 / sig).sum(1) + 0.5 * self.lam0 * prior, q

    def learn(self):
        with torch.no_grad():
            b = {k: v[:, : self.n] for k, v in self.buf.items()}
            sig = self.obs_noise(b["o2"], b["d"])
            X = featurize(b["o"], self.L)
            S = self.sigma()
            for _ in range(self.steps):
                y = b["r"] + (~b["d"]) * forward(self.p, featurize(b["o2"], self.L))[0].amax(-1)
                old, _ = self._loss(self.p, y, sig)
                q, h1, h2 = forward(self.p, X)
                res = y - q.gather(-1, b["a"][..., None]).squeeze(-1)
                grad = jt_weighted(jac_factors(self.p, X, b["a"], h1, h2), res / sig)
                e = lambda t: self.eta.view(-1, *[1] * (t.dim() - 1))
                new = {k: self.p[k] + e(self.p[k]) * S[k] * (grad[k] - self.lam0 * (self.p[k] - self.p0[k])) for k in self.p}
                nl, _ = self._loss(new, y, sig)
                ok = nl < old
                for k in self.p:
                    self.p[k].copy_(torch.where(ok.view(-1, *[1] * (self.p[k].dim() - 1)), new[k], self.p[k]))
                self.eta = torch.where(ok, (self.eta * 1.5).clamp_max(1.0), self.eta * 0.5)


class PropKalman(GGNKalman):
    """(d+) TD observation noise = sigma_ale^2 + g(s', a*)' Sigma g(s', a*), where a* is the bootstrap action."""

    name = "prop_kalman(d+)"

    def obs_noise(self, next_obs, done):
        with torch.no_grad():
            shp = done.shape
            o2 = next_obs.reshape(self.N, -1, 2)
            q2 = forward(self.p, featurize(o2, self.L))[0]
            a_star = q2.argmax(-1)
            K = self.kernel(o2, a_star, o2, a_star).reshape(shp)
            return SIG2 + (~done) * K


LEARNERS = [Greedy, RPFThompson, LastLayerBayes, AdamV, GGNKalman, PropKalman]


# ----------------------------------------------------------------------------- diagnostics (falsifier i)
def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return (a * b).sum().item() / max((a.norm() * b.norm()).item(), 1e-12), (a * b).sum().item() / max((a * a).sum().item(), 1e-12)


def diagnose(lr, env, gen):
    N, ar = env.N, torch.arange(env.N, device=DEV)
    pts = env.reachable()
    P = len(pts)
    key = {tuple(x.tolist()): i for i, x in enumerate(pts)}
    other = torch.tensor([key[(d, c, 1 - a)] for d, c, a in pts.tolist()], device=DEV)
    allo, alla = pts[None, :, :2].expand(N, -1, -1), pts[None, :, 2].expand(N, -1)
    out = {}
    q0 = lr.q_all(pts)

    # 1) predicted vs realized revision after one real observation at x (paired against no observation).
    ix = torch.randint(0, P, (N,), device=DEV, generator=gen)
    ox, ax = pts[ix, :2], pts[ix, 2]
    o2, done, _, _ = env.transition(ox, ax)
    r = env.sample_reward(ox, ax, gen)
    y = r + (~done) * lr.q_points(o2).amax(-1)
    innov = y - q0[ar, ix]
    sig = lr.obs_noise(o2, done)
    oxP, axP = ox[:, None].expand(-1, P, -1), ax[:, None].expand(-1, P)
    Kx = lr.kernel(oxP, axP, allo, alla)
    pred = Kx / (Kx[ar, ix] + sig)[:, None] * innov[:, None]
    A, B = lr.clone(), lr.clone()
    A.observe(ox, ax, r, o2, done)
    A.learn()
    B.learn()
    real = A.q_all(pts) - B.q_all(pts)
    held = torch.ones(N, P, dtype=torch.bool, device=DEV)
    held[ar, ix] = False
    out["corr_heldout"], out["slope_heldout"] = _corr(pred[held], real[held])
    io = other[ix]
    sgn = torch.where(ax == 1, 1.0, -1.0)  # D = Q(s,1) - Q(s,0)
    dpred = sgn * (pred[ar, ix] - pred[ar, io])
    dreal = sgn * (real[ar, ix] - real[ar, io])
    out["corr_dD"], out["slope_dD"] = _corr(dpred, dreal)

    # 2) zero-residual exposure intervention: identical weights, different exposed x, 4 exposures each.
    iA = torch.randint(0, P, (N,), device=DEV, generator=gen)
    iB = (iA + torch.randint(1, P, (N,), device=DEV, generator=gen)) % P
    hist = []
    for i in (iA, iB):
        h = lr.clone()
        o, a = pts[i, :2], pts[i, 2]
        n2, dn, _, _ = env.transition(o, a)
        for _ in range(4):
            rr = h.q_all(pts)[ar, i] - (~dn) * h.q_points(n2).amax(-1)  # makes the TD residual exactly zero
            h.observe(o, a, rr, n2, dn)
        hist.append(h)
    hA, hB = hist
    out["weight_diff"] = max((hA.p[k] - hB.p[k]).abs().max().item() for k in hA.p)
    oA, aA = pts[iA, :2][:, None], pts[iA, 2][:, None]
    kA, kB = hA.kernel(oA, aA, oA, aA)[:, 0], hB.kernel(oA, aA, oA, aA)[:, 0]
    out["std_ratio_exposed"] = (kA / kB.clamp_min(1e-30)).sqrt().log().mean().exp().item()
    flips, anyflip = [], torch.zeros(N, dtype=torch.bool, device=DEV)
    for d in range(env.L):
        for c in range(d + 1):
            obs = torch.tensor([d, c], device=DEV).expand(N, 2)
            sA, sB = [sum(h.premium(obs)) for h in (hA, hB)]
            f = (sA[:, 1] - sA[:, 0] > 0) != (sB[:, 1] - sB[:, 0] > 0)
            flips.append(f.float().mean().item())
            anyflip |= f
    out["order_flip_state"], out["order_flip_world"] = sum(flips) / len(flips), anyflip.float().mean().item()

    # 3) predictive log-likelihood of fresh TD-target outcomes at every probe (held-out draws).
    po2, pdone, _, pleaf = env.transition(allo, alla)
    pr = env.sample_reward(allo, alla, gen)
    q2 = torch.stack([lr.q_points(po2[:, j]).amax(-1) for j in range(P)], 1)
    py = pr + (~pdone) * q2
    var = lr.kernel(allo, alla, allo, alla) + torch.stack([lr.obs_noise(po2[:, j], pdone[:, j]) for j in range(P)], 1)
    ll = -0.5 * torch.log(2 * math.pi * var) - (py - q0) ** 2 / (2 * var)
    out["ll_all"] = ll.mean().item()
    out["ll_leaf"] = ll[pleaf].mean().item()
    ph = (env._succ + 1.0) / (env._visits + 1.0 + env.b0)  # oracle Beta predictive, Gaussian moment-matched
    rl = pr[pleaf]
    out["ll_leaf_oracle"] = (-0.5 * torch.log(2 * math.pi * ph * (1 - ph)) - (rl - ph) ** 2 / (2 * ph * (1 - ph))).mean().item()
    return out


# ----------------------------------------------------------------------------- harness
def run(cls, prior, hp, N, seed, diag_eps=()):
    env = DeepSeaEnv(prior, N, seed)
    torch.manual_seed(seed + 1)
    gen = torch.Generator(device=DEV).manual_seed(seed + 2)
    learner, diags = cls(env, hp), {}
    for ep in range(env.E):
        if ep in diag_eps:
            diags[ep] = diagnose(learner, env, gen)
        obs = env.reset()
        for _ in range(env.L):
            a = learner.act(obs)
            nxt, r, done = env.step(a)
            learner.update(obs, a, r, nxt, done)
            obs = nxt
    return env, diags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--priors", default="easy,hard")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--plugins", default="", help="comma-separated modules exposing LEARNERS")
    ap.add_argument("--only", default="")
    ap.add_argument("--diag-eps", default="2,8,16")
    args = ap.parse_args()
    learners = list(LEARNERS)
    for mod in filter(None, args.plugins.split(",")):
        learners += importlib.import_module(mod).LEARNERS
    if args.only:
        learners = [c for c in learners if c.name in args.only.split(",")]
    diag_eps = tuple(int(x) for x in args.diag_eps.split(",") if x)
    for prior in args.priors.split(","):
        ref, _ = run(BayesDP, prior, None, args.n, args.seed)
        R0 = ref.returns
        print(f"\n=== {prior}: Deep-Sea L=6, E={ref.E}, V*={ref.v_star:.4f}, N={args.n}; DP sim mean "
              f"{R0.mean().item():.4f} +/- {R0.std().item() / math.sqrt(args.n):.4f}, leaf visits {ref._visits.float().mean().item():.2f}")
        print(f"  {'learner':<18}{'best hp':>14}  {'gap vs DP (paired)':>20}  {'V*-mean':>8}  {'leaf':>6}  {'reach':>5}   grid gaps")
        best = {}
        for cls in learners:
            t0, rows = time.time(), []
            for hp in cls.grid:
                env, _ = run(cls, prior, hp, args.n, args.seed)
                d = R0 - env.returns
                rows.append((d.mean().item(), d.std().item() / math.sqrt(args.n), hp, env))
            gap, se, hp, env = min(rows, key=lambda r: r[0])
            best[cls] = hp
            grid = " ".join(f"{r[0]:+.2f}" for r in rows)
            print(f"  {cls.name:<18}{cls.hp_name}={hp!s:<6}  {gap:+9.4f} +/- {se:.4f}  {ref.v_star - env.returns.mean().item():+8.3f}  "
                  f"{env._visits.float().mean().item():6.2f}  {(env._visits > 0).float().mean().item():5.2f}   [{grid}] ({time.time() - t0:.0f}s)", flush=True)
        if not diag_eps:
            continue
        print(f"  -- diagnostics at best hp ({prior}); episodes {diag_eps} --")
        for cls in learners:
            if not hasattr(cls, "kernel"):
                continue
            _, diags = run(cls, prior, best[cls], args.n, args.seed, diag_eps)
            for ep, o in diags.items():
                print(f"  {cls.name:<16} ep{ep:<3} corr(dQ held-out) {o['corr_heldout']:+.3f} slope {o['slope_heldout']:+.2f} | "
                      f"corr(dD) {o['corr_dD']:+.3f} slope {o['slope_dD']:+.2f} | zero-res: wdiff {o['weight_diff']:.1e} "
                      f"std ratio {o['std_ratio_exposed']:.3f} flips state {o['order_flip_state']:.3f} world {o['order_flip_world']:.3f} | "
                      f"LL all {o['ll_all']:+.3f} leaf {o['ll_leaf']:+.3f} (oracle {o['ll_leaf_oracle']:+.3f})", flush=True)


if __name__ == "__main__":
    main()
