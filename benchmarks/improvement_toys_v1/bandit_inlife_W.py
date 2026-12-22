"""Toy 8: practice credited by the change in an in-lifetime learned W, on toy 1's final-commit bandit.

Each lifetime is one independent learner (lifetimes are parallel copies for statistics; every network is per-lifetime,
batched with bmm). Grounded critic: conjugate N(0,1) posterior per arm; commit = argmax posterior mean; Jhat = max
posterior mean (calibrated, toy 1). Measured improvement dJ_t = Jhat_{t+1} - Jhat_t.

Shared per-arm functions (DeepSets), so what is learned from one arm's situation is scored by every other arm's outcome:
  f_a = (m_a - Jhat, sd_a, sd_a after one more pull, remaining fraction, log1p(remaining)/5)
  practice logits_a = h_phi(f_a);  R = remfrac * sum_a g_psi(f_a)  (0 at the end);  W = Jhat + R.
R: learner-time TD(lambda) with a trace over psi. lambda_t is not hand-set: greedy signal/noise rule (White & White 2016)
  lambda_t = bias_t^2 / (bias_t^2 + var_t), bias_t = R(x_t) - G(x_t), var_t = Var(x_t), where G is the same net trained
  as an online Monte-Carlo (TD(1)) estimate of the improvement-to-go and Var a TD(1) estimate of its return variance
  (Sherstan et al. 2018 direct variance, reward = squared TD(1) error). Bootstrap where R agrees with the MC estimate
  relative to the return's spread; keep integrating real dJ where it does not.
Credit for the pull at t (practice is REINFORCE on h_phi, credit minus running baseline, / running RMS, lr beta0/sqrt(N)):
  dW      c = dJ_t + R_psi_t(x_{t+1}) - R_psi_t(x_t) = the TD error with pre-update weights at both ends. Own-time weights
          (dW_own) add R_psi_{t+1}(x_{t+1}) - R_psi_t(x_{t+1}): the effect of this sample's TD step on the estimator,
          ~ eta*delta_t*<grad R(x_t), grad R(x_{t+1})>, i.e. the credit re-injects its own outcome. That is a change of the
          measuring instrument, not of the learner's state, so dW excludes it; telescoping then holds for the true W and
          the residual sum of estimator drift is reported.
  dW_cv   c - k_t * (y_t - yhat_t), k_t = d/dy [Jhat_{t+1}(y) + R_psi_t(x_{t+1}(y))] at y = yhat_t (the posterior
          predictive mean of the pulled arm). k_t depends only on (state, action), and E[y - yhat | state, action] = 0 under
          the learner's posterior, so the control variate is unbiased for the Bayes objective. It removes the part of the
          credit linear in the observation noise; Jhat is piecewise linear in y, so what is left is mostly the kink
          (option value), which is the signal.
  dJ_only, dJ_cv: same without R.  null: N(0,1) credit.  random: phi frozen at 0.
  Diagnostic bounds (not methods): dW_expected (noise-free credit E_y[W_{t+1}] - W_t, Gauss-Hermite over the pulled arm's
  outcome with learned R); dW_oracleR (R = Monte-Carlo improvement-to-go under the current frozen practice policy,
  continuations sample mu from the posterior, common random numbers between W_t and W_{t+1}); A_oracle (credit = MC
  learner-time advantage, noise-free and perfect R).
Diag mode: fixed uniform-random behavior; per credit, corr with the MC oracle advantage and the single-lifetime policy-
gradient SNR (linear-in-f logits at 0) along the true gradient direction.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import bandit_final as base  # same directory (script dir is on sys.path)

P = argparse.ArgumentParser()
P.add_argument("--arms", type=int, default=10)
P.add_argument("--noise", type=float, default=3.0)
P.add_argument("--budgets", type=int, nargs="+", default=[100, 300, 1000])
P.add_argument("--mode", choices=["main", "oracle", "diag"], default="main")
P.add_argument("--lifetimes", type=int, default=4096, help="main mode lifetimes per budget")
P.add_argument("--oracle-lifetimes", type=int, default=512, help="oracle/diag mode lifetimes per budget")
P.add_argument("--mc", type=int, default=16, help="Monte-Carlo continuations per lifetime per step (oracle/diag)")
P.add_argument("--policies", nargs="+", default=None)
P.add_argument("--beta0", type=float, nargs="+", default=[1.0], help="practice lr = beta0 / sqrt(N) (noise drift O(beta0))")
P.add_argument("--hidden", type=int, default=16)
P.add_argument("--r-lr", type=float, default=3e-3)
P.add_argument("--lam", default="greedy", help="'greedy' (signal/noise) or a constant in [0, 1]")
P.add_argument("--kappa", type=float, nargs="+", default=[0.0], help="diag behavior logits = kappa * gap")
P.add_argument("--q-lr", type=float, default=1e-2, help="Adam lr of the learner-time action value q (_q policies)")
P.add_argument("--rms-rate", type=float, default=0.01)
P.add_argument("--out", default=None)
ARGS, _ = P.parse_known_args()
DEV = "cuda"
PO = 1.0 / ARGS.noise ** 2
F = 5
GH_X, GH_W = (torch.tensor(v, device=DEV, dtype=torch.float32) for v in np.polynomial.hermite.hermgauss(8))
LEARNED = ["random", "null", "dJ_only", "dJ_cv", "dW", "dW_own", "dW_cv", "dW_expected"]
ORACLE = ["dW_oracleR", "A_oracle"]
REFS = ["uniform", "thompson", "top_two_thompson"]


def features(n, s, rem, N):
    """Per-arm features over the last dim (arms). Returns f (..., K, F), posterior means m, Jhat."""
    prec = 1.0 + n * PO
    m = s * PO / prec
    J = m.max(-1, keepdim=True).values
    rf = torch.full_like(m, rem / N)
    lr = torch.full_like(m, math.log1p(rem) / 5)
    return torch.stack([m - J, prec.rsqrt(), (prec + PO).rsqrt(), rf, lr], -1), m, J.squeeze(-1)


class SetNet:
    """Per-lifetime per-arm function u(f_a) = <w, f_a> + w2 . tanh(W1 f_a + b1); batched over lifetimes with bmm."""

    def __init__(self, B, H, gen):
        self.params = [torch.zeros(B, F, 1, device=DEV), torch.randn(B, F, H, device=DEV, generator=gen) * F ** -0.5,
                       torch.zeros(B, 1, H, device=DEV), torch.zeros(B, H, 1, device=DEV)]
        for p in self.params:
            p.requires_grad_()

    def per_arm(self, f):  # (B, ..., K, F) -> (B, ..., K)
        shape = f.shape[:-1]
        x = f.reshape(shape[0], -1, F)
        w, W1, b1, w2 = self.params
        u = torch.bmm(x, w) + torch.bmm(torch.tanh(torch.baddbmm(b1, x, W1)), w2)
        return u.view(shape)

    def value(self, f, kind="plain"):  # remfrac * sum over arms; f[..., 0, 3] is the remaining fraction
        u = self.per_arm(f)
        if kind == "var":
            u = torch.nn.functional.softplus(u - 4.0)
        return f[..., 0, 3] * u.sum(-1)


def vgrad(net, f, kind="plain"):
    out = net.value(f, kind)
    return out.detach(), torch.autograd.grad(out.sum(), net.params)


class RLearner:
    """R (TD(lambda_t)), G (TD(1) MC mean), Var (TD(1) on squared G-errors), each its own SetNet + trace; Adam on -delta*z."""

    def __init__(self, B, gen):
        self.R, self.G, self.V = SetNet(B, ARGS.hidden, gen), SetNet(B, ARGS.hidden, gen), SetNet(B, ARGS.hidden, gen)
        self.nets = (self.R, self.G, self.V)
        self.z = [[torch.zeros_like(p) for p in net.params] for net in self.nets]
        self.opt = torch.optim.Adam([p for net in self.nets for p in net.params], lr=ARGS.r_lr)
        self.lam = torch.zeros(B, device=DEV)
        self.lam_log = []

    def step(self, f0, f1, dJ):
        """One TD step on transition x_t -> x_{t+1}. Returns pre-update R0, R1 (R1 = 0 at the end) and G0."""
        R0, gR = vgrad(self.R, f0)
        G0, gG = vgrad(self.G, f0)
        V0, gV = vgrad(self.V, f0, "var")
        with torch.no_grad():
            R1, G1, V1 = self.R.value(f1), self.G.value(f1), self.V.value(f1, "var")
            delta = dJ + R1 - R0
            dbar = dJ + G1 - G0
            dv = dbar ** 2 + V1 - V0
            lam = self.lam[:, None, None]
            for z, g, d, decay in ((self.z[0], gR, delta, lam), (self.z[1], gG, dbar, 1.0), (self.z[2], gV, dv, 1.0)):
                for zi, gi in zip(z, g):
                    zi.mul_(decay).add_(gi)
            for net, z, d in zip(self.nets, self.z, (delta, dbar, dv)):
                for p, zi in zip(net.params, z):
                    p.grad = -d[:, None, None] * zi
            self.opt.step()
            if ARGS.lam == "greedy":
                b2 = (R1 - G1) ** 2
                self.lam = b2 / (b2 + V1 + 1e-8)  # lambda for bootstrapping at x_{t+1}
            else:
                self.lam = torch.full_like(R1, float(ARGS.lam))
        self.lam_log.append(self.lam.mean().item() if len(self.lam_log) % 50 == 0 else None)
        return R0, R1, G0


def hypothetical(n1, s, oh, y, rem, N):
    """Belief state after pulling arm oh with outcome y (y broadcast over leading node dims)."""
    s_h = s + oh * y[..., None]
    return features(n1.expand_as(s_h), s_h, rem, N)


def control_k(R, n1, s, oh, yhat, rem, N, with_R):
    """k = d/dy [Jhat_{t+1}(y) + R(x_{t+1}(y))] at y = yhat."""
    yv = yhat.detach().clone().requires_grad_()
    fh, _, Jh = hypothetical(n1, s, oh, yv, rem, N)
    W = Jh + (R.value(fh) if with_R and rem > 0 else 0.0)
    return torch.autograd.grad(W.sum(), yv)[0]


@torch.no_grad()
def expected_next(R, n1, s, oh, yhat, sd_y, rem, N, with_R=True):
    """E_y[Jhat_{t+1} + R(x_{t+1})], y ~ N(yhat, sd_y^2), 8-point Gauss-Hermite."""
    y = yhat[:, None] + math.sqrt(2.0) * sd_y[:, None] * GH_X[None]  # (B, 8)
    fh, _, Jh = hypothetical(n1[:, None], s[:, None], oh[:, None], y, rem, N)
    W = Jh + (R.value(fh) if with_R and rem > 0 else 0.0)
    return (W * GH_W).sum(1) / math.sqrt(math.pi)


@torch.no_grad()
def mc_final(n, s, n1, s1, a, t, N, pol, M, gen):
    """Mean final Jhat over M posterior continuations under the frozen practice policy, common random numbers.
    Copies: 0 = from x_t (step t sampled), 1 = from x_{t+1}, 2 = from x_t with a_t forced at step t. Returns (B, 3)."""
    B, K = n.shape
    nn_ = torch.stack([n, n1, n], 1)[:, :, None].expand(B, 3, M, K).contiguous()
    ss = torch.stack([s, s1, s], 1)[:, :, None].expand(B, 3, M, K).contiguous()
    prec = 1.0 + nn_ * PO
    mu = ss * PO / prec + torch.randn(B, 1, M, K, device=DEV, generator=gen) * prec.rsqrt()
    first_mask = torch.tensor([1.0, 0.0, 1.0], device=DEV)[None, :, None, None]
    for k in range(t, N):
        if pol is None:
            act = torch.randint(0, K, (B, 1, M), device=DEV, generator=gen).expand(B, 3, M)
        else:
            f, _, _ = features(nn_, ss, N - k, N)
            probs = torch.softmax(pol.per_arm(f), -1)
            u = torch.rand(B, 1, M, 1, device=DEV, generator=gen)
            act = (probs.cumsum(-1) < u).sum(-1).clamp(max=K - 1)
        if k == t:
            act = act.clone()
            act[:, 2] = a[:, None]
        y = mu.gather(-1, act[..., None]).squeeze(-1) + ARGS.noise * torch.randn(B, 1, M, device=DEV, generator=gen)
        oh = torch.nn.functional.one_hot(act, K).float()
        if k == t:
            oh = oh * first_mask
        nn_ += oh
        ss += oh * y[..., None]
    return (ss * PO / (1.0 + nn_ * PO)).max(-1).values.mean(-1)


def corr(x, y):
    return torch.corrcoef(torch.stack([x.flatten(), y.flatten()]))[0, 1].item()


def run_learned(policy, N, mu, beta0, gen):
    B, K = mu.shape
    rows = torch.arange(B, device=DEV)
    n = torch.zeros(B, K, device=DEV)
    s = torch.zeros(B, K, device=DEV)
    pol = SetNet(B, ARGS.hidden, gen)
    rl = RLearner(B, gen)
    beta = beta0 / math.sqrt(N)
    c_mean = torch.zeros(B, device=DEV)
    c_sq = torch.zeros(B, device=DEV)
    f, m, J = features(n, s, N, N)
    J0 = J.clone()
    W_start, c_sum = None, torch.zeros(B, device=DEV)
    snaps, ent, csd = {}, {}, []
    oracle = policy in ORACLE
    qmode = policy.endswith("_q")
    tau = beta0  # for _q policies the --beta0 list is the softmax temperature over q (units of credit RMS; 0 = argmax)
    policy = {"dJ": "dJ_only"}.get(policy[:-2], policy[:-2]) if qmode else policy
    qopt = torch.optim.Adam(pol.params, lr=ARGS.q_lr) if qmode else None
    for t in range(N):
        rem1 = N - t - 1
        if policy == "random":
            logp = torch.full((B, K), -math.log(K), device=DEV)
        elif qmode:
            with torch.no_grad():
                qa = pol.per_arm(f)
                if tau > 0:
                    logp = torch.log_softmax(qa / tau, -1)
                else:  # argmax with tie noise
                    logp = torch.log(torch.nn.functional.one_hot((qa + 1e-6 * torch.rand(B, K, device=DEV, generator=gen)).argmax(1), K).float() + 1e-30)
        else:
            logp = torch.log_softmax(pol.per_arm(f), -1)
        probs = logp.detach().exp()
        if t % max(1, N // 10) == 0 or t == N - 1:
            ent[t] = (-(probs * logp.detach()).sum(1)).mean().item() / math.log(K)
        a = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        oh = torch.nn.functional.one_hot(a, K).float()
        y = mu[rows, a] + ARGS.noise * torch.randn(B, device=DEV, generator=gen)
        yhat = m[rows, a]
        n1, s1 = n + oh, s + oh * y[:, None]
        f1, m1, J1 = features(n1, s1, rem1, N)
        dJ = J1 - J
        if oracle:
            Jf = mc_final(n, s, n1, s1, a, t, N, pol, ARGS.mc, gen)
        R0, R1, G0 = rl.step(f, f1, dJ)  # psi_t -> psi_{t+1}; R0, R1 with psi_t
        if t == 0:
            W_start = J + (Jf[:, 0] - J if oracle else R0)
        if t in (0, N // 4, N // 2):
            snaps[t] = {"J": J, "R": R0, "G": G0, "Rstar": (Jf[:, 0] - J) if oracle else None}
        if policy == "null":
            c = torch.randn(B, device=DEV, generator=gen)
        elif policy in ("dJ_only", "dJ_cv"):
            c = dJ
            if policy == "dJ_cv":
                c = c - control_k(rl.R, n1, s, oh, yhat, rem1, N, False) * (y - yhat)
        elif policy in ("dW", "dW_cv", "random"):
            c = dJ + R1 - R0
            if policy == "dW_cv":
                c = c - control_k(rl.R, n1, s, oh, yhat, rem1, N, True) * (y - yhat)
        elif policy == "dW_own":
            with torch.no_grad():
                R1_new = rl.R.value(f1) if rem1 > 0 else torch.zeros_like(R1)
            c = dJ + R1_new - R0  # R0 = R_psi_t(x_t) is the stored own-time W_t (minus Jhat)
        elif policy == "dW_expected":
            sd_y = torch.sqrt(ARGS.noise ** 2 + 1.0 / (1.0 + n[rows, a] * PO))
            c = expected_next(rl.R, n1, s, oh, yhat, sd_y, rem1, N) - J - R0
        elif policy == "dW_oracleR":
            c = Jf[:, 1] - Jf[:, 0]
        elif policy == "A_oracle":
            c = Jf[:, 2] - Jf[:, 0]
        c = c.detach()
        c_sum += c
        csd.append(c.std().item() if t % max(1, N // 10) == 0 else None)
        if qmode:  # learner-time action value: regress q(f_{a_t}) on the credit, in units of the running credit RMS
            rate = max(1.0 / (t + 1), ARGS.rms_rate)
            c_sq += rate * (c * c - c_sq)
            target = c / (c_sq + 1e-12).sqrt()
            qopt.zero_grad()
            (0.5 * (pol.per_arm(f)[rows, a] - target) ** 2).sum().backward()
            qopt.step()
        elif policy != "random":
            rate = max(1.0 / (t + 1), ARGS.rms_rate)
            adv = c - c_mean
            c_mean += rate * adv
            c_sq += rate * (adv * adv - c_sq)
            adv = adv / (c_sq + 1e-12).sqrt()
            g = torch.autograd.grad(logp[rows, a].sum(), pol.params)
            with torch.no_grad():
                for p, gi in zip(pol.params, g):
                    p += beta * adv[:, None, None] * gi
        n, s, f, m, J = n1, s1, f1, m1, J1
    commit = m.argmax(1)
    out = {"simple_regret": (mu.max(1).values - mu[rows, commit]).mean().item(),
           "p_correct": (commit == mu.argmax(1)).float().mean().item(),
           "entropy": ent, "credit_sd": [v for v in csd if v is not None],
           "lambda": [v for v in rl.lam_log if v is not None],
           "telescope_residual_abs": (c_sum - (J - W_start)).abs().mean().item() if policy != "null" else None}
    for t, sn in snaps.items():
        if t == 0:
            continue
        real = J - sn["J"]
        for name in ("R", "G", "Rstar"):
            if sn[name] is not None:
                out[f"{name}@{t}_bias"] = (sn[name] - real).mean().item()
                out[f"{name}@{t}_corr"] = corr(sn[name], real)
    out["R@0"] = snaps[0]["R"].mean().item()
    out["E_Jhat_N"] = J.mean().item()
    out["E_mu_commit"] = mu[rows, commit].mean().item()
    return out


def run_diag(N, mu, gen, kappa=0.0):
    """Fixed behavior logits_a = kappa * (m_a - Jhat) (kappa = 0: uniform random). Records all credits along the same
    trajectories; scores are grad log mu of linear-in-f logits at that point, so the gradient is the local direction."""
    B, K = mu.shape
    beh = None
    if kappa:
        beh = SetNet(B, ARGS.hidden, gen)
        with torch.no_grad():
            beh.params[0][:, 0, 0] = kappa
    rows = torch.arange(B, device=DEV)
    n = torch.zeros(B, K, device=DEV)
    s = torch.zeros(B, K, device=DEV)
    rl = RLearner(B, gen)
    f, m, J = features(n, s, N, N)
    names = ["null", "dJ_only", "dJ_cv", "dJ_expected", "dW", "dW_own", "dW_cv", "dW_expected", "dW_oracleR",
             "A_oracle", "reward_to_go", "final"]
    C = {k: [] for k in names}
    scores, Js = [], []
    for t in range(N):
        rem1 = N - t - 1
        probs = torch.full((B, K), 1.0 / K, device=DEV) if beh is None else torch.softmax(kappa * f[..., 0], -1)
        a = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        oh = torch.nn.functional.one_hot(a, K).float()
        scores.append(f[rows, a, :3] - (probs[..., None] * f[..., :3]).sum(1))
        y = mu[rows, a] + ARGS.noise * torch.randn(B, device=DEV, generator=gen)
        yhat = m[rows, a]
        sd_y = torch.sqrt(ARGS.noise ** 2 + 1.0 / (1.0 + n[rows, a] * PO))
        n1, s1 = n + oh, s + oh * y[:, None]
        f1, m1, J1 = features(n1, s1, rem1, N)
        dJ = J1 - J
        Jf = mc_final(n, s, n1, s1, a, t, N, beh, ARGS.mc, gen)
        kJ = control_k(rl.R, n1, s, oh, yhat, rem1, N, False)
        kW = control_k(rl.R, n1, s, oh, yhat, rem1, N, True)
        R0_pre = rl.R.value(f).detach()
        eW = expected_next(rl.R, n1, s, oh, yhat, sd_y, rem1, N)
        eJ = expected_next(rl.R, n1, s, oh, yhat, sd_y, rem1, N, with_R=False)
        R0, R1, _ = rl.step(f, f1, dJ)
        with torch.no_grad():
            R1_new = rl.R.value(f1) if rem1 > 0 else torch.zeros_like(R1)
        C["null"].append(torch.randn(B, device=DEV, generator=gen))
        C["dJ_only"].append(dJ)
        C["dJ_cv"].append(dJ - kJ * (y - yhat))
        C["dJ_expected"].append(eJ - J)
        C["dW"].append(dJ + R1 - R0)
        C["dW_own"].append(dJ + R1_new - R0)
        C["dW_cv"].append(dJ + R1 - R0 - kW * (y - yhat))
        C["dW_expected"].append(eW - J - R0_pre)
        C["dW_oracleR"].append(Jf[:, 1] - Jf[:, 0])
        C["A_oracle"].append(Jf[:, 2] - Jf[:, 0])
        Js.append(J)
        n, s, f, m, J = n1, s1, f1, m1, J1
    Jt = torch.stack(Js)  # (N, B)
    C["reward_to_go"] = list(J[None] - Jt)
    C["final"] = list((J - J.mean())[None].expand_as(Jt))
    S = torch.stack(scores)  # (N, B, 3)
    A = torch.stack(C["A_oracle"])
    grads = {k: (torch.stack(v)[..., None] * S).sum(0) for k, v in C.items()}  # (B, 3) per-lifetime gradient
    ref = (grads["A_oracle"].mean(0) + grads["reward_to_go"].mean(0))
    u = ref / ref.norm()
    out = {"grad_ref": ref.tolist(), "grad_mean": {k: G.mean(0).tolist() for k, G in grads.items()},
           "grad_se": {k: (G.std(0) / B ** 0.5).tolist() for k, G in grads.items()},
           "regret_behavior": (mu.max(1).values - mu[rows, m.argmax(1)]).mean().item()}
    for k, G in grads.items():
        gm = G.mean(0)
        proj = G @ u
        out[k] = {"corr_A_oracle": corr(torch.stack(C[k]), A), "credit_sd": torch.stack(C[k]).std().item(),
                  "cos_true_grad": (gm @ u / gm.norm().clamp(min=1e-12)).item(), "proj_mean": proj.mean().item(),
                  "proj_sd": proj.std().item(), "snr_lifetime": (proj.mean() / proj.std()).item()}
    return out


def main():
    gen = torch.Generator(device=DEV).manual_seed(1)
    res = {"args": vars(ARGS), "results": {}}
    out_path = ARGS.out or f"benchmarks/improvement_toys_v1/results/bandit_inlife_W_{ARGS.mode}.json"
    for N in ARGS.budgets:
        B = ARGS.lifetimes if ARGS.mode == "main" else ARGS.oracle_lifetimes
        mu = torch.randn(B, ARGS.arms, device=DEV, generator=torch.Generator(device=DEV).manual_seed(1000 + N))
        r = res["results"][N] = {}
        t0 = time.time()
        if ARGS.mode == "diag":
            for kappa in ARGS.kappa:
                r[f"diag@k{kappa:g}"] = d = run_diag(N, mu, gen, kappa)
                print(f"N={N:5d} kappa {kappa:g} behavior regret {d['regret_behavior']:.3f}", flush=True)
                for k, v in d.items():
                    if isinstance(v, dict) and "snr_lifetime" in v:
                        print(f"N={N:5d} k{kappa:g} {k:14s} " + " ".join(f"{a} {b:+.3f}" for a, b in v.items())
                              + " g " + " ".join(f"{x:+.3f}" for x in d["grad_mean"][k]), flush=True)
        else:
            if ARGS.mode == "main":
                for p in ARGS.policies or REFS:
                    if p in REFS:
                        r[p] = {"simple_regret": base.run(p, N, mu, ARGS.noise, gen)["simple_regret"]}
                        print(f"N={N:5d} {p:24s} regret {r[p]['simple_regret']:.3f}", flush=True)
            pols = ARGS.policies or (LEARNED if ARGS.mode == "main" else ORACLE)
            for p in [q for q in pols if q not in REFS]:
                for b0 in ARGS.beta0 if p != "random" else ARGS.beta0[:1]:
                    key = f"{p}@b{b0:g}"
                    r[key] = o = run_learned(p, N, mu, b0, gen)
                    print(f"N={N:5d} {key:24s} regret {o['simple_regret']:.3f} " + " ".join(
                        f"{k} {v:+.3f}" for k, v in o.items() if isinstance(v, float) and k != "simple_regret")
                          + f" ent {[round(e, 3) for e in o['entropy'].values()][::3]}", flush=True)
        print(f"N={N} done in {time.time() - t0:.0f}s", flush=True)
        Path(out_path).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
