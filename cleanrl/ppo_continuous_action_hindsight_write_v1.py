# Hindsight write v1: one policy network, no value output, no PPO epochs.
#
# Idea: theta changes only through its own K-FAC-shaped writes. A copy of the
# policy that has learned from OTHER environments looks back at actions taken
# here; rho = log pi_later/pi_then + KL(then||later) is its zero-mean opinion of
# each action. That opinion explains away later-action noise in the measured
# return (beta_fut) and the action's own return (beta_own, with its expected
# gradient restored analytically). Real return remains the only source of bias-
# free signal. Gates and layer rates (psi) are trained on held-out write gain.
# Novelty: the critic is replaced by cross-fitted later selves of the same net.
# Hypothesis: held-out rho correlates with return, lowering gradient variance,
# and held-out gain can train the rule that writes the weights.
import os
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from math import log, pi
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import torch
import tyro
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm

LOG_SIGMA_LOW, LOG_SIGMA_HIGH = -3.0, 0.5
HISTORY = 32
PROBE_LAGS = (1, 4, 16)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8_000_000
    num_envs: int = 16
    num_steps: int = 512
    folds: int = 4
    """environment folds; each fold is judged by a self that never saw it"""
    credit_horizon: int = 128
    gamma: float = 0.99
    hidden: int = 256

    beta_fut: bool = True
    """subtract the later self's opinion of subsequent actions"""
    beta_own: bool = True
    """subtract its opinion of this action, restoring the mean with an analytic KL"""
    judge: Literal["crossfit", "self", "shuffled"] = "crossfit"
    freeze_psi: bool = False
    """keep the writer (gates and layer rates) at initialization"""
    kappa: float = 0.1
    """weight of the credit for producing data that teaches well"""
    precond: Literal["kfac", "none"] = "kfac"
    baseline: Literal["history", "ridge"] = "history"

    write_kl: float = 0.01
    """KL budget of one write in the lagged K-FAC metric"""
    damping: float = 1.0
    """fraction of the mean factor eigenvalue; below ~1 the lagged quadratic KL
    underestimates the measured one by 10-1000x and early writes saturate tanh"""
    factor_ema: float = 0.95
    beta_ema: float = 0.9
    psi_lr: float = 3e-4

    env_threads: int = 2
    compile: bool = True


# --- policy: matrices W_l [..., out, in + 1] act on inputs with a trailing 1 ---

def with_bias(x):
    return F.pad(x, (0, 1), value=1.0)


def forward(weights, x):
    """Layer inputs h_l (bias included) and the raw output z."""
    inputs = [x]
    for w in weights[:-1]:
        inputs.append(with_bias(torch.tanh(inputs[-1] @ w.mT)))
    return inputs, inputs[-1] @ weights[-1].mT


def backward(weights, inputs, out):
    """Per-sample dL/dz_l for every layer from dL/dz at the output."""
    errors = [out]
    for w, h in zip(reversed(weights[1:]), reversed(inputs[1:])):
        errors.append((errors[-1] @ w[..., :-1]) * (1 - h[..., :-1].square()))
    return errors[::-1]


def moments(z):
    mean, raw = z.chunk(2, -1)
    return mean, LOG_SIGMA_LOW + (LOG_SIGMA_HIGH - LOG_SIGMA_LOW) * raw.sigmoid()


def log_prob(z, u):
    """Density of the stored pre-tanh sample; the tanh Jacobian always cancels."""
    mean, log_sigma = moments(z)
    return (-0.5 * ((u - mean) * (-log_sigma).exp()).square() - log_sigma - 0.5 * log(2 * pi)).sum(-1)


def kl(p, q):
    (mp, lp), (mq, lq) = moments(p), moments(q)
    return (lq - lp + 0.5 * ((2 * (lp - lq)).exp() + ((mp - mq) * (-lq).exp()).square() - 1)).sum(-1)


def chain_sigma(z, d_log_sigma):
    gate = z.chunk(2, -1)[1].sigmoid()
    return d_log_sigma * (LOG_SIGMA_HIGH - LOG_SIGMA_LOW) * gate * (1 - gate)


def score(z, u):
    """d log pi(u) / dz."""
    mean, log_sigma = moments(z)
    unit = (u - mean) * (-log_sigma).exp()
    return torch.cat((unit * (-log_sigma).exp(), chain_sigma(z, unit.square() - 1)), -1)


def kl_descent(p, q):
    """d(-KL(p||q)) / dp."""
    (mp, lp), (mq, lq) = moments(p), moments(q)
    return -torch.cat(((mp - mq) * (-2 * lq).exp(), chain_sigma(p, (2 * (lp - lq)).exp() - 1)), -1)


def hindsight(z_then, logp_then, z_later, u):
    """(log ratio, rho); rho has exact mean zero under the policy that acted."""
    ratio = log_prob(z_later, u) - logp_then
    return ratio, ratio + kl(z_then, z_later)


# --- the write ---

class Metric(NamedTuple):
    """Damped K-FAC factors from previous rollouts, with their inverses."""
    out: list
    inp: list
    out_inv: list
    inp_inv: list


def damped(factor, damping):
    factor = factor.double()
    eye = torch.eye(len(factor), device=factor.device, dtype=factor.dtype)
    full = factor + damping * factor.diagonal().mean() * eye
    return full, torch.cholesky_inverse(torch.linalg.cholesky(full))


def make_metric(out, inp, damping, dtype=torch.float32):
    b, c = [damped(x, damping) for x in out], [damped(x, damping) for x in inp]
    return Metric(*([x[i].to(dtype) for x in f] for i in (0, 1) for f in (b, c)))


def moment(coef, error, inp):
    """sum_t coef_t e_t h_t^T for each leading row of coef [J, N]."""
    return (coef[..., None] * error).mT @ inp


def gates(inputs, gate):
    return 2 * torch.sigmoid(inputs[-1] @ gate.mT)


def write(gradients, metric, log_rate, budget, kfac):
    """Shape and size one update per leading row; differentiable in the writer."""
    delta, size = [], 0
    for g, b, c, bi, ci, a in zip(gradients, *metric, log_rate.exp()):
        d = a * (bi @ g @ ci if kfac else g)
        size = size + (d * (b @ d @ c)).sum((-2, -1))
        delta.append(d)
    scale = (2 * budget / size.clamp_min(1e-30)).sqrt().clamp_max(1)
    return [scale[..., None, None] * d for d in delta], scale


def judge(weights, inputs, errors, metric, gate, log_rate, credit, count, held_x, held_u, held_z, held_logp,
          budget, kfac):
    """Write one fork per credit row [J, N] and let it look back at its held-out fold."""
    g = gates(inputs, gate)
    raw = [moment(credit * g[:, l], errors[l], inputs[l]) / count[:, None, None] for l in range(3)]
    delta, scale = write(raw, metric, log_rate, budget, kfac)
    later = [w + d for w, d in zip(weights, delta)]
    _, z = forward(later, held_x)
    ratio, rho = hindsight(held_z, held_logp, z, held_u)
    return ratio, rho, z, delta, scale


def observe(weights, x, u):
    inputs, z = forward(weights, x)
    return inputs, z, log_prob(z, u), backward(weights, inputs, score(z, u))


def look_back(weights, x, u, z, logp):
    _, later = forward(weights, x)
    _, rho = hindsight(z, logp, later, u)
    return rho, kl(z, later).mean()


# --- time: windows never cross an episode boundary ---

class Clock:
    def __init__(self, steps, horizon, gamma, device, dtype=torch.float32):
        self.steps, self.horizon, self.used = steps, horizon, steps - horizon
        t = torch.arange(steps, device=device)
        ahead = t[None] - t[: self.used, None]
        decay = gamma ** ahead.clamp_min(0).to(dtype)
        self.returns = decay * ((ahead >= 0) & (ahead < horizon))
        self.future = decay * ((ahead >= 1) & (ahead < horizon))
        self.learning = (decay * (ahead.abs() <= horizon))[:, : self.used]
        self.cuts = ((ahead >= 0) & (ahead < horizon - 1)).to(dtype)

    def bind(self, terminated, truncated):
        """Episode ids, and the usable steps: no time-limit cut inside the window."""
        done = torch.maximum(terminated, truncated)
        self.episode = done.cumsum(0) - done
        self.same = self.episode[: self.used, None] == self.episode[None]
        self.valid = self.sum(self.cuts, truncated * (1 - terminated)) == 0
        return self.valid

    def sum(self, window, x):
        return torch.einsum("tk,tkn,kn->tn", window, self.same[:, : len(x)].to(x.dtype), x)


def history_features(rewards, done, past_rewards, past_done):
    """[1, r_{t-1}, sum of the last 32 r] within the current episode, before a_t."""
    r = torch.cat((past_rewards, rewards))
    d = torch.cat((past_done, done))
    episode = d.cumsum(0) - d
    window = r.unfold(0, HISTORY, 1)[: len(rewards)]
    same = episode.unfold(0, HISTORY, 1)[: len(rewards)] == episode[HISTORY:, :, None]
    window = window * same
    return torch.stack((torch.ones_like(rewards), window[..., -1], window.sum(-1)), -1)


def crossfit(features, target, valid, folds, ridge):
    """Predictions [K, t, n]: row j never saw env n's fold NOR fold j.

    Judge j is written with credits of other folds. If those credits' baseline
    were fitted on fold j, fold j's returns would leak into its own judge.
    The entry whose fold is j itself is the ordinary leave-own-fold-out fit.
    """
    t, n, p = features.shape
    x = (features * valid[..., None]).double().view(t, folds, -1, p).transpose(0, 1).reshape(folds, -1, p)
    y = (target * valid).double().view(t, folds, -1).transpose(0, 1).reshape(folds, -1, 1)
    gram, cross = x.mT @ x, x.mT @ y
    pair = 1 - torch.eye(folds, device=x.device, dtype=x.dtype)[..., None, None]
    a = gram.sum(0) - gram[:, None] - pair * gram[None]
    b = cross.sum(0) - cross[:, None] - pair * cross[None]
    # Scale-free ridge: features carry very different units.
    scale = a.diagonal(dim1=-2, dim2=-1).clamp_min(1e-12).sqrt()
    a = a / scale[..., None] / scale[..., None, :] + ridge * torch.eye(p, device=x.device, dtype=x.dtype)
    solution = torch.linalg.solve(a, b / scale[..., None])[..., 0] / scale  # [own fold, judge, p]
    per_env = solution.repeat_interleave(n // folds, 0)
    return torch.einsum("tnp,njp->jtn", features.double(), per_env).to(target.dtype)


# --- learner ---

def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum()


def correlation(x, y, mask):
    x, y = (x - masked_mean(x, mask)) * mask, (y - masked_mean(y, mask)) * mask
    return (x * y).sum() / (x.square().sum() * y.square().sum()).sqrt().clamp_min(1e-30)


def variance(x, mask):
    return masked_mean((x - masked_mean(x, mask)).square(), mask)


def spread(per_env, metric=None):
    """Total variance over envs, raw or in the natural-gradient metric."""
    total = 0
    for l, g in enumerate(per_env):
        g = g - g.mean(0)
        total = total + (g * (g if metric is None else metric.out_inv[l] @ g @ metric.inp_inv[l])).sum() / (len(g) - 1)
    return total


class Rollout(NamedTuple):
    obs: torch.Tensor  # [T, N, obs], frozen normalizer
    u: torch.Tensor  # [T, N, act], pre-tanh
    rewards: torch.Tensor  # raw
    terminated: torch.Tensor
    truncated: torch.Tensor


class Learner:
    def __init__(self, args, obs_dim, act_dim, device="cuda", dtype=torch.float32):
        if args.num_envs % args.folds or args.folds < 3 or args.num_steps <= args.credit_horizon + HISTORY:
            raise ValueError("need three or more equal folds and a rollout longer than its windows")
        self.args, self.dtype, self.device = args, dtype, device
        self.actor = nn.Sequential(nn.Linear(obs_dim, args.hidden), nn.Tanh(),
                                   nn.Linear(args.hidden, args.hidden), nn.Tanh(),
                                   nn.Linear(args.hidden, 2 * act_dim))
        # A near-zero readout would make hidden writes look free to the KL metric.
        for layer, gain in zip(self.actor[::2], (2**0.5, 2**0.5, 1.0)):
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)
        level = (log(0.5) - LOG_SIGMA_LOW) / (LOG_SIGMA_HIGH - LOG_SIGMA_LOW)
        nn.init.constant_(self.actor[-1].bias[act_dim:], log(level / (1 - level)))
        self.actor.to(device, dtype).requires_grad_(False)
        self.gate = nn.Parameter(torch.zeros(3, args.hidden + 1, device=device, dtype=dtype))
        self.log_rate = nn.Parameter(torch.zeros(3, device=device, dtype=dtype))
        self.initial_writer = self.gate.detach().clone(), self.log_rate.detach().clone()
        self.optimizer = torch.optim.Adam((self.gate, self.log_rate), lr=args.psi_lr, fused=True)
        self.clock = Clock(args.num_steps, args.credit_horizon, args.gamma, device, dtype)
        zero = partial(torch.zeros, (), device=device, dtype=dtype)
        self.fut, self.own = [zero(), zero()], [zero(), zero()]
        self.credit_var, self.learning_mean = zero(), zero()
        self.past = [torch.zeros(HISTORY, args.num_envs, device=device, dtype=dtype) for _ in range(2)]
        self.factors = self.metric = None
        self.memory = deque(maxlen=max(PROBE_LAGS))
        self.shifts = np.random.default_rng(args.seed + 1)
        wrap = graph_compile if args.compile else (lambda f: f)
        self.observe, self.look_back = wrap(observe), wrap(look_back)
        self.judge = wrap(partial(judge, budget=args.write_kl, kfac=args.precond == "kfac"))

    def weights(self):
        return [torch.cat((m.weight, m.bias[:, None]), 1) for m in self.actor[::2]]

    def apply(self, delta):
        for m, d in zip(self.actor[::2], delta):
            m.weight.add_(d[:, :-1])
            m.bias.add_(d[:, -1])

    def by_fold(self, x):
        """[T, N, ...] -> [K, T * N/K, ...]."""
        k = self.args.folds
        return x.reshape(len(x), k, -1, *x.shape[2:]).transpose(0, 1).flatten(1, 2)

    def by_env(self, x):
        k = self.args.folds
        return x.reshape(k, -1, self.args.num_envs // k).transpose(0, 1).flatten(1)

    @torch.no_grad()
    def prepare(self, data):
        """Everything measurable before any fork: scores, returns, baselines."""
        args, clock = self.args, self.clock
        used = clock.used
        weights = self.weights()
        x = with_bias(data.obs)
        inputs, z, logp, errors = self.observe(weights, x.flatten(0, 1), data.u.flatten(0, 1))
        valid = clock.bind(data.terminated, data.truncated).to(self.dtype)
        returns = clock.sum(clock.returns, data.rewards)
        done = torch.maximum(data.terminated, data.truncated)
        history = history_features(data.rewards, done, *self.past)[:used]
        self.past = [data.rewards[-HISTORY:].clone(), done[-HISTORY:].clone()]
        trunk = inputs[-1].view(args.num_steps, args.num_envs, -1)[:used]
        fits = {"history": crossfit(history, returns, valid, args.folds, 1e-8),
                "ridge": crossfit(trunk, returns, valid, args.folds, 1e-3)}
        fold = torch.arange(args.num_envs, device=x.device) // (args.num_envs // args.folds)
        env = torch.arange(args.num_envs, device=x.device)
        own = {name: fit[fold, :, env].T for name, fit in fits.items()}  # leave own fold out
        total = (valid * (returns - masked_mean(returns, valid)).square()).sum()
        r2 = {name: 1 - (valid * (returns - fit).square()).sum() / total for name, fit in own.items()}
        return dict(weights=weights, x=x, u=data.u, inputs=inputs, z=z, logp=logp, errors=errors, valid=valid,
                    nested=returns - fits[args.baseline], residual=returns - own[args.baseline], fold=fold, r2=r2)

    @torch.no_grad()
    def absorb(self, p):
        """Statistics that only the NEXT rollout may use."""
        n = len(p["z"])
        fresh = [[e.mT @ e / n for e in p["errors"]], [h.mT @ h / n for h in p["inputs"]]]
        var = masked_mean(p["residual"].square(), p["valid"])
        if self.factors is None:
            self.factors, self.credit_var = fresh, var
        else:
            for old, new in zip(self.factors, fresh):
                torch._foreach_lerp_(old, new, 1 - self.args.factor_ema)
            self.credit_var = self.credit_var.lerp(var, 1 - self.args.beta_ema)
        self.metric = make_metric(*self.factors, self.args.damping, self.dtype)

    def judge_credit(self, p, kind):
        """Credit rows [K, t*n] and counts for the K forks' writes."""
        args, k, n = self.args, self.args.folds, self.args.num_envs
        rows = p["nested"] / self.credit_var.sqrt()
        outside = (p["fold"] != torch.arange(k, device=rows.device)[:, None]).to(self.dtype)
        mask = p["valid"] * outside[:, None]
        if kind == "self":
            rows = (p["residual"] / self.credit_var.sqrt()).expand(k, -1, -1)
            mask = p["valid"].expand(k, -1, -1)
        elif kind == "shuffled":
            size, source = n // k, np.tile(np.arange(n), (k, 1))
            for j in range(k):
                others = np.delete(np.arange(n), slice(j * size, (j + 1) * size))
                source[j, others] = np.roll(others, self.shifts.integers(1, len(others)))
            index = torch.as_tensor(source, device=rows.device)[:, None].expand_as(rows)
            rows, mask = rows.gather(2, index), mask * mask.gather(2, index)
        return (rows * mask).flatten(1), mask.sum((1, 2))

    def fork(self, p, kind, gate, log_rate):
        """Held-out log ratio and rho [T, N], the forks' outputs and their writes."""
        used = self.clock.used * self.args.num_envs
        credit, count = self.judge_credit(p, kind)
        t, n = self.args.num_steps, self.args.num_envs
        ratio, rho, z, delta, scale = self.judge(
            p["weights"], [h[:used] for h in p["inputs"]], [e[:used] for e in p["errors"]], self.metric,
            gate, log_rate, credit, count, self.by_fold(p["x"]), self.by_fold(p["u"]),
            self.by_fold(p["z"].view(t, n, -1)), self.by_fold(p["logp"].view(t, n)))
        return self.by_env(ratio), self.by_env(rho), z, delta, scale

    def gain(self, ratio, credit, valid):
        """Held-out surrogate improvement, averaged within then across folds."""
        value = ((ratio[: self.clock.used].exp() - 1) * credit * valid).view(self.clock.used, self.args.folds, -1)
        return (value.sum((0, 2)) / valid.view(self.clock.used, self.args.folds, -1).sum((0, 2))).mean()

    def gradients(self, p, credit, distill, own_beta, g=None):
        """Summed-over-time gradients per env [N, out, in] of the write objective."""
        used, n = self.clock.used, self.args.num_envs
        total = []
        for l in range(3):
            shape = (used, n, -1)
            e = p["errors"][l][: used * n].view(shape) * credit[..., None] + own_beta * distill[l].view(shape)
            e = e * p["valid"][..., None]
            if g is not None:
                e = e * g[..., l, None]
            total.append(torch.einsum("tno,tni->noi", e, p["inputs"][l][: used * n].view(shape)))
        return [x * n / p["valid"].sum() for x in total]

    def update(self, data):
        args, clock, used = self.args, self.clock, self.clock.used
        p = self.prepare(data)
        if self.metric is None:  # the discarded rollout only seeds statistics
            self.absorb(p)
            return {}
        valid = p["valid"]
        c0 = p["residual"] / self.credit_var.sqrt()
        # Lagged regressions; tracked even when a term is switched off.
        fut, own = ((a / b.clamp_min(1e-30)).clamp_min(0) for a, b in (self.fut, self.own))
        use_fut, use_own = fut * args.beta_fut, own * args.beta_own

        # Hindsight: forks trained elsewhere judge each fold.
        with torch.set_grad_enabled(not args.freeze_psi):
            ratio, rho, z_later, delta_j, scale_j = self.fork(p, args.judge, self.gate, self.log_rate)
        with torch.no_grad():
            rho, z_later = rho.detach(), z_later.detach()
            future = clock.sum(clock.future, rho)
            now = rho[:used]
            c = c0 - use_fut * future
            learned = c * now * valid
            learning = clock.sum(clock.learning, learned) * valid
        gain = self.gain(ratio, c, valid)
        if not args.freeze_psi:
            self.optimizer.zero_grad(set_to_none=True)
            (-gain).backward()
        with torch.no_grad():
            metrics = self.diagnose(p, c0, c, rho, future, gain)

            # The real write, with the writer as it was during judging.
            t, n = args.num_steps, args.num_envs
            fold_z = z_later.reshape(args.folds, t, n // args.folds, -1).transpose(0, 1).flatten(1, 2)
            distill = backward(p["weights"], [h[: used * n] for h in p["inputs"]],
                               kl_descent(p["z"][: used * n], fold_z[:used].flatten(0, 1)))
            centered = args.kappa * (learning - self.learning_mean)
            credit = c - use_own * now + centered
            g = gates(p["inputs"], self.gate)[: used * n].view(used, n, 3)
            per_env = self.gradients(p, credit, distill, use_own, g)
            delta, scale = write([x.mean(0) for x in per_env], self.metric, self.log_rate, args.write_kl,
                                 args.precond == "kfac")

            shadow = c0 - fut * future - own * now
            plain, helped = self.gradients(p, c0, distill, 0.0), self.gradients(p, shadow, distill, own)
            for name, m in (("raw", None), ("natural", self.metric)):
                a, b = spread(plain, m), spread(helped, m)
                metrics |= {f"grad_var/{name}_return": a, f"grad_var/{name}_hindsight": b,
                            f"grad_var/{name}_ratio": b / a}
            if not args.freeze_psi:
                self.optimizer.step()
            self.apply(delta)
            metrics |= self.probe(p, c0)
            policy = p["z"][: used * n].view(used, n, -1)
            sigma = moments(policy)[1].exp()
            metrics |= {
                "write/scale": scale, "write/scale_fork": scale_j.mean(),
                "write/kl_over_budget": metrics.pop("write/kl") / args.write_kl,
                "writer/gate_mean": g.mean(), "writer/gate_std": g.std(),
                **{f"writer/log_rate_{i}": x for i, x in enumerate(self.log_rate.detach().clone())},
                "policy/sigma": sigma.mean(), "policy/sigma_min": sigma.min(),
                "policy/abs_mean": moments(policy)[0].abs().mean(),
                "hindsight/beta_fut": fut, "hindsight/beta_own": own,
                "credit/kappa_share": variance(centered, valid) / variance(credit, valid).clamp_min(1e-30),
                "credit/std": self.credit_var.sqrt(), "credit/valid": valid.mean(),
                "credit/r2_history": p["r2"]["history"], "credit/r2_trunk_ridge": p["r2"]["ridge"],
            }

            # Lagged state, used from the next rollout on.
            mix = 1 - args.beta_ema
            pairs = ((self.fut, c0, future), (self.own, c0 - fut * future, now))
            for state, y, x in pairs:
                state[0] = state[0].lerp((y * x * valid).sum(), mix)
                state[1] = state[1].lerp((x.square() * valid).sum(), mix)
            self.learning_mean = self.learning_mean.lerp(masked_mean(learning, valid), mix)
            self.absorb(p)
        return metrics

    def diagnose(self, p, c0, c, rho, future, gain):
        args, valid, used = self.args, p["valid"], self.clock.used
        other, *_ = self.fork(p, "shuffled", self.gate, self.log_rate)
        metrics = {
            "hindsight/corr_credit": correlation(c, rho[:used], valid),
            "hindsight/corr_return": correlation(c0, rho[:used], valid),
            "hindsight/corr_future": correlation(c0, future, valid),
            "hindsight/rho_z": rho.mean() / (rho.std() / rho.numel() ** 0.5).clamp_min(1e-30),
            "hindsight/rho_std": rho.std(), "hindsight/rho_max": rho.abs().max(),
            "gain/held_out": gain.detach(), "gain/shuffled": self.gain(other, c, valid),
        }
        if not args.freeze_psi:
            initial, *_ = self.fork(p, args.judge, *self.initial_writer)
            metrics["gain/learned_minus_initial"] = metrics["gain/held_out"] - self.gain(initial, c, valid)
        return metrics

    def probe(self, p, c0):
        """LOG ONLY. These later selves were shaped by the data they judge.

        ``since`` subtracts the self that existed right after the judged data was
        written in, leaving only what was learned from subsequent rollouts.
        """
        used, n, weights = self.clock.used, self.args.num_envs, self.weights()
        flat = slice(None, used * n)
        item = dict(x=p["x"][:used].flatten(0, 1), u=p["u"][:used].flatten(0, 1).clone(), z=p["z"][flat].clone(),
                    logp=p["logp"][flat].clone(), c0=c0, valid=p["valid"])
        self.memory.append(item)
        metrics = {}
        for lag in PROBE_LAGS:
            if lag > len(self.memory):
                continue
            m = self.memory[-lag]
            rho, distance = self.look_back(weights, m["x"], m["u"], m["z"], m["logp"])
            rho = rho.view(used, n)
            metrics[f"probe/corr_lag{lag}"] = correlation(rho, m["c0"], m["valid"])
            metrics[f"probe/kl_lag{lag}"] = distance
            if lag == 1:
                m["first"] = rho.clone()
                metrics["write/kl"] = distance
            else:
                metrics[f"probe/corr_since_lag{lag}"] = correlation(rho - m["first"], m["c0"], m["valid"])
        return metrics


class Actor:
    """Host rollout policy with a normalizer that is frozen between updates."""

    def __init__(self, learner, obs_norm, seed):
        self.mirror = make_host_mirror(learner.actor, learner.args.num_envs)
        self.norm, self.rng = obs_norm, np.random.default_rng(seed)

    def refresh(self):
        self.mirror.refresh()
        self.mean = self.norm.means.copy()
        self.scale = np.sqrt(self.norm.variances + self.norm.epsilon)

    def normalize(self, raw):
        return np.ascontiguousarray(((raw - self.mean) / self.scale).clip(-self.norm.clip, self.norm.clip),
                                    dtype=np.float32)

    def sample(self, obs):
        mean, raw = np.split(self.mirror(obs), 2, 1)
        sigma = np.exp(LOG_SIGMA_LOW + (LOG_SIGMA_HIGH - LOG_SIGMA_LOW) / (1 + np.exp(-raw)))
        u = mean + sigma * self.rng.standard_normal(mean.shape, dtype=np.float32)
        return u, np.tanh(u)


def train(args, env, writer, resources):
    n, t = args.num_envs, args.num_steps
    obs_dim, act_dim = env.single_observation_space.shape[0], env.single_action_space.shape[0]
    horizon = episode_horizon(args.env_id)
    learner = Learner(args, obs_dim, act_dim)
    norm = PooledObsNorm(n, (obs_dim,))
    actor = Actor(learner, norm, args.seed)
    actor.refresh()
    # Raw observations out, so the first frozen normalizer sees all of warmup.
    warm = run_phase_warmup(env, obs_norm=None, act_fn=lambda raw: actor.sample(norm.normalize(raw))[1],
                            horizon=horizon, phase_offsets=compute_phase_offsets(n, horizon, args.seed),
                            seed=args.seed)
    raw, step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
    env_step = make_rollout_step(env)
    transfer = RolloutTransfer(t, n, (obs_dim,), "cuda", fields={"obs": (obs_dim,), "u": (act_dim,)})
    resources.callback(transfer.close)
    seen = np.empty((t, n, obs_dim))
    timer, start = PhaseTimer(), time.perf_counter()
    for iteration in range((args.total_timesteps - step) // (n * t)):
        actor.refresh()
        for i in range(t):
            with timer.span("rollout", use_cuda=False):
                seen[i] = raw
                obs = actor.normalize(raw)
                u, action = actor.sample(obs)
            with timer.span("env", use_cuda=False):
                raw, reward, terminated, truncated, infos = env_step(action)
            with timer.span("rollout", use_cuda=False):
                transfer.push(i, reward, terminated, truncated, obs=obs, u=u)
            step += n
            for lane, info in enumerate(infos.get("final_info", ())):
                if info and "episode" in info:
                    if suppress[lane]:
                        suppress[lane] = False
                        continue
                    writer.add_scalar("charts/episodic_return", float(info["episode"]["r"]), step)
                    writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), step)
        with timer.span("update"):
            batch = transfer.upload()
            metrics = learner.update(Rollout(batch.fields["obs"], batch.fields["u"], batch.rewards,
                                             batch.terminations, batch.truncations))
            norm.normalize(seen.reshape(-1, obs_dim), rows=slice(None))
        if not metrics:
            continue
        logged = gather_metrics(metrics)
        if not np.isfinite(list(logged.values())).all():
            raise FloatingPointError(logged)
        for name, value in logged.items():
            writer.add_scalar(name, value, step)
        for name, spent in timer.summary().items():
            writer.add_scalar(f"timing/{name}_s", spent["total_s"], step)
        timer.reset()
        sps = int(step / (time.perf_counter() - start))
        writer.add_scalar("charts/SPS", sps, step)
        if iteration % 40 == 1:
            print(f"step={step} sps={sps} reward={batch.rewards.mean().item():.3f} "
                  + " ".join(f"{k.split('/')[1]}={logged[k]:.4g}" for k in (
                      "hindsight/corr_credit", "grad_var/natural_ratio", "gain/held_out", "gain/shuffled",
                      "write/kl_over_budget", "policy/sigma")), flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"done step={step} seconds={time.perf_counter() - start:.0f} peak_tensor_mib={peak:.0f}")


def main():
    args = tyro.cli(Args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    # Factor solves and small log ratios want full FP32 products.
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(args.seed)
    name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    with ExitStack() as resources:
        writer = resources.enter_context(SummaryWriter(str(Path("runs") / name)))
        writer.add_text("hyperparameters", str(vars(args)))
        env = make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=args.env_threads, run_name=name)
        resources.callback(env.close)
        train(args, env, writer, resources)


if __name__ == "__main__":
    main()
