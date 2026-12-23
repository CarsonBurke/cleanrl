# QSD Per-Perceptron Activation-Predictive Critic v2: pure weight-sampled exploration
# (Case 2 OU walk, zero action noise) paired with QSD's K-head ensemble critic, SALE +
# 134-dim next-activation prediction, Peng's Q(lambda) traces, Activation-Space K-FAC
# natural-gradient optimizer, and HindsightTrust radius + pessimism calibration.
#
# Key ideas & novelty:
# 1. Exploration comes ONLY from per-step OU weight sampling on a deterministic 64x64 Tanh
#    MLP actor (P=5,702 on HC; zero Beta/Gaussian action noise). GPU CUDA-graphed rollout
#    executes OU stepping, actor forward, and records executed pre-activations u_exec (134d).
# 2. Lossless invariant replay (K=4 recent rollouts, ~46 MB VRAM): stores (raw_obs, raw_next,
#    u_exec, a_exec, raw_reward, term, trunc) and reconstructs exact current-frame x, u_bar,
#    and exogenous node perturbations xi_eff under live PooledObsNorm & (mu, sigma) each refresh.
# 3. QSD critic foundation:
#    - ActivationSALE encoder: zs(x) + zsa(zs, c_in) predicting both latent next_zs AND all 134
#      next-step perceptron pre-activations (residual u_bar + head_du -> u_bar_next).
#    - Batched K=8 ensemble heads (torch.bmm) with zero-sum frozen randomized priors scaled by
#      0.1 * sqrt(td_ms), FP32 Q readout, RecencyLAPBuffer (decay=0.50, overwrite amax).
#    - True off-policy Peng Q(lambda=0.90) targets via parallel doubling (solve_backward),
#      anchored to current (mu, sigma) via exact Local Reparameterization antithetic draws.
# 4. Rethought optimizer — Per-Perceptron Activation-Space K-FAC + HindsightTrust:
#    - Computes per-perceptron advantages delta_l (l=1,2,3) in --credit-mode backprop (exact
#      rank-D_a backprop from Q(x, a) with zero 116-dim nullspace noise) or local (direct
#      dQ(x, e_node)/d xi_l with zero actor backprop, logging local-vs-backprop cosine).
#    - Preconditions each layer with exact hybrid activation+weight Fisher A_l + c_w * diag(1/s^2)
#      via 3 closed-form Cholesky solves (18x18, 65x65, 65x65 — <50 us, replacing 120-iter CG).
#    - HindsightTrust re-scores (mu_old, mu_half, mu_new) on the refit critic next rollout to
#      auto-calibrate delta_kl_mu and ensemble pessimism beta (Q_bar - beta * sigma_ens).
#    - Exploration std sigma updates via pure Q_bar curvature (never contaminated by -beta*sigma_ens).
#
# Hypothesis: replacing 5,702D weight-only regression with per-perceptron activation/action
# advantages + QSD Peng Q(lambda) + K-head HindsightTrust + activation K-FAC boosts SNR by
# >10x and climbs HalfCheetah-v4 competitively with QSD using purely weight-sampled exploration.
import copy
import hashlib
import math
import os
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = True
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99

    # Pure weight-space OU exploration (Case 2, zero action noise)
    rho: float = 0.90
    """OU step-to-step weight correlation in [0, 1); 0.0 is i.i.d. per-step weight sampling"""
    actor_hidden_dim: int = 64
    init_w3_gain: float = 0.45
    init_sigma_hidden_scale: float = 0.6
    init_sigma_out_scale: float = 0.35
    sigma_mode: Literal["per_layer", "fixed"] = "per_layer"
    sigma_min_ratio: float = 0.05
    sigma_max_ratio: float = 2.0

    # Credit mode & Activation-Predictive QSD Critic
    credit_mode: Literal["backprop", "local"] = "backprop"
    """backprop: Q(x, a_exec) -> exact backprop per-perceptron delta_l; local: Q(x, e_node) -> zero actor backprop"""
    ensemble_heads: int = 8
    prior_coef: float = 0.1
    hidden_dim: int = 256
    zs_dim: int = 256
    act_pred_coef: float = 0.25
    """weight on auxiliary 134-dim next-activation prediction loss in ActivationSALE encoder"""
    encoder_lr: float = 3e-4
    critic_lr: float = 3e-4
    critic_batch_size: int = 256
    critic_updates_per_rollout: int = 1024
    critic_graph_block_size: int = 16
    target_update_samples: int = 65536
    """256 updates per target segment -> 4 start-of-segment refreshes per rollout"""
    trace_lambda: float = 0.90
    """Peng Q(lambda) trace parameter; 0.0 reduces to 1-step TD(0)"""
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    history_span: int = 4
    history_decay: float = 0.50
    next_policy_samples: int = 2
    """antithetic local-reparameterization draws for V_target(x_next)"""

    # Per-Perceptron Activation-Space K-FAC Optimizer & HindsightTrust
    actor_warmup_rollouts: int = 1
    actor_grad_states: int = 4096
    actor_grad_pairs: int = 2
    """antithetic noise pairs per state for pathwise delta_l and log_sigma curvature"""
    actor_val_states: int = 4096
    actor_val_pairs: int = 2
    kfac_weight_damp: float = 0.1
    """scale-invariant weight-Fisher damping c_w: A_reg = A_act + c_w * diag(1 / sigma^2)"""
    local_layer_balance: bool = True
    """in local mode, cap hidden layers' KL norm share so L1 noise cannot starve L3"""
    delta_kl_mu: float = 0.03
    trust_adapt: bool = True
    trust_min_kl: float = 0.005
    trust_max_kl: float = 0.15
    trust_growth: float = 1.25
    trust_shrink: float = 0.70
    trust_ema: float = 0.75
    pess_beta_max: float = 3.0
    delta_kl_sigma: float = 0.02
    max_dls_step: float = 0.01
    ent_coef: float = 0.0
    actor_gain_se_mu: float = 1.0
    actor_gain_se_sigma: float = 1.5

    # Environment & runtime
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "default"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    checkpoint_interval: int = 2000000
    save_model: bool = True
    batch_size: int = 0
    num_iterations: int = 0


def avg_l1_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


def lap_huber_per_sample(td_loss: torch.Tensor, min_priority: float = 1.0) -> torch.Tensor:
    """td_loss: (K, B) -> scalar mean over B, sum over K (scaled by 2/K to match twin LR)."""
    h = torch.where(td_loss < min_priority, 0.5 * td_loss.square(), min_priority * td_loss)
    return h.mean(dim=-1).sum() * (2.0 / float(td_loss.shape[0]))


def solve_backward(delta: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """qsd_peng_v9 exact parallel doubling: x_t = delta_t + weight_t * x_{t+1} along dim 0."""
    x, w, shift = delta, weight, 1
    while shift < delta.shape[0]:
        x = x + w * F.pad(x[shift:], (0, 0, 0, shift))
        w = w * F.pad(w[shift:], (0, 0, 0, shift))
        shift *= 2
    return x


def raw_transition_observations(raw_next: np.ndarray, terminations: np.ndarray, truncations: np.ndarray, infos: dict) -> np.ndarray:
    if not (np.count_nonzero(terminations) or np.count_nonzero(truncations)):
        return raw_next
    transition = np.array(raw_next, copy=True)
    finals, masks = infos.get("final_observation"), infos.get("_final_observation")
    if finals is None:
        raise RuntimeError("completed transition missing final_observation")
    for idx in np.flatnonzero(np.logical_or(terminations, truncations)):
        if (masks is not None and not masks[idx]) or finals[idx] is None:
            raise RuntimeError(f"completed environment {idx} missing final observation")
        transition[idx] = finals[idx]
    return transition


class TrackingPooledObsNorm(PooledObsNorm):
    """PooledObsNorm that tracks latest raw observations across scheduled warmup resets."""

    def __init__(self, num_envs: int, obs_shape: tuple[int, ...]):
        super().__init__(num_envs, obs_shape)
        self.raw = np.empty((num_envs,) + tuple(obs_shape), dtype=np.float32)

    def normalize(self, obs, rows=None, out_dtype=np.float32):
        self.raw[slice(None) if rows is None else rows] = obs
        return super().normalize(obs, rows=rows, out_dtype=out_dtype)


class ActorLayoutV2:
    """Flat parameter & activation layout for deterministic 2-hidden-layer Tanh MLP."""

    def __init__(self, state_dim: int, hidden_dim: int, action_dim: int, device: torch.device):
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)
        self.act_total_dim = hidden_dim + hidden_dim + action_dim
        self.u1_sl = slice(0, hidden_dim)
        self.u2_sl = slice(hidden_dim, 2 * hidden_dim)
        self.u3_sl = slice(2 * hidden_dim, self.act_total_dim)
        self.u_slices = (self.u1_sl, self.u2_sl, self.u3_sl)

        specs = (
            ("w1", (hidden_dim, state_dim), state_dim, "hidden"),
            ("b1", (hidden_dim,), state_dim, "hidden"),
            ("w2", (hidden_dim, hidden_dim), hidden_dim, "hidden"),
            ("b2", (hidden_dim,), hidden_dim, "hidden"),
            ("w3", (action_dim, hidden_dim), hidden_dim, "out"),
            ("b3", (action_dim,), hidden_dim, "out"),
        )
        self.names = tuple(s[0] for s in specs)
        self.shapes = tuple(s[1] for s in specs)
        self.fan_ins = tuple(s[2] for s in specs)
        self.groups = tuple(s[3] for s in specs)
        slices, sizes, layer_idx = [], [], []
        offset = 0
        for idx, (_, shape, _, _) in enumerate(specs):
            sz = int(math.prod(shape))
            slices.append(slice(offset, offset + sz))
            sizes.append(sz)
            layer_idx.extend([idx] * sz)
            offset += sz
        self.slices = tuple(slices)
        self.sizes = tuple(sizes)
        self.param_dim = offset
        self.w1_sl, self.b1_sl, self.w2_sl, self.b2_sl, self.w3_sl, self.b3_sl = self.slices
        self.layer_index = torch.tensor(layer_idx, dtype=torch.long, device=device)
        self.layer_sizes_f = torch.tensor(self.sizes, dtype=torch.float32, device=device)

    def init_mu_and_sigma(self, args: Args, device: torch.device):
        parts_mu, sigma_layer = [], []
        for name, shape, fan_in, group in zip(self.names, self.shapes, self.fan_ins, self.groups):
            t = torch.zeros(shape, dtype=torch.float32, device=device)
            if name in ("w1", "w2"):
                nn.init.orthogonal_(t, gain=math.sqrt(2.0))
            elif name == "w3":
                nn.init.orthogonal_(t, gain=args.init_w3_gain)
            parts_mu.append(t.reshape(-1))
            scale = args.init_sigma_hidden_scale if group == "hidden" else args.init_sigma_out_scale
            sigma_layer.append(scale / math.sqrt(float(fan_in) + 1.0))
        return torch.cat(parts_mu, dim=0), torch.tensor(sigma_layer, dtype=torch.float32, device=device)

    def split_mu(self, mu: torch.Tensor):
        w1 = mu[self.w1_sl].view(self.hidden_dim, self.state_dim)
        b1 = mu[self.b1_sl]
        w2 = mu[self.w2_sl].view(self.hidden_dim, self.hidden_dim)
        b2 = mu[self.b2_sl]
        w3 = mu[self.w3_sl].view(self.action_dim, self.hidden_dim)
        b3 = mu[self.b3_sl]
        return w1, b1, w2, b2, w3, b3

    def forward_mean_preacts(self, x: torch.Tensor, mu: torch.Tensor):
        """Clean deterministic forward pass u_bar = (u1, u2, u3) for batch x (B, D_s)."""
        w1, b1, w2, b2, w3, b3 = self.split_mu(mu)
        u1 = F.linear(x, w1, b1)
        h1 = torch.tanh(u1)
        u2 = F.linear(h1, w2, b2)
        h2 = torch.tanh(u2)
        u3 = F.linear(h2, w3, b3)
        return torch.cat((u1, u2, u3), dim=-1), h1, h2, torch.tanh(u3)

    def forward_batched_weights(
        self,
        obs: torch.Tensor,
        theta: torch.Tensor,
        action_mid: torch.Tensor,
        action_half: torch.Tensor,
    ):
        """Evaluate B distinct actors theta (B, P) on obs (B, D_s) -> (a_env, a_unit, u_exec)."""
        bsz = obs.shape[0]
        hdim = self.hidden_dim
        w1 = theta[:, self.w1_sl].view(bsz, hdim, self.state_dim)
        b1 = theta[:, self.b1_sl]
        w2 = theta[:, self.w2_sl].view(bsz, hdim, hdim)
        b2 = theta[:, self.b2_sl]
        w3 = theta[:, self.w3_sl].view(bsz, self.action_dim, hdim)
        b3 = theta[:, self.b3_sl]
        u1 = torch.bmm(w1, obs.unsqueeze(-1)).squeeze(-1) + b1
        h1 = torch.tanh(u1)
        u2 = torch.bmm(w2, h1.unsqueeze(-1)).squeeze(-1) + b2
        h2 = torch.tanh(u2)
        u3 = torch.bmm(w3, h2.unsqueeze(-1)).squeeze(-1) + b3
        a_unit = torch.tanh(u3)
        return action_mid + action_half * a_unit, a_unit, torch.cat((u1, u2, u3), dim=-1)

    def reconstruct_e_node(
        self,
        x: torch.Tensor,
        u_exec: torch.Tensor,
        mu: torch.Tensor,
        sigma_layer: torch.Tensor,
    ) -> torch.Tensor:
        """Exact lossless reconstruction of standardized exogenous node perturbations e_node (B, 134)."""
        w1, b1, w2, b2, w3, b3 = self.split_mu(mu)
        sw1, sb1, sw2, sb2, sw3, sb3 = sigma_layer.unbind(0)
        u1_e, u2_e, u3_e = u_exec[:, self.u1_sl], u_exec[:, self.u2_sl], u_exec[:, self.u3_sl]
        h1_e = torch.tanh(u1_e)
        h2_e = torch.tanh(u2_e)

        xi1 = u1_e - F.linear(x, w1, b1)
        xi2 = u2_e - F.linear(h1_e, w2, b2)
        xi3 = u3_e - F.linear(h2_e, w3, b3)

        s1 = (sw1.square() * x.square().sum(-1, keepdim=True) + sb1.square()).clamp_min(1e-12).sqrt()
        s2 = (sw2.square() * h1_e.square().sum(-1, keepdim=True) + sb2.square()).clamp_min(1e-12).sqrt()
        s3 = (sw3.square() * h2_e.square().sum(-1, keepdim=True) + sb3.square()).clamp_min(1e-12).sqrt()
        return torch.cat((xi1 / s1, xi2 / s2, xi3 / s3), dim=-1).clamp(-10.0, 10.0)

    def forward_local_reparam(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma_layer: torch.Tensor,
        eps_cat: torch.Tensor,
    ):
        """Exact Local Reparameterization forward pass matching theta ~ N(mu, diag(sigma^2)).

        Returns (a_unit, (u1, u2, u3), (h0, h1, h2), (s1, s2, s3)).
        """
        w1, b1, w2, b2, w3, b3 = self.split_mu(mu)
        sw1, sb1, sw2, sb2, sw3, sb3 = sigma_layer.unbind(0)
        e1, e2, e3 = eps_cat[:, self.u1_sl], eps_cat[:, self.u2_sl], eps_cat[:, self.u3_sl]

        s1 = (sw1.square() * x.square().sum(-1, keepdim=True) + sb1.square()).clamp_min(1e-12).sqrt()
        u1 = F.linear(x, w1, b1) + s1 * e1
        h1 = torch.tanh(u1)

        s2 = (sw2.square() * h1.square().sum(-1, keepdim=True) + sb2.square()).clamp_min(1e-12).sqrt()
        u2 = F.linear(h1, w2, b2) + s2 * e2
        h2 = torch.tanh(u2)

        s3 = (sw3.square() * h2.square().sum(-1, keepdim=True) + sb3.square()).clamp_min(1e-12).sqrt()
        u3 = F.linear(h2, w3, b3) + s3 * e3
        a_unit = torch.tanh(u3)
        return a_unit, (u1, u2, u3), (x, h1, h2), (s1, s2, s3)


class ActivationSALEEncoder(nn.Module):
    """TD7 SALE encoder augmented with explicit 134-dim next-activation residual prediction."""

    def __init__(self, state_dim: int, ctrl_dim: int, act_total_dim: int, zs_dim: int = 256, hdim: int = 256):
        super().__init__()
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)

        self.zsa1 = nn.Linear(zs_dim + ctrl_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

        # Auxiliary per-perceptron next-activation residual predictor (134 targets/step)
        self.pred_du = nn.Linear(zs_dim, act_total_dim)

    def zs(self, x: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.zs1(x))
        z = F.elu(self.zs2(z))
        return avg_l1_norm(self.zs3(z))

    def zsa(self, zs: torch.Tensor, ctrl: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.zsa1(torch.cat((zs, ctrl), dim=-1)))
        z = F.elu(self.zsa2(z))
        return self.zsa3(z)


class PackedEnsemblePrior(nn.Module):
    """Frozen zero-sum K-head randomized prior MLP (qsd_fast_ens style) for genuine epistemic spread."""

    def __init__(self, heads: int, state_dim: int, ctrl_dim: int, pdim: int = 64):
        super().__init__()
        self.heads = int(heads)
        in_dim = state_dim + ctrl_dim
        w1 = torch.empty(heads, in_dim, pdim)
        b1 = torch.empty(heads, 1, pdim)
        w2 = torch.empty(heads, pdim, 1)
        for k in range(heads):
            nn.init.orthogonal_(w1[k], gain=math.sqrt(2.0))
            nn.init.uniform_(b1[k], -0.5, 0.5)
            nn.init.orthogonal_(w2[k], gain=1.0)
        self.register_buffer("w1", w1)
        self.register_buffer("b1", b1)
        self.register_buffer("w2", w2)

    def forward(self, x: torch.Tensor, ctrl: torch.Tensor) -> torch.Tensor:
        """Returns (K, B) zero-sum across heads so prior cancels exactly in Q_bar."""
        xc = torch.cat((x, ctrl), dim=-1).unsqueeze(0).expand(self.heads, -1, -1)
        h = torch.tanh(torch.bmm(xc, self.w1) + self.b1)
        p = torch.bmm(h, self.w2).squeeze(-1)  # (K, B)
        return p - p.mean(dim=0, keepdim=True)


class PackedEnsembleCritic(nn.Module):
    """Batched K-head TD7 critic (torch.bmm across K heads) with FP32 Q readout + randomized priors."""

    def __init__(self, heads: int, state_dim: int, ctrl_dim: int, zs_dim: int = 256, hdim: int = 256, prior_coef: float = 0.1):
        super().__init__()
        self.heads = int(heads)
        self.prior_coef = float(prior_coef)
        in0 = state_dim + ctrl_dim
        in1 = 2 * zs_dim + hdim

        self.q0_w = nn.Parameter(torch.empty(heads, in0, hdim))
        self.q0_b = nn.Parameter(torch.empty(heads, 1, hdim))
        self.q1_w = nn.Parameter(torch.empty(heads, in1, hdim))
        self.q1_b = nn.Parameter(torch.empty(heads, 1, hdim))
        self.q2_w = nn.Parameter(torch.empty(heads, hdim, hdim))
        self.q2_b = nn.Parameter(torch.empty(heads, 1, hdim))
        self.q3_w = nn.Parameter(torch.empty(heads, hdim, 1))
        self.q3_b = nn.Parameter(torch.empty(heads, 1, 1))
        self._init_weights()

        self.prior = PackedEnsemblePrior(heads, state_dim, ctrl_dim)
        self.register_buffer("td_ms", torch.ones((), dtype=torch.float32))

    def _init_weights(self):
        for w, b in (
            (self.q0_w, self.q0_b),
            (self.q1_w, self.q1_b),
            (self.q2_w, self.q2_b),
            (self.q3_w, self.q3_b),
        ):
            fan_in = w.shape[1]
            bound = 1.0 / math.sqrt(float(fan_in))
            with torch.no_grad():
                w.uniform_(-bound, bound)
                b.uniform_(-bound, bound)

    def prior_scale(self) -> torch.Tensor:
        return self.prior_coef * self.td_ms.clamp_min(1e-6).sqrt()

    def forward(
        self,
        x: torch.Tensor,
        ctrl: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        *,
        prior_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns (K, B) float32 Q values (with randomized prior added)."""
        xc = torch.cat((x, ctrl), dim=-1).unsqueeze(0).expand(self.heads, -1, -1)
        emb = torch.cat((zsa, zs), dim=-1).unsqueeze(0).expand(self.heads, -1, -1)
        h0 = avg_l1_norm(torch.bmm(xc, self.q0_w) + self.q0_b)
        h1 = F.elu(torch.bmm(torch.cat((h0, emb), dim=-1), self.q1_w) + self.q1_b)
        h2 = F.elu(torch.bmm(h1, self.q2_w) + self.q2_b)
        q = (torch.bmm(h2, self.q3_w) + self.q3_b).squeeze(-1)  # (K, B)
        if self.prior_coef > 0.0:
            p = self.prior(x, ctrl) if prior_override is None else prior_override
            q = q + self.prior_scale() * p
        return q


class PerceptronAgentV2(nn.Module):
    """Holds weight-sampled actor (mu, sigma_layer) + ActivationSALE encoder + K-head ensemble critic."""

    def __init__(self, envs, args: Args, device: torch.device):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("PerceptronAgentV2 requires a Box action space")
        low = np.asarray(space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(space.high, dtype=np.float32).reshape(-1)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("action bounds must be finite and strictly ordered")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.state_dim = int(np.prod(envs.single_observation_space.shape))
        self.layout = ActorLayoutV2(self.state_dim, args.actor_hidden_dim, self.action_dim, device)
        self.ctrl_dim = self.action_dim if args.credit_mode == "backprop" else self.layout.act_total_dim

        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_mid", 0.5 * (self.action_low + self.action_high))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))

        mu_init, sigma_layer_init = self.layout.init_mu_and_sigma(args, device)
        self.register_buffer("mu", mu_init)
        self.register_buffer("log_sigma_layer", sigma_layer_init.log())
        self.register_buffer("log_sigma_min", (sigma_layer_init * args.sigma_min_ratio).log())
        self.register_buffer("log_sigma_max", (sigma_layer_init * args.sigma_max_ratio).log())
        self.register_buffer("sigma_layer", sigma_layer_init.clone())
        self.register_buffer("sigma_full", sigma_layer_init[self.layout.layer_index].clone())

        self.encoder = ActivationSALEEncoder(
            self.state_dim, self.ctrl_dim, self.layout.act_total_dim, args.zs_dim, args.hidden_dim
        ).to(device)
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)

        self.critic = PackedEnsembleCritic(
            args.ensemble_heads, self.state_dim, self.ctrl_dim, args.zs_dim, args.hidden_dim, args.prior_coef
        ).to(device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)

    @torch.no_grad()
    def sync_sigma(self):
        self.sigma_layer.copy_(self.log_sigma_layer.exp())
        self.sigma_full.copy_(self.sigma_layer[self.layout.layer_index])

    def q_values(self, x: torch.Tensor, ctrl: torch.Tensor, *, target: bool = False) -> torch.Tensor:
        enc = self.fixed_encoder_target if target else self.fixed_encoder
        crit = self.critic_target if target else self.critic
        zs = enc.zs(x)
        zsa = enc.zsa(zs, ctrl)
        return crit(x, ctrl, zsa, zs)


class GPURolloutEngineV2:
    """Pure-GPU CUDA-graphed OU weight stepper recording (u_exec, a_unit) with zero 374 MB PCIe traffic."""

    def __init__(self, agent: PerceptronAgentV2, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.num_envs = args.num_envs
        self.num_steps = args.num_steps
        self.param_dim = agent.layout.param_dim
        self.rho = float(args.rho)
        self.innov_scale = math.sqrt(max(0.0, 1.0 - self.rho * self.rho))

        self.z_env = torch.randn(self.num_envs, self.param_dim, dtype=torch.float32, device=device)
        self.rollout_u_exec = torch.empty(
            self.num_steps, self.num_envs, agent.layout.act_total_dim, dtype=torch.float32, device=device
        )
        self.rollout_a_unit = torch.empty(
            self.num_steps, self.num_envs, agent.action_dim, dtype=torch.float32, device=device
        )
        self.obs_mean = torch.zeros(agent.state_dim, dtype=torch.float32, device=device)
        self.obs_std = torch.ones(agent.state_dim, dtype=torch.float32, device=device)

        self.step_raw_obs = torch.zeros(self.num_envs, agent.state_dim, dtype=torch.float32, device=device)
        self.step_term = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=device)
        self.step_action = torch.zeros(self.num_envs, agent.action_dim, dtype=torch.float32, device=device)
        self.step_idx = torch.zeros(1, dtype=torch.long, device=device)

        self._obs_host = torch.empty(self.num_envs, agent.state_dim, dtype=torch.float32, pin_memory=True)
        self._term_host = torch.empty(self.num_envs, 1, dtype=torch.float32, pin_memory=True)
        self._action_host = torch.empty(self.num_envs, agent.action_dim, dtype=torch.float32, pin_memory=True)
        self._obs_np = self._obs_host.numpy()
        self._term_np = self._term_host.numpy()
        self._action_np = self._action_host.numpy()
        self._done_event = torch.cuda.Event()
        self._step_graph = None

    @torch.no_grad()
    def set_obs_frame(self, mean: np.ndarray, std: np.ndarray):
        self.obs_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.device))
        self.obs_std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def _record_step_body(self):
        self.step_raw_obs.copy_(self._obs_host, non_blocking=True)
        self.step_term.copy_(self._term_host, non_blocking=True)
        eps = torch.randn_like(self.z_env)
        z_ou = self.rho * self.z_env + self.innov_scale * eps
        self.z_env.copy_(torch.where(self.step_term > 0.5, eps, z_ou))
        theta = self.agent.mu.unsqueeze(0) + self.agent.sigma_full.unsqueeze(0) * self.z_env
        norm_obs = ((self.step_raw_obs - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)
        a_env, a_unit, u_exec = self.agent.layout.forward_batched_weights(
            norm_obs, theta, self.agent.action_mid, self.agent.action_half
        )
        self.rollout_u_exec.index_copy_(0, self.step_idx, u_exec.unsqueeze(0))
        self.rollout_a_unit.index_copy_(0, self.step_idx, a_unit.unsqueeze(0))
        self.step_action.copy_(a_env)
        self._action_host.copy_(self.step_action, non_blocking=True)
        self.step_idx.add_(1).remainder_(self.num_steps)

    @torch.no_grad()
    def _capture_step_graph(self):
        z_snap = self.z_env.clone()
        rng = torch.cuda.get_rng_state(self.device)
        caller = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.step_idx.zero_()
                    self._record_step_body()
                self.z_env.copy_(z_snap)
                self.step_idx.zero_()
            stream.synchronize()
            torch.cuda.set_rng_state(rng, self.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._record_step_body()
            self._step_graph = graph
        finally:
            stream.synchronize()
            caller.wait_stream(stream)

    @torch.no_grad()
    def begin_rollout(self):
        self.step_idx.zero_()
        if self._step_graph is None:
            self._capture_step_graph()

    @torch.no_grad()
    def step_act(self, raw_obs_np: np.ndarray, prev_term_np: np.ndarray) -> np.ndarray:
        self._obs_np[...] = raw_obs_np
        self._term_np[:, 0] = prev_term_np
        self._step_graph.replay()
        self._done_event.record()
        self._done_event.synchronize()
        if not np.isfinite(self._action_np).all():
            raise FloatingPointError("weight-sampled actor produced nonfinite actions")
        return self._action_np.reshape((self.num_envs,) + self.agent.action_shape).copy()

    @torch.no_grad()
    def act_warmup(self, norm_obs_np: np.ndarray) -> np.ndarray:
        eps = torch.randn_like(self.z_env)
        self.z_env.mul_(self.rho).add_(eps, alpha=self.innov_scale)
        theta = self.agent.mu.unsqueeze(0) + self.agent.sigma_full.unsqueeze(0) * self.z_env
        obs_t = torch.as_tensor(norm_obs_np, dtype=torch.float32, device=self.device)
        a_env, _, _ = self.agent.layout.forward_batched_weights(
            obs_t, theta, self.agent.action_mid, self.agent.action_half
        )
        out = a_env.cpu().numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError("warmup actor produced nonfinite actions")
        return out.reshape((self.num_envs,) + self.agent.action_shape)


class InvariantRecencyLAPBuffer:
    """Compact GPU ring buffer storing invariant raw transitions + u_exec with QSD recency-weighted LAP."""

    def __init__(
        self,
        history_span: int,
        num_steps: int,
        num_envs: int,
        history_decay: float,
        state_dim: int,
        act_total_dim: int,
        action_dim: int,
        device: torch.device,
    ):
        self.history_span = int(history_span)
        self.num_steps = int(num_steps)
        self.num_envs = int(num_envs)
        self.batch_size = self.num_steps * self.num_envs
        self.history_decay = float(history_decay)
        self.capacity = self.history_span * self.batch_size
        self.device = device

        self.raw_obs = torch.zeros(self.capacity, state_dim, dtype=torch.float32, device=device)
        self.raw_next = torch.zeros(self.capacity, state_dim, dtype=torch.float32, device=device)
        self.u_exec = torch.zeros(self.capacity, act_total_dim, dtype=torch.float32, device=device)
        self.a_unit = torch.zeros(self.capacity, action_dim, dtype=torch.float32, device=device)
        self.raw_rew = torch.zeros(self.capacity, 1, dtype=torch.float32, device=device)
        self.term = torch.zeros(self.capacity, 1, dtype=torch.float32, device=device)
        self.trunc = torch.zeros(self.capacity, 1, dtype=torch.float32, device=device)

        self.raw_priority = torch.zeros(self.capacity, dtype=torch.float32, device=device)
        self.recency_weight = torch.zeros(self.capacity, dtype=torch.float32, device=device)
        self.eff_priority = torch.zeros(self.capacity, dtype=torch.float32, device=device)
        self.last = torch.zeros((), dtype=torch.long, device=device)

        self.slot_ptr = 0
        self.valid_slots = 0
        self.size = 0
        self.newest_slot = 0

    @torch.no_grad()
    def add_rollout(
        self,
        raw_obs: torch.Tensor,
        raw_next: torch.Tensor,
        u_exec: torch.Tensor,
        a_unit: torch.Tensor,
        raw_rew: torch.Tensor,
        term: torch.Tensor,
        trunc: torch.Tensor,
    ):
        slot = self.slot_ptr
        s0 = slot * self.batch_size
        s1 = s0 + self.batch_size
        self.raw_obs[s0:s1].copy_(raw_obs.reshape(self.batch_size, -1))
        self.raw_next[s0:s1].copy_(raw_next.reshape(self.batch_size, -1))
        self.u_exec[s0:s1].copy_(u_exec.reshape(self.batch_size, -1))
        self.a_unit[s0:s1].copy_(a_unit.reshape(self.batch_size, -1))
        self.raw_rew[s0:s1].copy_(raw_rew.reshape(self.batch_size, 1))
        self.term[s0:s1].copy_(term.reshape(self.batch_size, 1))
        self.trunc[s0:s1].copy_(trunc.reshape(self.batch_size, 1))

        # Decay prior slots' recency weight, initialize new slot with max priority of existing active rows
        if self.size > 0:
            init_p = self.raw_priority[: self.size].max().clamp_min(1.0)
            self.recency_weight[: self.size].mul_(self.history_decay)
        else:
            init_p = torch.ones((), dtype=torch.float32, device=self.device)
        self.raw_priority[s0:s1].fill_(init_p)
        self.recency_weight[s0:s1].fill_(1.0)

        self.newest_slot = slot
        self.slot_ptr = (self.slot_ptr + 1) % self.history_span
        self.valid_slots = min(self.valid_slots + 1, self.history_span)
        self.size = self.valid_slots * self.batch_size
        self.eff_priority[: self.size].copy_(self.raw_priority[: self.size] * self.recency_weight[: self.size])
        if self.size < self.capacity:
            self.eff_priority[self.size :].zero_()
        self.last.fill_(self.size - 1)

    def sample(self, count: int) -> torch.Tensor:
        cumulative = self.eff_priority.cumsum(0)
        total = cumulative.gather(0, self.last.unsqueeze(0)).squeeze(0).clamp_min(1e-12)
        indices = torch.searchsorted(cumulative, torch.rand(count, device=self.device) * total, right=True)
        return torch.minimum(indices, self.last)

    def update_priorities(self, indices: torch.Tensor, raw_priorities: torch.Tensor):
        # QSD v6 parity fix: overwrite sampled rows with intra-batch amax, then apply recency_weight
        self.raw_priority.scatter_reduce_(0, indices, raw_priorities, reduce="amax", include_self=False)
        eff = self.raw_priority.index_select(0, indices) * self.recency_weight.index_select(0, indices)
        self.eff_priority.index_copy_(0, indices, eff)


class HindsightTrustV2:
    """QSD-style hindsight probe: re-scores previous (mu_old, mu_half, mu_new) on refit critic.

    Calibrates both delta_kl_mu (trust radius) and ensemble pessimism beta (Q_bar - beta * sigma_ens).
    """

    def __init__(self, args: Args):
        self.args = args
        self.delta_kl = float(args.delta_kl_mu)
        self.pending = None
        self.a_ema = 1.0
        self.ratio_ema = 0.0
        self.weight_sum = 0.0
        self.updates = 0
        self.last_a = 1.0
        self.last_g_real = 0.0
        self.last_g_hat = 0.0

    def pessimism(self) -> tuple[float, float]:
        if self.updates < 2 or self.ratio_ema <= 1e-8 or self.weight_sum <= 0.0:
            return 0.0, 0.0
        ratio = self.ratio_ema / self.weight_sum
        a_est = self.a_ema / self.weight_sum
        beta = max(0.0, 1.0 - a_est) / max(ratio, 1e-6)
        return min(beta, self.args.pess_beta_max), 1.0

    def record(
        self,
        raw_obs: torch.Tensor,
        mu_old: torch.Tensor,
        mu_half: torch.Tensor,
        mu_new: torch.Tensor,
        sigma_layer: torch.Tensor,
        g_hat: float,
        eps_probe: torch.Tensor,
    ):
        if not (math.isfinite(g_hat) and g_hat > 1e-6):
            return
        self.pending = (
            raw_obs.detach().clone(),
            mu_old.detach().clone(),
            mu_half.detach().clone(),
            mu_new.detach().clone(),
            sigma_layer.detach().clone(),
            float(g_hat),
            eps_probe.detach().clone(),
        )

    @torch.no_grad()
    def update(self, eval_heads_fn, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        if self.pending is None:
            return
        raw_obs, mu_old, mu_half, mu_new, sigma_layer, g_hat, eps_probe = self.pending
        self.pending = None
        x = ((raw_obs - obs_mean) / obs_std).clamp(-10.0, 10.0)
        q_old = eval_heads_fn(x, mu_old, sigma_layer, eps_probe)  # (K, N)
        q_half = eval_heads_fn(x, mu_half, sigma_layer, eps_probe)
        q_new = eval_heads_fn(x, mu_new, sigma_layer, eps_probe)

        d_full = q_new - q_old  # (K, N)
        d_half = q_half - q_old
        g_full = float(d_full.mean())
        g_half = float(d_half.mean())
        sigma_delta = float(d_full.std(dim=0, unbiased=True).mean())

        if not (math.isfinite(g_full) and math.isfinite(g_half) and math.isfinite(sigma_delta)):
            return

        # Two-point linear intercept estimate: A = 2 * (g_half / (0.5 * g_hat)) - (g_full / g_hat)
        # Clamped smoothly to [-1, 2] to prevent noisy spikes
        z1 = g_full / g_hat
        z2 = 2.0 * g_half / g_hat
        a_obs = max(-1.0, min(2.0, 2.0 * z2 - z1))
        ratio_obs = sigma_delta / g_hat

        dec = self.args.trust_ema
        self.a_ema = dec * self.a_ema + (1.0 - dec) * a_obs
        self.ratio_ema = dec * self.ratio_ema + (1.0 - dec) * ratio_obs
        self.weight_sum = dec * self.weight_sum + (1.0 - dec)
        self.updates += 1
        self.last_a = a_obs
        self.last_g_real = g_full
        self.last_g_hat = g_hat

        if self.args.trust_adapt:
            # Grow if realized full gain tracks predicted gain cleanly; shrink if overshooting/hallucinating
            if z1 >= 0.70:
                self.delta_kl = min(self.args.trust_max_kl, self.delta_kl * self.args.trust_growth)
            elif z1 < 0.30:
                self.delta_kl = max(self.args.trust_min_kl, self.delta_kl * self.args.trust_shrink)


class QSDPerceptronCriticTrainer:
    """Cached-target Peng Q(lambda) + ActivationSALE + K-head Ensemble trainer with CUDA-graphed 16-step blocks."""

    metric_names = (
        "encoder_loss",
        "sale_loss",
        "act_pred_loss",
        "critic_loss",
        "q_mean",
        "q_std",
        "ens_sigma",
        "target_mean",
        "absolute_td",
        "priority_floor_fraction",
        "target_clip_fraction",
        "td_ms",
    )

    def __init__(self, agent: PerceptronAgentV2, buffer: InvariantRecencyLAPBuffer, args: Args, device: torch.device):
        self.agent = agent
        self.buffer = buffer
        self.args = args
        self.device = device
        self.cap = buffer.capacity

        self.enc_optimizer = torch.optim.Adam(agent.encoder.parameters(), lr=args.encoder_lr, eps=1e-8, fused=True)
        self.crit_optimizer = torch.optim.Adam(agent.critic.parameters(), lr=args.critic_lr, eps=1e-8, fused=True)

        self.obs_mean = torch.zeros(agent.state_dim, dtype=torch.float32, device=device)
        self.obs_std = torch.ones(agent.state_dim, dtype=torch.float32, device=device)
        self.min_target = torch.zeros((), dtype=torch.float32, device=device)
        self.max_target = torch.zeros((), dtype=torch.float32, device=device)
        self.running_min = torch.full((), 1e8, dtype=torch.float32, device=device)
        self.running_max = torch.full((), -1e8, dtype=torch.float32, device=device)

        # Cached canonical features & Peng Q(lambda) targets (rebuilt at start of each target segment)
        self.cached_x = torch.zeros(self.cap, agent.state_dim, dtype=torch.float32, device=device)
        self.cached_x_next = torch.zeros(self.cap, agent.state_dim, dtype=torch.float32, device=device)
        self.cached_ctrl = torch.zeros(self.cap, agent.ctrl_dim, dtype=torch.float32, device=device)
        self.cached_u_bar = torch.zeros(self.cap, agent.layout.act_total_dim, dtype=torch.float32, device=device)
        self.cached_u_bar_next = torch.zeros(self.cap, agent.layout.act_total_dim, dtype=torch.float32, device=device)
        self.cached_zs = torch.zeros(self.cap, args.zs_dim, dtype=torch.float32, device=device)
        self.cached_zsa = torch.zeros(self.cap, args.zs_dim, dtype=torch.float32, device=device)
        self.cached_prior = torch.zeros(args.ensemble_heads, self.cap, dtype=torch.float32, device=device)
        self.cached_targets = torch.zeros(self.cap, dtype=torch.float32, device=device)
        self.cached_clip_frac = torch.zeros((), dtype=torch.float32, device=device)
        self.cached_trace_mean = torch.zeros((), dtype=torch.float32, device=device)

        self.block_metrics = torch.zeros(len(self.metric_names), dtype=torch.float32, device=device)
        self.pess_beta = 0.0
        self.pess_gate = 0.0
        self.updates = 0
        self.sampled_examples = 0
        self.target_version = 0
        self.block_graph = None
        self.replay_window = ReplayWindow(depth=2)
        self.enc_loss_fn = graph_compile(self._encoder_loss) if args.compile else self._encoder_loss
        self.crit_loss_fn = graph_compile(self._critic_loss) if args.compile else self._critic_loss

    @torch.no_grad()
    def set_obs_frame(self, mean: np.ndarray, std: np.ndarray):
        self.obs_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.device))
        self.obs_std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def set_pessimism(self, beta: float, gate: float):
        self.pess_beta = float(beta)
        self.pess_gate = float(gate)

    @torch.no_grad()
    def hard_update(self):
        self.agent.critic_target.load_state_dict(self.agent.critic.state_dict())
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.agent.fixed_encoder.load_state_dict(self.agent.encoder.state_dict())
        if float(self.running_min) < float(self.running_max):
            self.min_target.copy_(self.running_min)
            self.max_target.copy_(self.running_max)
        self.target_version += 1

    @torch.no_grad()
    def refresh_cache_and_peng_targets(self):
        """Canonicalize buffer under live (obs_norm, mu, sigma) and compute exact Peng Q(lambda) targets."""
        buf = self.buffer
        agent = self.agent
        args = self.args
        size = buf.size
        chunk = buf.batch_size  # 16,384 rows per rollout slot

        one_step_targets = torch.empty(size, dtype=torch.float32, device=self.device)
        next_values = torch.empty(size, dtype=torch.float32, device=self.device)
        clip_acc = 0.0
        num_chunks = 0

        for s0 in range(0, size, chunk):
            s1 = min(s0 + chunk, size)
            n = s1 - s0
            x = ((buf.raw_obs[s0:s1] - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)
            x_next = ((buf.raw_next[s0:s1] - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)
            self.cached_x[s0:s1].copy_(x)
            self.cached_x_next[s0:s1].copy_(x_next)

            u_bar, _, _, _ = agent.layout.forward_mean_preacts(x, agent.mu)
            u_bar_next, _, _, _ = agent.layout.forward_mean_preacts(x_next, agent.mu)
            self.cached_u_bar[s0:s1].copy_(u_bar)
            self.cached_u_bar_next[s0:s1].copy_(u_bar_next)

            if args.credit_mode == "backprop":
                ctrl = buf.a_unit[s0:s1]
            else:
                ctrl = agent.layout.reconstruct_e_node(x, buf.u_exec[s0:s1], agent.mu, agent.sigma_layer)
            self.cached_ctrl[s0:s1].copy_(ctrl)

            # Fixed-encoder features + frozen prior cached for fast critic blocks
            zs_f = agent.fixed_encoder.zs(x)
            zsa_f = agent.fixed_encoder.zsa(zs_f, ctrl)
            self.cached_zs[s0:s1].copy_(zs_f)
            self.cached_zsa[s0:s1].copy_(zsa_f)
            self.cached_prior[:, s0:s1].copy_(agent.critic.prior(x, ctrl))

            # Current-policy V_target(x_next) via exact antithetic local reparameterization (M=next_policy_samples)
            zs_t_next = agent.fixed_encoder_target.zs(x_next)
            n_pairs = max(1, args.next_policy_samples // 2)
            v_sum = torch.zeros(n, dtype=torch.float32, device=self.device)
            for _ in range(n_pairs):
                eps = torch.randn(n, agent.layout.act_total_dim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    e_cur = sign * eps
                    if args.credit_mode == "backprop":
                        a_next, _, _, _ = agent.layout.forward_local_reparam(x_next, agent.mu, agent.sigma_layer, e_cur)
                        c_next = a_next
                    else:
                        c_next = e_cur
                    zsa_t = agent.fixed_encoder_target.zsa(zs_t_next, c_next)
                    q_next = agent.critic_target(x_next, c_next, zsa_t, zs_t_next)  # (K, n)
                    twin_min = q_next[:2].amin(dim=0)
                    ens_val = q_next.mean(dim=0) - self.pess_beta * q_next.std(dim=0, unbiased=True)
                    val_draw = torch.lerp(twin_min, ens_val, self.pess_gate)
                    v_sum.add_(val_draw)
            v_next = v_sum / float(2 * n_pairs)

            if args.target_range:
                clipped = v_next.clamp(self.min_target, self.max_target)
                clip_acc += float((clipped != v_next).float().mean())
            else:
                clipped = v_next
            num_chunks += 1
            rew = buf.raw_rew[s0:s1, 0]
            alive = 1.0 - buf.term[s0:s1, 0]
            one_step_targets[s0:s1].copy_(rew + args.gamma * alive * clipped)
            next_values[s0:s1].copy_(clipped)

        self.cached_clip_frac.fill_(clip_acc / max(1, num_chunks))

        # Exact Peng Q(lambda) via parallel doubling (qsd_peng_v9.py)
        if args.trace_lambda > 0.0:
            n_slots = size // buf.batch_size
            t_len, n_envs = args.num_steps, args.num_envs
            term_3d = buf.term[:size].view(n_slots, t_len, n_envs)
            trunc_3d = buf.trunc[:size].view(n_slots, t_len, n_envs)
            cont = 1.0 - torch.maximum(term_3d, trunc_3d)
            cont[:, -1, :] = 0.0  # stop trace at rollout end
            trace_w = args.trace_lambda * cont
            self.cached_trace_mean.copy_(trace_w.mean())

            lanes = lambda t: t.view(n_slots, t_len, n_envs).transpose(0, 1).reshape(t_len, n_slots * n_envs)  # noqa: E731
            t_one = lanes(one_step_targets)
            v_next_l = lanes(next_values)
            w_l = args.gamma * lanes(trace_w)
            delta_corr = w_l * (t_one.roll(-1, dims=0) - v_next_l)
            correction = solve_backward(delta_corr, w_l)
            corr_flat = correction.view(t_len, n_slots, n_envs).transpose(0, 1).reshape(size)
            targets = one_step_targets + corr_flat
        else:
            self.cached_trace_mean.zero_()
            targets = one_step_targets

        self.cached_targets[:size].copy_(targets)
        torch.minimum(self.running_min, targets.min(), out=self.running_min)
        torch.maximum(self.running_max, targets.max(), out=self.running_max)

    def _encoder_loss(
        self,
        x: torch.Tensor,
        ctrl: torch.Tensor,
        x_next: torch.Tensor,
        u_bar: torch.Tensor,
        u_bar_next: torch.Tensor,
    ):
        with torch.no_grad():
            target_zs = self.agent.encoder.zs(x_next)
        zs = self.agent.encoder.zs(x)
        zsa = self.agent.encoder.zsa(zs, ctrl)
        sale_loss = F.mse_loss(zsa, target_zs)
        if self.args.act_pred_coef > 0.0:
            pred_u = u_bar + self.agent.encoder.pred_du(zsa)
            act_loss = F.mse_loss(pred_u, u_bar_next)
            total = sale_loss + self.args.act_pred_coef * act_loss
        else:
            act_loss = torch.zeros((), dtype=torch.float32, device=x.device)
            total = sale_loss
        return total, sale_loss.detach(), act_loss.detach()

    def _critic_loss(
        self,
        x: torch.Tensor,
        ctrl: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        prior: torch.Tensor,
        targets: torch.Tensor,
    ):
        q = self.agent.critic(x, ctrl, zsa, zs, prior_override=prior)  # (K, B)
        td = (q - targets.unsqueeze(0)).abs()  # (K, B)
        loss = lap_huber_per_sample(td, self.args.min_priority)
        return loss, td.detach(), q.detach()

    def _single_step(self):
        idx = self.buffer.sample(self.args.critic_batch_size)
        x = self.cached_x.index_select(0, idx)
        x_next = self.cached_x_next.index_select(0, idx)
        ctrl = self.cached_ctrl.index_select(0, idx)
        u_bar = self.cached_u_bar.index_select(0, idx)
        u_bar_next = self.cached_u_bar_next.index_select(0, idx)
        zs = self.cached_zs.index_select(0, idx)
        zsa = self.cached_zsa.index_select(0, idx)
        prior = self.cached_prior.index_select(1, idx)
        targets = self.cached_targets.index_select(0, idx)

        self.enc_optimizer.zero_grad(set_to_none=False)
        enc_loss, sale_loss, act_loss = self.enc_loss_fn(x, ctrl, x_next, u_bar, u_bar_next)
        enc_loss.backward()
        self.enc_optimizer.step()

        self.crit_optimizer.zero_grad(set_to_none=False)
        crit_loss, td, q = self.crit_loss_fn(x, ctrl, zsa, zs, prior, targets)
        crit_loss.backward()
        self.crit_optimizer.step()

        with torch.no_grad():
            # Update LAP priorities from twin heads 0, 1 (exact QSD convention) + td_ms EMA for prior scale
            abs_td_twin = td[:2].amax(dim=0)
            raw_p = abs_td_twin.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
            self.buffer.update_priorities(idx, raw_p)
            self.agent.critic.td_ms.mul_(0.995).add_(td.square().mean(), alpha=0.005)

            q_bar = q.mean(dim=0)
            step_m = torch.stack(
                (
                    enc_loss.detach(),
                    sale_loss,
                    act_loss,
                    crit_loss.detach(),
                    q_bar.mean(),
                    q_bar.std(unbiased=False),
                    q.std(dim=0, unbiased=True).mean(),
                    targets.mean(),
                    td.mean(),
                    (abs_td_twin <= self.args.min_priority).float().mean(),
                    self.cached_clip_frac,
                    self.agent.critic.td_ms,
                )
            )
            self.block_metrics.add_(step_m)

    def _block_step(self):
        self.block_metrics.zero_()
        for _ in range(self.args.critic_graph_block_size):
            self._single_step()
        self.block_metrics.div_(float(self.args.critic_graph_block_size))

    def capture(self):
        state_tensors = [
            self.buffer.raw_priority,
            self.buffer.eff_priority,
            self.agent.critic.td_ms,
            self.block_metrics,
        ]
        self.block_graph = capture_steps(
            [self._block_step],
            optimizers=[self.enc_optimizer, self.crit_optimizer],
            state_tensors=state_tensors,
        )[0]

    def train_rollout(self) -> tuple[torch.Tensor, int]:
        blk = self.args.critic_graph_block_size
        seg_updates = max(blk, self.args.target_update_samples // self.args.critic_batch_size)
        total_updates = self.args.critic_updates_per_rollout
        num_segments = max(1, total_updates // seg_updates)
        blocks_per_seg = max(1, seg_updates // blk)

        metrics_acc = torch.zeros_like(self.block_metrics)
        total_blocks = 0
        for seg in range(num_segments):
            if self.updates > 0:
                self.hard_update()
            self.refresh_cache_and_peng_targets()
            if self.block_graph is None:
                self.capture()
            for _ in range(blocks_per_seg):
                self.replay_window.replay(self.block_graph)
                metrics_acc.add_(self.block_metrics)
                self.updates += blk
                self.sampled_examples += blk * self.args.critic_batch_size
                total_blocks += 1
        # Final cache-aligned refresh? Keep fixed_encoder as trained this segment for post-fit actor!
        return metrics_acc / float(max(1, total_blocks)), total_blocks * blk


class PerceptronKFACActorTrainer:
    """Per-perceptron activation-space K-FAC natural-gradient optimizer with CRN line search & HindsightTrust."""

    def __init__(self, agent: PerceptronAgentV2, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.layout = agent.layout

    @torch.no_grad()
    def sample_actor_states(self, buffer: InvariantRecencyLAPBuffer, count: int, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        """Sample states across recent K rollouts (qsd_actor_states_v10 prevents single-rollout overfitting)."""
        idx = torch.randint(0, buffer.size, (count,), device=self.device)
        raw = buffer.raw_obs.index_select(0, idx)
        x = ((raw - obs_mean) / obs_std).clamp(-10.0, 10.0)
        return raw, x

    def _eval_heads_for_policy(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma_layer: torch.Tensor,
        eps_pairs: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate K heads over antithetic pairs eps_pairs (P_pairs, N, 134), returning (K, N) mean across draws."""
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        q_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            for sign in (1.0, -1.0):
                e_cur = sign * e_base
                if self.args.credit_mode == "backprop":
                    a_unit, _, _, _ = self.layout.forward_local_reparam(x, mu, sigma_layer, e_cur)
                    q_draw = agent.q_values(x, a_unit, target=False)
                else:
                    # Exact 3-layer sequential evaluation of candidate mu inside Q_local(x, e_node_eff)
                    a_unit, (u1, u2, u3), _, _ = self.layout.forward_local_reparam(x, mu, sigma_layer, e_cur)
                    u_cand = torch.cat((u1, u2, u3), dim=-1)
                    e_eff = self.layout.reconstruct_e_node(x, u_cand, agent.mu, agent.sigma_layer)
                    q_draw = agent.q_values(x, e_eff, target=False)
                q_acc.add_(q_draw)
        return q_acc / float(2 * p_pairs)

    def _objective_from_heads(self, q_heads: torch.Tensor, beta: float, gate: float) -> torch.Tensor:
        q_bar = q_heads.mean(dim=0)
        if beta > 0.0 and gate > 0.0:
            return q_bar - (beta * gate) * q_heads.std(dim=0, unbiased=True)
        return q_bar

    def update(
        self,
        buffer: InvariantRecencyLAPBuffer,
        critic_trainer: QSDPerceptronCriticTrainer,
        hindsight: HindsightTrustV2,
    ) -> dict[str, torch.Tensor]:
        args = self.args
        agent = self.agent
        layout = self.layout
        obs_mean, obs_std = critic_trainer.obs_mean, critic_trainer.obs_std
        beta_pess, pess_gate = hindsight.pessimism()

        # 1. Hindsight probe on PREVIOUS accepted move under newly refit critic
        hindsight.update(self._eval_heads_for_policy, obs_mean, obs_std)
        beta_pess, pess_gate = hindsight.pessimism()
        critic_trainer.set_pessimism(beta_pess, pess_gate)
        delta_kl_mu = hindsight.delta_kl

        # 2. Sample multi-rollout actor states & compute exact antithetic per-perceptron advantages delta_1, delta_2, delta_3
        raw_x, x = self.sample_actor_states(buffer, args.actor_grad_states, obs_mean, obs_std)
        n = x.shape[0]
        p_pairs = args.actor_grad_pairs
        mu_old = agent.mu.clone()
        sigma_old = agent.sigma_layer.clone()
        log_sigma_old = agent.log_sigma_layer.clone()

        # Freeze critic & encoder weights during pathwise differentiation
        frozen_params = list(agent.critic.parameters()) + list(agent.fixed_encoder.parameters())
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        G_acc = [
            torch.zeros(layout.hidden_dim, layout.state_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.hidden_dim, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.action_dim, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
        ]
        A_acc = [
            torch.zeros(layout.state_dim + 1, layout.state_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.hidden_dim + 1, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.hidden_dim + 1, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
        ]
        g_ls_acc = torch.zeros(6, dtype=torch.float32, device=self.device)
        local_bp_cos = [torch.ones((), dtype=torch.float32, device=self.device) for _ in range(3)]
        total_draws = 2 * p_pairs
        ones_col = torch.ones(n, 1, dtype=torch.float32, device=self.device)

        try:
            for p_idx in range(p_pairs):
                eps = torch.randn(n, layout.act_total_dim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    e_cur = sign * eps
                    ls_var = log_sigma_old.detach().clone().requires_grad_(True)
                    sig_var = ls_var.exp()
                    if args.credit_mode == "backprop":
                        mu_var = mu_old.detach().clone().requires_grad_(True)
                        # Build differentiable pre-activations u1, u2, u3 so we get exact per-perceptron delta_l
                        w1, b1, w2, b2, w3, b3 = layout.split_mu(mu_var)
                        sw1, sb1, sw2, sb2, sw3, sb3 = sig_var.unbind(0)
                        e1, e2, e3 = e_cur[:, layout.u1_sl], e_cur[:, layout.u2_sl], e_cur[:, layout.u3_sl]
                        s1 = (sw1.square() * x.square().sum(-1, keepdim=True) + sb1.square()).clamp_min(1e-12).sqrt()
                        u1 = (F.linear(x, w1, b1) + s1 * e1)
                        u1.retain_grad()
                        h1 = torch.tanh(u1)
                        s2 = (sw2.square() * h1.square().sum(-1, keepdim=True) + sb2.square()).clamp_min(1e-12).sqrt()
                        u2 = (F.linear(h1, w2, b2) + s2 * e2)
                        u2.retain_grad()
                        h2 = torch.tanh(u2)
                        s3 = (sw3.square() * h2.square().sum(-1, keepdim=True) + sb3.square()).clamp_min(1e-12).sqrt()
                        u3 = (F.linear(h2, w3, b3) + s3 * e3)
                        u3.retain_grad()
                        a_unit = torch.tanh(u3)
                        q_heads = agent.q_values(x, a_unit, target=False)
                        j_mu = self._objective_from_heads(q_heads, beta_pess, pess_gate)
                        deltas = torch.autograd.grad(j_mu.sum(), (u1, u2, u3), retain_graph=(args.sigma_mode != "fixed"))
                        if args.sigma_mode != "fixed":
                            # Pure Q_bar (ZERO -beta*sigma_ens) for sigma curvature so exploration never collapses!
                            q_bar = q_heads.mean(dim=0)
                            g_ls_draw = torch.autograd.grad(q_bar.sum(), ls_var)[0]
                            g_ls_acc.add_(g_ls_draw / float(n))
                        hs = (x, h1.detach(), h2.detach())
                        ss = (s1.detach(), s2.detach(), s3.detach())
                    else:
                        # Local per-perceptron credit: differentiate Q_local(x, e_node) directly w.r.t. e_node (ZERO actor backprop!)
                        with torch.no_grad():
                            _, (u1_d, u2_d, u3_d), (h0_d, h1_d, h2_d), (s1_d, s2_d, s3_d) = layout.forward_local_reparam(
                                x, mu_old, sigma_old, e_cur
                            )
                        e_var = e_cur.detach().clone().requires_grad_(True)
                        q_heads = agent.q_values(x, e_var, target=False)
                        j_mu = self._objective_from_heads(q_heads, beta_pess, pess_gate)
                        g_e = torch.autograd.grad(j_mu.sum(), e_var, retain_graph=(args.sigma_mode != "fixed"))[0]
                        d1 = g_e[:, layout.u1_sl] / s1_d
                        d2 = g_e[:, layout.u2_sl] / s2_d
                        d3 = g_e[:, layout.u3_sl] / s3_d
                        deltas = (d1, d2, d3)
                        if p_idx == 0 and sign > 0:
                            # Diagnostic: compare direct local delta_1, delta_2 against analytical backprop from delta_3!
                            with torch.no_grad():
                                _, _, w2_m, _, w3_m, _ = layout.split_mu(mu_old)
                                d2_bp = (1.0 - h2_d.square()) * (d3 @ w3_m)
                                d1_bp = (1.0 - h1_d.square()) * (d2_bp @ w2_m)
                                local_bp_cos[1] = F.cosine_similarity(d2.flatten()[None], d2_bp.flatten()[None], eps=1e-12).squeeze(0)
                                local_bp_cos[0] = F.cosine_similarity(d1.flatten()[None], d1_bp.flatten()[None], eps=1e-12).squeeze(0)
                        if args.sigma_mode != "fixed":
                            # Pure Q_bar curvature w.r.t. sigma via s_l(sigma) * e_l
                            q_bar = q_heads.mean(dim=0)
                            g_e_bar = torch.autograd.grad(q_bar.sum(), e_var)[0]
                            # d(xi_l)/d(log_sigma_W_l) = (sw^2 * ||h||^2 / s_l) * e_l -> divided by s_l gives ratio!
                            for li, (sl_u, h_in, s_in, sw_idx, sb_idx) in enumerate((
                                (layout.u1_sl, h0_d, s1_d, 0, 1),
                                (layout.u2_sl, h1_d, s2_d, 2, 3),
                                (layout.u3_sl, h2_d, s3_d, 4, 5),
                            )):
                                ge_e = (g_e_bar[:, sl_u] * e_cur[:, sl_u]).sum(dim=-1, keepdim=True)
                                sw_sq = sigma_old[sw_idx].square() * h_in.square().sum(-1, keepdim=True)
                                sb_sq = sigma_old[sb_idx].square()
                                s_sq = s_in.square()
                                g_ls_acc[sw_idx].add_((ge_e * (sw_sq / s_sq)).mean())
                                g_ls_acc[sb_idx].add_((ge_e * (sb_sq / s_sq)).mean())
                        hs = (h0_d, h1_d, h2_d)
                        ss = (s1_d, s2_d, s3_d)

                    # Accumulate exact paired K-FAC gradient G_l and activation Fisher A_l
                    with torch.no_grad():
                        for li in range(3):
                            h_aug = torch.cat((hs[li], ones_col), dim=-1)  # (N, d_in + 1)
                            G_acc[li].add_(deltas[li].T @ h_aug, alpha=1.0 / float(n * total_draws))
                            h_scaled = h_aug / ss[li]
                            A_acc[li].add_(h_scaled.T @ h_scaled, alpha=1.0 / float(n * total_draws))
        finally:
            for p, r in zip(frozen_params, prev_req):
                p.requires_grad_(r)

        g_ls = g_ls_acc / float(total_draws)

        # 3. Exact closed-form hybrid Activation+Weight K-FAC Natural Gradient (3 tiny Cholesky solves!)
        D_layers = []
        layer_kls = []
        with torch.no_grad():
            for li, (sw_idx, sb_idx) in enumerate(((0, 1), (2, 3), (4, 5))):
                d_in = A_acc[li].shape[0] - 1
                w_diag = torch.empty(d_in + 1, dtype=torch.float32, device=self.device)
                w_diag[:d_in].fill_(1.0 / float(sigma_old[sw_idx].square().clamp_min(1e-10)))
                w_diag[d_in].fill_(1.0 / float(sigma_old[sb_idx].square().clamp_min(1e-10)))
                A_reg = A_acc[li] + args.kfac_weight_damp * torch.diag(w_diag)
                # Ensure tiny jitter for guaranteed SPD Cholesky
                A_reg.diagonal().add_(1e-6)
                L = torch.linalg.cholesky(A_reg)
                D_l = torch.cholesky_solve(G_acc[li].T, L).T  # (d_out, d_in + 1)
                kl_l = 0.5 * (D_l * (D_l @ A_reg)).sum().clamp_min(0.0)
                D_layers.append(D_l)
                layer_kls.append(kl_l)

            # In local mode, optionally cap hidden layers' KL share so L1/L2 regression noise never starves L3
            if args.credit_mode == "local" and args.local_layer_balance:
                kl_total_raw = sum(layer_kls).clamp_min(1e-24)
                for li in (0, 1):
                    share = layer_kls[li] / kl_total_raw
                    if float(share) > 0.35:
                        scale = math.sqrt(0.35 / float(share))
                        D_layers[li].mul_(scale)
                        layer_kls[li] = layer_kls[li] * (scale * scale)

            total_quad_kl = sum(layer_kls).clamp_min(1e-24)
            kl_shares = [kl / total_quad_kl for kl in layer_kls]

            # Pack D_layers back into flat parameter vector (P,)
            step_parts = []
            for D_l in D_layers:
                step_parts.append(D_l[:, :-1].reshape(-1))
                step_parts.append(D_l[:, -1].reshape(-1))
            d_flat = torch.cat(step_parts, dim=0)
            eta_full = math.sqrt(delta_kl_mu / float(total_quad_kl)) if float(total_quad_kl) > 1e-18 else 0.0
            step_mu_full = eta_full * d_flat

            # 4. Exact 3-layer forward CRN line search for mu
            raw_val, x_val = self.sample_actor_states(buffer, args.actor_val_states, obs_mean, obs_std)
            eps_val = torch.randn(args.actor_val_pairs, x_val.shape[0], layout.act_total_dim, dtype=torch.float32, device=self.device)
            q_base_heads = self._eval_heads_for_policy(x_val, mu_old, sigma_old, eps_val)
            j_base = self._objective_from_heads(q_base_heads, beta_pess, pess_gate)
            qbar_base = q_base_heads.mean(dim=0)

            best_alpha_mu = 0.0
            best_score_mu = -float("inf")
            best_gain_j = 0.0
            best_gain_qbar = 0.0
            if eta_full > 0.0:
                for alpha in (1.0, 0.5, 0.25, 0.125):
                    mu_cand = mu_old + alpha * step_mu_full
                    q_cand_heads = self._eval_heads_for_policy(x_val, mu_cand, sigma_old, eps_val)
                    j_cand = self._objective_from_heads(q_cand_heads, beta_pess, pess_gate)
                    qbar_cand = q_cand_heads.mean(dim=0)
                    diff_j = j_cand - j_base
                    diff_qbar = qbar_cand - qbar_base
                    mean_j = float(diff_j.mean())
                    se_j = float(diff_j.std(unbiased=True)) / math.sqrt(float(diff_j.numel()))
                    mean_qbar = float(diff_qbar.mean())
                    se_qbar = float(diff_qbar.std(unbiased=True)) / math.sqrt(float(diff_qbar.numel()))
                    passes = (mean_j > args.actor_gain_se_mu * se_j) and (mean_qbar > 0.0)
                    if passes and mean_j > best_score_mu:
                        best_score_mu = mean_j
                        best_alpha_mu = alpha
                        best_gain_j = mean_j
                        best_gain_qbar = mean_qbar

            mu_new = mu_old + best_alpha_mu * step_mu_full
            kl_mu_used = (best_alpha_mu * best_alpha_mu) * delta_kl_mu

            # Record accepted mu step for next rollout's HindsightTrust probe!
            if best_alpha_mu > 0.0 and best_gain_qbar > 1e-6:
                mu_half = 0.5 * (mu_old + mu_new)
                hindsight.record(raw_val, mu_old, mu_half, mu_new, sigma_old, best_gain_qbar, eps_val)

            # 5. Pure Q_bar (+ ent_coef) sequential update for log_sigma_layer (ZERO -beta*sigma_ens!)
            best_alpha_sigma = 0.0
            best_gain_sigma = 0.0
            log_sigma_new = log_sigma_old.clone()
            if args.sigma_mode == "per_layer" and args.delta_kl_sigma > 0.0:
                d_ls = (g_ls + args.ent_coef * layout.layer_sizes_f) / (2.0 * layout.layer_sizes_f)
                f_norm = float((layout.layer_sizes_f * d_ls.square()).sum().sqrt())
                if f_norm > 1e-12:
                    step_ls_full = (math.sqrt(args.delta_kl_sigma) / f_norm) * d_ls
                    step_ls_full = step_ls_full.clamp(-args.max_dls_step, args.max_dls_step)
                    q_base_s = self._eval_heads_for_policy(x_val, mu_new, sigma_old, eps_val).mean(dim=0)
                    best_score_s = -float("inf")
                    for alpha in (1.0, 0.5, 0.25):
                        ls_cand = (log_sigma_old + alpha * step_ls_full).clamp(agent.log_sigma_min, agent.log_sigma_max)
                        sig_cand = ls_cand.exp()
                        q_cand_s = self._eval_heads_for_policy(x_val, mu_new, sig_cand, eps_val).mean(dim=0)
                        diff_s = q_cand_s - q_base_s
                        ent_gain = args.ent_coef * float(((ls_cand - log_sigma_old) * layout.layer_sizes_f).sum())
                        mean_s = float(diff_s.mean()) + ent_gain
                        se_s = float(diff_s.std(unbiased=True)) / math.sqrt(float(diff_s.numel()))
                        if mean_s > args.actor_gain_se_sigma * se_s and mean_s > best_score_s:
                            best_score_s = mean_s
                            best_alpha_sigma = alpha
                            best_gain_sigma = mean_s
                            log_sigma_new = ls_cand

            agent.mu.copy_(mu_new)
            agent.log_sigma_layer.copy_(log_sigma_new)
            agent.sync_sigma()
            sigma_new = agent.sigma_layer
            kl_sigma = 0.5 * (
                layout.layer_sizes_f * ((sigma_old / sigma_new).square() - 1.0 + 2.0 * (log_sigma_new - log_sigma_old))
            ).sum()

            # Measure actual induced action-space std of weight noise across validation states
            a_p, _, _, _ = layout.forward_local_reparam(x_val, agent.mu, agent.sigma_layer, eps_val[0])
            a_m, _, _, _ = layout.forward_local_reparam(x_val, agent.mu, agent.sigma_layer, -eps_val[0])
            action_std_induced = (0.5 * (a_p - a_m).square().mean()).sqrt()

        return {
            "actor/kl_mu": torch.tensor(kl_mu_used, dtype=torch.float32, device=self.device),
            "actor/delta_kl_target": torch.tensor(delta_kl_mu, dtype=torch.float32, device=self.device),
            "actor/kl_sigma": kl_sigma,
            "actor/alpha_mu": torch.tensor(best_alpha_mu, dtype=torch.float32, device=self.device),
            "actor/alpha_sigma": torch.tensor(best_alpha_sigma, dtype=torch.float32, device=self.device),
            "actor/val_gain_j": torch.tensor(best_gain_j, dtype=torch.float32, device=self.device),
            "actor/val_gain_qbar": torch.tensor(best_gain_qbar, dtype=torch.float32, device=self.device),
            "actor/val_gain_sigma": torch.tensor(best_gain_sigma, dtype=torch.float32, device=self.device),
            "actor/kfac_kl_share_1": kl_shares[0],
            "actor/kfac_kl_share_2": kl_shares[1],
            "actor/kfac_kl_share_3": kl_shares[2],
            "actor/local_bp_cos_1": local_bp_cos[0],
            "actor/local_bp_cos_2": local_bp_cos[1],
            "actor/action_std_induced": action_std_induced,
            "hindsight/a_last": torch.tensor(hindsight.last_a, dtype=torch.float32, device=self.device),
            "hindsight/g_real": torch.tensor(hindsight.last_g_real, dtype=torch.float32, device=self.device),
            "hindsight/g_hat": torch.tensor(hindsight.last_g_hat, dtype=torch.float32, device=self.device),
            "hindsight/pess_beta": torch.tensor(beta_pess, dtype=torch.float32, device=self.device),
        }


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("qsd_perceptron_critic_v2 requires CUDA")
    if not (0.0 <= args.rho < 1.0):
        raise ValueError("rho must lie in [0, 1)")
    if not (0.0 <= args.trace_lambda <= 1.0):
        raise ValueError("trace_lambda must lie in [0, 1]")
    if args.env_backend not in {"auto", "native", "threaded", "sync"}:
        raise ValueError("invalid env_backend")
    if args.ensemble_heads < 2:
        raise ValueError("ensemble_heads must be >= 2")
    if args.next_policy_samples < 2 or args.next_policy_samples % 2 != 0:
        raise ValueError("next_policy_samples must be an even integer >= 2 for antithetic draws")
    if args.critic_updates_per_rollout % args.critic_graph_block_size != 0:
        raise ValueError("critic_updates_per_rollout must be divisible by critic_graph_block_size")
    if args.target_update_samples % args.critic_batch_size != 0:
        raise ValueError("target_update_samples must be divisible by critic_batch_size")
    if args.actor_val_states < 2:
        raise ValueError("actor_val_states must be >= 2")
    args.batch_size = args.num_envs * args.num_steps
    return args


def make_training_env(args: Args, run_name: str):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(
        args.env_id,
        args.num_envs,
        backend=backend,
        num_threads=min(args.env_threads, args.num_envs),
        capture_video=args.capture_video,
        run_name=run_name,
    )


def compute_mc_returns_np(rewards: np.ndarray, terms: np.ndarray, truncs: np.ndarray, boot: np.ndarray, gamma: float) -> np.ndarray:
    steps = rewards.shape[0]
    out = np.empty_like(rewards)
    running = boot[-1].copy()
    for t in range(steps - 1, -1, -1):
        alive = 1.0 - terms[t]
        next_v = np.where(truncs[t] > 0.5, boot[t], running)
        running = rewards[t] + gamma * alive * next_v
        out[t] = running
    return out


def save_checkpoint(run_dir: Path, payload: dict, reason: str):
    path = run_dir / "checkpoint.pt"
    tmp = run_dir / "checkpoint.pt.tmp"
    payload["checkpoint_reason"] = reason
    torch.save(payload, tmp)
    os.replace(tmp, path)
    step = payload["global_step"]
    archive = run_dir / f"checkpoint_{step}.pt"
    if not archive.exists():
        os.link(path, archive)
    print(f"checkpoint saved: {path} ({reason}, step={step})", flush=True)


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="highest",
        allow_tf32=False,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and at least one rollout")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {num: signal.signal(num, request_stop) for num in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for num, handler in previous_handlers.items():
            resources.callback(signal.signal, num, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
        )

        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        obs_shape = envs.single_observation_space.shape
        if len(obs_shape) != 1:
            raise ValueError("qsd_perceptron_critic_v2 expects flat observations")

        agent = PerceptronAgentV2(envs, args, device)
        rollout_engine = GPURolloutEngineV2(agent, args, device)
        buffer = InvariantRecencyLAPBuffer(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.layout.act_total_dim,
            agent.action_dim,
            device,
        )
        critic_trainer = QSDPerceptronCriticTrainer(agent, buffer, args, device)
        actor_trainer = PerceptronKFACActorTrainer(agent, args, device)
        hindsight = HindsightTrustV2(args)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=False,
            non_blocking=args.non_blocking_transfers,
            fields={"raw_obs": obs_shape, "raw_next": obs_shape},
        )
        resources.callback(transfer.close)

        obs_norm = TrackingPooledObsNorm(args.num_envs, obs_shape)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=None,
                act_fn=rollout_engine.act_warmup,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
            )
            global_step, suppress = warm.transitions, warm.suppress_mask
            raw_obs_np = obs_norm.raw.copy()
        else:
            raw, _ = envs.reset(seed=args.seed)
            raw_obs_np = np.asarray(raw, dtype=np.float32).copy()
            obs_norm.normalize(raw_obs_np)
            global_step = 0

        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        print(
            f"initialized QSD PerceptronCritic v2: P={agent.layout.param_dim}, credit={args.credit_mode}, "
            f"ctrl_dim={agent.ctrl_dim}, K_heads={args.ensemble_heads}, rho={args.rho}, lam={args.trace_lambda}",
            flush=True,
        )

        frame_mean = obs_norm.means[0].astype(np.float32).copy()
        frame_std = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32).copy()
        rollout_engine.set_obs_frame(frame_mean, frame_std)
        critic_trainer.set_obs_frame(frame_mean, frame_std)

        prev_term_np = np.zeros(args.num_envs, dtype=np.float32)
        rew_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        term_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        trunc_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        next_checkpoint = args.checkpoint_interval
        interval_start, interval_step = time.perf_counter(), global_step
        last_saved_step = -1

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break

            rollout_engine.begin_rollout()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    cur_raw_obs = raw_obs_np
                    actions = rollout_engine.step_act(cur_raw_obs, prev_term_np)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_trans = raw_transition_observations(raw_next, terminated, truncated, infos)
                    # Update PooledObsNorm cleanly in exact wrapper order (final_obs then reset_obs)
                    obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    rew_f = np.asarray(raw_rewards, dtype=np.float32)
                    term_f = np.asarray(terminated, dtype=np.float32)
                    trunc_f = np.asarray(truncated, dtype=np.float32)
                    rew_cpu[step] = rew_f
                    term_cpu[step] = term_f
                    trunc_cpu[step] = trunc_f
                    transfer.push(step, rew_f, term_f, trunc_f, raw_obs=cur_raw_obs, raw_next=raw_trans)
                    raw_obs_np = np.asarray(raw_next, dtype=np.float32)
                    prev_term_np = term_f
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        val = float(info["episode"]["r"])
                        writer.add_scalar("charts/episodic_return", val, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        print(f"global_step={global_step}, episodic_return={val}", flush=True)

            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                # Leak-free prefit EV on the incoming rollout BEFORE fitting critic on it
                b_x = ((batch.fields["raw_obs"].flatten(0, 1) - critic_trainer.obs_mean) / critic_trainer.obs_std).clamp(-10.0, 10.0)
                if args.credit_mode == "backprop":
                    b_ctrl = rollout_engine.rollout_a_unit.reshape(args.batch_size, -1)
                else:
                    b_ctrl = agent.layout.reconstruct_e_node(
                        b_x, rollout_engine.rollout_u_exec.reshape(args.batch_size, -1), agent.mu, agent.sigma_layer
                    )
                prefit_chunks = []
                for s0 in range(0, args.batch_size, 1024):
                    q_out = agent.q_values(b_x[s0 : s0 + 1024], b_ctrl[s0 : s0 + 1024], target=False)
                    prefit_chunks.append(q_out.mean(dim=0))
                prefit_v_np = torch.cat(prefit_chunks, dim=0).view(args.num_steps, args.num_envs).cpu().numpy()
                boot_np = np.concatenate((prefit_v_np[1:], prefit_v_np[-1:]), axis=0)
                mc_ret_np = compute_mc_returns_np(rew_cpu, term_cpu, trunc_cpu, boot_np, args.gamma)
                prefit_ev = explained_variance(
                    torch.as_tensor(prefit_v_np.reshape(-1), device=device),
                    torch.as_tensor(mc_ret_np.reshape(-1), device=device),
                )

                # Update live canonical frame (rollout_engine + critic_trainer) and push invariant raw rollout
                frame_mean = obs_norm.means[0].astype(np.float32).copy()
                frame_std = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32).copy()
                rollout_engine.set_obs_frame(frame_mean, frame_std)
                critic_trainer.set_obs_frame(frame_mean, frame_std)

                buffer.add_rollout(
                    batch.fields["raw_obs"],
                    batch.fields["raw_next"],
                    rollout_engine.rollout_u_exec,
                    rollout_engine.rollout_a_unit,
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                )

            if stopping["signal"] is not None:
                break

            with timer.span("critic"):
                critic_metrics, critic_updates_iter = critic_trainer.train_rollout()

            actor_metrics = {}
            with timer.span("update"):
                if iteration >= args.actor_warmup_rollouts:
                    actor_metrics = actor_trainer.update(buffer, critic_trainer, hindsight)

            with timer.span("diagnostics"), torch.no_grad():
                sig_l = agent.sigma_layer
                diag = {
                    **{f"critic/{name}": val for name, val in zip(critic_trainer.metric_names, critic_metrics)},
                    "critic/prefit_ev": prefit_ev,
                    "critic/trace_mean": critic_trainer.cached_trace_mean,
                    "sigma/w1": sig_l[0],
                    "sigma/b1": sig_l[1],
                    "sigma/w2": sig_l[2],
                    "sigma/b2": sig_l[3],
                    "sigma/w3": sig_l[4],
                    "sigma/b3": sig_l[5],
                    "policy/mu_rms": agent.mu.square().mean().sqrt(),
                    "targets/minimum": critic_trainer.min_target,
                    "targets/maximum": critic_trainer.max_target,
                    **actor_metrics,
                }
                logged = gather_metrics(diag)

            for name, value in logged.items():
                if name != "critic/prefit_ev" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}: {value}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("training/critic_updates_iter", critic_updates_iter, global_step)
            writer.add_scalar("training/critic_updates_total", critic_trainer.updates, global_step)
            writer.add_scalar("training/target_version", critic_trainer.target_version, global_step)
            now = time.perf_counter()
            sps = global_step / (now - start_time)
            interval_sps = (global_step - interval_step) / max(now - interval_start, 1e-6)
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("charts/interval_SPS", interval_sps, global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(
                f"iter={iteration} step={global_step} SPS={int(sps)} intSPS={int(interval_sps)} "
                f"ev={logged['critic/prefit_ev']:.3f} td={logged['critic/absolute_td']:.2f} "
                f"act_l={logged['critic/act_pred_loss']:.3f} kl={logged.get('actor/delta_kl_target', 0.0):.4f} "
                f"beta={logged.get('hindsight/pess_beta', 0.0):.2f} astd={logged.get('actor/action_std_induced', 0.0):.3f}",
                flush=True,
            )
            interval_start, interval_step = time.perf_counter(), global_step

            checkpoint_due = bool(args.checkpoint_interval and global_step >= next_checkpoint)
            if args.save_model and (checkpoint_due or stopping["signal"] is not None):
                reason = "signal" if stopping["signal"] is not None else "periodic"
                save_checkpoint(
                    run_dir,
                    {
                        "version": 2,
                        "implementation_sha256": IMPLEMENTATION_SHA256,
                        "args": vars(args),
                        "global_step": global_step,
                        "iteration": iteration,
                        "agent": {k: v.detach().cpu() for k, v in agent.state_dict().items()},
                        "obs_norm": {
                            "means": obs_norm.means.copy(),
                            "variances": obs_norm.variances.copy(),
                            "counts": obs_norm.counts.copy(),
                        },
                    },
                    reason,
                )
                last_saved_step = global_step
                while args.checkpoint_interval and next_checkpoint <= global_step:
                    next_checkpoint += args.checkpoint_interval
            if stopping["signal"] is not None:
                break

        if args.save_model and global_step != last_saved_step:
            reason = "signal" if stopping["signal"] is not None else "final"
            save_checkpoint(
                run_dir,
                {
                    "version": 2,
                    "implementation_sha256": IMPLEMENTATION_SHA256,
                    "args": vars(args),
                    "global_step": global_step,
                    "iteration": iteration,
                    "agent": {k: v.detach().cpu() for k, v in agent.state_dict().items()},
                    "obs_norm": {
                        "means": obs_norm.means.copy(),
                        "variances": obs_norm.variances.copy(),
                        "counts": obs_norm.counts.copy(),
                    },
                },
                reason,
            )


if __name__ == "__main__":
    main()
