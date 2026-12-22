# Multi-Span-Batch GRPO v2 — Strictly Outcome-Only Batch-Symmetric KDA Memory.
#
# Diagnosis from v1 (cleanrl/msgrpo/FAMILY.md):
# - In v1, feeding (obs, mu, a_native) into V let S_b collapse into a 99.5%-static extra MLP
#   branch on obs (ablation_kl ~ 2.95 nats vs inter_batch_kl ~ 0.001-0.006 at 1M-4M), and
#   unit-normalizing m / sqrt(||m||^2 + 1e-6) amplified late-training residual noise into a
#   0.045-0.107 nat unclipped inter-batch policy jitter at 6M-8M.
#
# v2 fixes both root causes cleanly:
# 1. Strictly Outcome-Only Value Path (zero static obs/mu shortcut):
#    - Keys K = phi_k(obs) and queries Q = phi_q(obs) still address by state.
#    - Values V NEVER see obs, mu, or age_norm, and use bias=False + soft radial norm
#      x / sqrt(mean(x^2) + 1.0) throughout. Inputs are pure zero-mean batch outcomes:
#        * z = clip((a - mu) / (sigma + 1e-4), -5, 5)      [E[z | s] = 0: exploration perturbation]
#        * tanh(0.5 * z * A)                               [E[z*A | s] = local grad_mu J(s)]
#        * tanh(0.25 * (z^2 - 1) * A)                      [E[(z^2-1)*A | s] = local grad_log_sigma J(s)]
#        * tanh(0.5 * A)                                   [E[A] = 0: signed advantage]
#    - Exact invariant: if A == 0 and a == mu, then V == 0 identically -> S_b cannot act as a
#      static MLP on obs; it can ONLY store state-indexed history of what worked/failed!
# 2. Soft Radial Readout Norm:
#    - m_dir = m / sqrt(||m||^2 + 1.0) instead of unit normalization, so small residual noise
#      stays near zero late in training while strong coherent signal saturates smoothly < 1.0.
# 3. Clean --no-use-uncertainty default so even visitation-density log_u(obs) cannot act as a
#    static obs channel; --use-uncertainty remains available as a clean ablation arm.
import math
import os
import random
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.msgrpo.grpo_continuous_action_control_v1 import (
    BatchSnapshotObsNorm,
    compute_clip_bounds,
    compute_mc_rloo_advantages,
    layer_init,
    make_training_env,
)
from cleanrl.msgrpo.msgrpo_continuous_action_symkda_v1 import (
    beta_kl_mean,
    beta_mean_and_log_std,
    compute_episode_ids,
    pearson_corr,
)
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.ppo_loop import device_minibatches, gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import episode_horizon
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = False
    wandb_project_name: str = "cleanRL"
    wandb_entity: str | None = None
    capture_video: bool = False
    save_model: bool = False

    # GRPO / RL arguments
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    learning_rate: float = 0.0024
    memory_lr: float = 0.0012
    num_envs: int = 16
    num_steps: int = 1000
    anneal_lr: bool = True
    gamma: float = 0.99
    trajectory_level_adv: bool = False
    num_minibatches: int = 1
    update_epochs: int = 10
    writer_epochs: int = 2
    clip_mode: str = "ripo_upper"
    isometric_rms: float = 0.3
    ripo_max_ratio: float = 1.6
    clip_coef: float = 0.2
    clip_coef_upper: float = 0.28
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    # Outcome-only SymKDA memory arguments
    span_len: int = 4
    mem_heads: int = 4
    mem_dk: int = 32
    mem_dv: int = 32
    mem_encoder_dim: int = 128
    use_uncertainty: bool = False
    """off by default so memory readout is 100% pure outcome-only S_b with zero static obs channel"""
    anchor_values: bool = False
    """additionally anchor first 2*act_dim value channels to [grad_mu_sig, grad_var_sig]"""
    aux_coef: float = 0.0
    forget_bias_init: float = 1.5
    lambda_floor: float = 1e-2
    salience_tau: float = 1e-2
    mem_gate_init: float = 0.05

    # Execution controls
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def soft_rms_squash(x: torch.Tensor) -> torch.Tensor:
    """Zero-preserving soft radial normalization: linear near 0, bounded RMS < 1."""
    rms2 = (x * x).mean(dim=-1, keepdim=True)
    return x / torch.sqrt(rms2 + 1.0)


def soft_l2_squash(x: torch.Tensor) -> torch.Tensor:
    """Zero-preserving soft L2 normalization: linear near 0, bounded L2 norm < 1."""
    norm2 = (x * x).sum(dim=-1, keepdim=True)
    return x / torch.sqrt(norm2 + 1.0)


class ZeroBiasEpisodeMaskedDepthwiseConv1d(nn.Module):
    """5-tap zero-bias depthwise Conv1D strictly masked within episode boundaries."""

    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        self.channels = channels
        self.kernel_size = kernel_size
        self.radius = kernel_size // 2
        self.weight = nn.Parameter(torch.empty(kernel_size, channels))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(kernel_size))
        with torch.no_grad():
            self.weight[self.radius].add_(0.5)

    def forward(self, x_tnc: torch.Tensor, ep_ids_tn: torch.Tensor, valid_tn: torch.Tensor) -> torch.Tensor:
        out = x_tnc * self.weight[self.radius]
        valid_b = valid_tn > 0.5
        for offset in range(-self.radius, self.radius + 1):
            if offset == 0:
                continue
            w = self.weight[self.radius + offset]
            if offset < 0:
                k = -offset
                same_ep = (ep_ids_tn[k:] == ep_ids_tn[:-k]) & valid_b[:-k]
                contrib = x_tnc[:-k] * (same_ep.unsqueeze(-1).float() * w)
                out = torch.cat((out[:k], out[k:] + contrib), dim=0)
            else:
                k = offset
                same_ep = (ep_ids_tn[:-k] == ep_ids_tn[k:]) & valid_b[k:]
                contrib = x_tnc[k:] * (same_ep.unsqueeze(-1).float() * w)
                out = torch.cat((out[:-k] + contrib, out[-k:]), dim=0)
        return out * valid_tn.unsqueeze(-1)


class OutcomeOnlySymKDAMemory(nn.Module):
    """Batch-Symmetric KDA whose values V depend STRICTLY on zero-mean batch outcomes."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_heads: int = 4,
        head_dim_k: int = 32,
        head_dim_v: int = 32,
        encoder_dim: int = 128,
        use_uncertainty: bool = False,
        anchor_values: bool = False,
        forget_bias_init: float = 1.5,
        lambda_floor: float = 1e-2,
        salience_tau: float = 1e-2,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_heads = num_heads
        self.head_dim_k = head_dim_k
        self.head_dim_v = head_dim_v
        self.encoder_dim = encoder_dim
        self.use_uncertainty = bool(use_uncertainty)
        self.anchor_values = bool(anchor_values)
        self.lambda_floor = float(lambda_floor)
        self.salience_tau = float(salience_tau)

        if self.anchor_values and 2 * self.act_dim > self.head_dim_v:
            raise ValueError("anchor_values requires head_dim_v >= 2 * act_dim")

        # Pure outcome vector: z, grad_mu_sig, grad_var_sig, adv_sig (zero when z==0 and A==0!)
        d_out = 3 * act_dim + 1
        self.val_in = layer_init(nn.Linear(d_out, encoder_dim, bias=False), std=math.sqrt(2.0))
        self.temp_conv = ZeroBiasEpisodeMaskedDepthwiseConv1d(encoder_dim, kernel_size=5)
        self.val_proj = layer_init(nn.Linear(encoder_dim, num_heads * head_dim_v, bias=False), std=1.0)

        # Outcome-only salience gate beta (allowed to see |A| and z^2 - 1 magnitudes)
        d_sal = d_out + act_dim + 1
        self.beta_net = nn.Sequential(
            layer_init(nn.Linear(d_sal, 64), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(64, num_heads), std=0.1, bias_const=0.0),
        )

        # State-addressed nonlinear key & query encoders (only K/Q see obs)
        self.key_net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(64, num_heads * head_dim_k), std=1.0),
        )
        self.query_net = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64), std=math.sqrt(2.0)),
            nn.SiLU(),
            layer_init(nn.Linear(64, num_heads * head_dim_k), std=1.0),
        )
        with torch.no_grad():
            for qp, kp in zip(self.query_net.parameters(), self.key_net.parameters()):
                qp.copy_(kp)

        # Outcome-summary conditioned KDA decay & precision gates
        self.forget_proj = layer_init(nn.Linear(2 * encoder_dim, num_heads * head_dim_k), std=0.05, bias_const=0.0)
        self.forget_bias = nn.Parameter(torch.full((num_heads, head_dim_k), float(forget_bias_init)))
        self.lambda_proj = layer_init(nn.Linear(2 * encoder_dim, num_heads), std=0.05, bias_const=0.0)
        self.lambda_bias = nn.Parameter(torch.zeros(num_heads))

        self.read_dim = num_heads * head_dim_v + (num_heads if use_uncertainty else 0)
        self.aux_head = layer_init(nn.Linear(num_heads * head_dim_v, act_dim, bias=False), std=0.1)
        self.register_buffer("eye_k", torch.eye(head_dim_k, dtype=torch.float32).unsqueeze(0))

    def initial_state(self, device):
        S0 = torch.zeros((self.num_heads, self.head_dim_v, self.head_dim_k), dtype=torch.float32, device=device)
        C0 = torch.zeros((self.num_heads, self.head_dim_k, self.head_dim_k), dtype=torch.float32, device=device)
        P0 = self.eye_k.to(device=device).expand(self.num_heads, -1, -1).clone()
        return S0, C0, P0

    def encode_keys(self, obs_flat: torch.Tensor) -> torch.Tensor:
        k = self.key_net(obs_flat).view(-1, self.num_heads, self.head_dim_k)
        return F.normalize(k, p=2, dim=-1)

    def encode_queries(self, obs_flat: torch.Tensor) -> torch.Tensor:
        q = self.query_net(obs_flat).view(-1, self.num_heads, self.head_dim_k)
        return F.normalize(q, p=2, dim=-1)

    def read(self, obs_flat: torch.Tensor, S: torch.Tensor, P: torch.Tensor):
        q = self.encode_queries(obs_flat)  # (B, H, dk)
        m_val = torch.einsum("hvk,bhk->bhv", S, q).reshape(obs_flat.shape[0], self.num_heads * self.head_dim_v)
        if not self.use_uncertainty:
            return m_val, m_val, None
        u = torch.einsum("bhk,hkj,bhj->bh", q, P, q).clamp(min=1e-6)
        log_u = torch.log(u + 1e-4)
        return torch.cat((m_val, log_u), dim=-1), m_val, u

    def step_batch(
        self,
        S_prev: torch.Tensor,
        C_prev: torch.Tensor,
        obs_tn: torch.Tensor,
        a_native_tn: torch.Tensor,
        mu_tn: torch.Tensor,
        log_std_tn: torch.Tensor,
        adv_tn: torch.Tensor,
        age_norm_tn: torch.Tensor,
        valid_tn: torch.Tensor,
        ep_ids_tn: torch.Tensor,
    ):
        """Permutation-symmetric Batch-Symmetric KDA update from strictly outcome-only V."""
        T, N, _ = obs_tn.shape
        L = T * N
        H, dk, dv = self.num_heads, self.head_dim_k, self.head_dim_v

        # Pure zero-mean batch-outcome features (no obs, no mu, no age_norm!)
        sigma_tn = torch.exp(log_std_tn).clamp(min=1e-4)
        z_tn = ((a_native_tn - mu_tn) / sigma_tn).clamp(-5.0, 5.0)
        adv_u = adv_tn.unsqueeze(-1)
        grad_mu_sig = torch.tanh(0.5 * z_tn * adv_u)
        grad_var_sig = torch.tanh(0.25 * (z_tn * z_tn - 1.0) * adv_u)
        adv_sig = torch.tanh(0.5 * adv_u)
        x_out = torch.cat((z_tn, grad_mu_sig, grad_var_sig, adv_sig), dim=-1)  # (T, N, 3*act_dim + 1)

        # Strictly zero-preserving value encoder (0 input -> 0 output -> zero static shortcut!)
        h0 = F.silu(self.val_in(x_out))
        h_conv = self.temp_conv(h0, ep_ids_tn, valid_tn)
        u_tnc = F.silu(soft_rms_squash(h_conv))

        u_flat = u_tnc.reshape(L, self.encoder_dim)
        obs_flat = obs_tn.reshape(L, self.obs_dim)
        valid_flat = valid_tn.reshape(L)

        v_denom = valid_flat.sum().clamp(min=1.0)
        u_mean = (u_flat * valid_flat.unsqueeze(-1)).sum(dim=0) / v_denom
        u_var = (((u_flat - u_mean) ** 2) * valid_flat.unsqueeze(-1)).sum(dim=0) / v_denom
        c_b = torch.cat((u_mean, torch.sqrt(u_var + 1e-6)), dim=0)

        a_b = torch.sigmoid(self.forget_proj(c_b).view(H, dk) + self.forget_bias)
        lambda_b = F.softplus(self.lambda_proj(c_b) + self.lambda_bias) + self.lambda_floor

        K = self.encode_keys(obs_flat)  # (L, H, dk)
        V_raw = self.val_proj(u_flat).view(L, H, dv)
        V = soft_rms_squash(V_raw)
        if self.anchor_values:
            anchor_sig = torch.cat(
                (grad_mu_sig.reshape(L, self.act_dim), grad_var_sig.reshape(L, self.act_dim)), dim=-1
            )
            d_a = 2 * self.act_dim
            V = torch.cat((V[:, :, :d_a] + anchor_sig.unsqueeze(1), V[:, :, d_a:]), dim=-1)

        # Outcome-only salience gate
        x_sal = torch.cat(
            (x_out.reshape(L, -1), (z_tn * z_tn - 1.0).reshape(L, self.act_dim), adv_tn.abs().reshape(L, 1)),
            dim=-1,
        )
        beta = F.softplus(self.beta_net(x_sal)) * valid_flat.unsqueeze(-1)
        w = (float(dk) * beta) / (beta.sum(dim=0, keepdim=True) + self.salience_tau)

        K_h = K.permute(1, 0, 2).float()
        V_h = V.permute(1, 0, 2).float()
        w_h = w.permute(1, 0).float()
        Kw = K_h * w_h.unsqueeze(-1)

        G_b = torch.bmm(K_h.transpose(1, 2), Kw)
        M_b = torch.bmm(V_h.transpose(1, 2), Kw)

        S_bar = S_prev.float() * a_b.float()[:, None, :]
        lam = lambda_b.float()[:, None, None]
        A_mat = lam * self.eye_k + G_b
        RHS = lam * S_bar + M_b
        L_chol = torch.linalg.cholesky(A_mat)
        S_next = torch.cholesky_solve(RHS.transpose(-1, -2), L_chol).transpose(-1, -2)

        with torch.no_grad():
            a_det = a_b.detach().float()
            C_next = C_prev.detach().float() * (a_det[:, :, None] * a_det[:, None, :]) + G_b.detach()
            A_prec = lam.detach() * self.eye_k + C_next
            L_prec = torch.linalg.cholesky(A_prec)
            P_next = torch.cholesky_solve(self.eye_k.expand(H, -1, -1), L_prec)

        stats = (a_b.detach(), lambda_b.detach(), beta.detach())
        return S_next, C_next, P_next, stats


class SoftMemoryResidualActor(nn.Module):
    """ResidualMLP with zero-preserving soft-L2 memory injection (never amplifies small noise)."""

    def __init__(self, observation_dim: int, output_dim: int, read_dim: int, output_std: float, mem_gate_init: float = 0.05):
        super().__init__()

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))
        self.mem_proj = layer_init(nn.Linear(read_dim, 64, bias=False), std=1.0)
        self.mem_gate = nn.Parameter(torch.tensor(float(mem_gate_init)))

    def forward(self, x: torch.Tensor, mem_feat: torch.Tensor | None = None, has_memory: float = 1.0):
        h = F.normalize(self.first(x), p=2, dim=-1)
        if mem_feat is not None and has_memory != 0.0:
            m_dir = soft_l2_squash(self.mem_proj(mem_feat))
            h_in = F.normalize(h + (has_memory * torch.tanh(self.mem_gate)) * m_dir, p=2, dim=-1)
        else:
            h_in = h
        branch = F.normalize(self.second(8.0 * h_in), p=2, dim=-1)
        return self.readout_gain * self.head(8.0 * F.normalize(h_in + branch, p=2, dim=-1))


class SoftMemoryResidualHostMirror:
    """Fast FP32 host mirror matching SoftMemoryResidualActor + OutcomeOnlySymKDAMemory."""

    def __init__(self, agent, num_envs: int):
        self.agent = agent
        self.num_envs = num_envs
        self.first = make_host_mirror(agent.actor.first, num_envs)
        self.second = make_host_mirror(agent.actor.second, num_envs)
        self.head = make_host_mirror(agent.actor.head, num_envs)
        self.hidden = np.empty((num_envs, 64), dtype=np.float32)
        self.branch = np.empty_like(self.hidden)
        self.squared = np.empty_like(self.hidden)
        self.norm = np.empty((num_envs, 1), dtype=np.float32)
        self.readout_gain = np.empty(agent.actor.readout_gain.numel(), dtype=np.float32)

        mem = agent.memory
        self.H = mem.num_heads
        self.dk = mem.head_dim_k
        self.dv = mem.head_dim_v
        self.use_uncertainty = mem.use_uncertainty
        self.q_w1 = np.empty_like(mem.query_net[0].weight.detach().cpu().numpy().T)
        self.q_b1 = np.empty_like(mem.query_net[0].bias.detach().cpu().numpy())
        self.q_w2 = np.empty_like(mem.query_net[2].weight.detach().cpu().numpy().T)
        self.q_b2 = np.empty_like(mem.query_net[2].bias.detach().cpu().numpy())
        self.mem_proj_w = np.empty_like(agent.actor.mem_proj.weight.detach().cpu().numpy().T)
        self.mem_gate_val = np.float32(0.0)
        self.has_memory = False
        self.S = np.zeros((self.H, self.dv, self.dk), dtype=np.float32)
        self.S_T = np.zeros((self.H, self.dk, self.dv), dtype=np.float32)
        self.P = np.broadcast_to(np.eye(self.dk, dtype=np.float32), (self.H, self.dk, self.dk)).copy()
        self.refresh(None, None, has_memory=False)

    def refresh(self, S_t, P_t, has_memory: bool):
        self.first.refresh()
        self.second.refresh()
        self.head.refresh()
        np.copyto(self.readout_gain, self.agent.actor.readout_gain.detach().cpu().numpy())
        mem = self.agent.memory
        np.copyto(self.q_w1, mem.query_net[0].weight.detach().cpu().numpy().T)
        np.copyto(self.q_b1, mem.query_net[0].bias.detach().cpu().numpy())
        np.copyto(self.q_w2, mem.query_net[2].weight.detach().cpu().numpy().T)
        np.copyto(self.q_b2, mem.query_net[2].bias.detach().cpu().numpy())
        np.copyto(self.mem_proj_w, self.agent.actor.mem_proj.weight.detach().cpu().numpy().T)
        self.mem_gate_val = np.float32(math.tanh(float(self.agent.actor.mem_gate.detach().item())))
        self.has_memory = bool(has_memory)
        if S_t is not None:
            np.copyto(self.S, S_t.detach().cpu().numpy())
            np.copyto(self.S_T, np.ascontiguousarray(self.S.transpose(0, 2, 1)))
        if P_t is not None:
            np.copyto(self.P, np.ascontiguousarray(P_t.detach().cpu().numpy()))

    def _normalize_rows(self, values):
        np.multiply(values, values, out=self.squared)
        np.sum(self.squared, axis=1, keepdims=True, out=self.norm)
        np.sqrt(self.norm, out=self.norm)
        np.maximum(self.norm, np.float32(1e-12), out=self.norm)
        np.divide(values, self.norm, out=values)

    def _query_and_project(self, obs_np):
        z = obs_np @ self.q_w1 + self.q_b1
        z = z * (1.0 / (1.0 + np.exp(-np.clip(z, np.float32(-80.0), np.float32(80.0)), dtype=np.float32)))
        q = (z @ self.q_w2 + self.q_b2).reshape(obs_np.shape[0], self.H, self.dk)
        qn = np.maximum(np.sqrt(np.sum(q * q, axis=-1, keepdims=True)), np.float32(1e-12))
        q = q / qn
        q_h = np.transpose(q, (1, 0, 2))
        m_val = np.matmul(q_h, self.S_T).transpose(1, 0, 2).reshape(obs_np.shape[0], self.H * self.dv)
        if self.use_uncertainty:
            u = np.maximum(np.sum(q_h * np.matmul(q_h, self.P), axis=-1).T, np.float32(1e-6))
            log_u = np.log(u + np.float32(1e-4))
            feat = np.concatenate((m_val, log_u), axis=-1)
        else:
            feat = m_val
        m = feat @ self.mem_proj_w
        mn = np.sqrt(np.sum(m * m, axis=-1, keepdims=True) + np.float32(1.0))
        return m / mn

    def __call__(self, observations):
        np.copyto(self.hidden, self.first(observations))
        self._normalize_rows(self.hidden)
        if self.has_memory:
            m_dir = self._query_and_project(observations)
            self.hidden += self.mem_gate_val * m_dir
            self._normalize_rows(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.branch)
        np.copyto(self.branch, self.second(self.branch))
        self._normalize_rows(self.branch)
        np.add(self.hidden, self.branch, out=self.hidden)
        self._normalize_rows(self.hidden)
        np.multiply(self.hidden, np.float32(8.0), out=self.hidden)
        output = self.head(self.hidden)
        np.multiply(output, self.readout_gain, out=output)
        return output


class OutcomeSymKDAGRPOAgent(nn.Module):
    def __init__(self, envs, args: Args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("Beta GRPO requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        self.register_buffer("log_action_scale", self.action_scale.log())

        self.memory = OutcomeOnlySymKDAMemory(
            obs_dim=self.obs_dim,
            act_dim=self.action_dim,
            num_heads=args.mem_heads,
            head_dim_k=args.mem_dk,
            head_dim_v=args.mem_dv,
            encoder_dim=args.mem_encoder_dim,
            use_uncertainty=args.use_uncertainty,
            anchor_values=args.anchor_values,
            forget_bias_init=args.forget_bias_init,
            lambda_floor=args.lambda_floor,
            salience_tau=args.salience_tau,
        )
        self.actor = SoftMemoryResidualActor(
            observation_dim=self.obs_dim,
            output_dim=2 * self.action_dim,
            read_dim=self.memory.read_dim,
            output_std=0.01,
            mem_gate_init=args.mem_gate_init,
        )

    def actor_trunk_parameters(self):
        return (
            list(self.actor.first.parameters())
            + list(self.actor.second.parameters())
            + list(self.actor.head.parameters())
            + [self.actor.readout_gain]
        )

    def memory_system_parameters(self):
        return (
            list(self.memory.parameters())
            + list(self.actor.mem_proj.parameters())
            + [self.actor.mem_gate]
        )

    @torch.no_grad()
    def normalize_matrices(self):
        for stage in (self.actor.first, self.actor.second):
            branch = stage[0]
            for weight, dim in ((branch.gate.weight, 1),
                                (branch.up.weight, 1),
                                (branch.down.weight, 0)):
                weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
        weight = self.actor.head[0].weight
        weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_policy_logits(self, x: torch.Tensor, S: torch.Tensor, P: torch.Tensor, has_memory: float = 1.0):
        if has_memory == 0.0:
            return self.actor(x, None, 0.0), None, None
        mem_feat, m_val, u = self.memory.read(x, S, P)
        logits = self.actor(x, mem_feat, has_memory)
        return logits, m_val, u

    def get_policy(self, x: torch.Tensor, S: torch.Tensor, P: torch.Tensor, has_memory: float = 1.0):
        logits, m_val, u = self.get_policy_logits(x, S, P, has_memory)
        alpha, beta = (F.softplus(logits) + 1.0).chunk(2, dim=-1)
        return alpha, beta, m_val, u

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)


def unroll_outcome_memory_span(memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm: BatchSnapshotObsNorm, step_fn=None):
    S, C, P = S_anchor, C_anchor, P_anchor
    last_stats = None
    fn = memory.step_batch if step_fn is None else step_fn
    for rec in ring_buf:
        obs_tn = obs_norm.transform_torch(rec["raw_obs"])
        S, C, P, last_stats = fn(
            S, C, obs_tn, rec["a_native"], rec["mu"], rec["log_std"],
            rec["adv"], rec["age_norm"], rec["valid"], rec["ep_ids"],
        )
    return S, C, P, last_stats


def outcome_symkda_grpo_loss(
    agent: OutcomeSymKDAGRPOAgent,
    observations,
    native_actions,
    old_logprobs,
    log_r_lower,
    log_r_upper,
    advantages,
    valid_mask,
    aux_target,
    S,
    P,
    has_memory: float,
    args: Args,
):
    alpha, beta, m_val, _u = agent.get_policy(observations, S, P, has_memory)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    clipped_ratio = torch.clamp(logratio, log_r_lower, log_r_upper).exp()

    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * clipped_ratio
    per_sample_pg = torch.max(pg_loss1, pg_loss2)

    denom = valid_mask.sum().clamp(min=1.0)
    pg_loss = (per_sample_pg * valid_mask).sum() / denom
    entropy_loss = (entropy * valid_mask).sum() / denom

    if args.aux_coef > 0.0 and m_val is not None:
        pred = agent.memory.aux_head(m_val)
        aux_mse = (((pred - aux_target) ** 2).mean(dim=-1) * valid_mask).sum() / denom
    else:
        aux_mse = torch.zeros((), dtype=torch.float32, device=observations.device)

    loss = pg_loss - args.ent_coef * entropy_loss + args.aux_coef * aux_mse

    with torch.no_grad():
        old_approx_kl = ((-logratio) * valid_mask).sum() / denom
        approx_kl = (((ratio - 1.0) - logratio) * valid_mask).sum() / denom
        clipped = ((logratio < log_r_lower) | (logratio > log_r_upper)).float()
        clipfrac = (clipped * valid_mask).sum() / denom
        upper_clipfrac = ((logratio > log_r_upper).float() * valid_mask).sum() / denom
    metrics = torch.stack((
        pg_loss.detach(), entropy_loss.detach(), old_approx_kl,
        approx_kl, clipfrac, upper_clipfrac, aux_mse.detach(),
    ))
    return loss, metrics


def validate_args(args: Args) -> Args:
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.span_len <= 0 or args.writer_epochs < 0:
        raise ValueError("span_len must be > 0 and writer_epochs >= 0")
    if args.clip_mode not in {"ripo_upper", "ripo_sym", "asymclip"}:
        raise ValueError("clip_mode must be ripo_upper, ripo_sym, or asymclip")
    if not (0.0 < args.gamma <= 1.0):
        raise ValueError("gamma must be in (0, 1]")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0:
        raise ValueError("num_minibatches cannot exceed batch_size")
    if not args.cuda:
        raise ValueError("CUDA is required")
    if args.env_id == "HalfCheetah-v4" and args.num_steps < episode_horizon(args.env_id):
        raise ValueError("HalfCheetah-v4 full-MC MS-GRPO requires num_steps >= episode horizon (1000)")
    return args


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic,
                      matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id)
    warmup_transitions = args.num_envs * horizon
    args.num_iterations = (args.total_timesteps - warmup_transitions) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover obs warmup and at least one rollout")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = OutcomeSymKDAGRPOAgent(envs, args).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()

        actor_parameters = tuple(agent.actor_trunk_parameters())
        memory_parameters = tuple(agent.memory_system_parameters())
        optimizer = optim.Adam(
            [
                {"params": actor_parameters, "lr": args.learning_rate},
                {"params": memory_parameters, "lr": args.memory_lr},
            ],
            eps=1e-5,
            fused=True,
        )

        step_memory_fn = agent.memory.step_batch
        if args.compile:
            step_memory_fn = torch.compile(step_memory_fn, fullgraph=False, dynamic=False,
                                           options={"triton.cudagraphs": False})

        def loss_fn_mem(obs, nat, old_lp, lo, hi, adv, valid, aux_tgt, S, P):
            return outcome_symkda_grpo_loss(agent, obs, nat, old_lp, lo, hi, adv, valid, aux_tgt, S, P, 1.0, args)

        def loss_fn_nomem(obs, nat, old_lp, lo, hi, adv, valid, aux_tgt, S, P):
            return outcome_symkda_grpo_loss(agent, obs, nat, old_lp, lo, hi, adv, valid, aux_tgt, S, P, 0.0, args)

        if args.compile:
            loss_fn_mem_frozen = torch.compile(loss_fn_mem, mode=args.compile_mode, fullgraph=True, dynamic=False)
            loss_fn_nomem_compiled = torch.compile(loss_fn_nomem, mode=args.compile_mode, fullgraph=True, dynamic=False)
        else:
            loss_fn_mem_frozen = loss_fn_mem
            loss_fn_nomem_compiled = loss_fn_nomem

        obs_shape = envs.single_observation_space.shape
        host_actor = SoftMemoryResidualHostMirror(agent, args.num_envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device,
            non_blocking=args.non_blocking_transfers,
            fields={"raw_observations": obs_shape, "native_actions": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        obs_norm = BatchSnapshotObsNorm(args.num_envs, obs_shape, device)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 7), device=device)
        grad_norms = torch.empty((max_updates, 2), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()

        raw_obs, _ = envs.reset(seed=args.seed)
        warm_obs = obs_norm.warmup_step(raw_obs)
        for _ in range(horizon):
            _, warm_action = act(warm_obs)
            raw_obs, _, terms, truncs, infos = envs.step(warm_action)
            warm_obs = obs_norm.warmup_step(raw_obs, terms, truncs, infos)
        obs_norm.snapshot()
        global_step = warmup_transitions
        raw_next_obs, _ = envs.reset(seed=args.seed + 1)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        fixed_horizon_sync = args.env_id == "HalfCheetah-v4" and args.num_steps == horizon
        S_anchor, C_anchor, P_anchor = agent.memory.initial_state(device)
        ring_buf = deque()
        zero_scalar = torch.zeros((), dtype=torch.float32, device=device)

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                optimizer.param_groups[0]["lr"] = frac * args.learning_rate
                optimizer.param_groups[1]["lr"] = frac * args.memory_lr

            has_mem = len(ring_buf) > 0
            with timer.span("mem_unroll"), torch.no_grad():
                if has_mem:
                    S_rollout, C_rollout, P_rollout, _ = unroll_outcome_memory_span(
                        agent.memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm, step_fn=step_memory_fn
                    )
                else:
                    S_rollout, C_rollout, P_rollout = S_anchor, C_anchor, P_anchor
            host_actor.refresh(S_rollout, P_rollout, has_memory=has_mem)

            if not fixed_horizon_sync and iteration > 1:
                raw_next_obs, _ = envs.reset(seed=args.seed + iteration)

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    raw_step = raw_next_obs
                    obs_step = obs_norm.transform_np(raw_step)
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    transfer.push(step, raw_reward, terms, truncs, raw_observations=raw_step, native_actions=native)
                global_step += args.num_envs
                for info in infos.get("final_info", ()):
                    if info and "episode" in info:
                        episode_return = float(info["episode"]["r"])
                        print(f"global_step={global_step}, episodic_return={episode_return}")
                        writer.add_scalar("charts/episodic_return", episode_return, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            with timer.span("mc_adv"), torch.no_grad():
                batch = transfer.upload()
                raw_obs_tn = batch.fields["raw_observations"].clone()
                native_tn = batch.fields["native_actions"].clone()
                b_obs = obs_norm.transform_torch(raw_obs_tn.flatten(0, 1))
                b_native = native_tn.flatten(0, 1)
                if has_mem:
                    b_alpha, b_beta, b_mval, b_u = agent.get_policy(b_obs, S_rollout, P_rollout, 1.0)
                    b_logprobs = agent.action_logprob(b_alpha, b_beta, b_native)
                    a0, b0, _, _ = agent.get_policy(b_obs, S_anchor, P_anchor, 0.0)
                    ablation_kl = beta_kl_mean(b_alpha, b_beta, a0, b0)
                    read_norm = torch.linalg.vector_norm(b_mval, dim=-1).mean()
                else:
                    b_alpha, b_beta, _, _ = agent.get_policy(b_obs, S_anchor, P_anchor, 0.0)
                    b_logprobs = agent.action_logprob(b_alpha, b_beta, b_native)
                    b_u = None
                    ablation_kl = zero_scalar
                    read_norm = zero_scalar

                b_log_r_lower, b_log_r_upper = compute_clip_bounds(b_alpha, b_beta, b_native, args)
                advantages, returns, valid_mask, ep_ages = compute_mc_rloo_advantages(
                    batch.rewards, batch.terminations, batch.truncations,
                    gamma=args.gamma, trajectory_level_adv=args.trajectory_level_adv,
                )
                done_tn = (batch.terminations > 0.5) | (batch.truncations > 0.5)
                ep_ids_tn = compute_episode_ids(done_tn)
                age_norm_tn = ep_ages.float() / float(horizon)
                mu_tn, log_std_tn = beta_mean_and_log_std(
                    b_alpha.view(args.num_steps, args.num_envs, agent.action_dim),
                    b_beta.view(args.num_steps, args.num_envs, agent.action_dim),
                )
                b_advantages = advantages.flatten().clone()
                b_valid = valid_mask.flatten().clone()
                sigma_flat = torch.exp(log_std_tn.flatten(0, 1)).clamp(min=1e-4)
                z_flat = ((b_native - mu_tn.flatten(0, 1)) / sigma_flat).clamp(-5.0, 5.0)
                b_aux_target = torch.tanh(0.5 * z_flat * b_advantages.unsqueeze(-1))

                valid_frac = b_valid.mean()
                ret_mean = (returns * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
                if b_u is not None:
                    u_mean_sample = b_u.mean(dim=-1)
                    b_ent = (Beta(b_alpha, b_beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1)
                    u_mean_val = (u_mean_sample * b_valid).sum() / b_valid.sum().clamp(min=1.0)
                    u_ent_corr = pearson_corr(u_mean_sample, b_ent, b_valid)
                else:
                    u_mean_val = zero_scalar
                    u_ent_corr = zero_scalar

            updates = 0
            S_frozen, P_frozen = S_rollout, P_rollout
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    train_writer = has_mem and (epoch < args.writer_epochs)
                    if has_mem and args.writer_epochs > 0 and epoch == args.writer_epochs:
                        with torch.no_grad():
                            S_frozen, _, P_frozen, _ = unroll_outcome_memory_span(
                                agent.memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm, step_fn=step_memory_fn
                            )
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if train_writer:
                            S_cur, _, P_cur, _ = unroll_outcome_memory_span(
                                agent.memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm, step_fn=step_memory_fn
                            )
                            loss, metrics = loss_fn_mem(
                                b_obs[indices], b_native[indices], b_logprobs[indices],
                                b_log_r_lower[indices], b_log_r_upper[indices],
                                b_advantages[indices], b_valid[indices], b_aux_target[indices],
                                S_cur, P_cur,
                            )
                        else:
                            if args.compile:
                                torch.compiler.cudagraph_mark_step_begin()
                            fn = loss_fn_mem_frozen if has_mem else loss_fn_nomem_compiled
                            loss, metrics = fn(
                                b_obs[indices], b_native[indices], b_logprobs[indices],
                                b_log_r_lower[indices], b_log_r_upper[indices],
                                b_advantages[indices], b_valid[indices], b_aux_target[indices],
                                S_frozen, P_frozen,
                            )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(actor_parameters, args.max_grad_norm, foreach=True)
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(memory_parameters, args.max_grad_norm, foreach=True)
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 3] > args.target_kl:
                        break

            with timer.span("mem_commit"), torch.no_grad():
                if has_mem:
                    S_before, C_before, P_before, _ = unroll_outcome_memory_span(
                        agent.memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm, step_fn=step_memory_fn
                    )
                    a_pre, b_pre, _, _ = agent.get_policy(b_obs, S_before, P_before, 1.0)
                else:
                    S_before, C_before, P_before = S_anchor, C_anchor, P_anchor
                    a_pre, b_pre, _, _ = agent.get_policy(b_obs, S_anchor, P_anchor, 0.0)
                cur_rec = {
                    "raw_obs": raw_obs_tn,
                    "a_native": native_tn,
                    "mu": mu_tn,
                    "log_std": log_std_tn,
                    "adv": advantages.clone(),
                    "age_norm": age_norm_tn,
                    "valid": valid_mask.clone(),
                    "ep_ids": ep_ids_tn,
                }
                S_after, _, P_after, push_stats = step_memory_fn(
                    S_before, C_before,
                    obs_norm.transform_torch(raw_obs_tn),
                    cur_rec["a_native"], cur_rec["mu"], cur_rec["log_std"],
                    cur_rec["adv"], cur_rec["age_norm"], cur_rec["valid"], cur_rec["ep_ids"],
                )
                a_post, b_post, _, _ = agent.get_policy(b_obs, S_after, P_after, 1.0)
                inter_batch_kl = beta_kl_mean(a_pre, b_pre, a_post, b_post)
                a_b_stat, lam_stat, beta_stat = push_stats
                beta_mean_step = beta_stat.mean(dim=-1)
                beta_adv_corr = pearson_corr(beta_mean_step, b_advantages, b_valid)
                beta_abs_adv_corr = pearson_corr(beta_mean_step, b_advantages.abs(), b_valid)
                state_norm = torch.linalg.vector_norm(S_after)
                ring_buf.append(cur_rec)

            obs_norm.commit_batch(transfer._host_extra["raw_observations"])
            obs_norm.snapshot()

            if len(ring_buf) > args.span_len:
                with timer.span("mem_commit"), torch.no_grad():
                    oldest = ring_buf.popleft()
                    S_anchor, C_anchor, P_anchor, _ = step_memory_fn(
                        S_anchor, C_anchor,
                        obs_norm.transform_torch(oldest["raw_obs"]),
                        oldest["a_native"], oldest["mu"], oldest["log_std"],
                        oldest["adv"], oldest["age_norm"], oldest["valid"], oldest["ep_ids"],
                    )
                    S_anchor, C_anchor, P_anchor = S_anchor.detach(), C_anchor.detach(), P_anchor.detach()

            last = update_metrics[updates - 1]
            logged = gather_metrics({
                "losses/policy_loss": last[0],
                "losses/entropy": last[1],
                "losses/old_approx_kl": last[2],
                "losses/approx_kl": last[3],
                "losses/clipfrac": update_metrics[:updates, 4].mean(),
                "losses/upper_clipfrac": update_metrics[:updates, 5].mean(),
                "losses/aux_mse": update_metrics[:updates, 6].mean(),
                "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                "grad/memory_preclip_norm": grad_norms[:updates, 1].mean(),
                "mc/valid_frac": valid_frac,
                "mc/return_mean": ret_mean,
                "mem/ablation_kl": ablation_kl,
                "mem/inter_batch_kl": inter_batch_kl,
                "mem/read_norm": read_norm,
                "mem/state_norm": state_norm,
                "mem/mem_gate": torch.tanh(agent.actor.mem_gate.detach()),
                "mem/forget_gate_mean": a_b_stat.mean(),
                "mem/forget_gate_std": a_b_stat.std(unbiased=False),
                "mem/lambda_mean": lam_stat.mean(),
                "mem/beta_mean": beta_stat.mean(),
                "mem/beta_adv_corr": beta_adv_corr,
                "mem/beta_abs_adv_corr": beta_abs_adv_corr,
                "mem/u_mean": u_mean_val,
                "mem/u_entropy_corr": u_ent_corr,
            })
            if any(not np.isfinite(value) for value in logged.values()):
                raise FloatingPointError("nonfinite MS-GRPO v2 learner metrics")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
            interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
    finally:
        resources.close()


if __name__ == "__main__":
    main()
