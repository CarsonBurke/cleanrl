# Multi-Span-Batch GRPO with Batch-Symmetric KDA Memory (Stage 2 of cleanrl/msgrpo/FAMILY.md).
#
# Premise: Equipping a critic-free GRPO policy with a persistent inter-batch recurrent
# associative memory S_b in R^{H x d_v x d_k} updated from prior batches' rollout outcomes
# (obs, action, mu, log_sigma, action - mu, advantage, episode_age) enables faster
# state-local adaptation and targeted exploration without per-step RNN overhead.
#
# Key mechanisms:
# - Exact Batch-Symmetric KDA (Anchored Ridge Delta Rule): permutation-invariant across all
#   16 parallel environments, reduces algebraically to Gated DeltaNet / KDA for L=1,
#   strictly bounded transition eigenvalues in (0, 1], <0.1ms on RTX 5090 at full 16k
#   step resolution (preserving HalfCheetah gait-phase key precision).
# - Spectrally-normalized salience weights w = d_k * beta / (sum(beta) + tau) so eig_avg(G_b) ~ 1.
# - Free inter-batch epistemic uncertainty u_b(s) = q(s)^T (lambda_b I + C_b)^{-1} q(s)
#   from the same decayed key precision matrix C_b, informing targeted exploration.
# - Read-only during rollout (mirrored on CPU in MemoryResidualHostMirror for zero GPU syncs);
#   Multi-Span BPTT across an M=4 raw-obs GPU ring buffer with batch-snapshot PooledObsNorm
#   guaranteeing exact epoch-0 ratio == 1.0000 and zero intra-span coordinate drift.
# - Decoupled writer cadence (writer_epochs=2) and separate actor/memory grad clipping (sepclip).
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
    NATIVE_TASKS,
    SAMPLE_EPS,
    compute_clip_bounds,
    compute_mc_rloo_advantages,
    layer_init,
    make_training_env,
)
from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.ppo_loop import device_minibatches, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
from cleanrl.shared.staggered_envs import episode_horizon
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str | None = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""

    # GRPO / RL arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 0.0024
    """actor learning rate"""
    memory_lr: float = 0.0012
    """memory writer/reader learning rate"""
    num_envs: int = 16
    """the number of parallel environments"""
    num_steps: int = 1000
    """the number of steps per rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing"""
    gamma: float = 0.99
    """discount factor for full Monte Carlo returns (1.0 = undiscounted full MC)"""
    trajectory_level_adv: bool = False
    """if True, use flat episode return R_e instead of causal reward-to-go G_{e,t}"""
    num_minibatches: int = 1
    """the number of mini-batches"""
    update_epochs: int = 10
    """total policy update epochs per batch"""
    writer_epochs: int = 2
    """number of initial epochs per batch that backprop through multi-span memory BPTT"""
    clip_mode: str = "ripo_upper"
    """policy clip mode: ripo_upper | ripo_sym | asymclip"""
    isometric_rms: float = 0.3
    """RMS per-sample RIPO log-ratio bound"""
    ripo_max_ratio: float = 1.6
    """hard cap on upper RIPO ratio"""
    clip_coef: float = 0.2
    """lower policy ratio clipping coefficient"""
    clip_coef_upper: float = 0.28
    """upper policy ratio clipping coefficient (when clip_mode == asymclip)"""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    max_grad_norm: float = 0.5
    """max grad norm applied separately to actor and memory modules (sepclip)"""
    target_kl: float | None = None
    """optional target KL early-stop threshold"""

    # Inter-batch SymKDA memory arguments
    span_len: int = 4
    """number of past batches kept in the multi-span BPTT ring buffer"""
    mem_heads: int = 4
    """number of KDA memory heads H"""
    mem_dk: int = 32
    """key/query dimension per head"""
    mem_dv: int = 32
    """value dimension per head"""
    mem_encoder_dim: int = 128
    """hidden width of the per-step temporal batch encoder"""
    use_uncertainty: bool = True
    """append free epistemic uncertainty log(q^T P_b q + eps) to memory readout"""
    anchor_values: bool = False
    """structurally anchor first act_dim value channels per head to tanh((a - mu) * A)"""
    aux_coef: float = 0.0
    """optional out-of-sample cross-batch aux MSE weight predicting tanh((a - mu) * A) from S_b @ q"""
    forget_bias_init: float = 1.5
    """initial logit bias for channel-wise KDA retention gate (~0.82 at 1.5)"""
    lambda_floor: float = 1e-2
    """minimum ridge anchor precision for Cholesky conditioning"""
    salience_tau: float = 1e-2
    """pseudocount in spectral salience normalization w = d_k * beta / (sum(beta) + tau)"""
    mem_gate_init: float = 0.02
    """initial mem_gate value (exact 0 on batch 1 via has_memory=0; smooth nonzero grad on batch 2)"""

    # Execution controls
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False

    # runtime-computed
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def beta_mean_and_log_std(alpha: torch.Tensor, beta: torch.Tensor):
    """Exact Beta mean and log-std in native (0, 1) action coordinates."""
    ab = alpha + beta
    mu = alpha / ab
    var = (alpha * beta) / (ab * ab * (ab + 1.0))
    log_std = 0.5 * torch.log(var.clamp(min=1e-12))
    return mu, log_std


def compute_episode_ids(done_tn: torch.Tensor) -> torch.Tensor:
    """Assign a monotonically increasing episode id per env along time T."""
    T, N = done_tn.shape
    if T <= 1:
        return torch.zeros((T, N), dtype=torch.long, device=done_tn.device)
    shifted = torch.zeros((T, N), dtype=torch.long, device=done_tn.device)
    shifted[1:] = (done_tn[:-1] > 0.5).long()
    return torch.cumsum(shifted, dim=0)


class EpisodeMaskedDepthwiseConv1d(nn.Module):
    """5-tap depthwise temporal Conv1D masked strictly within each episode segment."""

    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        self.channels = channels
        self.kernel_size = kernel_size
        self.radius = kernel_size // 2
        self.weight = nn.Parameter(torch.empty(kernel_size, channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(kernel_size))
        with torch.no_grad():
            self.weight[self.radius].add_(0.5)

    def forward(self, x_tnc: torch.Tensor, ep_ids_tn: torch.Tensor, valid_tn: torch.Tensor) -> torch.Tensor:
        """x_tnc: (T, N, C), ep_ids_tn: (T, N) long, valid_tn: (T, N) float."""
        T, N, C = x_tnc.shape
        out = x_tnc * self.weight[self.radius] + self.bias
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


class BatchSymKDAMemory(nn.Module):
    """Exact permutation-symmetric Batch-Symmetric KDA (Anchored Ridge Delta Rule) memory."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        num_heads: int = 4,
        head_dim_k: int = 32,
        head_dim_v: int = 32,
        encoder_dim: int = 128,
        use_uncertainty: bool = True,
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

        if self.anchor_values and self.act_dim > self.head_dim_v:
            raise ValueError("anchor_values requires head_dim_v >= act_dim")

        # Raw step feature vector: obs + a_native + mu + log_std + (a - mu) + adv + age_norm
        d_step = obs_dim + 4 * act_dim + 2
        self.step_ln = nn.LayerNorm(d_step)
        self.step_in = layer_init(nn.Linear(d_step, encoder_dim), std=math.sqrt(2.0))
        self.temp_conv = EpisodeMaskedDepthwiseConv1d(encoder_dim, kernel_size=5)
        self.conv_ln = nn.LayerNorm(encoder_dim)

        # Nonlinear 2-layer state-addressed key & query encoders (avoids rank <= obs_dim bottleneck)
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
        # Initialize query close to key so initial associative lookup aligns on state similarity.
        with torch.no_grad():
            for qp, kp in zip(self.query_net.parameters(), self.key_net.parameters()):
                qp.copy_(kp)

        self.val_proj = layer_init(nn.Linear(encoder_dim, num_heads * head_dim_v), std=1.0)
        self.val_ln = nn.LayerNorm(head_dim_v)
        self.beta_proj = layer_init(nn.Linear(encoder_dim, num_heads), std=0.1, bias_const=0.0)

        # Batch-summary conditioned KDA channel-wise forget gate & ridge anchor precision
        self.forget_proj = layer_init(nn.Linear(2 * encoder_dim, num_heads * head_dim_k), std=0.05, bias_const=0.0)
        self.forget_bias = nn.Parameter(torch.full((num_heads, head_dim_k), float(forget_bias_init)))
        self.lambda_proj = layer_init(nn.Linear(2 * encoder_dim, num_heads), std=0.05, bias_const=0.0)
        self.lambda_bias = nn.Parameter(torch.zeros(num_heads))

        # Optional dense out-of-sample aux head predicting tanh((a - mu) * A) from memory read
        read_dim = num_heads * head_dim_v + (num_heads if use_uncertainty else 0)
        self.read_dim = read_dim
        self.aux_head = layer_init(nn.Linear(num_heads * head_dim_v, act_dim), std=0.1)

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
        """Query read-only memory S (H, d_v, d_k) and inverse precision P (H, d_k, d_k)."""
        q = self.encode_queries(obs_flat)  # (B, H, d_k)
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
        """One permutation-symmetric Batch-Symmetric KDA update from a complete batch."""
        T, N, _ = obs_tn.shape
        L = T * N
        H, dk, dv = self.num_heads, self.head_dim_k, self.head_dim_v

        delta_a_tn = a_native_tn - mu_tn
        x_step = torch.cat(
            (obs_tn, a_native_tn, mu_tn, log_std_tn, delta_a_tn, adv_tn.unsqueeze(-1), age_norm_tn.unsqueeze(-1)),
            dim=-1,
        )
        h0 = F.silu(self.step_in(self.step_ln(x_step)))
        h_conv = self.temp_conv(h0, ep_ids_tn, valid_tn)
        u_tnc = F.silu(self.conv_ln(h_conv))

        u_flat = u_tnc.reshape(L, self.encoder_dim)
        obs_flat = obs_tn.reshape(L, self.obs_dim)
        valid_flat = valid_tn.reshape(L)

        # Masked batch summary c_b for channel-wise KDA forget gate & ridge anchor precision
        v_denom = valid_flat.sum().clamp(min=1.0)
        u_mean = (u_flat * valid_flat.unsqueeze(-1)).sum(dim=0) / v_denom
        u_var = (((u_flat - u_mean) ** 2) * valid_flat.unsqueeze(-1)).sum(dim=0) / v_denom
        c_b = torch.cat((u_mean, torch.sqrt(u_var + 1e-6)), dim=0)

        a_b = torch.sigmoid(self.forget_proj(c_b).view(H, dk) + self.forget_bias)
        lambda_b = F.softplus(self.lambda_proj(c_b) + self.lambda_bias) + self.lambda_floor

        K = self.encode_keys(obs_flat)  # (L, H, dk)
        V = self.val_ln(self.val_proj(u_flat).view(L, H, dv))
        if self.anchor_values:
            anchor_sig = torch.tanh(delta_a_tn.reshape(L, self.act_dim) * adv_tn.reshape(L, 1))
            V = torch.cat((V[:, :, : self.act_dim] + anchor_sig.unsqueeze(1), V[:, :, self.act_dim :]), dim=-1)

        beta = F.softplus(self.beta_proj(u_flat)) * valid_flat.unsqueeze(-1)  # (L, H)
        w = (float(dk) * beta) / (beta.sum(dim=0, keepdim=True) + self.salience_tau)  # (L, H)

        # Batch-Symmetric KDA in FP32
        K_h = K.permute(1, 0, 2).float()  # (H, L, dk)
        V_h = V.permute(1, 0, 2).float()  # (H, L, dv)
        w_h = w.permute(1, 0).float()     # (H, L)
        Kw = K_h * w_h.unsqueeze(-1)

        G_b = torch.bmm(K_h.transpose(1, 2), Kw)  # (H, dk, dk), symmetric PSD
        M_b = torch.bmm(V_h.transpose(1, 2), Kw)  # (H, dv, dk)

        S_bar = S_prev.float() * a_b.float()[:, None, :]
        lam = lambda_b.float()[:, None, None]
        A_mat = lam * self.eye_k + G_b
        RHS = lam * S_bar + M_b
        L_chol = torch.linalg.cholesky(A_mat)
        S_next = torch.cholesky_solve(RHS.transpose(-1, -2), L_chol).transpose(-1, -2)

        # Decayed symmetric key precision C_b and inverse P_b (detached: pure epistemic uncertainty)
        with torch.no_grad():
            a_det = a_b.detach().float()
            C_next = C_prev.detach().float() * (a_det[:, :, None] * a_det[:, None, :]) + G_b.detach()
            A_prec = lam.detach() * self.eye_k + C_next
            L_prec = torch.linalg.cholesky(A_prec)
            P_next = torch.cholesky_solve(self.eye_k.expand(H, -1, -1), L_prec)

        stats = (a_b.detach(), lambda_b.detach(), beta.detach())
        return S_next, C_next, P_next, stats


class MemoryResidualActor(nn.Module):
    """ResidualMLP (sepclip_control) with hypersphere-safe inter-batch memory injection."""

    def __init__(self, observation_dim: int, output_dim: int, read_dim: int, output_std: float, mem_gate_init: float = 0.02):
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
            m = self.mem_proj(mem_feat)
            m_dir = m / torch.sqrt((m * m).sum(dim=-1, keepdim=True) + 1e-6)
            h_in = F.normalize(h + (has_memory * torch.tanh(self.mem_gate)) * m_dir, p=2, dim=-1)
        else:
            h_in = h
        branch = F.normalize(self.second(8.0 * h_in), p=2, dim=-1)
        return self.readout_gain * self.head(8.0 * F.normalize(h_in + branch, p=2, dim=-1))


class MemoryResidualHostMirror:
    """FP32 host-side mirror of MemoryResidualActor + read-only query against frozen (S_b, P_b)."""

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

        # Query MLP & memory readout weights on host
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
        q_h = np.transpose(q, (1, 0, 2))  # (H, B, dk)
        m_val = np.matmul(q_h, self.S_T).transpose(1, 0, 2).reshape(obs_np.shape[0], self.H * self.dv)
        if self.use_uncertainty:
            u = np.maximum(np.sum(q_h * np.matmul(q_h, self.P), axis=-1).T, np.float32(1e-6))
            log_u = np.log(u + np.float32(1e-4))
            feat = np.concatenate((m_val, log_u), axis=-1)
        else:
            feat = m_val
        m = feat @ self.mem_proj_w
        mn = np.sqrt(np.sum(m * m, axis=-1, keepdims=True) + np.float32(1e-6))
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


class SymKDAGRPOAgent(nn.Module):
    def __init__(self, envs, args: Args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("Beta GRPO requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("Beta GRPO requires finite, strictly ordered action bounds")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        self.register_buffer("log_action_scale", self.action_scale.log())

        self.memory = BatchSymKDAMemory(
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
        self.actor = MemoryResidualActor(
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


def unroll_memory_span(memory: BatchSymKDAMemory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm: BatchSnapshotObsNorm, step_fn=None):
    """Differentiably unroll Batch-Symmetric KDA over the stored M-batch raw-obs ring buffer."""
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


def symkda_grpo_loss(
    agent: SymKDAGRPOAgent,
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


def beta_kl_mean(alpha_p, beta_p, alpha_q, beta_q):
    """Mean KL(Beta(p) || Beta(q)) summed over action dims."""
    p = Beta(alpha_p, beta_p, validate_args=False)
    q = Beta(alpha_q, beta_q, validate_args=False)
    return torch.distributions.kl_divergence(p, q).sum(-1).mean()


def pearson_corr(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor):
    w = mask.float()
    denom = w.sum().clamp(min=1.0)
    mx = (x * w).sum() / denom
    my = (y * w).sum() / denom
    dx = x - mx
    dy = y - my
    cov = (dx * dy * w).sum() / denom
    vx = (dx * dx * w).sum() / denom
    vy = (dy * dy * w).sum() / denom
    return cov / (torch.sqrt(vx * vy) + 1e-8)


def validate_args(args: Args) -> Args:
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.span_len <= 0 or args.writer_epochs < 0:
        raise ValueError("span_len must be > 0 and writer_epochs >= 0")
    if args.clip_mode not in {"ripo_upper", "ripo_sym", "asymclip"}:
        raise ValueError("clip_mode must be ripo_upper, ripo_sym, or asymclip")
    if not (0.0 < args.gamma <= 1.0):
        raise ValueError("gamma must be in (0, 1]")
    if args.num_minibatches != 1 and args.writer_epochs > 0:
        # Allowed, though num_minibatches=1 is optimal for multi-span BPTT efficiency.
        pass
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
    if args.track:
        import wandb
        wandb.init(project=args.wandb_project_name, entity=args.wandb_entity,
                   sync_tensorboard=True, config=vars(args), name=run_name,
                   monitor_gym=True, save_code=True)
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()))
        writer.add_text(
            "algorithm",
            f"Multi-Span-Batch GRPO (SymKDA H={args.mem_heads}, dk={args.mem_dk}, dv={args.mem_dv}, "
            f"span={args.span_len}, writer_epochs={args.writer_epochs}, u={args.use_uncertainty}, "
            f"anchor={args.anchor_values}, aux={args.aux_coef}, gamma={args.gamma}, clip={args.clip_mode})",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = SymKDAGRPOAgent(envs, args).to(device)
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

        # Compile single-step memory transition (no cudagraphs due to Cholesky & dynamic span 0..M)
        step_memory_fn = agent.memory.step_batch
        if args.compile:
            step_memory_fn = torch.compile(step_memory_fn, fullgraph=False, dynamic=False,
                                           options={"triton.cudagraphs": False})

        def rollout_stats_mem(observations, native, S, P):
            alpha, beta, _m, u = agent.get_policy(observations, S, P, 1.0)
            return alpha, beta, agent.action_logprob(alpha, beta, native), u

        def rollout_stats_nomem(observations, native):
            alpha, beta, _m, _u = agent.get_policy(observations, S_anchor, P_anchor, 0.0)
            return alpha, beta, agent.action_logprob(alpha, beta, native)

        def loss_fn_mem(observations, native, old_logprobs, lo, hi, adv, valid, aux_tgt, S, P):
            return symkda_grpo_loss(agent, observations, native, old_logprobs, lo, hi, adv, valid, aux_tgt, S, P, 1.0, args)

        def loss_fn_nomem(observations, native, old_logprobs, lo, hi, adv, valid, aux_tgt, S, P):
            return symkda_grpo_loss(agent, observations, native, old_logprobs, lo, hi, adv, valid, aux_tgt, S, P, 0.0, args)

        if args.compile:
            loss_fn_mem_frozen = torch.compile(loss_fn_mem, mode=args.compile_mode, fullgraph=True, dynamic=False)
            loss_fn_nomem_compiled = torch.compile(loss_fn_nomem, mode=args.compile_mode, fullgraph=True, dynamic=False)
        else:
            loss_fn_mem_frozen = loss_fn_mem
            loss_fn_nomem_compiled = loss_fn_nomem

        obs_shape = envs.single_observation_space.shape
        host_actor = MemoryResidualHostMirror(agent, args.num_envs)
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

        # Initial stochastic warmup for PooledObsNorm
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

        # Multi-span state & ring buffer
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
                    S_rollout, C_rollout, P_rollout, last_mem_stats = unroll_memory_span(
                        agent.memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm, step_fn=step_memory_fn
                    )
                else:
                    S_rollout, C_rollout, P_rollout, last_mem_stats = S_anchor, C_anchor, P_anchor, None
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
                    transfer.push(
                        step, raw_reward, terms, truncs,
                        raw_observations=raw_step, native_actions=native,
                    )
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
                    b_alpha, b_beta, b_logprobs, b_u = rollout_stats_mem(b_obs, b_native, S_rollout, P_rollout)
                    a0, b0, _ = rollout_stats_nomem(b_obs, b_native)
                    ablation_kl = beta_kl_mean(b_alpha, b_beta, a0, b0)
                else:
                    b_alpha, b_beta, b_logprobs = rollout_stats_nomem(b_obs, b_native)
                    b_u = None
                    ablation_kl = zero_scalar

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
                b_aux_target = torch.tanh((b_native - mu_tn.flatten(0, 1)) * b_advantages.unsqueeze(-1))

                # Diagnostics before update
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
                            S_frozen, _, P_frozen, _ = unroll_memory_span(
                                agent.memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm, step_fn=step_memory_fn
                            )
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if train_writer:
                            S_cur, _, P_cur, _ = unroll_memory_span(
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

            # Measure inter-batch KL jump when pushing current batch into S_{b+1} (in current obs frame),
            # then advance ring buffer & anchor, then commit PooledObsNorm for next batch.
            with timer.span("mem_commit"), torch.no_grad():
                if has_mem:
                    S_before_push, C_before_push, P_before_push, _ = unroll_memory_span(
                        agent.memory, S_anchor, C_anchor, P_anchor, ring_buf, obs_norm, step_fn=step_memory_fn
                    )
                    a_pre, b_pre, _, _ = agent.get_policy(b_obs, S_before_push, P_before_push, 1.0)
                else:
                    S_before_push, C_before_push, P_before_push = S_anchor, C_anchor, P_anchor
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
                S_after_push, _, P_after_push, push_stats = step_memory_fn(
                    S_before_push, C_before_push,
                    obs_norm.transform_torch(raw_obs_tn),
                    cur_rec["a_native"], cur_rec["mu"], cur_rec["log_std"],
                    cur_rec["adv"], cur_rec["age_norm"], cur_rec["valid"], cur_rec["ep_ids"],
                )
                a_post, b_post, _, _ = agent.get_policy(b_obs, S_after_push, P_after_push, 1.0)
                inter_batch_kl = beta_kl_mean(a_pre, b_pre, a_post, b_post)

                a_b_stat, lam_stat, beta_stat = push_stats
                beta_mean_per_step = beta_stat.mean(dim=-1)
                beta_adv_corr = pearson_corr(beta_mean_per_step, b_advantages, b_valid)
                beta_abs_adv_corr = pearson_corr(beta_mean_per_step, b_advantages.abs(), b_valid)
                state_norm = torch.linalg.vector_norm(S_after_push)

                ring_buf.append(cur_rec)

            # Commit obs_norm first so folding `oldest` into S_anchor uses the exact obs_norm_{b+1}
            # coordinate frame that iteration b+1's unroll_memory_span will use.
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
                    S_anchor = S_anchor.detach()
                    C_anchor = C_anchor.detach()
                    P_anchor = P_anchor.detach()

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
                raise FloatingPointError("nonfinite MS-GRPO learner metrics")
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
        if args.save_model:
            model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
            torch.save(agent.state_dict(), model_path)
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
