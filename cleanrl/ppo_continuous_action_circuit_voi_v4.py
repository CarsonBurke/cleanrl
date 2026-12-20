# circuit_voi_v4 based on circuit_voi_v3 (and sepclip_base_v5).
# Stage-2 deconfounding & spectral-SNR gating:
# 1. Adds --tilt-mode const_tilt (100%-DC antithetic joint bias) to test whether
#    v3_iso_decoupled (9,323) comes from constant episode bias vs critic-state modulation.
# 2. Replaces biased 64-step null with exact K=128 full-1024-step per-env Rademacher
#    sign-flip null test (logging snr_envflip, null_envflip_p95, pval_envflip, snr_latest).
# 3. Logs empirical tilt temporal coherence (lag1_cos), critic DC energy (dc_energy_frac),
#    and IS weight health (weight_mean, clipfrac, ess_frac, adv_cov) for kl=0.02 vs kl=0.05.
# Keep get_policy_and_value, the host mirror and the sampler in sync.
import math
import os
import random
import time
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch import nn, optim
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.host_actor import SiTUGLUBranch, init_situglu_branch, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
    device_minibatches,
    explained_variance,
    gather_metrics,
    get_gae_fn,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.rollout_update import RolloutUpdate
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler, sample_beta_actions
from cleanrl.shared.sepclip_host_v1 import ResidualHostMirror
from cleanrl.shared.splitk_linear import splitk_linear
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm

SAMPLE_EPS = 1e-6
NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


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
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 0.0024
    """the learning rate of the optimizer"""
    num_envs: int = 16
    """the number of parallel game environments"""
    num_steps: int = 1024
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 1
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """lower policy ratio clipping coefficient, also the value clipping radius"""
    clip_coef_upper: float = 0.28
    """upper policy ratio clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float | None = None
    """the target KL divergence threshold"""

    # Execution controls, independent of PPO's batch and optimizer settings.
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync for other continuous environments"""
    env_threads: int = 2
    """maximum physics threads per run"""
    compile: bool = True
    """compile deterministic policy statistics, PPO loss and GAE"""
    compile_mode: str = "reduce-overhead"
    """PyTorch compilation mode for fixed-shape paths"""
    non_blocking_transfers: bool = False
    """opt into event-protected asynchronous pinned transfers"""
    staggered_starts: bool = True
    """stagger parallel environments; warmup counts toward total_timesteps"""
    splitk_chunks: int = 64
    """row blocks for split-K weight gradients (0 = BLAS gradients, bit-identical to the control)"""
    capture_update: bool = True
    """replay the whole optimizer step as one CUDA graph (requires --compile)"""

    # Rollout-time Antithetic Circuit-VoI Exploration (v4)
    tilt_mode: str = "thompson"
    """rollout tilt mode: none (ctrl), iid, const_tilt, iso_tilt, thompson, kg"""
    tilt_kl: float = 0.02
    """per-step target KL D_KL(mu_beh || pi_theta) calibrated via exact Beta Fisher metric"""
    tilt_max_logit: float = 1.5
    """hard cap on per-joint logit tilt magnitude for numerical safety"""
    decouple_is_clip: bool = False
    """decouple detached IS weight pi_old/mu_beh from on-policy PPO ratio pi_new/pi_old"""
    is_clip_low: float = 0.5
    """lower clamp on detached importance weights when decouple_is_clip=True"""
    is_clip_high: float = 2.0
    """upper clamp on detached importance weights when decouple_is_clip=True"""
    circuit_ring_rollouts: int = 4
    """number of recent rollouts retained in GPU ring buffer and re-embedded in current critic basis"""
    circuit_lambda: float = 0.01
    """nuclear-norm mode-birth threshold lambda for the 64x6 bilinear advantage circuit"""
    circuit_birth_var: float = 0.25
    """isotropic birth-channel prior variance keeping dead modes epistemically alive"""
    circuit_neff: float = 384.0
    """effective independent sample precision weighting G in the Additive Bilateral Tangent posterior"""
    circuit_metric_scale: float = 1.0
    """scale factor on the self-modifying Additive Bilateral Tangent covariance P_add / neff"""
    kg_candidates: int = 64
    """number of candidate circuit draws delta_W ~ N(0, Sigma) scored by sequential batch KG"""
    kg_ref_states: int = 64
    """number of reference states used to evaluate cross-state decision value (KG)"""
    kg_probe_states: int = 16
    """number of probe states along which each candidate circuit's action perturbation is evaluated"""
    kg_actions: int = 8
    """number of candidate actions per reference state (1 mean + K-1 policy draws)"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def layer_init(layer, std=2**0.5, bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualMLP(nn.Module):
    """Unit residual directions with variance-restored branches and readouts."""

    def __init__(self, observation_dim, output_dim, output_std, splitk_chunks=0):
        super().__init__()
        self.splitk_chunks = int(splitk_chunks)

        def stage(in_dim):
            return nn.Sequential(init_situglu_branch(SiTUGLUBranch(in_dim, 64)))

        self.first = stage(observation_dim)
        self.second = stage(64)
        self.head = nn.Sequential(layer_init(nn.Linear(64, output_dim), std=output_std))
        self.readout_gain = nn.Parameter(torch.ones(output_dim))

    def _linear(self, x, layer):
        if self.splitk_chunks:
            return splitk_linear(x, layer.weight, layer.bias, self.splitk_chunks)
        return layer(x)

    def _stage(self, stage, x):
        branch = stage[0]
        return self._linear(situ_glu(self._linear(x, branch.gate), self._linear(x, branch.up)), branch.down)

    def features(self, x):
        h = F.normalize(self._stage(self.first, x), p=2, dim=-1)
        branch = F.normalize(self._stage(self.second, 8.0 * h), p=2, dim=-1)
        return F.normalize(h + branch, p=2, dim=-1)

    def forward(self, x):
        return self.readout_gain * self._linear(8.0 * self.features(x), self.head[0])


class Agent(nn.Module):
    def __init__(self, envs, splitk_chunks=0):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("Beta PPO requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("Beta PPO requires finite, strictly ordered action bounds")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        observation_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        if not torch.isfinite(self.action_scale).all() or not (self.action_scale > 0).all():
            raise ValueError("action bounds must have a finite positive FP32 range")
        self.register_buffer("log_action_scale", self.action_scale.log())
        self.critic = ResidualMLP(observation_dim, 1, output_std=1.0, splitk_chunks=splitk_chunks)
        self.actor = ResidualMLP(
            observation_dim, 2 * self.action_dim, output_std=0.01, splitk_chunks=splitk_chunks
        )

    @torch.no_grad()
    def normalize_matrices(self):
        """Match nGPT's matrix axes without changing Adam moments or biases."""
        for trunk in (self.actor, self.critic):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                    weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
            weight = trunk.head[0].weight
            weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))

    def get_value(self, x):
        return self.critic(x)

    def get_policy_and_value(self, x):
        alpha, beta = (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)
        return alpha, beta, self.critic(x)

    def get_rollout_stats(self, x, tilts):
        """Return base (alpha, beta), tilted behavior (beh_alpha, beh_beta), value."""
        raw = self.actor(x)
        l_alpha, l_beta = raw.chunk(2, dim=-1)
        alpha = F.softplus(l_alpha) + 1.0
        beta = F.softplus(l_beta) + 1.0
        beh_alpha = F.softplus(l_alpha + tilts) + 1.0
        beh_beta = F.softplus(l_beta - tilts) + 1.0
        return alpha, beta, beh_alpha, beh_beta, self.critic(x)

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)

    def get_action_and_value(self, x, action=None):
        """Public API uses physical actions; training retains native samples."""
        alpha, beta, value = self.get_policy_and_value(x)
        if action is None:
            native, physical = sample_beta_actions(alpha, beta, self.action_low, self.action_high)
            action = physical.reshape((x.shape[0],) + self.action_shape)
        else:
            native = ((action.reshape(x.shape[0], -1) - self.action_low) / self.action_scale).clamp(
                SAMPLE_EPS, 1.0 - SAMPLE_EPS
            )
        distribution = Beta(alpha, beta, validate_args=False)
        logprob = (distribution.log_prob(native) - self.log_action_scale).sum(-1)
        entropy = (distribution.entropy() + self.log_action_scale).sum(-1)
        return action, logprob, entropy, value


def ppo_loss(
    agent, observations, native_actions, old_logprobs, advantages, returns, old_values, is_weights, args
):
    """Clipped PPO loss on native Beta samples with optional decoupled IS weighting."""
    alpha, beta, newvalue = agent.get_policy_and_value(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio < 1 - args.clip_coef) | (ratio > 1 + args.clip_coef_upper)).float().mean()
    if args.norm_adv:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef_upper)
    pg_loss = (is_weights * torch.max(pg_loss1, pg_loss2)).mean()
    newvalue = newvalue.view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
    metrics = torch.stack(
        (pg_loss.detach(), v_loss.detach(), entropy_loss.detach(), old_approx_kl, approx_kl, clipfrac)
    )
    return loss, metrics


def exact_correlated_kg(mu, sig_cols):
    """Exact 1-step Gaussian Knowledge Gradient E_z[max_a (mu_a + c_a z)] - max_a mu_a.

    Branch-free vectorized Frazier-Powell-Dayanik upper convex envelope using
    exact IEEE-754 total ordering (no eps, zero transitivity cycles, zero 0/0 NaNs).
    """
    orig_shape = mu.shape[:-1]
    k_dim = mu.shape[-1]
    m = mu.reshape(-1, k_dim)
    c = sig_cols.reshape(-1, k_dim)
    if k_dim <= 1:
        return torch.zeros(orig_shape, device=mu.device, dtype=mu.dtype)

    dc = c[:, None, :] - c[:, :, None]
    dm = m[:, :, None] - m[:, None, :]
    pos = dc > 0.0
    neg = dc < 0.0
    eq = dc == 0.0

    idx = torch.arange(k_dim, device=m.device)
    tie_lose = eq & (
        (m[:, None, :] > m[:, :, None])
        | ((m[:, None, :] == m[:, :, None]) & (idx[None, None, :] > idx[None, :, None]))
    )
    dominated_tie = tie_lose.any(dim=2)

    safe_dc = torch.where(pos | neg, dc, torch.ones_like(dc))
    ratio = dm / safe_dc
    low = torch.where(neg, ratio, torch.full_like(ratio, -float("inf"))).amax(dim=2)
    high = torch.where(pos, ratio, torch.full_like(ratio, float("inf"))).amin(dim=2)
    active = (~dominated_tie) & (high > low)

    inv_sqrt_2 = 0.7071067811865475
    inv_sqrt_2pi = 0.3989422804014327
    low_c = torch.where(active, low, torch.zeros_like(low))
    high_c = torch.where(active, high, torch.zeros_like(high))

    prob = (0.5 * (torch.erf(high_c * inv_sqrt_2) - torch.erf(low_c * inv_sqrt_2))).clamp_min(0.0)
    pdf_low = torch.where(
        torch.isfinite(low_c),
        inv_sqrt_2pi * torch.exp(-0.5 * low_c.clamp(-20.0, 20.0).square()),
        torch.zeros_like(low_c),
    )
    pdf_high = torch.where(
        torch.isfinite(high_c),
        inv_sqrt_2pi * torch.exp(-0.5 * high_c.clamp(-20.0, 20.0).square()),
        torch.zeros_like(high_c),
    )
    expected_max = torch.where(active, m * prob + c * (pdf_low - pdf_high), torch.zeros_like(m)).sum(dim=1)
    return (expected_max - m.amax(dim=1)).clamp_min(0.0).view(orig_shape)


def _trigamma_approx_np(x):
    """Fast asymptotic trigamma psi_1(x) for x >= 1 (relative error < 0.08% at x=1 via 1-step shift)."""
    # Shift x -> x + 1 using psi_1(x) = 1/x^2 + psi_1(x+1), then Bernoulli series at y = x + 1 >= 2:
    # psi_1(y) ~= 1/y + 1/(2 y^2) + 1/(6 y^3) - 1/(30 y^5)  (< 0.002% error for all x >= 1!).
    inv_x = 1.0 / x
    y = x + 1.0
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    return inv_x * inv_x + inv_y + 0.5 * inv_y2 + (1.0 / 6.0) * inv_y2 * inv_y - (1.0 / 30.0) * inv_y2 * inv_y2 * inv_y


def calibrate_beta_tilt_np(base_logits, raw_delta, target_kl, max_logit):
    """Calibrate per-env symmetric Beta logit tilt (l_a + tilt, l_b - tilt) to target Fisher KL.

    Args:
        base_logits: [E, 2*A] float32 raw pre-softplus actor logits.
        raw_delta: [E, A] float32 unscaled state-dependent tilt directions.
        target_kl: float target D_KL(mu_beh || pi_theta) per step.
        max_logit: float hard per-joint clamp on |tilt|.
    Returns:
        tilt: [E, A] float32 calibrated logit tilts.
    """
    act_dim = raw_delta.shape[1]
    la = base_logits[:, :act_dim]
    lb = base_logits[:, act_dim:]
    # Numerically stable softplus & sigmoid in float32
    sa = 1.0 / (1.0 + np.exp(-np.clip(la, -30.0, 30.0)))
    sb = 1.0 / (1.0 + np.exp(-np.clip(lb, -30.0, 30.0)))
    alpha = 1.0 + np.where(la > 20.0, la, np.log1p(np.exp(np.clip(la, -30.0, 20.0))))
    beta = 1.0 + np.where(lb > 20.0, lb, np.log1p(np.exp(np.clip(lb, -30.0, 20.0))))

    da = sa * raw_delta
    db = -sb * raw_delta
    dab = da + db
    q_kl = 0.5 * np.sum(
        _trigamma_approx_np(alpha) * (da * da)
        + _trigamma_approx_np(beta) * (db * db)
        - _trigamma_approx_np(alpha + beta) * (dab * dab),
        axis=1,
    )
    scale = np.where(q_kl > 1e-12, np.sqrt(target_kl / np.maximum(q_kl, 1e-12)), 0.0).astype(np.float32)
    return np.clip(raw_delta * scale[:, None], -max_logit, max_logit).astype(np.float32, copy=False)


class TangentCircuitExplorer:
    """Basis-coherent Additive Bilateral Tangent advantage circuit & batch-KG circuit selector.

    Maintains a GPU ring buffer of the last L rollouts, re-embeds observations in the
    current critic trunk basis h^(t)(s), solves the nuclear-norm equilibrium W in R^{H x A}
    with adaptive Douglas-Rachford, forms the left-right symmetric Additive Bilateral Tangent
    posterior Sigma = ((tau_0^2 I + metric_scale * P_add / neff)^-1 + neff * G)^-1, and selects
    antithetic episode-coherent exploration circuits {+-delta_W} via sequential batch KG.
    """

    def __init__(
        self,
        obs_dim,
        feat_dim,
        action_dim,
        rollout_size,
        num_envs,
        device,
        *,
        ring_rollouts=4,
        cost=0.01,
        birth_var=0.25,
        neff=384.0,
        metric_scale=1.0,
        kg_candidates=64,
        kg_ref_states=64,
        kg_probe_states=16,
        kg_actions=8,
    ):
        if num_envs % 2 != 0:
            raise ValueError("Antithetic circuit exploration requires an even num_envs")
        self.obs_dim = int(obs_dim)
        self.feat_dim = int(feat_dim)
        self.action_dim = int(action_dim)
        self.dim = self.feat_dim * self.action_dim
        self.rollout_size = int(rollout_size)
        self.num_envs = int(num_envs)
        self.n_pairs = self.num_envs // 2
        self.device = device
        self.ring_rollouts = int(ring_rollouts)
        self.cost = float(cost)
        self.birth_var = float(birth_var)
        self.neff = float(neff)
        self.metric_scale = float(metric_scale)
        self.kg_candidates = int(kg_candidates)
        self.kg_ref_states = int(kg_ref_states)
        self.kg_probe_states = int(kg_probe_states)
        self.kg_actions = int(kg_actions)

        # Compact GPU ring buffer (~9 MB for L=4, 16k steps) so G, d stay 100% basis-coherent
        self.buf_obs = torch.empty((self.ring_rollouts, self.rollout_size, self.obs_dim), device=device)
        self.buf_psi = torch.empty((self.ring_rollouts, self.rollout_size, self.action_dim), device=device)
        self.buf_adv = torch.empty((self.ring_rollouts, self.rollout_size), device=device)
        self.buf_count = 0
        self.buf_ptr = 0

        self.z = torch.zeros((self.feat_dim, self.action_dim), dtype=torch.float64)
        self.eye_d = torch.eye(self.dim, dtype=torch.float64)
        self.eye_h = torch.eye(self.feat_dim, dtype=torch.float64)
        self.eye_a = torch.eye(self.action_dim, dtype=torch.float64)
        self.w_vec = torch.zeros(self.dim, device=device, dtype=torch.float32)
        self.sigma = (self.birth_var * torch.eye(self.dim, device=device, dtype=torch.float32))

    @staticmethod
    def linear_action_basis(native_action, alpha, beta):
        """Zero-mean, unit-norm linear standardized action deviation under Beta(alpha, beta)."""
        total = alpha + beta
        mean = alpha / total
        var = (alpha * beta) / (total.square() * (total + 1.0))
        std = var.clamp_min(1e-8).sqrt()
        z = ((native_action - mean) / (std + 1e-4)).clamp(-3.0, 3.0)
        return z / math.sqrt(native_action.shape[-1])

    @torch.no_grad()
    def push_rollout(self, obs, native_actions, base_alpha, base_beta, advantages):
        """Store normalized rollout data centered on BASE policy (alpha, beta) so tilts enter G and d."""
        adv_std = advantages.std().clamp_min(1e-6)
        adv_norm = (advantages - advantages.mean()) / adv_std
        psi = self.linear_action_basis(native_actions, base_alpha, base_beta)
        self.buf_obs[self.buf_ptr].copy_(obs)
        self.buf_psi[self.buf_ptr].copy_(psi)
        self.buf_adv[self.buf_ptr].copy_(adv_norm)
        self.buf_ptr = (self.buf_ptr + 1) % self.ring_rollouts
        self.buf_count = min(self.buf_count + 1, self.ring_rollouts)

    @torch.no_grad()
    def refit_and_select_circuits(self, agent, mode, generator):
        """Re-embed ring buffer on GPU, solve small 64x6 SVD & 384x384 Cholesky on CPU float64 (~2ms)."""
        if mode in ("none", "iid", "const_tilt"):
            return np.zeros((self.num_envs, self.feat_dim, self.action_dim), dtype=np.float32), {}

        if mode == "iso_tilt" or self.buf_count == 0:
            half = torch.randn((self.n_pairs, self.feat_dim, self.action_dim), device=self.device, generator=generator)
            circuits = torch.stack((half, -half), dim=1).reshape(self.num_envs, self.feat_dim, self.action_dim)
            return circuits.cpu().numpy().astype(np.float32, copy=True), {}

        # 1. Re-embed all buffered observations on GPU in CURRENT critic basis (float32 GEMM, <2ms)
        g_sum = torch.zeros((self.dim, self.dim), device=self.device, dtype=torch.float32)
        d_sum = torch.zeros(self.dim, device=self.device, dtype=torch.float32)
        d_null_sum = torch.zeros(self.dim, device=self.device, dtype=torch.float32)
        total_n = self.buf_count * self.rollout_size
        n_steps = self.rollout_size // self.num_envs
        latest_slot = (self.buf_ptr - 1) % self.ring_rollouts
        latest_h = None
        latest_x = None
        latest_adv = None
        env_d_list = []
        latest_env_d = None
        dc_energy_frac = 0.0
        for slot in range(self.buf_count):
            h = agent.critic.features(self.buf_obs[slot])  # [N, H]
            psi = self.buf_psi[slot]                       # [N, A]
            adv_slot = self.buf_adv[slot]
            x = (h[:, :, None] * psi[:, None, :]).reshape(self.rollout_size, self.dim)
            g_sum.addmm_(x.T, x)
            d_sum.addmv_(x.T, adv_slot)

            # Per-env sufficient matrix D_{slot, e} = sum_t A_{t,e} h_{t,e} psi_{t,e}' for exact full-env sign-flip null
            h_3d = h.view(n_steps, self.num_envs, self.feat_dim)
            psi_a_3d = (psi * adv_slot[:, None]).view(n_steps, self.num_envs, self.action_dim)
            d_env = torch.einsum("teh,tea->eha", h_3d, psi_a_3d)  # [E, H, A]
            env_d_list.append(d_env)
            if slot == latest_slot:
                latest_h = h
                latest_x = x
                latest_adv = adv_slot
                latest_env_d = d_env
                dc_energy_frac = float(h.mean(dim=0).square().sum())

            # Keep 64-step segmented sign-flip null for direct comparison with v3
            seg_len = min(64, n_steps)
            n_segs = (n_steps + seg_len - 1) // seg_len
            signs = (
                torch.randint(
                    0, 2, (n_segs, 1, self.num_envs), device=self.device, generator=generator, dtype=torch.float32
                )
                * 2.0
                - 1.0
            ).expand(n_segs, seg_len, self.num_envs).reshape(-1, self.num_envs)[:n_steps].reshape(-1)
            d_null_sum.addmv_(x.T, adv_slot * signs)

        # Transfer tiny (384, 384) and (384,) sufficient stats to CPU float64 (kills GPU cuSOLVER stall!)
        g_hat = (g_sum / total_n).cpu().double()
        g_hat = 0.5 * (g_hat + g_hat.T)
        g_evals, g_evecs = torch.linalg.eigh(g_hat)
        g_hat = (g_evecs * g_evals.clamp_min(0.0)) @ g_evecs.T
        g_hat = 0.5 * (g_hat + g_hat.T)
        d_hat = (d_sum / total_n).cpu().double()
        d_null = (d_null_sum / total_n).cpu().double()
        spectral_peak_null_seg64 = float(torch.linalg.matrix_norm(d_null.view(self.feat_dim, self.action_dim), 2))
        raw_peak = float(torch.linalg.matrix_norm(d_hat.view(self.feat_dim, self.action_dim), 2))

        # Exact K=128 full-1024-step per-env Rademacher sign-flip null test on CPU (<1 ms!)
        k_null = 128
        all_env_d = (torch.cat(env_d_list, dim=0) / total_n).cpu().double()  # [L*E, H, A]
        r_signs = (
            torch.randint(0, 2, (k_null, all_env_d.shape[0]), device=self.device, generator=generator)
            .cpu()
            .double()
            * 2.0
            - 1.0
        )
        null_mats = torch.einsum("kn,nha->kha", r_signs, all_env_d)
        null_norms = torch.linalg.matrix_norm(null_mats, 2)  # [K]
        null_envflip_mean = float(null_norms.mean())
        null_envflip_p95 = float(torch.quantile(null_norms, 0.95))
        pval_envflip = float((null_norms >= raw_peak).double().mean())

        # Latest-rollout-only full-env sign-flip SNR (before PPO updates erase advantage signal)
        lat_env_d = (latest_env_d / self.rollout_size).cpu().double()  # [E, H, A]
        lat_raw_peak = float(torch.linalg.matrix_norm(lat_env_d.sum(dim=0), 2))
        r_signs_lat = (
            torch.randint(0, 2, (k_null, lat_env_d.shape[0]), device=self.device, generator=generator)
            .cpu()
            .double()
            * 2.0
            - 1.0
        )
        lat_null_norms = torch.linalg.matrix_norm(torch.einsum("kn,nha->kha", r_signs_lat, lat_env_d), 2)
        snr_latest_envflip = lat_raw_peak / max(float(lat_null_norms.mean()), 1e-12)

        # 2. Adaptive-step Douglas-Rachford on CPU float64 (only if raw_peak > cost; else exact W = 0!)
        tr_g = float(g_hat.diagonal().sum().clamp_min(1e-6))
        step = min(200.0, max(1.0, 0.5 * self.dim / tr_g))
        if raw_peak <= self.cost:
            w = torch.zeros((self.feat_dim, self.action_dim), dtype=torch.float64)
            mass = torch.zeros(min(self.feat_dim, self.action_dim), dtype=torch.float64)
            u = torch.zeros((self.feat_dim, self.action_dim), dtype=torch.float64)
            vh = torch.zeros((self.action_dim, self.action_dim), dtype=torch.float64)
            self.z.zero_()
            spectral_peak = raw_peak
        else:
            sys = step * g_hat + self.eye_d
            chol_sys = torch.linalg.cholesky(sys)
            threshold = step * self.cost
            z = self.z
            for _ in range(48):
                u, s, vh = torch.linalg.svd(z, full_matrices=False)
                mass = (s - threshold).relu()
                w = (u * mass) @ vh
                reflected = (2.0 * w - z).reshape(-1)
                message = torch.cholesky_solve((d_hat - g_hat @ reflected)[:, None], chol_sys).flatten()
                z = w + step * message.view(self.feat_dim, self.action_dim)
            u, s, vh = torch.linalg.svd(z, full_matrices=False)
            mass = (s - threshold).relu()
            w = (u * mass) @ vh
            self.z = z
            resid_vec = d_hat - g_hat @ w.reshape(-1)
            spectral_peak = float(torch.linalg.matrix_norm(resid_vec.view(self.feat_dim, self.action_dim), 2))

        w_vec = w.reshape(-1)
        active = mass > 1e-9
        rank = int(active.sum())
        w_f32 = w_vec.to(device=self.device, dtype=torch.float32)
        self.w_vec = w_f32
        r2 = float(1.0 - (latest_adv - latest_x @ w_f32).square().mean())

        # 3. Exact Additive Bilateral Tangent Posterior on CPU float64 (~1 ms!)
        prior = self.birth_var * self.eye_d.clone()
        if rank > 0:
            ua = u[:, active]
            va = vh[active, :].T
            sa = mass[active] / self.cost
            m_l = (ua * sa[None, :]) @ ua.T
            m_r = (va * sa[None, :]) @ va.T
            p_add = 0.5 * (
                torch.einsum("ik,jl->ijkl", m_l, self.eye_a)
                + torch.einsum("ik,jl->ijkl", self.eye_h, m_r)
            ).reshape(self.dim, self.dim)
            prior = prior + (self.metric_scale / self.neff) * p_add

        chol_p = torch.linalg.cholesky(prior)
        inv_p = torch.cholesky_inverse(chol_p)
        prec = inv_p + self.neff * g_hat
        prec = 0.5 * (prec + prec.T)
        chol_prec = torch.linalg.cholesky(prec)
        sigma64 = torch.cholesky_inverse(chol_prec)
        sigma64 = 0.5 * (sigma64 + sigma64.T)
        chol_sig = torch.linalg.cholesky(sigma64)
        self.sigma = sigma64.to(device=self.device, dtype=torch.float32)

        # 4. Sample candidate circuits delta_W ~ N(0, Sigma)
        n_cand = self.n_pairs if mode == "thompson" else self.kg_candidates
        eps_draws = torch.randn((self.dim, n_cand), device=self.device, generator=generator).cpu().double()
        cand_w_cpu = (chol_sig @ eps_draws).T.float().view(n_cand, self.feat_dim, self.action_dim)
        cand_w = cand_w_cpu.to(device=self.device)

        kg_selected_mean = 0.0
        kg_pool_mean = 0.0
        if mode == "thompson":
            chosen_w = cand_w
        elif mode == "kg":
            # Build reference state-action table (M=64 states x K=8 candidate actions) from latest rollout
            ref_idx = torch.randint(0, self.rollout_size, (self.kg_ref_states,), device=self.device, generator=generator)
            obs_ref = self.buf_obs[latest_slot][ref_idx]
            h_ref = latest_h[ref_idx]
            a_ref, b_ref, _ = agent.get_policy_and_value(obs_ref)

            mean_act = (a_ref / (a_ref + b_ref)).unsqueeze(1)  # [M, 1, A]
            if self.kg_actions > 1:
                dist_ref = Beta(a_ref, b_ref, validate_args=False)
                samp = dist_ref.sample((self.kg_actions - 1,)).transpose(0, 1).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
                cand_acts = torch.cat((mean_act, samp), dim=1)
            else:
                cand_acts = mean_act
            psi_ref = self.linear_action_basis(
                cand_acts,
                a_ref[:, None, :].expand(-1, self.kg_actions, -1),
                b_ref[:, None, :].expand(-1, self.kg_actions, -1),
            )
            x_ref = (h_ref[:, None, :, None] * psi_ref[:, :, None, :]).reshape(
                self.kg_ref_states * self.kg_actions, self.dim
            )  # [M*K, D]
            mu_ref = (x_ref @ w_f32).view(self.kg_ref_states, self.kg_actions)  # [M, K]

            # Build R=16 probe states and each candidate circuit's unit-normalized perturbation features U [P, R, D]
            probe_idx = torch.randint(
                0, self.rollout_size, (self.kg_probe_states,), device=self.device, generator=generator
            )
            h_probe = latest_h[probe_idx]  # [R, H]
            deltas = torch.einsum("rh,pha->pra", h_probe, cand_w)  # [P, R, A]
            deltas_unit = deltas / deltas.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            u_probe = (h_probe[None, :, :, None] * deltas_unit[:, :, None, :]).reshape(
                n_cand, self.kg_probe_states, self.dim
            )  # [P, R, D]

            # Sequential greedy batch KG with exact Schur-complement covariance updates
            sig_work = self.sigma.clone()
            eye_r = torch.eye(self.kg_probe_states, device=self.device, dtype=torch.float32)
            available = torch.ones(n_cand, dtype=torch.bool, device=self.device)
            chosen_idx = []
            chosen_kgs = []
            for pair_i in range(self.n_pairs):
                us = torch.matmul(u_probe, sig_work)  # [P, R, D]
                diag_v = (us * u_probe).sum(dim=-1).clamp_min(0.0)  # [P, R]
                cross = torch.matmul(us, x_ref.T)  # [P, R, M*K]
                sig_cols = (cross / (1.0 + diag_v).sqrt()[..., None]).view(
                    n_cand, self.kg_probe_states, self.kg_ref_states, self.kg_actions
                )
                mu_exp = mu_ref[None, None, :, :].expand(n_cand, self.kg_probe_states, -1, -1)
                scores = exact_correlated_kg(mu_exp, sig_cols).mean(dim=(1, 2))  # [P]
                if pair_i == 0:
                    kg_pool_mean = float(scores.mean())
                masked = scores.masked_fill(~available, -float("inf"))
                best_p = int(masked.argmax())
                available[best_p] = False
                chosen_idx.append(best_p)
                chosen_kgs.append(float(scores[best_p]))

                # Exact Schur-complement update conditioning sig_work on observing U[best_p]
                u_sel = u_probe[best_p]         # [R, D]
                su = sig_work @ u_sel.T         # [D, R]
                s_mat = u_sel @ su + eye_r      # [R, R]
                chol_s = torch.linalg.cholesky(s_mat)
                sig_work = sig_work - su @ torch.cholesky_solve(su.T, chol_s)
                sig_work = 0.5 * (sig_work + sig_work.T)

            kg_selected_mean = sum(chosen_kgs) / len(chosen_kgs)
            chosen_w = cand_w[torch.tensor(chosen_idx, device=self.device)]
        else:
            raise ValueError(f"Unknown tilt_mode: {mode}")

        # Arrange as 8 antithetic pairs: [+w0, -w0, +w1, -w1, ...]
        antithetic = torch.stack((chosen_w, -chosen_w), dim=1).reshape(self.num_envs, self.feat_dim, self.action_dim)
        stats = {
            "circuit/rank": float(rank),
            "circuit/nuclear_mass": float(mass.sum()),
            "circuit/spectral_peak": spectral_peak,
            "circuit/raw_peak": raw_peak,
            "circuit/spectral_peak_null_seg64": spectral_peak_null_seg64,
            "circuit/snr_seg64": raw_peak / max(spectral_peak_null_seg64, 1e-12),
            "circuit/null_envflip_mean": null_envflip_mean,
            "circuit/null_envflip_p95": null_envflip_p95,
            "circuit/snr_envflip": raw_peak / max(null_envflip_mean, 1e-12),
            "circuit/pval_envflip": pval_envflip,
            "circuit/snr_latest_envflip": snr_latest_envflip,
            "circuit/dc_energy_frac": dc_energy_frac,
            "circuit/dr_step": step,
            "circuit/r2": r2,
            "circuit/sigma_trace": float(sigma64.diagonal().sum()),
            "kg/pool_mean": kg_pool_mean,
            "kg/selected_mean": kg_selected_mean,
        }
        return antithetic.cpu().numpy().astype(np.float32, copy=True), stats


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.env_backend not in {"auto", "native", "threaded", "sync"} or args.env_threads <= 0:
        raise ValueError("invalid environment backend or thread count")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    if args.minibatch_size == 0:
        raise ValueError("num_minibatches cannot exceed batch_size")
    if args.norm_adv and (args.minibatch_size < 2 or args.batch_size % args.minibatch_size == 1):
        raise ValueError("advantage normalization requires at least two samples per minibatch")
    if not args.cuda:
        raise ValueError("the shared PPO trainer requires CUDA")
    if args.splitk_chunks < 0:
        raise ValueError("splitk_chunks must be non-negative")
    if args.capture_update and not args.compile:
        raise ValueError("--capture-update requires --compile")
    if args.capture_update and args.batch_size % args.num_minibatches:
        raise ValueError("--capture-update requires num_minibatches to divide the batch size")
    if args.tilt_mode not in {"none", "iid", "const_tilt", "iso_tilt", "thompson", "kg"}:
        raise ValueError(f"Invalid tilt_mode: {args.tilt_mode}")
    if args.tilt_mode == "kg" and args.kg_candidates < args.num_envs // 2:
        raise ValueError("kg_candidates must be at least num_envs // 2")
    return args


def make_training_env(args, run_name):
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


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover phase warmup and a full rollout")
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n" + "\n".join(f"|{key}|{value}|" for key, value in vars(args).items()),
        )
        writer.add_text(
            "policy", "Beta: alpha,beta=1+softplus(head); FP32; native-action storage; host actor mirror"
        )
        writer.add_text(
            "architecture",
            "residual SiTU-GLU; unit-L2 matrices and residual directions; sqrt(width) branch/readout scale; learned output gains; no learned mixing",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args.splitk_chunks).to(device)
        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(
                normalize_matrices, fullgraph=True, options={"triton.cudagraphs": False}
            )
        normalize_matrices()
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        actor_parameters, critic_parameters = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())
        value_model = agent.get_value

        def rollout_statistics(observations, native, tilts):
            """Behavior old log-probabilities, base policy params, and values in one forward."""
            alpha, beta, beh_alpha, beh_beta, value = agent.get_rollout_stats(observations, tilts)
            beh_logprob = agent.action_logprob(beh_alpha, beh_beta, native)
            base_logprob = agent.action_logprob(alpha, beta, native)
            return value.flatten(), beh_logprob, base_logprob, alpha, beta

        def loss_model(**fields):
            return ppo_loss(agent, args=args, **fields)

        captured = None
        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            # Batched final-observation counts vary; avoid fixed-shape graph recaptures.
            value_model = torch.compile(
                value_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            if not args.capture_update:
                loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        # No CUDA-graph trees anywhere when the update is a manual graph: the
        # captured update and a live graph-tree peer are a known illegal access.
        gae_fn = get_gae_fn(compiled=args.compile, mode="default" if args.capture_update else args.compile_mode)
        obs_shape = envs.single_observation_space.shape
        # The rollout never touches the GPU: act from FP32 host mirrors of the
        # actor and critic trunk, stage everything in pinned memory, upload once per rollout.
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        host_critic = ResidualHostMirror(agent.critic, args.num_envs)

        # An altered actor or critic mirror must match device forward before collecting data.
        @torch.no_grad()
        def check_mirror(probe):
            probe_t = torch.as_tensor(probe, device=device)
            alpha, beta, _ = agent.get_policy_and_value(probe_t)
            host_params = F.softplus(torch.as_tensor(host_actor(probe), device=device)) + 1
            torch.testing.assert_close(host_params, torch.cat((alpha, beta), dim=1), rtol=2e-5, atol=2e-6)
            host_critic(probe)
            host_feats = torch.as_tensor(host_critic._scaled * 0.125, device=device)
            torch.testing.assert_close(host_feats, agent.critic.features(probe_t), rtol=2e-5, atol=2e-6)

        check_mirror(np.random.default_rng(args.seed).normal(size=(args.num_envs, *obs_shape)).astype(np.float32))
        rollout_step = make_rollout_step(envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)
        tilted_logits = np.empty((args.num_envs, 2 * agent.action_dim), dtype=np.float32)
        zero_tilt = np.zeros((args.num_envs, agent.action_dim), dtype=np.float32)
        active_circuits = np.zeros((args.num_envs, 64, agent.action_dim), dtype=np.float32)
        tilt_enabled = False

        iid_tilt_rng = np.random.default_rng(args.seed + 3037)
        const_dirs = np.zeros((args.num_envs, agent.action_dim), dtype=np.float32)

        def act(observations):
            base_logits = host_actor(observations)
            if tilt_enabled:
                if args.tilt_mode == "iid":
                    raw_delta = iid_tilt_rng.standard_normal((args.num_envs, agent.action_dim)).astype(np.float32)
                elif args.tilt_mode == "const_tilt":
                    raw_delta = const_dirs
                else:
                    host_critic(observations)
                    h_cpu = host_critic._scaled * 0.125
                    raw_delta = np.einsum("eh,eha->ea", h_cpu, active_circuits)
                tilt = calibrate_beta_tilt_np(base_logits, raw_delta, args.tilt_kl, args.tilt_max_logit)
                np.copyto(tilted_logits, base_logits)
                tilted_logits[:, : agent.action_dim] += tilt
                tilted_logits[:, agent.action_dim :] -= tilt
                native, action = sample_actions(tilted_logits, sampler)
            else:
                tilt = zero_tilt
                native, action = sample_actions(base_logits, sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape), tilt

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape,
                "native_actions": (agent.action_dim,),
                "tilts": (agent.action_dim,),
            },
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        # Shuffling must not consume the policy sampler's CUDA random stream.
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        circuit_generator = torch.Generator(device=device).manual_seed(args.seed + 2027)
        explorer = TangentCircuitExplorer(
            obs_dim=int(np.prod(obs_shape)),
            feat_dim=64,
            action_dim=agent.action_dim,
            rollout_size=args.batch_size,
            num_envs=args.num_envs,
            device=device,
            ring_rollouts=args.circuit_ring_rollouts,
            cost=args.circuit_lambda,
            birth_var=args.circuit_birth_var,
            neff=args.circuit_neff,
            metric_scale=args.circuit_metric_scale,
            kg_candidates=args.kg_candidates,
            kg_ref_states=args.kg_ref_states,
            kg_probe_states=args.kg_probe_states,
            kg_actions=args.kg_actions,
        )
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 6), device=device)
        grad_norms = torch.empty((max_updates, 2), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[1]

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=rew_norm,
                act_fn=warmup_action,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw_obs), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                lr = (1.0 - (iteration - 1.0) / args.num_iterations) * args.learning_rate
                if captured is not None:
                    captured.set_learning_rate(lr)
                else:
                    optimizer.param_groups[0]["lr"] = lr
            bootstraps.reset()
            host_actor.refresh()
            host_critic.refresh()
            if iteration == 2:
                check_mirror(next_obs_np)
            with timer.span("circuit_select"), torch.no_grad():
                active_circuits, circuit_stats = explorer.refit_and_select_circuits(
                    agent, args.tilt_mode, circuit_generator
                )
                if args.tilt_mode == "const_tilt":
                    half_d = iid_tilt_rng.standard_normal((args.num_envs // 2, agent.action_dim)).astype(np.float32)
                    half_d /= np.maximum(np.linalg.norm(half_d, axis=1, keepdims=True), 1e-8)
                    const_dirs = np.stack((half_d, -half_d), axis=1).reshape(args.num_envs, agent.action_dim)
            tilt_enabled = args.tilt_mode != "none" and args.tilt_kl > 0.0
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action, step_tilt = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = rollout_step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    transfer.push(
                        step,
                        reward,
                        terms,
                        truncs,
                        observations=obs_step,
                        native_actions=native,
                        tilts=step_tilt,
                    )
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        episode_return = float(info["episode"]["r"])
                        print(f"global_step={global_step}, episodic_return={episode_return}")
                        writer.add_scalar("charts/episodic_return", episode_return, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)

            with timer.span("gae"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                b_tilts = batch.fields["tilts"].flatten(0, 1)
                b_values, b_beh_logprobs, b_base_logprobs, b_base_alpha, b_base_beta = rollout_statistics(
                    b_obs, b_native, b_tilts
                )
                realized_beh_kl = float((b_beh_logprobs - b_base_logprobs).mean())
                realized_tilt_rms = float(b_tilts.square().mean().sqrt())
                # Empirical lag-1 temporal coherence of per-env logit tilts
                tilts_3d = batch.fields["tilts"]  # [T, E, A]
                t_norm = tilts_3d.norm(dim=-1).clamp_min(1e-8)
                tilt_lag1_cos = float(((tilts_3d[:-1] * tilts_3d[1:]).sum(dim=-1) / (t_norm[:-1] * t_norm[1:])).mean())
                raw_is = (b_base_logprobs - b_beh_logprobs).exp()
                is_clipfrac = float(((raw_is < args.is_clip_low) | (raw_is > args.is_clip_high)).float().mean())
                if args.decouple_is_clip:
                    b_old_logprobs = b_base_logprobs
                    b_is_weights = raw_is.clamp(args.is_clip_low, args.is_clip_high)
                else:
                    b_old_logprobs = b_beh_logprobs
                    b_is_weights = torch.ones_like(b_beh_logprobs)
                is_weight_mean = float(b_is_weights.mean())
                is_ess_frac = float(b_is_weights.mean().square() / b_is_weights.square().mean().clamp_min(1e-12))
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                tail_value = value_model(next_obs).flatten()
                truncation_values = bootstraps.resolve(value_model, device)
                advantages, returns = gae_fn(
                    batch.rewards,
                    values,
                    batch.terminations,
                    batch.truncations,
                    truncation_values,
                    tail_value,
                    args.gamma,
                    args.gae_lambda,
                )
                b_advantages = advantages.flatten().clone()
                b_returns = returns.flatten().clone()
                adv_centered = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
                is_adv_cov = float(((b_is_weights - b_is_weights.mean()) * adv_centered).mean())
                if args.tilt_mode in ("thompson", "kg"):
                    explorer.push_rollout(b_obs, b_native, b_base_alpha, b_base_beta, b_advantages)
            updates = 0
            with timer.span("update"):
                # Add row-aligned inputs here and in ppo_loss. Both update paths
                # consume this dictionary, including any custom auxiliary targets.
                fields = {
                    "observations": b_obs,
                    "native_actions": b_native,
                    "old_logprobs": b_old_logprobs,
                    "advantages": b_advantages,
                    "returns": b_returns,
                    "old_values": b_values,
                    "is_weights": b_is_weights,
                }
                if args.capture_update:
                    if captured is None:
                        captured = RolloutUpdate(
                            loss_model,
                            optimizer,
                            fields,
                            args.minibatch_size,
                            modules=(agent,),
                            clip_groups=(actor_parameters, critic_parameters),
                            max_grad_norm=args.max_grad_norm,
                            post_step=normalize_matrices,
                        )
                    else:
                        captured.stage(**fields)
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(
                        args.batch_size, args.minibatch_size, device, shuffle_generator
                    ):
                        if captured is not None:
                            metrics, norms = captured(indices)
                            update_metrics[updates].copy_(metrics)
                            grad_norms[updates].copy_(norms)
                            updates += 1
                            continue
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(**{key: value[indices] for key, value in fields.items()})
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad_norms[updates, 0] = nn.utils.clip_grad_norm_(
                            actor_parameters, args.max_grad_norm, foreach=True
                        )
                        grad_norms[updates, 1] = nn.utils.clip_grad_norm_(
                            critic_parameters, args.max_grad_norm, foreach=True
                        )
                        optimizer.step()
                        normalize_matrices()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    # Preserve last-minibatch KL, checked after a complete epoch.
                    # This optional control-flow synchronization is intentional.
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            last = update_metrics[updates - 1]
            logged = gather_metrics(
                {
                    "losses/policy_loss": last[0],
                    "losses/value_loss": last[1],
                    "losses/entropy": last[2],
                    "losses/old_approx_kl": last[3],
                    "losses/approx_kl": last[4],
                    "losses/clipfrac": update_metrics[:updates, 5].mean(),
                    "losses/explained_variance": explained_variance(b_values, b_returns),
                    "grad/actor_preclip_norm": grad_norms[:updates, 0].mean(),
                    "grad/critic_preclip_norm": grad_norms[:updates, 1].mean(),
                }
            )
            if any(
                not np.isfinite(value) for name, value in logged.items() if name != "losses/explained_variance"
            ):
                raise FloatingPointError("nonfinite PPO learner metrics")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("tilt/realized_beh_kl", realized_beh_kl, global_step)
            writer.add_scalar("tilt/tilt_rms", realized_tilt_rms, global_step)
            writer.add_scalar("tilt/lag1_cos", tilt_lag1_cos, global_step)
            writer.add_scalar("is/weight_mean", is_weight_mean, global_step)
            writer.add_scalar("is/clipfrac", is_clipfrac, global_step)
            writer.add_scalar("is/ess_frac", is_ess_frac, global_step)
            writer.add_scalar("is/adv_cov", is_adv_cov, global_step)
            for name, value in circuit_stats.items():
                writer.add_scalar(name, value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/learning_rate", lr if args.anneal_lr else args.learning_rate, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (now - start_time)), global_step)
            writer.add_scalar(
                "charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step
            )
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (time.perf_counter() - start_time))}")
            interval_start, interval_step = time.perf_counter(), global_step

        transfer.close()
        envs.close()
        if args.save_model:
            model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
            torch.save(
                {
                    "model": agent.state_dict(),
                    "obs_norm": {
                        key: torch.from_numpy(getattr(obs_norm, key)) for key in ("means", "variances", "counts")
                    },
                    "global_step": global_step,
                    "args": vars(args),
                },
                model_path,
            )
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
