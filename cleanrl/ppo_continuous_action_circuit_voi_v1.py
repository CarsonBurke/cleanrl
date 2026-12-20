# circuit_voi_v1 based on sepclip_base_v5.
# Hypothesis: A self-modifying symmetric bilateral bilinear advantage circuit with exact continuous correlated Knowledge Gradient (VoI) directs PPO exploration toward decision-relevant state-action couplings and beats both sepclip_base_v5 and diagonal variance curiosity on HalfCheetah-v4.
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

    # Self-modifying bilinear advantage circuit & decision-valued exploration (Circuit-VoI)
    voi_mode: str = "voi"
    """exploration scoring mode: voi (exact cross-action KG), variance (diag), eig (full-cov MSE), none"""
    voi_coef: float = 0.15
    """strength of peak-scale-normalized exploration bonus added to advantages"""
    circuit_lambda: float = 0.008
    """nuclear-norm mode-birth threshold lambda (~2.5x Marchenko-Pastur noise floor)"""
    circuit_ema: float = 0.85
    """exponential moving average decay for streaming bilinear sufficient statistics (G, d)"""
    circuit_birth_var: float = 0.05
    """isotropic birth-channel prior variance tau_0^2 keeping unseen modes epistemically alive"""
    circuit_neff: float = 256.0
    """effective independent sample count weighting G in the symmetric posterior covariance"""
    circuit_metric_scale: float = 1.0
    """scale factor on the self-modifying symmetric harmonic covariance B_sym B_sym'"""
    voi_ref_states: int = 64
    """number of reference states sampled from the rollout to evaluate cross-state decision VoI"""
    voi_candidates: int = 8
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

    def get_policy_value_and_features(self, x):
        alpha, beta = (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)
        feats = self.critic.features(x)
        value = self.critic.readout_gain * self.critic._linear(8.0 * feats, self.critic.head[0])
        return alpha, beta, value, feats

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


def ppo_loss(agent, observations, native_actions, old_logprobs, advantages, returns, old_values, args):
    """Pure clipped PPO loss on native Beta samples; no inverse action scaling."""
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
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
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

    Branch-free vectorized Frazier-Powell-Dayanik upper convex envelope on CUDA.
    Args:
        mu: [..., K] predicted means across K candidate actions.
        sig_cols: [..., K] predictive shift vectors c_k = Cov(f_k, y_q) / sqrt(sigma^2 + Var(f_q)).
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


class BilinearCircuitVoI:
    """Self-modifying symmetric bilateral advantage circuit + continuous Knowledge Gradient.

    Maintains streaming EMA sufficient statistics (G, d) over bilinear state-action
    features x(s,a) = vec(h(s) psi(s,a)') predicting standardized GAE advantages,
    settles the nuclear-norm equilibrium W from zero via Douglas-Rachford, builds
    the left-right symmetric harmonic prior covariance plus an isotropic birth
    channel, and scores every rollout transition by exact cross-action VoI.
    """

    def __init__(
        self,
        feat_dim,
        action_dim,
        device,
        *,
        cost=0.008,
        ema=0.85,
        birth_var=0.05,
        neff=256.0,
        metric_scale=1.0,
        ref_states=64,
        candidates=8,
    ):
        self.feat_dim = int(feat_dim)
        self.act_feat_dim = 2 * int(action_dim)
        self.dim = self.feat_dim * self.act_feat_dim
        self.device = device
        self.cost = float(cost)
        self.ema = float(ema)
        self.birth_var = float(birth_var)
        self.neff = float(neff)
        self.metric_scale = float(metric_scale)
        self.ref_states = int(ref_states)
        self.candidates = int(candidates)

        self.gram = torch.zeros((self.dim, self.dim), device=device, dtype=torch.float64)
        self.drive = torch.zeros(self.dim, device=device, dtype=torch.float64)
        self.z = torch.zeros((self.feat_dim, self.act_feat_dim), device=device, dtype=torch.float64)
        self.eye = torch.eye(self.dim, device=device, dtype=torch.float64)
        self.updates = 0
        self.peak_std = 0.0

    @staticmethod
    def action_basis(native_action, alpha, beta):
        """Zero-mean, unit-scale action features relative to the current Beta policy."""
        total = alpha + beta
        mean = alpha / total
        var = (alpha * beta) / (total.square() * (total + 1.0))
        std = var.clamp_min(1e-8).sqrt()
        z = ((native_action - mean) / (std + 1e-4)).clamp(-3.0, 3.0)
        q = ((z.square() - 1.0).clamp(-3.0, 3.0)) * 0.7071067811865475
        scale = 1.0 / math.sqrt(2.0 * native_action.shape[-1])
        return torch.cat((z, q), dim=-1) * scale

    def _settle_and_covariance(self, g_hat, d_hat):
        """Solve min_W 0.5 w'Gw - d'w + lambda ||W||_* via DR and build symmetric posterior Sigma."""
        step = 1.0
        sys = g_hat.clone()
        sys.diagonal().add_(1.0)
        chol_sys = torch.linalg.cholesky(sys)
        threshold = step * self.cost
        z = self.z
        w = torch.zeros_like(z)
        mass = torch.zeros(min(self.feat_dim, self.act_feat_dim), device=self.device, dtype=torch.float64)
        for _ in range(32):
            u, s, vh = torch.linalg.svd(z, full_matrices=False)
            mass = (s - threshold).relu()
            w = (u * mass) @ vh
            reflected = (2.0 * w - z).reshape(-1)
            message = torch.cholesky_solve((d_hat - g_hat @ reflected)[:, None], chol_sys).flatten()
            z = w + step * message.view(self.feat_dim, self.act_feat_dim)
        u, s, vh = torch.linalg.svd(z, full_matrices=False)
        mass = (s - threshold).relu()
        w = (u * mass) @ vh

        self.z = z
        w_vec = w.reshape(-1)
        resid_vec = d_hat - g_hat @ w_vec
        spectral_peak = float(torch.linalg.matrix_norm(resid_vec.view(self.feat_dim, self.act_feat_dim), 2))
        active = mass > 1e-9
        rank = int(active.sum())

        # Exact left-right symmetric bilateral harmonic prior + live isotropic birth channel:
        # P = birth_var * I + metric_scale * B_sym B_sym'
        prior = self.birth_var * self.eye.clone()
        if rank > 0:
            ua = u[:, active]
            va = vh[active, :].T
            sa = mass[active]
            kappa = (2.0 / self.cost) * (sa[:, None] * sa[None, :]) / (sa[:, None] + sa[None, :])
            atoms = torch.einsum("ia,jb,ab->ijab", ua, va, kappa.sqrt()).reshape(self.dim, rank * rank)
            prior = prior + self.metric_scale * (atoms @ atoms.T)

        chol_p = torch.linalg.cholesky(prior)
        inv_p = torch.cholesky_inverse(chol_p)
        prec = inv_p + self.neff * g_hat
        chol_prec = torch.linalg.cholesky(prec)
        sigma = torch.cholesky_inverse(chol_prec)
        return w_vec, sigma, rank, float(mass.sum()), spectral_peak

    @torch.no_grad()
    def score_rollout(self, feats, native_actions, alpha, beta, advantages, mode, generator):
        """Update circuit sufficient stats and return (normalized_bonus, diagnostics_dict)."""
        n = feats.shape[0]
        adv_mean = advantages.mean()
        adv_std = advantages.std().clamp_min(1e-6)
        adv_norm = (advantages - adv_mean) / adv_std

        psi = self.action_basis(native_actions, alpha, beta)  # [N, 2*act_dim]
        x = (feats[:, :, None] * psi[:, None, :]).reshape(n, self.dim)  # [N, D]

        x64 = x.double()
        g_batch = (x64.T @ x64) / n
        d_batch = (x64.T @ adv_norm.double()) / n
        self.updates += 1
        self.gram.mul_(self.ema).add_(g_batch, alpha=1.0 - self.ema)
        self.drive.mul_(self.ema).add_(d_batch, alpha=1.0 - self.ema)
        corr = 1.0 - self.ema ** self.updates
        g_hat = self.gram / corr
        d_hat = self.drive / corr

        w_vec, sigma, rank, nuclear_mass, spectral_peak = self._settle_and_covariance(g_hat, d_hat)
        w_f32 = w_vec.float()
        sigma_f32 = sigma.float()

        pred_adv = x @ w_f32
        r2 = float(1.0 - (adv_norm - pred_adv).square().mean())

        xs = x @ sigma_f32  # [N, D]
        diag_var = (xs * x).sum(dim=1).clamp_min(0.0)

        if mode == "variance":
            raw = diag_var.sqrt()
        else:
            # Sample M reference states from the rollout and K candidate actions per state
            # (candidate 0 = policy mean, candidates 1..K-1 = Beta samples from current policy).
            m_ref = min(self.ref_states, n)
            k_cand = self.candidates
            ref_idx = torch.randint(0, n, (m_ref,), device=self.device, generator=generator)
            h_ref = feats[ref_idx]   # [M, H]
            a_ref = alpha[ref_idx]   # [M, act_dim]
            b_ref = beta[ref_idx]    # [M, act_dim]

            mean_act = (a_ref / (a_ref + b_ref)).unsqueeze(1)  # [M, 1, act_dim]
            if k_cand > 1:
                dist_ref = Beta(a_ref, b_ref, validate_args=False)
                # Beta.sample uses global torch RNG; keep rollout sampler isolated on CPU numpy
                cand_samples = dist_ref.sample((k_cand - 1,)).transpose(0, 1).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
                cand_acts = torch.cat((mean_act, cand_samples), dim=1)  # [M, K, act_dim]
            else:
                cand_acts = mean_act

            psi_ref = self.action_basis(
                cand_acts,
                a_ref[:, None, :].expand(-1, k_cand, -1),
                b_ref[:, None, :].expand(-1, k_cand, -1),
            )  # [M, K, 2*act_dim]
            x_ref = (h_ref[:, None, :, None] * psi_ref[:, :, None, :]).reshape(m_ref * k_cand, self.dim)
            mu_ref = (x_ref @ w_f32).view(m_ref, k_cand)

            denom = (1.0 + diag_var).sqrt()  # sigma_obs = 1.0 in standardized advantage units
            if mode == "eig":
                cross = xs @ x_ref.T  # [N, M*K]
                raw = (cross.square().mean(dim=1)) / (1.0 + diag_var)
            elif mode == "voi":
                raw = torch.empty(n, device=self.device, dtype=torch.float32)
                chunk = 2048
                for start in range(0, n, chunk):
                    end = min(start + chunk, n)
                    cross_c = xs[start:end] @ x_ref.T  # [C, M*K]
                    sig_c = (cross_c / denom[start:end, None]).view(end - start, m_ref, k_cand)
                    mu_c = mu_ref[None, :, :].expand(end - start, m_ref, k_cand)
                    raw[start:end] = exact_correlated_kg(mu_c, sig_c).mean(dim=1)
            else:
                raise ValueError(f"Unknown voi_mode: {mode}")

        raw_mean = float(raw.mean())
        raw_std = float(raw.std())
        self.peak_std = max(self.peak_std, raw_std)
        if self.peak_std > 1e-12:
            bonus_norm = (raw - raw.mean()) / self.peak_std
        else:
            bonus_norm = torch.zeros_like(raw)

        stats = {
            "circuit/rank": float(rank),
            "circuit/nuclear_mass": nuclear_mass,
            "circuit/spectral_peak": spectral_peak,
            "circuit/r2": r2,
            "voi/raw_mean": raw_mean,
            "voi/raw_std": raw_std,
            "voi/peak_std": self.peak_std,
            "voi/effective_std": float(bonus_norm.std()),
        }
        return bonus_norm, stats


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
    if args.voi_mode not in {"none", "voi", "variance", "eig"}:
        raise ValueError(f"Invalid voi_mode: {args.voi_mode}")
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

        def rollout_statistics(observations, native):
            """Old log-probabilities, values, policy params and critic features in one forward."""
            alpha, beta, value, feats = agent.get_policy_value_and_features(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native), alpha, beta, feats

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
        # The rollout never touches the GPU: act from an FP32 host mirror of the
        # actor, stage everything in pinned memory, upload once per rollout.
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)

        # An altered actor must have a matching rollout implementation.
        # Probe it before collecting a single transition without consuming RNG.
        @torch.no_grad()
        def check_mirror(probe):
            alpha, beta, _ = agent.get_policy_and_value(torch.as_tensor(probe, device=device))
            host_params = F.softplus(torch.as_tensor(host_actor(probe), device=device)) + 1
            torch.testing.assert_close(host_params, torch.cat((alpha, beta), dim=1), rtol=2e-5, atol=2e-6)

        check_mirror(np.random.default_rng(args.seed).normal(size=(args.num_envs, *obs_shape)).astype(np.float32))
        rollout_step = make_rollout_step(envs)
        action_low, action_high = (buffer.cpu().numpy() for buffer in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(args.num_envs, agent.action_dim, action_low, action_high)

        def act(observations):
            native, action = sample_actions(host_actor(observations), sampler)
            if not np.isfinite(action).all():
                raise FloatingPointError("policy produced nonfinite actions")
            return native, action.reshape((args.num_envs,) + agent.action_shape)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "native_actions": (agent.action_dim,)},
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        # Shuffling must not consume the policy sampler's CUDA random stream.
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        voi_generator = torch.Generator(device=device).manual_seed(args.seed + 1009)
        circuit_voi = (
            BilinearCircuitVoI(
                feat_dim=64,
                action_dim=agent.action_dim,
                device=device,
                cost=args.circuit_lambda,
                ema=args.circuit_ema,
                birth_var=args.circuit_birth_var,
                neff=args.circuit_neff,
                metric_scale=args.circuit_metric_scale,
                ref_states=args.voi_ref_states,
                candidates=args.voi_candidates,
            )
            if args.voi_mode != "none"
            else None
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
            if iteration == 2:
                check_mirror(next_obs_np)
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = rollout_step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    transfer.push(step, reward, terms, truncs, observations=obs_step, native_actions=native)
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
                b_values, b_logprobs, b_alpha, b_beta, b_feats = rollout_statistics(b_obs, b_native)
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
            voi_stats = {}
            if circuit_voi is not None:
                with timer.span("circuit_voi"), torch.no_grad():
                    bonus_norm, voi_stats = circuit_voi.score_rollout(
                        b_feats,
                        b_native,
                        b_alpha,
                        b_beta,
                        b_advantages,
                        args.voi_mode,
                        voi_generator,
                    )
                    b_advantages = b_advantages + (args.voi_coef * b_advantages.std().clamp_min(1e-6)) * bonus_norm
            updates = 0
            with timer.span("update"):
                # Add row-aligned inputs here and in ppo_loss. Both update paths
                # consume this dictionary, including any custom auxiliary targets.
                fields = {
                    "observations": b_obs,
                    "native_actions": b_native,
                    "old_logprobs": b_logprobs,
                    "advantages": b_advantages,
                    "returns": b_returns,
                    "old_values": b_values,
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
            for name, value in voi_stats.items():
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
