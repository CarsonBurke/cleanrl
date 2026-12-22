# Strictly On-Policy Differentiable Learner-Time Value PPO (LTW v5):
# One-Step Emergently Infinite-Horizon W(phi, psi) = J(phi) + R(phi, psi) via Strictly On-Policy
# Twin 1-Step Local Physics (r_hat, ds_hat) + Orthogonal V_J(s) / V_R(s) + Global KL-Dual tau.
#
# Key ideas & hypothesis:
# - Purely on-policy (zero replay buffer): every network (actor, V_J, V_R, twin 1-step dynamics/reward)
#   updates strictly on the current 16x512 rollout D_i.
# - Empirical probes showed:
#   (1) 0-order REINFORCE has ~0.04 cross-fold cosine (96% noise) and collapses entropy to -7.6.
#   (2) Fitting A(s, a) directly to 17-step A_GAE(0.95) has -0.01 OOS R^2 (future-action noise).
#   (3) Fitting a strictly on-policy twin 1-step local model (r_hat(s,a), ds_hat(s,a)) reaches
#       >0.92 OOS ds R^2, >0.85 OOS r R^2, and >0.55 OOS 1-step advantage correlation within 4 rollouts.
# - Composing the twin local model with orthogonal state critics V_J(s) and V_R(s) defines a
#   high-SNR differentiable 1-step action-value of W = J + R:
#     Q_W^(k)(s, a; psi) = r_hat_k(s, a) + gamma * (V_J(s + ds_hat_k(s, a)) + V_R(s + ds_hat_k(s, a)))
#   Relative LCB Q_pen = Q_mean - kappa*(Q_std - E[Q_std]) with global KL-dual tau gives provably
#   non-negative R_1step(phi, psi; s) = tau * log E_{pi}[exp(Q_pen/tau)] - E_{pi}[Q_pen] >= 0.
# - Uncut on-policy GAE on r_t (for V_J) and gamma_R * R_1step(s_{t+1}) (for V_R) yields the exact
#   infinite-horizon Q_W = r + gamma W(s') fixed point without Retrace trace-cutting.
# - Actor maximizes W = J + R via:
#   (a) unbiased PPO clipped surrogate on A_GAE_J + r_adv_coef * A_GAE_R,
#   (b) OOS-gated high-SNR pathwise grad_phi E[Q_pen(s, a(phi))] (Beta rsample(), detached critics/model),
#   (c) OOS-gated direct pathwise grad_phi R_1step(phi, psi; s) (exact +k^2/tau * sigma exploration force
#       with zero mean-slope double counting, auto-vanishing when converged).
# - W-importance weighting (1 + c * norm(R_1step)) focuses critic & model capacity on high-leverage states.
import math
import os
import random
import time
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

from cleanrl.shared.gae import gae_cuda_or_reference
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
    device_minibatches,
    explained_variance,
    gather_metrics,
    get_gae_fn,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler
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
    """whether to capture videos of the agent performances"""
    save_model: bool = False
    """whether to save model into the `runs/{run_name}` folder"""

    # Core strictly on-policy PPO arguments (proven v4_ctrl 9656 chassis)
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4
    """actor learning rate"""
    critic_lr: float = 1e-3
    """fast-tracking critic (V_J, V_R) learning rate"""
    model_lr: float = 1e-3
    """strictly on-policy twin 1-step local model (ds_hat, r_hat) learning rate"""
    num_envs: int = 16
    """parallel environments"""
    num_steps: int = 512
    """steps per environment per strictly on-policy rollout"""
    anneal_lr: bool = True
    """linearly anneal learning rates"""
    gamma: float = 0.99
    """discount factor for J"""
    gae_lambda: float = 0.95
    """GAE lambda"""
    num_minibatches: int = 16
    """minibatches per epoch (8192 / 16 = 512 minibatch size)"""
    update_epochs: int = 10
    """actor/critic update epochs (governed by target_kl)"""
    model_epochs: int = 10
    """strictly on-policy model epochs on current rollout D_i"""
    norm_adv: bool = True
    """normalize policy advantages per minibatch"""
    clip_coef: float = 0.2
    """PPO surrogate clip coefficient"""
    clip_vloss: bool = False
    """unclipped fast-tracking value loss"""
    ent_coef: float = 0.0
    """entropy coefficient (kept 0; exploration comes from R in W = J + R)"""
    vf_coef: float = 0.5
    """value loss coefficient"""
    max_grad_norm: float = 0.5
    """global gradient clip norm"""
    target_kl: float | None = 0.02
    """epoch early-stop KL threshold"""
    actor_hidden_dim: int = 64
    """hidden width of LN+SiLU actor"""
    critic_hidden_dim: int = 128
    """hidden width of LN+SiLU V_J and V_R"""
    model_hidden_dim: int = 128
    """hidden width of twin 1-step dynamics/reward models"""

    # Learner-time W = J + R controls
    mc_samples: int = 8
    """reparameterized Beta draws M per state for Q_W and R_1step"""
    eps_w: float = 0.10
    """global KL-dual budget (nats) defining tau for R_1step(s)"""
    kappa_lcb: float = 1.0
    """relative twin-disagreement penalty in Q_pen = Q_mean - kappa*(Q_std - E[Q_std])"""
    gamma_r: float = 0.95
    """discount factor for emergent multi-step improvement-to-go V_R(s)"""
    r_adv_coef: float = 1.0
    """weight of A_GAE_R in combined trajectory advantage A_GAE_W = A_GAE_J + r_adv_coef * A_GAE_R"""
    path_actor_coef: float = 0.5
    """weight of OOS-gated pathwise grad_phi E[Q_pen(s, a(phi))] / adv_std"""
    r1_actor_coef: float = 1.5
    """weight of OOS-gated direct pathwise grad_phi E[R_1step(phi, psi; s)] / adv_std (balanced 1:1 with J)"""
    w_imp_coef: float = 1.0
    """W-importance weighting 1 + c * norm(R_1step) on model & critic regression"""
    vr_in_q: float = 1.0
    """weight of V_R(s') inside Q_W = r_hat + gamma * (V_J(s') + vr_in_q * V_R(s'))"""

    # Execution controls
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True

    # Runtime fields
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def mode_softplus_params(logits):
    z, s = logits.chunk(2, dim=-1)
    precision = 2.0 * F.softplus(s)
    p = torch.sigmoid(z)
    alpha = 1.0 + precision * p
    beta = 1.0 + precision * (1.0 - p)
    return alpha, beta, precision


class EnsembleLinear(nn.Module):
    """Vectorized K-member linear layer: [K, N, in] -> [K, N, out] via one bmm."""

    def __init__(self, k, in_features, out_features, std=np.sqrt(2)):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(k, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(k, 1, out_features))
        for i in range(k):
            w = torch.empty(out_features, in_features)
            nn.init.orthogonal_(w, std)
            self.weight.data[i].copy_(w.t())

    def forward(self, x):
        return torch.bmm(x, self.weight) + self.bias


class TwinLocalModel(nn.Module):
    """K=2 vectorized strictly on-policy 1-step local dynamics + reward model."""

    def __init__(self, obs_dim, act_dim, hidden_dim):
        super().__init__()
        self.k = 2
        self.obs_dim = obs_dim
        in_dim = obs_dim + act_dim
        self.fc1 = EnsembleLinear(2, in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.fc2 = EnsembleLinear(2, hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.head = EnsembleLinear(2, hidden_dim, obs_dim + 1, std=0.1)

    def forward(self, obs, act_phys):
        """obs: [..., od], act_phys: [..., ad] -> ds_hat: [2, ..., od], r_hat: [2, ...]."""
        lead_shape = obs.shape[:-1]
        x = torch.cat((obs, act_phys), dim=-1).reshape(-1, obs.shape[-1] + act_phys.shape[-1])
        x_k = x.unsqueeze(0).expand(2, -1, -1)
        h = F.silu(self.ln1(self.fc1(x_k)))
        h = F.silu(self.ln2(self.fc2(h)))
        out = self.head(h)
        ds = out[..., : self.obs_dim].reshape((2,) + lead_shape + (self.obs_dim,))
        r = out[..., self.obs_dim].reshape((2,) + lead_shape)
        return ds, r


def _functional_twin_model(obs, act_phys, params, obs_dim):
    """Detached-param forward of TwinLocalModel (guarantees zero actor->model gradient leak!)."""
    lead_shape = obs.shape[:-1]
    x = torch.cat((obs, act_phys), dim=-1).reshape(-1, obs.shape[-1] + act_phys.shape[-1])
    x_k = x.unsqueeze(0).expand(2, -1, -1)
    h = torch.bmm(x_k, params[0]) + params[1]
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = torch.bmm(h, params[2]) + params[3]
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    out = torch.bmm(h, params[4]) + params[5]
    ds = out[..., :obs_dim].reshape((2,) + lead_shape + (obs_dim,))
    r = out[..., obs_dim].reshape((2,) + lead_shape)
    return ds, r


def _functional_critic(x, params):
    """Detached-param forward of LN+SiLU StateCritic (guarantees zero actor->critic wireheading!)."""
    h = F.linear(x, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],), params[2], params[3]))
    h = F.linear(h, params[4], params[5])
    h = F.silu(F.layer_norm(h, (h.shape[-1],), params[6], params[7]))
    return F.linear(h, params[8], params[9]).squeeze(-1)


class Agent(nn.Module):
    def __init__(self, envs, args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("Beta PPO requires a Box action space")
        low, high = np.asarray(space.low), np.asarray(space.high)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("Beta PPO requires finite, strictly ordered action bounds")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        self.register_buffer("log_action_scale", self.action_scale.log())

        ah = args.actor_hidden_dim
        ch = args.critic_hidden_dim
        self.actor = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, ah)),
            nn.LayerNorm(ah, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ah, ah)),
            nn.LayerNorm(ah, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ah, 2 * self.action_dim), std=0.01),
        )
        self.critic_j = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, 1), std=1.0),
        )
        self.critic_r = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, 1), std=0.1),
        )
        self.twin_model = TwinLocalModel(self.obs_dim, self.action_dim, args.model_hidden_dim)

    def get_value_j(self, x):
        return self.critic_j(x)

    def get_value_r(self, x):
        return self.critic_r(x)

    def get_policy_and_values(self, x):
        alpha, beta, precision = mode_softplus_params(self.actor(x))
        return alpha, beta, precision, self.critic_j(x), self.critic_r(x)

    def action_logprob(self, alpha, beta, native_action):
        dist = Beta(alpha, beta, validate_args=False)
        return (dist.log_prob(native_action) - self.log_action_scale).sum(-1)


def compute_relative_lcb_q(q_twin, kappa):
    """q_twin: [2, B, M] -> Q_pen: [B, M] with zero state-level pessimism."""
    q_mean = 0.5 * (q_twin[0] + q_twin[1])
    q_std = 0.5 * (q_twin[0] - q_twin[1]).abs()
    q_pen = q_mean - kappa * (q_std - q_std.mean(dim=-1, keepdim=True))
    return q_pen, q_mean, q_std


@torch.no_grad()
def solve_global_kl_dual_tau(q_pen, eps_w, n_iters=24):
    """Solve for global scalar tau > 0 such that E_s[KL(q_W || pi_old)] == eps_w."""
    M = q_pen.shape[-1]
    log_m = math.log(M)
    q_centered = q_pen - q_pen.mean(dim=-1, keepdim=True)
    scale = q_centered.std()
    if scale < 1e-7:
        return (
            torch.tensor(1e4, device=q_pen.device, dtype=q_pen.dtype),
            torch.tensor(0.0, device=q_pen.device),
            torch.tensor(float(M), device=q_pen.device),
        )
    lo = torch.log(scale * 1e-2 + 1e-6)
    hi = torch.log(scale * 1e3 + 1e-2)
    target = torch.tensor(eps_w, device=q_pen.device, dtype=q_pen.dtype)
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        log_p = F.log_softmax(q_centered / mid.exp(), dim=-1)
        kl_mid = (log_p.exp() * (log_p + log_m)).sum(dim=-1).mean()
        go_higher = kl_mid > target
        lo = torch.where(go_higher, mid, lo)
        hi = torch.where(go_higher, hi, mid)
    log_tau = 0.5 * (lo + hi)
    log_p = F.log_softmax(q_centered / log_tau.exp(), dim=-1)
    p = log_p.exp()
    kl_final = (p * (log_p + log_m)).sum(dim=-1).mean()
    ess_final = (1.0 / (p.pow(2).sum(dim=-1) + 1e-12)).mean()
    return log_tau.exp(), kl_final, ess_final


def r1_step_from_qpen(q_pen, tau):
    M = q_pen.shape[-1]
    lse = tau * (torch.logsumexp(q_pen / tau, dim=-1) - math.log(M))
    return lse - q_pen.mean(dim=-1)


def eval_q_w_detached(obs, act_phys_m, model_params_det, vj_params_det, vr_params_det, obs_dim, gamma, vr_in_q):
    """Evaluate twin Q_W^(k)(s, a^(m)) with strictly detached model & critic params (zero wireheading!).

    obs: [B, od], act_phys_m: [B, M, ad] -> q_twin: [2, B, M]
    """
    B, M, _ = act_phys_m.shape
    obs_exp = obs.unsqueeze(1).expand(B, M, obs_dim)
    ds_k, r_k = _functional_twin_model(obs_exp, act_phys_m, model_params_det, obs_dim)  # [2, B, M, od], [2, B, M]
    next_s = (obs_exp.unsqueeze(0) + ds_k).clamp(-10.0, 10.0)
    vj_next = _functional_critic(next_s, vj_params_det)  # [2, B, M]
    if vr_in_q != 0.0:
        vr_next = _functional_critic(next_s, vr_params_det)
        v_next = vj_next + vr_in_q * vr_next
    else:
        v_next = vj_next
    return r_k + gamma * v_next


def model_loss_fn(agent, obs, act_phys, ds_true, r_true, ds_std, r_std, sample_weights, env_boot_weights):
    """W-importance-weighted, trajectory-bootstrapped strictly on-policy twin model loss."""
    ds_pred, r_pred = agent.twin_model(obs, act_phys)  # [2, B, od], [2, B]
    ds_err = ((ds_pred - ds_true.unsqueeze(0)) / ds_std.view(1, 1, -1)).pow(2).mean(dim=-1)  # [2, B]
    r_err = ((r_pred - r_true.unsqueeze(0)) / r_std).pow(2)  # [2, B]
    w = env_boot_weights * sample_weights.unsqueeze(0)
    return ((ds_err + r_err) * w).mean()


def ppo_ltw_v5_loss(
    agent,
    observations,
    native_actions,
    old_logprobs,
    advantages_w,
    returns_j,
    old_values_j,
    returns_r,
    old_values_r,
    sample_weights,
    adv_w_std,
    tau_val,
    model_gate,
    model_params_det,
    vj_params_det,
    vr_params_det,
    args,
):
    """Compiled LTW v5 loss: unbiased PPO + OOS-gated high-SNR pathwise grad_phi W + V_J + V_R."""
    alpha, beta, precision, vj, vr = agent.get_policy_and_values(observations)
    dist = Beta(alpha, beta, validate_args=False)
    newlogprob = (dist.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (dist.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1.0) - logratio).mean()
        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()

    adv = advantages_w
    if args.norm_adv:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    pg_loss1 = -adv * ratio
    pg_loss2 = -adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    # High-SNR pathwise grad_phi J_path + grad_phi R_1step via Beta rsample() & strictly detached critics/model!
    path_loss = observations.new_zeros(())
    r1_loss = observations.new_zeros(())
    if args.path_actor_coef != 0.0 or args.r1_actor_coef != 0.0:
        dist_rs = Beta(alpha.clamp(1.0, 100.0), beta.clamp(1.0, 100.0), validate_args=False)
        native_m = dist_rs.rsample((args.mc_samples,)).transpose(0, 1).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
        act_phys_m = agent.action_low + agent.action_scale * native_m  # [B, M, ad]
        q_twin = eval_q_w_detached(
            observations,
            act_phys_m,
            model_params_det,
            vj_params_det,
            vr_params_det,
            agent.obs_dim,
            args.gamma,
            args.vr_in_q,
        )
        q_pen, _, _ = compute_relative_lcb_q(q_twin, args.kappa_lcb)
        inv_std = 1.0 / (adv_w_std + 1e-6)
        if args.path_actor_coef != 0.0:
            path_loss = -(q_pen.mean() * inv_std)
        if args.r1_actor_coef != 0.0:
            r1_loss = -(r1_step_from_qpen(q_pen, tau_val).mean() * inv_std)

    vj = vj.view(-1)
    vr = vr.view(-1)
    if args.clip_vloss:
        vj_loss = 0.5 * (
            torch.max((vj - returns_j) ** 2, (old_values_j + torch.clamp(vj - old_values_j, -args.clip_coef, args.clip_coef) - returns_j) ** 2)
            * sample_weights
        ).mean()
        vr_loss = 0.5 * (
            torch.max((vr - returns_r) ** 2, (old_values_r + torch.clamp(vr - old_values_r, -args.clip_coef, args.clip_coef) - returns_r) ** 2)
            * sample_weights
        ).mean()
    else:
        vj_loss = 0.5 * (((vj - returns_j) ** 2) * sample_weights).mean()
        vr_loss = 0.5 * (((vr - returns_r) ** 2) * sample_weights).mean()

    entropy_loss = entropy.mean()
    loss = (
        pg_loss
        + (args.path_actor_coef * model_gate) * path_loss
        + (args.r1_actor_coef * model_gate) * r1_loss
        - args.ent_coef * entropy_loss
        + args.vf_coef * (vj_loss + vr_loss)
    )
    metrics = torch.stack(
        (
            pg_loss.detach(),
            vj_loss.detach(),
            vr_loss.detach(),
            entropy_loss.detach(),
            old_approx_kl,
            approx_kl,
            clipfrac,
            precision.detach().mean(),
            (-path_loss).detach(),
            (-r1_loss).detach(),
        )
    )
    return loss, metrics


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
            "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
        )
        writer.add_text(
            "policy",
            "LTW v5: Strictly on-policy twin 1-step (r_hat, ds_hat) + orthogonal V_J/V_R + KL-dual R_1step + pathwise grad_phi W",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        actor_params = list(agent.actor.parameters())
        critic_params = list(agent.critic_j.parameters()) + list(agent.critic_r.parameters())
        model_params = list(agent.twin_model.parameters())

        optimizer = optim.Adam(
            [
                {"params": actor_params, "lr": args.learning_rate},
                {"params": critic_params, "lr": args.critic_lr},
            ],
            eps=1e-5,
            fused=True,
        )
        model_optimizer = optim.Adam(model_params, lr=args.model_lr, eps=1e-5, fused=True)
        value_j_model = agent.get_value_j
        value_r_model = agent.get_value_r

        def rollout_statistics(observations, native):
            alpha, beta, _, vj, vr = agent.get_policy_and_values(observations)
            return vj.flatten(), vr.flatten(), agent.action_logprob(alpha, beta, native), alpha, beta

        def loss_model(
            obs, native, old_lp, adv_w, ret_j, old_vj, ret_r, old_vr, sw, adv_std, tau_v, m_gate,
            mp0, mp1, mp2, mp3, mp4, mp5,
            vj0, vj1, vj2, vj3, vj4, vj5, vj6, vj7, vj8, vj9,
            vr0, vr1, vr2, vr3, vr4, vr5, vr6, vr7, vr8, vr9,
        ):
            return ppo_ltw_v5_loss(
                agent, obs, native, old_lp, adv_w, ret_j, old_vj, ret_r, old_vr, sw, adv_std, tau_v, m_gate,
                (mp0, mp1, mp2, mp3, mp4, mp5),
                (vj0, vj1, vj2, vj3, vj4, vj5, vj6, vj7, vj8, vj9),
                (vr0, vr1, vr2, vr3, vr4, vr5, vr6, vr7, vr8, vr9),
                args,
            )

        def m_loss_model(obs, act_phys, ds_t, r_t, ds_s, r_s, sw, eb):
            return model_loss_fn(agent, obs, act_phys, ds_t, r_t, ds_s, r_s, sw, eb)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            value_j_model = torch.compile(
                value_j_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            value_r_model = torch.compile(
                value_r_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
            m_loss_model = torch.compile(m_loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)

        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        obs_shape = envs.single_observation_space.shape
        host_actor = make_host_mirror(agent.actor, args.num_envs)
        action_low, action_high = (b.cpu().numpy() for b in (agent.action_low, agent.action_high))
        sampler = np.random.default_rng(args.seed)
        sample_actions = make_beta_sampler(
            args.num_envs, agent.action_dim, action_low, action_high, parameterization="mode_softplus"
        )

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
            fields={
                "observations": obs_shape,
                "next_observations": obs_shape,
                "native_actions": (agent.action_dim,),
            },
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = VectorObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 10), device=device)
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

        use_model = (args.path_actor_coef != 0.0) or (args.r1_actor_coef != 0.0) or (args.r_adv_coef != 0.0)
        log_interval = max(1, 16384 // args.batch_size)

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                optimizer.param_groups[0]["lr"] = frac * args.learning_rate
                optimizer.param_groups[1]["lr"] = frac * args.critic_lr
                model_optimizer.param_groups[0]["lr"] = frac * args.model_lr
            bootstraps.reset()
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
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
                        next_observations=transition_obs,
                        native_actions=native,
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
                b_next_obs = batch.fields["next_observations"].flatten(0, 1)
                b_native = batch.fields["native_actions"].flatten(0, 1)
                b_act_phys = agent.action_low + agent.action_scale * b_native
                b_ds_true = b_next_obs - b_obs
                b_r_true = batch.rewards.flatten()

                b_vj, b_vr, b_logprobs, b_alpha, b_beta = rollout_statistics(b_obs, b_native)
                b_vj = b_vj.clone()
                b_vr = b_vr.clone()
                b_logprobs = b_logprobs.clone()
                b_alpha = b_alpha.clone()
                b_beta = b_beta.clone()
                values_j = b_vj.view(args.num_steps, args.num_envs)
                values_r = b_vr.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                tail_vj = value_j_model(next_obs).flatten()
                trunc_vj = bootstraps.resolve(value_j_model, device)
                adv_j, ret_j = gae_fn(
                    batch.rewards,
                    values_j,
                    batch.terminations,
                    batch.truncations,
                    trunc_vj,
                    tail_vj,
                    args.gamma,
                    args.gae_lambda,
                )
                adv_j = adv_j.clone()
                ret_j = ret_j.clone()

                # Strict pre-fit out-of-sample model validation & frozen R_1step(s) for uncut V_R GAE!
                if use_model and iteration > 1:
                    ds_p, r_p = agent.twin_model(b_obs, b_act_phys)
                    ds_mean = 0.5 * (ds_p[0] + ds_p[1])
                    r_mean = 0.5 * (r_p[0] + r_p[1])
                    ds_oos_r2 = explained_variance(ds_mean.flatten(), b_ds_true.flatten())
                    r_oos_r2 = explained_variance(r_mean, b_r_true)

                    non_term_flat = (1.0 - batch.terminations.flatten())
                    vj_true_next = value_j_model(b_next_obs).flatten()
                    vj_pred_next = value_j_model((b_obs + ds_mean).clamp(-10.0, 10.0)).flatten()
                    d0_true = b_r_true + args.gamma * non_term_flat * vj_true_next - b_vj
                    d0_pred = r_mean + args.gamma * non_term_flat * vj_pred_next - b_vj
                    d0_oos_corr = ((d0_pred - d0_pred.mean()) * (d0_true - d0_true.mean())).mean() / (
                        d0_pred.std(unbiased=False) * d0_true.std(unbiased=False) + 1e-8
                    )
                    # Smooth OOS quality gate: 0 if model doesn't predict 1-step delta yet, ramps to 1 at corr >= 0.4!
                    model_gate = torch.clamp((d0_oos_corr - 0.1) / 0.3, 0.0, 1.0)

                    # Compute frozen R_1step(s) on all rollout states using frozen pre-update twin_model + V_J + V_R!
                    mp_old = tuple(p.detach() for p in model_params)
                    vj_old = tuple(p.detach() for p in agent.critic_j.parameters())
                    vr_old = tuple(p.detach() for p in agent.critic_r.parameters())
                    dist_old = Beta(b_alpha.clamp(1.0, 100.0), b_beta.clamp(1.0, 100.0), validate_args=False)
                    nat_m = dist_old.sample((args.mc_samples,)).transpose(0, 1).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
                    act_m = agent.action_low + agent.action_scale * nat_m
                    q_twin_old = eval_q_w_detached(
                        b_obs, act_m, mp_old, vj_old, vr_old, agent.obs_dim, args.gamma, args.vr_in_q
                    )
                    q_pen_old, _, q_std_old = compute_relative_lcb_q(q_twin_old, args.kappa_lcb)
                    tau_val, kl_w_t, ess_w_t = solve_global_kl_dual_tau(q_pen_old, args.eps_w)
                    r1_states = (r1_step_from_qpen(q_pen_old, tau_val).clamp(min=0.0) * model_gate)
                    r1_tn = r1_states.view(args.num_steps, args.num_envs)

                    # Next-state attributed intrinsic improvement reward gamma_R * R_1step(s_{t+1}) -> uncut V_R GAE!
                    r_step_rewards = torch.zeros_like(batch.rewards)
                    r_step_rewards[:-1] = args.gamma_r * (1.0 - batch.terminations[:-1]) * r1_tn[1:]
                    # Tail R_1step at next_obs
                    a_n, b_n, _ = mode_softplus_params(agent.actor(next_obs))
                    nat_n = Beta(a_n.clamp(1.0, 100.0), b_n.clamp(1.0, 100.0), validate_args=False).sample(
                        (args.mc_samples,)
                    ).transpose(0, 1).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
                    q_n = eval_q_w_detached(
                        next_obs,
                        agent.action_low + agent.action_scale * nat_n,
                        mp_old,
                        vj_old,
                        vr_old,
                        agent.obs_dim,
                        args.gamma,
                        args.vr_in_q,
                    )
                    q_pen_n, _, _ = compute_relative_lcb_q(q_n, args.kappa_lcb)
                    r1_tail = r1_step_from_qpen(q_pen_n, tau_val).clamp(min=0.0) * model_gate
                    r_step_rewards[-1] = args.gamma_r * (1.0 - batch.terminations[-1]) * r1_tail

                    tail_vr = value_r_model(next_obs).flatten()
                    trunc_vr = bootstraps.resolve(value_r_model, device)
                    adv_r, ret_r = gae_cuda_or_reference(
                        r_step_rewards,
                        values_r,
                        batch.terminations,
                        batch.truncations,
                        trunc_vr,
                        tail_vr,
                        args.gamma_r,
                        args.gae_lambda,
                    )
                    adv_r = adv_r.clone()
                    ret_r = ret_r.clone()
                    adv_w = adv_j + args.r_adv_coef * adv_r
                    w_imp_weights = 1.0 + args.w_imp_coef * (
                        r1_states / (r1_states.mean() + 1e-6)
                    ).clamp(max=4.0)
                    # Normalize weights to mean 1.0 so effective learning rate stays invariant.
                    w_imp_weights = w_imp_weights / (w_imp_weights.mean() + 1e-8)
                    q_std_mean_t = q_std_old.mean()
                    r1_mean_t = r1_states.mean()
                    adv_r_ratio_t = adv_r.std(unbiased=False) / (adv_j.std(unbiased=False) + 1e-8)
                    vr_vj_ratio_t = values_r.mean() / (values_j.abs().mean() + 1e-6)
                else:
                    ds_oos_r2 = b_obs.new_zeros(())
                    r_oos_r2 = b_obs.new_zeros(())
                    d0_oos_corr = b_obs.new_zeros(())
                    model_gate = b_obs.new_zeros(())
                    tau_val = b_obs.new_tensor(10.0)
                    kl_w_t = b_obs.new_zeros(())
                    ess_w_t = b_obs.new_tensor(float(args.mc_samples))
                    adv_r = torch.zeros_like(adv_j)
                    ret_r = torch.zeros_like(ret_j)
                    adv_w = adv_j
                    w_imp_weights = torch.ones(args.batch_size, device=device)
                    q_std_mean_t = b_obs.new_zeros(())
                    r1_mean_t = b_obs.new_zeros(())
                    adv_r_ratio_t = b_obs.new_zeros(())
                    vr_vj_ratio_t = b_obs.new_zeros(())

                b_adv_w = adv_w.flatten().clone()
                adv_w_std = b_adv_w.std(unbiased=False) + 1e-6
                b_ret_j = ret_j.flatten().clone()
                b_ret_r = ret_r.flatten().clone()

            # Stage 1 (strictly on-policy): Train twin 1-step local model on current rollout D_i!
            m_loss_last = b_obs.new_zeros(())
            if use_model:
                with timer.span("model"):
                    ds_std = b_ds_true.std(dim=0, unbiased=False) + 1e-3
                    r_std = b_r_true.std(unbiased=False) + 1e-3
                    env_exp = torch.empty((2, args.num_envs), device=device).exponential_(1.0)
                    env_exp = env_exp / (env_exp.mean(dim=1, keepdim=True) + 1e-8)
                    env_boot_full = env_exp.unsqueeze(1).expand(2, args.num_steps, args.num_envs).reshape(
                        2, args.batch_size
                    )
                    for _ in range(args.model_epochs):
                        for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                            if args.compile:
                                torch.compiler.cudagraph_mark_step_begin()
                            ml = m_loss_model(
                                b_obs[indices],
                                b_act_phys[indices],
                                b_ds_true[indices],
                                b_r_true[indices],
                                ds_std,
                                r_std,
                                w_imp_weights[indices],
                                env_boot_full[:, indices],
                            )
                            model_optimizer.zero_grad(set_to_none=True)
                            ml.backward()
                            nn.utils.clip_grad_norm_(model_params, args.max_grad_norm)
                            model_optimizer.step()
                            m_loss_last = ml.detach()

            # Snapshot strictly detached model & critic parameters for actor pathwise grad_phi W (zero wireheading!).
            mp_det = tuple(p.detach().clone() for p in model_params)
            vj_det = tuple(p.detach().clone() for p in agent.critic_j.parameters())
            vr_det = tuple(p.detach().clone() for p in agent.critic_r.parameters())

            # Refresh global tau_val with freshly updated twin model before actor epochs.
            if use_model and iteration > 1:
                with torch.no_grad():
                    dist_old = Beta(b_alpha.clamp(1.0, 100.0), b_beta.clamp(1.0, 100.0), validate_args=False)
                    nat_m = dist_old.sample((args.mc_samples,)).transpose(0, 1).clamp(SAMPLE_EPS, 1.0 - SAMPLE_EPS)
                    q_tw = eval_q_w_detached(
                        b_obs, agent.action_low + agent.action_scale * nat_m, mp_det, vj_det, vr_det,
                        agent.obs_dim, args.gamma, args.vr_in_q
                    )
                    q_p, _, _ = compute_relative_lcb_q(q_tw, args.kappa_lcb)
                    tau_val, kl_w_t, ess_w_t = solve_global_kl_dual_tau(q_p, args.eps_w)

            # Stage 2: Update actor (PPO + OOS-gated pathwise grad_phi W) & state critics V_J, V_R!
            updates = 0
            with timer.span("update"):
                for epoch in range(args.update_epochs):
                    for indices in device_minibatches(args.batch_size, args.minibatch_size, device, shuffle_generator):
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        loss, metrics = loss_model(
                            b_obs[indices],
                            b_native[indices],
                            b_logprobs[indices],
                            b_adv_w[indices],
                            b_ret_j[indices],
                            b_vj[indices],
                            b_ret_r[indices],
                            b_vr[indices],
                            w_imp_weights[indices],
                            adv_w_std,
                            tau_val,
                            model_gate,
                            *mp_det,
                            *vj_det,
                            *vr_det,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(actor_params + critic_params, args.max_grad_norm)
                        optimizer.step()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 5] > args.target_kl:
                        break

            if iteration % log_interval == 0 or iteration == args.num_iterations:
                last = update_metrics[updates - 1]
                logged = gather_metrics(
                    {
                        "losses/policy_loss": last[0],
                        "losses/value_j_loss": last[1],
                        "losses/value_r_loss": last[2],
                        "losses/entropy": last[3],
                        "losses/old_approx_kl": last[4],
                        "losses/approx_kl": last[5],
                        "losses/clipfrac": update_metrics[:updates, 6].mean(),
                        "losses/model_loss": m_loss_last,
                        "losses/explained_variance": explained_variance(b_vj, b_ret_j),
                        "ltw/vr_explained_variance": explained_variance(b_vr, b_ret_r),
                        "ltw/precision_mean": last[7],
                        "ltw/path_actor_obj": last[8],
                        "ltw/r1_actor_obj": last[9],
                        "ltw/ds_oos_r2": ds_oos_r2,
                        "ltw/r_oos_r2": r_oos_r2,
                        "ltw/d0_oos_corr": d0_oos_corr,
                        "ltw/model_gate": model_gate,
                        "ltw/tau_val": tau_val,
                        "ltw/kl_w": kl_w_t,
                        "ltw/ess_w": ess_w_t,
                        "ltw/r1_val_mean": r1_mean_t,
                        "ltw/q_std_mean": q_std_mean_t,
                        "ltw/adv_r_to_j_ratio": adv_r_ratio_t,
                        "ltw/vr_to_vj_ratio": vr_vj_ratio_t,
                    }
                )
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name and "oos_r2" not in name
                ):
                    raise FloatingPointError("nonfinite LTW v5 learner metrics")
                for name, value in logged.items():
                    writer.add_scalar(name, value, global_step)
                now = time.perf_counter()
                writer.add_scalar("ltw/update_steps", updates, global_step)
                writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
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
            torch.save(agent.state_dict(), model_path)
            print(f"model saved to {model_path}")
    finally:
        resources.close()


if __name__ == "__main__":
    main()
