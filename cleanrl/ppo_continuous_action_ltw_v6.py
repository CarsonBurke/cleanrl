# Strictly On-Policy Learner-Time Value PPO (LTW v6):
# Non-Wireheading W(phi, psi) = J(phi, psi) + R(phi, psi) via Strictly On-Policy 0.99-R^2
# Twin Local Physics (H-step Q_H) + Exact Linear KL-Trust-Region Spread R = c * sum_j sigma_j |dQ_H/da_j|.
#
# Key ideas & hypothesis:
# - Batch 5 proved two critical facts on HalfCheetah-v4:
#   (1) A strictly on-policy twin 1-step local model (ds_hat, r_hat) (zero replay buffer) achieves
#       ds_oos_r2 = 0.994, r_oos_r2 = 0.995, and d0_oos_corr = 0.55-0.76.
#   (2) Pure pathwise J (v5_path_j) collapsed entropy 2x faster (-6.20 @2M, -7.87 @4M -> 5817),
#       whereas feeding R_1step(sigma) as a per-step reward into V_R (v5_w_bal) created a wireheading
#       loop (R1 was 11x larger when flailing at 540 than running at 5800 -> entropy blew up to +2.33).
# - Here we implement the exact non-wireheading KL-trust-region learner-time improvement-to-go:
#     W(phi, psi; s) = E[Q_H(s, a; psi)] + r_slope_coef * sum_j sigma_orth_j(phi; s) * |dQ_H/da_j|.detach()
#   where Q_H is the H-step (H=1 or H=3) strictly on-policy twin-model return-to-go:
#     Q_H(s_0, a_0) = sum_{h=0}^{H-1} gamma^h r_hat(s_h, a_h) + gamma^H V_J(s_H).
# - Properties:
#   1. Strictly concave in sigma_j with unique finite optimum sigma_j*(s) = c * |g_j| / |h_j| = c * |a_j* - mu_j|.
#   2. Linear in sigma_j (never blows up to uniform noise); zero per-step intrinsic reward (zero wireheading).
#   3. Exact orthogonality: sigma_orth detaches mode sigmoid(z), so dR/dz == 0 identically (zero mean bias).
#   4. Dimensionless & reward-scale invariant ([action] * [value/action] = [value]); auto-vanishes when g_j -> 0.
#   5. Optional pathwise mean-steering detaches precision in Beta rsample(), so dQ_H/da accelerates mode
#      learning without ever crushing sigma.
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
    """fast-tracking V_J critic learning rate"""
    model_lr: float = 1e-3
    """strictly on-policy twin 1-step local model learning rate"""
    num_envs: int = 16
    """parallel environments"""
    num_steps: int = 512
    """steps per environment per strictly on-policy rollout"""
    anneal_lr: bool = True
    """linearly anneal learning rates"""
    gamma: float = 0.99
    """discount factor gamma"""
    gae_lambda: float = 0.95
    """GAE lambda"""
    num_minibatches: int = 32
    """minibatches per epoch (8192 / 32 = 256)"""
    update_epochs: int = 10
    """actor/critic update epochs (governed by target_kl)"""
    model_epochs: int = 10
    """strictly on-policy twin model epochs on current rollout D_i"""
    norm_adv: bool = True
    """normalize advantages per minibatch"""
    clip_coef: float = 0.2
    """PPO surrogate clip coefficient"""
    clip_vloss: bool = False
    """unclipped fast-tracking value loss"""
    ent_coef: float = 0.0
    """entropy bonus (kept 0; exploration comes from R = c * sigma_orth * |dQ_H/da|)"""
    vf_coef: float = 0.5
    """value loss coefficient"""
    max_grad_norm: float = 0.5
    """global gradient clip norm"""
    target_kl: float | None = 0.02
    """epoch early-stop KL threshold"""
    actor_hidden_dim: int = 64
    """hidden width of LN+SiLU actor"""
    critic_hidden_dim: int = 128
    """hidden width of LN+SiLU V_J critic"""
    model_hidden_dim: int = 128
    """hidden width of twin 1-step dynamics/reward models"""

    # Learner-time W = J + R controls
    rollout_horizon: int = 1
    """H-step strictly on-policy twin-model lookahead for Q_H(s, a) (1 or 3)"""
    r_slope_coef: float = 0.5
    """dimensionless strength of non-wireheading R = c * sum_j sigma_orth_j * |dQ_H/da_j|"""
    path_actor_coef: float = 0.25
    """OOS-gated pathwise mode-only grad_z Q_H(s, a_mode(z)) / adv_std (precision detached!)"""
    kappa_lcb: float = 1.0
    """twin epistemic penalty in Q_H^{LCB} = Q_mean - kappa * Q_std for mode pathwise steering"""
    grad_a_clip: float = 5.0
    """soft clip (in units of adv_std) on per-joint |dQ_H/da_j| for numerical hygiene"""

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
    return alpha, beta, precision, p


def orthogonal_physical_std(p, precision, action_scale):
    """Physical std with mode p detached: exact std scale AND strictly d(sigma_orth)/dz == 0!"""
    p_det = p.detach()
    var_native = (p_det * (1.0 - p_det)) / (precision + 3.0)
    return action_scale * torch.sqrt(var_native + 1e-8)


class EnsembleLinear(nn.Module):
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
        self.obs_dim = obs_dim
        in_dim = obs_dim + act_dim
        self.fc1 = EnsembleLinear(2, in_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.fc2 = EnsembleLinear(2, hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.head = EnsembleLinear(2, hidden_dim, obs_dim + 1, std=0.1)

    def forward(self, obs, act_phys):
        lead_shape = obs.shape[:-1]
        x = torch.cat((obs, act_phys), dim=-1).reshape(-1, obs.shape[-1] + act_phys.shape[-1])
        x_k = x.unsqueeze(0).expand(2, -1, -1)
        h = F.silu(self.ln1(self.fc1(x_k)))
        h = F.silu(self.ln2(self.fc2(h)))
        out = self.head(h)
        ds = out[..., : self.obs_dim].reshape((2,) + lead_shape + (self.obs_dim,))
        r = out[..., self.obs_dim].reshape((2,) + lead_shape)
        return ds, r


def _functional_twin_model(obs_k, act_k, params, obs_dim):
    """obs_k: [2, B, od], act_k: [2, B, ad] -> ds: [2, B, od], r: [2, B] (detached params!)."""
    x_k = torch.cat((obs_k, act_k), dim=-1)
    h = torch.bmm(x_k, params[0]) + params[1]
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = torch.bmm(h, params[2]) + params[3]
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    out = torch.bmm(h, params[4]) + params[5]
    return out[..., :obs_dim], out[..., obs_dim]


def _functional_actor_mode_phys(obs_k, actor_params, action_low, action_scale):
    """Deterministic physical mode action for H > 1 rollout continuation (detached actor!)."""
    h = F.linear(obs_k, actor_params[0], actor_params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = F.linear(h, actor_params[2], actor_params[3])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    logits = F.linear(h, actor_params[4], actor_params[5])
    a, b, _, _ = mode_softplus_params(logits)
    mu_native = a / (a + b)
    return action_low + action_scale * mu_native


def _functional_critic(x, params):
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
        self.critic = nn.Sequential(
            layer_init(nn.Linear(self.obs_dim, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, 1), std=1.0),
        )
        self.twin_model = TwinLocalModel(self.obs_dim, self.action_dim, args.model_hidden_dim)

    def get_value(self, x):
        return self.critic(x)

    def get_policy_and_value(self, x):
        alpha, beta, precision, p = mode_softplus_params(self.actor(x))
        return alpha, beta, precision, p, self.critic(x)

    def action_logprob(self, alpha, beta, native_action):
        dist = Beta(alpha, beta, validate_args=False)
        return (dist.log_prob(native_action) - self.log_action_scale).sum(-1)


def eval_q_h_detached(
    obs, act_phys, mp_det, vj_det, ap_det, action_low, action_scale, obs_dim, gamma, horizon
):
    """Evaluate H-step twin return-to-go Q_H^(k)(s_0, a_0) with strictly detached model/critic/continuation."""
    s_k = obs.unsqueeze(0).expand(2, -1, -1)
    a_k = act_phys.unsqueeze(0).expand(2, -1, -1)
    total = obs.new_zeros((2, obs.shape[0]))
    disc = 1.0
    for h in range(horizon):
        ds_k, r_k = _functional_twin_model(s_k, a_k, mp_det, obs_dim)
        total = total + disc * r_k
        s_k = (s_k + ds_k).clamp(-10.0, 10.0)
        disc = disc * gamma
        if h + 1 < horizon:
            a_k = _functional_actor_mode_phys(s_k, ap_det, action_low, action_scale)
    v_term = _functional_critic(s_k, vj_det)
    return total + disc * v_term  # [2, B]


def compute_action_slope_abs(
    obs, mu_phys, mp_det, vj_det, ap_det, action_low, action_scale, obs_dim, gamma, horizon, kappa_lcb
):
    """Exact |d Q_H^{LCB}(s, a) / d a| evaluated at current policy mean action a = mu(s)."""
    a_var = mu_phys.detach().requires_grad_(True)
    q_twin = eval_q_h_detached(
        obs, a_var, mp_det, vj_det, ap_det, action_low, action_scale, obs_dim, gamma, horizon
    )
    q_mean = 0.5 * (q_twin[0] + q_twin[1])
    q_std = 0.5 * (q_twin[0] - q_twin[1]).abs()
    q_lcb = q_mean - kappa_lcb * q_std
    g_a = torch.autograd.grad(q_lcb.sum(), a_var)[0].detach()
    return g_a.abs(), q_std.detach().mean()


def model_loss_fn(agent, obs, act_phys, ds_true, r_true, ds_std, r_std, env_boot_weights):
    ds_pred, r_pred = agent.twin_model(obs, act_phys)
    ds_err = ((ds_pred - ds_true.unsqueeze(0)) / ds_std.view(1, 1, -1)).pow(2).mean(dim=-1)
    r_err = ((r_pred - r_true.unsqueeze(0)) / r_std).pow(2)
    return ((ds_err + r_err) * env_boot_weights).mean()


def ppo_ltw_v6_loss(
    agent,
    observations,
    native_actions,
    old_logprobs,
    advantages,
    returns,
    old_values,
    abs_g_a,
    adv_std,
    model_gate,
    mp_det,
    vj_det,
    ap_det,
    args,
):
    """Compiled LTW v6 loss:
      1. Unbiased PPO clipped surrogate on A_GAE_J
      2. Non-wireheading exact linear R-spread: -r_slope_coef * mean[ sum_j sigma_orth_j * |dQ_H/da_j| / adv_std ]
         (strictly d/dz == 0, strictly concave equilibrium sigma_j* = c |g_j|/|h_j|, auto-vanishes as g_j -> 0!)
      3. Optional OOS-gated mode-only pathwise steering: -path_actor_coef * mean[ Q_H^{LCB}(s, a_mode(z)) / adv_std ]
         (precision detached, so it NEVER crushes sigma!)
    """
    alpha, beta, precision, p, newvalue = agent.get_policy_and_value(observations)
    dist = Beta(alpha, beta, validate_args=False)
    newlogprob = (dist.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (dist.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1.0) - logratio).mean()
        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()

    if args.norm_adv:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    inv_std = 1.0 / (adv_std + 1e-6)

    # 2. Exact linear non-wireheading R = sum_j sigma_orth_j * |dQ_H/da_j| / adv_std (zero grad on mode z!).
    sigma_orth = orthogonal_physical_std(p, precision, agent.action_scale)
    r_slope_val = (sigma_orth * abs_g_a).sum(dim=-1).mean() * inv_std
    r_slope_loss = -r_slope_val

    # 3. Mode-only pathwise Q_H^{LCB} steering (precision detached -> accelerates mean without crushing sigma!).
    path_loss = observations.new_zeros(())
    if args.path_actor_coef != 0.0:
        prec_det = precision.detach()
        alpha_m = 1.0 + prec_det * p
        beta_m = 1.0 + prec_det * (1.0 - p)
        mu_native = alpha_m / (alpha_m + beta_m)
        mu_phys = agent.action_low + agent.action_scale * mu_native
        q_twin = eval_q_h_detached(
            observations,
            mu_phys,
            mp_det,
            vj_det,
            ap_det,
            agent.action_low,
            agent.action_scale,
            agent.obs_dim,
            args.gamma,
            args.rollout_horizon,
        )
        q_mean = 0.5 * (q_twin[0] + q_twin[1])
        q_std = 0.5 * (q_twin[0] - q_twin[1]).abs()
        q_lcb = q_mean - args.kappa_lcb * q_std
        path_loss = -(q_lcb.mean() * inv_std)

    newvalue = newvalue.view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - returns) ** 2).mean()

    entropy_loss = entropy.mean()
    loss = (
        pg_loss
        + (args.r_slope_coef * model_gate) * r_slope_loss
        + (args.path_actor_coef * model_gate) * path_loss
        - args.ent_coef * entropy_loss
        + args.vf_coef * v_loss
    )
    metrics = torch.stack(
        (
            pg_loss.detach(),
            v_loss.detach(),
            entropy_loss.detach(),
            old_approx_kl,
            approx_kl,
            clipfrac,
            precision.detach().mean(),
            r_slope_val.detach(),
            (-path_loss).detach(),
        )
    )
    return loss, metrics


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.rollout_horizon <= 0:
        raise ValueError("rollout_horizon must be positive")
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
            "LTW v6: Strictly on-policy H-step twin local physics + non-wireheading R = c * sigma_orth * |dQ_H/da| + mode-only pathwise",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        actor_params = list(agent.actor.parameters())
        critic_params = list(agent.critic.parameters())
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
        value_model = agent.get_value

        def rollout_statistics(observations, native):
            alpha, beta, _, _, value = agent.get_policy_and_value(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native), alpha, beta

        def loss_model(
            obs, native, old_lp, adv, ret, old_v, abs_ga, adv_s, m_gate,
            mp0, mp1, mp2, mp3, mp4, mp5,
            vj0, vj1, vj2, vj3, vj4, vj5, vj6, vj7, vj8, vj9,
            ap0, ap1, ap2, ap3, ap4, ap5,
        ):
            return ppo_ltw_v6_loss(
                agent, obs, native, old_lp, adv, ret, old_v, abs_ga, adv_s, m_gate,
                (mp0, mp1, mp2, mp3, mp4, mp5),
                (vj0, vj1, vj2, vj3, vj4, vj5, vj6, vj7, vj8, vj9),
                (ap0, ap1, ap2, ap3, ap4, ap5),
                args,
            )

        def m_loss_model(obs, act_phys, ds_t, r_t, ds_s, r_s, eb):
            return model_loss_fn(agent, obs, act_phys, ds_t, r_t, ds_s, r_s, eb)

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            value_model = torch.compile(
                value_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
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
        update_metrics = torch.empty((max_updates, 9), device=device)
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

                b_values, b_logprobs, b_alpha, b_beta = rollout_statistics(b_obs, b_native)
                b_values = b_values.clone()
                b_logprobs = b_logprobs.clone()
                b_alpha = b_alpha.clone()
                b_beta = b_beta.clone()
                values = b_values.view(args.num_steps, args.num_envs)
                next_obs = transfer.observation(next_obs_np)
                tail_value = value_model(next_obs).flatten()
                trunc_values = bootstraps.resolve(value_model, device)
                advantages, returns = gae_fn(
                    batch.rewards,
                    values,
                    batch.terminations,
                    batch.truncations,
                    trunc_values,
                    tail_value,
                    args.gamma,
                    args.gae_lambda,
                )
                b_advantages = advantages.flatten().clone()
                b_returns = returns.flatten().clone()
                adv_std = b_advantages.std(unbiased=False) + 1e-6

                # Pre-fit strict OOS model validation on brand-new rollout D_i!
                if iteration > 1:
                    ds_p, r_p = agent.twin_model(b_obs, b_act_phys)
                    ds_mean = 0.5 * (ds_p[0] + ds_p[1])
                    r_mean = 0.5 * (r_p[0] + r_p[1])
                    ds_oos_r2 = explained_variance(ds_mean.flatten(), b_ds_true.flatten())
                    r_oos_r2 = explained_variance(r_mean, b_r_true)
                    non_term_flat = 1.0 - batch.terminations.flatten()
                    v_true_next = value_model(b_next_obs).flatten()
                    v_pred_next = value_model((b_obs + ds_mean).clamp(-10.0, 10.0)).flatten()
                    d0_true = b_r_true + args.gamma * non_term_flat * v_true_next - b_values
                    d0_pred = r_mean + args.gamma * non_term_flat * v_pred_next - b_values
                    d0_oos_corr = ((d0_pred - d0_pred.mean()) * (d0_true - d0_true.mean())).mean() / (
                        d0_pred.std(unbiased=False) * d0_true.std(unbiased=False) + 1e-8
                    )
                    model_gate = torch.clamp((d0_oos_corr - 0.1) / 0.3, 0.0, 1.0)
                else:
                    ds_oos_r2 = b_obs.new_zeros(())
                    r_oos_r2 = b_obs.new_zeros(())
                    d0_oos_corr = b_obs.new_zeros(())
                    model_gate = b_obs.new_zeros(())

            # Stage 1 (strictly on-policy): Train twin 1-step local model on D_i!
            m_loss_last = b_obs.new_zeros(())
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
                            env_boot_full[:, indices],
                        )
                        model_optimizer.zero_grad(set_to_none=True)
                        ml.backward()
                        nn.utils.clip_grad_norm_(model_params, args.max_grad_norm)
                        model_optimizer.step()
                        m_loss_last = ml.detach()

            # Snapshot strictly detached model, critic, and continuation actor params, and compute exact |dQ_H/da|!
            mp_det = tuple(p.detach().clone() for p in model_params)
            vj_det = tuple(p.detach().clone() for p in critic_params)
            ap_det = tuple(p.detach().clone() for p in actor_params)
            with timer.span("slope"):
                mu_native = b_alpha / (b_alpha + b_beta)
                mu_phys = agent.action_low + agent.action_scale * mu_native
                abs_g_a, q_std_mean_t = compute_action_slope_abs(
                    b_obs,
                    mu_phys,
                    mp_det,
                    vj_det,
                    ap_det,
                    agent.action_low,
                    agent.action_scale,
                    agent.obs_dim,
                    args.gamma,
                    args.rollout_horizon,
                    args.kappa_lcb,
                )
                if args.grad_a_clip > 0.0:
                    abs_g_a = torch.clamp(abs_g_a, max=args.grad_a_clip * adv_std)

            # Stage 2: Update actor (PPO + exact linear R-spread + mode-only pathwise Q_H) & V_J!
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
                            b_advantages[indices],
                            b_returns[indices],
                            b_values[indices],
                            abs_g_a[indices],
                            adv_std,
                            model_gate,
                            *mp_det,
                            *vj_det,
                            *ap_det,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(actor_params + critic_params, args.max_grad_norm)
                        optimizer.step()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            if iteration % log_interval == 0 or iteration == args.num_iterations:
                last = update_metrics[updates - 1]
                logged = gather_metrics(
                    {
                        "losses/policy_loss": last[0],
                        "losses/value_loss": last[1],
                        "losses/entropy": last[2],
                        "losses/old_approx_kl": last[3],
                        "losses/approx_kl": last[4],
                        "losses/clipfrac": update_metrics[:updates, 5].mean(),
                        "losses/model_loss": m_loss_last,
                        "losses/explained_variance": explained_variance(b_values, b_returns),
                        "ltw/precision_mean": last[6],
                        "ltw/r_slope_obj": last[7],
                        "ltw/path_actor_obj": last[8],
                        "ltw/abs_g_a_mean": abs_g_a.mean(),
                        "ltw/q_std_mean": q_std_mean_t,
                        "ltw/ds_oos_r2": ds_oos_r2,
                        "ltw/r_oos_r2": r_oos_r2,
                        "ltw/d0_oos_corr": d0_oos_corr,
                        "ltw/model_gate": model_gate,
                    }
                )
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name and "oos_r2" not in name
                ):
                    raise FloatingPointError("nonfinite LTW v6 learner metrics")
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
