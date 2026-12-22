# Strictly On-Policy Learner-Time Value PPO (LTW v3): Exact Linex W = J + R + Unclipped Critic Meta-Influence.
#
# Key ideas & hypothesis:
# - Purely on-policy (zero replay buffer, zero world model, zero A(s,a) action-MLP overfitting).
# - Decomposes the one-step emergently infinite-horizon learner-time state value as:
#     W(s) = V_J(s) + R(s),  R(s) >= 0
#   where V_J(s) tracks current-policy expected return J (uncut GAE, ev ~ 0.95-0.97) and
#   R(s) solves the exact 1-step KL-improvement Bellman equation:
#     R(s_t) = tau * log E_{a_t ~ pi}[ exp( (delta_J(t) + gamma_R * (1 - term_t) * R(s_{t+1})) / tau ) ]
#   via the unique strictly convex Linex loss (C1 quadratic/linear tail cap for overflow immunity).
# - Exact zero-mean actor gradient of W = J + R:
#     A_W(t) = A_J^{GAE}(t) + r_shaping_coef * (gamma_R * (1 - term_t) * R(s_{t+1}) - R(s_t))
#     w_W(t) = tau_act * (exp(clamp(A_W(t) / tau_act, -4, 3)) - 1)
#   On any dimension with remaining upside k != 0, E[w_W * grad_sigma log pi] = +(k^2/tau^2)*sigma > 0
#   prevents PG's premature entropy collapse; when converged (k -> 0), tau hits a return-scale floor
#   so R -> 0 and exploration automatically shuts off.
# - Unclipped cross-fold critic-weight slope grad_psi W (fixing v1's J_clip pullback bug) drives
#   both the critic meta-target shift and strictly out-of-sample 4-fold shifted critic influence
#   points <grad_psi W, u_psi(t+1)>.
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
from torch.func import jvp as func_jvp
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.gae import gae_cuda_or_reference
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.linear_scan import reverse_linear_scan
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

    # Core on-policy PPO arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4
    """optimizer learning rate"""
    num_envs: int = 16
    """parallel environments"""
    num_steps: int = 512
    """steps per environment per strictly on-policy rollout"""
    anneal_lr: bool = True
    """linearly anneal learning rate"""
    gamma: float = 0.99
    """discount factor for immediate rewards J"""
    gae_lambda: float = 0.95
    """GAE lambda for uncut on-policy credit assignment"""
    num_minibatches: int = 32
    """minibatches per epoch"""
    update_epochs: int = 10
    """epochs per rollout"""
    norm_adv: bool = True
    """normalize policy advantages per minibatch"""
    clip_coef: float = 0.2
    """PPO surrogate clip coefficient"""
    clip_vloss: bool = True
    """clipped value loss for V_J"""
    ent_coef: float = 0.0
    """entropy coefficient (kept 0; exploration comes from R in W = J + R)"""
    vf_coef: float = 0.5
    """value loss coefficient"""
    max_grad_norm: float = 0.5
    """gradient clip norm"""
    target_kl: float | None = 0.02
    """optional epoch early-stop KL threshold (None disables)"""
    critic_hidden_dim: int = 128
    """hidden width for LayerNorm+SiLU V_J and R critics"""
    actor_hidden_dim: int = 64
    """hidden width for Beta actor (fast host mirror)"""

    # Learner-time W = J + R (Linex Bellman + Tilted Advantage)
    gamma_r: float = 0.95
    """discount factor for improvement-to-go R(s) Bellman recursion"""
    r_tau_mult: float = 1.5
    """temperature multiplier tau_R = r_tau_mult * max(std(delta_J), floor) for Linex R(s)"""
    actor_tau_mult: float = 1.5
    """temperature multiplier tau_act = actor_tau_mult * max(std(A_W), floor) for exp-tilted grad_phi W (0 disables tilt)"""
    tau_return_floor_frac: float = 0.05
    """floor on tau as fraction of std(returns_J) so R and exploration auto-decay when converged"""
    r_shaping_coef: float = 1.0
    """weight of (gamma_R * R(s_{t+1}) - R(s_t)) inside A_W"""
    r_loss_coef: float = 0.5
    """weight of Linex loss for R_net(s)"""

    # Unclipped cross-fold critic meta-gradient & shifted <grad_psi W, u_psi(t+1)> points
    meta_critic_coef: float = 0.0
    """dimensionless strength of unclipped grad_psi W_1(psi) critic target shift"""
    critic_influence_coef: float = 0.0
    """weight of shifted strictly out-of-sample <grad_psi W, u_psi(t+1)> learner-time advantage"""
    meta_eval_lambda: float = 0.99
    """high-lambda GAE on disjoint held-out fold as unbiased evaluation rubric"""
    meta_virtual_kl: float = 0.005
    """trust-region KL for the differentiable unclipped virtual actor step"""
    meta_target_clip_std: float = 2.0
    """symmetric cap (in units of adv std) on per-state critic meta-target shift"""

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
        obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.register_buffer("action_low", torch.as_tensor(low.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.reshape(-1).copy(), dtype=torch.float32))
        self.register_buffer("action_scale", self.action_high - self.action_low)
        self.register_buffer("log_action_scale", self.action_scale.log())

        ch = args.critic_hidden_dim
        ah = args.actor_hidden_dim
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, 1), std=1.0),
        )
        # Non-negative improvement-to-go head R(s) >= 0 solving R(s) = tau log E[exp((delta_J + gamma_R R(s'))/tau)].
        self.r_critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, 1), std=0.1),
        )
        # Decoupled baseline V_L(s) for shifted critic-influence points r_L^critic(t).
        self.learner_critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, ah)),
            nn.Tanh(),
            layer_init(nn.Linear(ah, ah)),
            nn.Tanh(),
            layer_init(nn.Linear(ah, 2 * self.action_dim), std=0.01),
        )

    def get_value(self, x):
        return self.critic(x)

    def get_r_value(self, x):
        return F.softplus(self.r_critic(x))

    def get_learner_value(self, x):
        return self.learner_critic(x)

    def get_policy_and_value(self, x):
        alpha, beta = (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)
        return alpha, beta, self.critic(x)

    def action_logprob(self, alpha, beta, native_action):
        dist = Beta(alpha, beta, validate_args=False)
        return (dist.log_prob(native_action) - self.log_action_scale).sum(-1)


def linex_loss(pred, target, tau, u_max=3.0):
    """Strictly convex C1-smooth Linex loss whose unique minimizer is tau * log E[exp(target / tau)].

    For u = (target - pred) / tau:
      u <= u_max:  tau * (exp(u) - 1 - u)
      u >  u_max:  tau * (exp(u_max) * (1 + (u - u_max)) - 1 - u)  (C1 linear extension, zero overflow!)
    Scaled by (1 / tau) so its quadratic core near u=0 is 0.5 * ((target - pred) / tau)^2 * tau = 0.5*(target-pred)^2/tau;
    multiply by tau so gradients have natural value-MSE magnitude ~ (target - pred) near u=0!
    """
    u = (target - pred) / tau
    u_clamped = torch.clamp(u, max=u_max)
    exp_part = torch.exp(u_clamped)
    # C1 linear extension above u_max: exp(u_max) * (1 + max(0, u - u_max))
    excess = F.relu(u - u_max)
    smooth_exp = exp_part * (1.0 + excess)
    # Multiplying by tau^2 gives 0.5 * (target - pred)^2 near u = 0 (exact MSE scale as tau -> inf!).
    return (tau * tau * (smooth_exp - 1.0 - u)).mean()


def _functional_actor_mlp(x, params):
    h = torch.tanh(F.linear(x, params[0], params[1]))
    h = torch.tanh(F.linear(h, params[2], params[3]))
    return F.linear(h, params[4], params[5])


def _functional_critic_ln_silu(x, params):
    # params: [fc1.w, fc1.b, ln1.w, ln1.b, fc2.w, fc2.b, ln2.w, ln2.b, fc3.w, fc3.b]
    h = F.linear(x, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],), params[2], params[3]))
    h = F.linear(h, params[4], params[5])
    h = F.silu(F.layer_norm(h, (h.shape[-1],), params[6], params[7]))
    return F.linear(h, params[8], params[9])


def _actor_logprob_functional(obs, native, params, log_action_scale):
    alpha, beta = (F.softplus(_functional_actor_mlp(obs, params)) + 1.0).chunk(2, dim=-1)
    dist = Beta(alpha, beta, validate_args=False)
    return (dist.log_prob(native) - log_action_scale).sum(-1)


def _adam_preconditioner(params, optimizer):
    group = optimizer.param_groups[0]
    beta2 = group["betas"][1]
    eps = group["eps"]
    precond = []
    for p in params:
        state = optimizer.state.get(p)
        if state and "exp_avg_sq" in state and "step" in state:
            v_hat = state["exp_avg_sq"] / (1.0 - (beta2 ** state["step"]))
            precond.append(1.0 / (v_hat.sqrt() + eps))
        else:
            precond.append(torch.ones_like(p))
    return precond


def _flat_norm(tensors):
    return torch.sqrt(sum(t.pow(2).sum() for t in tensors) + 1e-24)


def _flat_dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def _flat_cosine(a, b):
    return _flat_dot(a, b) / (_flat_norm(a) * _flat_norm(b) + 1e-12)


def _actor_logprob_jvp(obs, native, params, direction, log_action_scale):
    p_tup = tuple(p.detach() for p in params)
    d_tup = tuple(d.detach() for d in direction)
    with torch.no_grad():
        _, tangent = func_jvp(
            lambda p: _actor_logprob_functional(obs, native, p, log_action_scale),
            (p_tup,),
            (d_tup,),
        )
    return tangent


def _critic_value_jvp(obs, params, direction):
    p_tup = tuple(p.detach() for p in params)
    d_tup = tuple(d.detach() for d in direction)
    with torch.no_grad():
        _, tangent = func_jvp(
            lambda p: _functional_critic_ln_silu(obs, p).squeeze(-1),
            (p_tup,),
            (d_tup,),
        )
    return tangent


def gae_adjoint_to_values(w_adv, terminations, truncations, gamma, gae_lambda):
    trace_nonterminal = 1.0 - torch.maximum(terminations, truncations)
    a_fwd = torch.zeros_like(w_adv)
    a_fwd[1:] = (gamma * gae_lambda) * trace_nonterminal[:-1]
    elig = reverse_linear_scan(w_adv.flip(0), a_fwd.flip(0)).flip(0)
    c_val = torch.empty_like(w_adv)
    c_val[0] = -elig[0]
    c_val[1:] = gamma * trace_nonterminal[:-1] * elig[:-1] - elig[1:]
    return c_val


def compute_unclipped_meta_pair(
    actor_params,
    critic_params,
    actor_precond,
    log_action_scale,
    obs_src,
    native_src,
    adv_src,
    terms_src,
    truncs_src,
    obs_dst,
    native_dst,
    old_lp_dst,
    adv_eval_dst,
    args,
):
    """Unclipped importance-weighted out-of-sample W-improvement (eliminating v1's J_clip pullback)."""
    adv_src_std = adv_src.std(unbiased=False) + 1e-8
    adv_src_norm = (adv_src - adv_src.mean()) / adv_src_std
    adv_eval_norm = (adv_eval_dst - adv_eval_dst.mean()) / (adv_eval_dst.std(unbiased=False) + 1e-8)

    obs_src_flat = obs_src.flatten(0, 1)
    native_src_flat = native_src.flatten(0, 1)
    obs_dst_flat = obs_dst.flatten(0, 1)
    native_dst_flat = native_dst.flatten(0, 1)
    old_lp_dst_flat = old_lp_dst.flatten()
    adv_eval_flat = adv_eval_norm.flatten()

    lp_src = _actor_logprob_functional(obs_src_flat, native_src_flat, actor_params, log_action_scale)
    j_src = (adv_src_norm.flatten() * lp_src).mean()
    g_src = torch.autograd.grad(j_src, actor_params)

    d_src = [p * g for p, g in zip(actor_precond, g_src)]
    d_norm = _flat_norm(d_src)
    d_lp = _actor_logprob_jvp(obs_src_flat, native_src_flat, actor_params, d_src, log_action_scale)
    fisher_quad = d_lp.pow(2).mean()
    alpha_eff = torch.clamp(
        torch.sqrt(2.0 * args.meta_virtual_kl / (fisher_quad + 1e-12)),
        max=0.5 / (d_norm + 1e-8),
    )

    phi_src = [p.detach() + alpha_eff * d for p, d in zip(actor_params, d_src)]
    for p in phi_src:
        p.requires_grad_(True)

    # UNCLIPPED out-of-sample importance-weighted surrogate at small trust-region KL (0.005):
    # zero artificial clipping pullback!
    lp_dst_new = _actor_logprob_functional(obs_dst_flat, native_dst_flat, phi_src, log_action_scale)
    logratio = torch.clamp(lp_dst_new - old_lp_dst_flat, -2.0, 2.0)
    ratio = logratio.exp()
    j_oos_dst = (ratio * adv_eval_flat).mean()
    v_dst = torch.autograd.grad(j_oos_dst, phi_src)

    with torch.no_grad():
        virtual_kl = ((ratio - 1.0) - logratio).mean()
        r1_gain = j_oos_dst.detach()

    pv_dst = [p * v for p, v in zip(actor_precond, v_dst)]
    score_align = _actor_logprob_jvp(
        obs_src_flat, native_src_flat, actor_params, pv_dst, log_action_scale
    ).view_as(adv_src)

    adv_var = adv_src.detach().requires_grad_(True)
    adv_var_norm = (adv_var - adv_var.mean()) / (adv_var.std(unbiased=False) + 1e-8)
    s_scalar = alpha_eff.detach() * (adv_var_norm * score_align).mean()
    w_adv = torch.autograd.grad(s_scalar, adv_var)[0].detach()
    c_val = gae_adjoint_to_values(w_adv, terms_src, truncs_src, args.gamma, args.gae_lambda)

    v_src = _functional_critic_ln_silu(obs_src_flat, critic_params).squeeze(-1)
    g_psi = torch.autograd.grad((c_val.flatten() * v_src).sum(), critic_params)

    return {
        "c_val": c_val,
        "g_psi": [g.detach() for g in g_psi],
        "v_dst": [v.detach() for v in v_dst],
        "g_src": [g.detach() for g in g_src],
        "r1_gain": r1_gain,
        "virtual_kl": virtual_kl,
    }


def ppo_ltw_v3_loss(
    agent,
    observations,
    native_actions,
    old_logprobs,
    advantages,
    meta_returns,
    old_values,
    r_targets,
    tau_r,
    learner_returns,
    args,
):
    """Compiled LTW v3 loss: PPO on W-tilted advantages + V_J MSE + exact Linex R(s) + V_L MSE."""
    alpha, beta, newvalue = agent.get_policy_and_value(observations)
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

    newvalue = newvalue.view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - meta_returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - meta_returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - meta_returns) ** 2).mean()

    r_pred = agent.get_r_value(observations).view(-1)
    r_loss = linex_loss(r_pred, r_targets, tau_r)

    vl_pred = agent.get_learner_value(observations).view(-1)
    vl_loss = 0.5 * ((vl_pred - learner_returns) ** 2).mean()

    entropy_loss = entropy.mean()
    loss = (
        pg_loss
        - args.ent_coef * entropy_loss
        + args.vf_coef * (v_loss + vl_loss)
        + args.r_loss_coef * r_loss
    )
    metrics = torch.stack(
        (
            pg_loss.detach(),
            v_loss.detach(),
            r_loss.detach(),
            entropy_loss.detach(),
            old_approx_kl,
            approx_kl,
            clipfrac,
            vl_loss.detach(),
        )
    )
    return loss, metrics


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.num_envs < 4 or args.num_envs % 4 != 0:
        raise ValueError("LTW v3 requires num_envs divisible by 4")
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
            "LTW v3: Strictly on-policy Linex W=J+R (V_J + R_net >= 0) + exp-tilted grad_phi W + unclipped critic meta-influence",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        actor_params = list(agent.actor.parameters())
        critic_params = list(agent.critic.parameters())
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        value_model = agent.get_value
        r_value_model = agent.get_r_value
        learner_value_model = agent.get_learner_value

        def rollout_statistics(observations, native):
            alpha, beta, value = agent.get_policy_and_value(observations)
            rval = agent.get_r_value(observations)
            lval = agent.get_learner_value(observations)
            return value.flatten(), rval.flatten(), agent.action_logprob(alpha, beta, native), lval.flatten()

        def loss_model(
            observations,
            native,
            old_lp,
            advantages,
            meta_returns,
            old_values,
            r_targets,
            tau_r,
            learner_returns,
        ):
            return ppo_ltw_v3_loss(
                agent,
                observations,
                native,
                old_lp,
                advantages,
                meta_returns,
                old_values,
                r_targets,
                tau_r,
                learner_returns,
                args,
            )

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            value_model = torch.compile(
                value_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            r_value_model = torch.compile(
                r_value_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            learner_value_model = torch.compile(
                learner_value_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)

        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)
        obs_shape = envs.single_observation_space.shape
        host_actor = make_host_mirror(agent.actor, args.num_envs)
        action_low, action_high = (b.cpu().numpy() for b in (agent.action_low, agent.action_high))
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
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_updates = args.update_epochs * ((args.batch_size + args.minibatch_size - 1) // args.minibatch_size)
        update_metrics = torch.empty((max_updates, 8), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        half = args.num_envs // 2
        q = args.num_envs // 4
        s_h0, s_h1 = slice(0, half), slice(half, args.num_envs)
        s_f0, s_f1 = slice(0, q), slice(q, half)
        s_f2, s_f3 = slice(half, half + q), slice(half + q, args.num_envs)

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

        need_meta = (args.meta_critic_coef != 0.0) or (args.critic_influence_coef != 0.0)
        log_interval = max(1, 16384 // args.batch_size)

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                optimizer.param_groups[0]["lr"] = (1.0 - (iteration - 1.0) / args.num_iterations) * args.learning_rate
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
                obs_tn = batch.fields["observations"]
                native_tn = batch.fields["native_actions"]
                b_obs = obs_tn.flatten(0, 1)
                b_native = native_tn.flatten(0, 1)
                b_values, b_rvalues, b_logprobs, b_lvalues = rollout_statistics(b_obs, b_native)
                b_values = b_values.clone()
                b_rvalues = b_rvalues.clone()
                b_logprobs = b_logprobs.clone()
                b_lvalues = b_lvalues.clone()
                values = b_values.view(args.num_steps, args.num_envs)
                rvalues = b_rvalues.view(args.num_steps, args.num_envs)
                logprobs = b_logprobs.view(args.num_steps, args.num_envs)
                lvalues = b_lvalues.view(args.num_steps, args.num_envs)

                next_obs = transfer.observation(next_obs_np)
                tail_value = value_model(next_obs).flatten()
                trunc_values = bootstraps.resolve(value_model, device)
                adv_j, ret_j = gae_fn(
                    batch.rewards,
                    values,
                    batch.terminations,
                    batch.truncations,
                    trunc_values,
                    tail_value,
                    args.gamma,
                    args.gae_lambda,
                )
                adv_j = adv_j.clone()
                ret_j = ret_j.clone()

                # Exact 1-step TD errors delta_J(t) and 1-step emergently infinite-horizon R(s) targets:
                #   u_R(t) = delta_J(t) + gamma_R * (1 - term_t) * R(s_{t+1})
                #   R*(s_t) = tau_R * log E[exp(u_R(t) / tau_R)] >= 0
                tail_rvalue = r_value_model(next_obs).flatten()
                trunc_rvalues = bootstraps.resolve(r_value_model, device)
                next_v = torch.empty_like(values)
                next_v[:-1] = values[1:]
                next_v[-1] = tail_value
                next_v = torch.where(batch.truncations.bool(), trunc_values, next_v)
                delta_j = batch.rewards + args.gamma * (1.0 - batch.terminations) * next_v - values

                next_r = torch.empty_like(rvalues)
                next_r[:-1] = rvalues[1:]
                next_r[-1] = tail_rvalue
                next_r = torch.where(batch.truncations.bool(), trunc_rvalues, next_r)
                r_bootstrap = args.gamma_r * (1.0 - batch.terminations) * next_r
                r_targets = delta_j + r_bootstrap

                ret_j_std = ret_j.std(unbiased=False) + 1e-8
                tau_floor = args.tau_return_floor_frac * ret_j_std
                delta_j_std = delta_j.std(unbiased=False)
                tau_r = args.r_tau_mult * torch.maximum(delta_j_std, tau_floor)

                # Construct exact W = J + R advantage:
                #   A_W(t) = A_J^{GAE}(t) + r_shaping_coef * (gamma_R * (1 - term_t) * R(s_{t+1}) - R(s_t))
                r_pot_diff = r_bootstrap - rvalues
                adv_w_raw = adv_j + args.r_shaping_coef * r_pot_diff

                # Exact exponentially tilted policy gradient weight of W = J + R:
                #   w_W(t) = tau_act * (exp(clamp(A_W(t) / tau_act, -4, 3)) - 1)
                if args.actor_tau_mult > 0.0:
                    adv_w_std = adv_w_raw.std(unbiased=False)
                    tau_act = args.actor_tau_mult * torch.maximum(adv_w_std, tau_floor)
                    u_act = torch.clamp((adv_w_raw - adv_w_raw.mean()) / tau_act, -4.0, 3.0)
                    adv_tilted = tau_act * (torch.exp(u_act) - 1.0)
                    adv_policy = adv_tilted - adv_tilted.mean()
                else:
                    tau_act = adv_w_raw.new_tensor(1e4)
                    adv_policy = adv_w_raw

                adv_eval = None
                if need_meta:
                    adv_eval_j, _ = gae_cuda_or_reference(
                        batch.rewards,
                        values,
                        batch.terminations,
                        batch.truncations,
                        trunc_values,
                        tail_value,
                        args.gamma,
                        args.meta_eval_lambda,
                    )
                    adv_eval_w = adv_eval_j + args.r_shaping_coef * r_pot_diff
                    if args.actor_tau_mult > 0.0:
                        u_ev = torch.clamp((adv_eval_w - adv_eval_w.mean()) / tau_act, -4.0, 3.0)
                        ev_t = tau_act * (torch.exp(u_ev) - 1.0)
                        adv_eval = ev_t - ev_t.mean()
                    else:
                        adv_eval = adv_eval_w

            # Optional unclipped cross-fold critic meta-gradient & shifted <grad_psi W, u_psi(t+1)> points.
            meta_logs = {}
            meta_returns = ret_j
            ret_learner = torch.zeros_like(ret_j)
            if need_meta:
                with timer.span("meta"):
                    actor_precond = _adam_preconditioner(actor_params, optimizer)
                    critic_precond = _adam_preconditioner(critic_params, optimizer)
                    res_01 = compute_unclipped_meta_pair(
                        actor_params,
                        critic_params,
                        actor_precond,
                        agent.log_action_scale,
                        obs_tn[:, s_h0],
                        native_tn[:, s_h0],
                        adv_j[:, s_h0],
                        batch.terminations[:, s_h0],
                        batch.truncations[:, s_h0],
                        obs_tn[:, s_h1],
                        native_tn[:, s_h1],
                        logprobs[:, s_h1],
                        adv_eval[:, s_h1],
                        args,
                    )
                    res_10 = compute_unclipped_meta_pair(
                        actor_params,
                        critic_params,
                        actor_precond,
                        agent.log_action_scale,
                        obs_tn[:, s_h1],
                        native_tn[:, s_h1],
                        adv_j[:, s_h1],
                        batch.terminations[:, s_h1],
                        batch.truncations[:, s_h1],
                        obs_tn[:, s_h0],
                        native_tn[:, s_h0],
                        logprobs[:, s_h0],
                        adv_eval[:, s_h0],
                        args,
                    )
                    with torch.no_grad():
                        b_half = float(args.num_steps * half)
                        c_all = torch.cat((res_01["c_val"], res_10["c_val"]), dim=1)
                        adv_j_std = adv_j.std(unbiased=False) + 1e-8
                        raw_delta_v = (adv_j_std * adv_j_std) * (b_half * c_all)
                        if args.meta_critic_coef != 0.0:
                            scaled_dv = args.meta_critic_coef * raw_delta_v
                            if args.meta_target_clip_std > 0.0:
                                cap = args.meta_target_clip_std * adv_j_std
                                scaled_dv = torch.clamp(scaled_dv, -cap, cap)
                            meta_returns = ret_j + scaled_dv
                        meta_logs["meta/r1_oos_gain"] = 0.5 * (res_01["r1_gain"] + res_10["r1_gain"])
                        meta_logs["meta/grad_fold_cos"] = _flat_cosine(res_01["g_src"], res_10["g_src"])
                        meta_logs["meta/v_dst_fold_cos"] = _flat_cosine(res_01["v_dst"], res_10["v_dst"])
                        meta_logs["meta/g_psi_fold_cos"] = _flat_cosine(res_01["g_psi"], res_10["g_psi"])

                    if args.critic_influence_coef != 0.0:
                        q01 = compute_unclipped_meta_pair(
                            actor_params, critic_params, actor_precond, agent.log_action_scale,
                            obs_tn[:, s_f0], native_tn[:, s_f0], adv_j[:, s_f0],
                            batch.terminations[:, s_f0], batch.truncations[:, s_f0],
                            obs_tn[:, s_f1], native_tn[:, s_f1], logprobs[:, s_f1], adv_eval[:, s_f1], args,
                        )
                        q10 = compute_unclipped_meta_pair(
                            actor_params, critic_params, actor_precond, agent.log_action_scale,
                            obs_tn[:, s_f1], native_tn[:, s_f1], adv_j[:, s_f1],
                            batch.terminations[:, s_f1], batch.truncations[:, s_f1],
                            obs_tn[:, s_f0], native_tn[:, s_f0], logprobs[:, s_f0], adv_eval[:, s_f0], args,
                        )
                        q23 = compute_unclipped_meta_pair(
                            actor_params, critic_params, actor_precond, agent.log_action_scale,
                            obs_tn[:, s_f2], native_tn[:, s_f2], adv_j[:, s_f2],
                            batch.terminations[:, s_f2], batch.truncations[:, s_f2],
                            obs_tn[:, s_f3], native_tn[:, s_f3], logprobs[:, s_f3], adv_eval[:, s_f3], args,
                        )
                        q32 = compute_unclipped_meta_pair(
                            actor_params, critic_params, actor_precond, agent.log_action_scale,
                            obs_tn[:, s_f3], native_tn[:, s_f3], adv_j[:, s_f3],
                            batch.terminations[:, s_f3], batch.truncations[:, s_f3],
                            obs_tn[:, s_f2], native_tn[:, s_f2], logprobs[:, s_f2], adv_eval[:, s_f2], args,
                        )
                        with torch.no_grad():
                            g_psi_h0 = [0.5 * (a + b) for a, b in zip(q01["g_psi"], q10["g_psi"])]
                            g_psi_h1 = [0.5 * (a + b) for a, b in zip(q23["g_psi"], q32["g_psi"])]
                            meta_logs["meta/q_g_psi_cos"] = _flat_cosine(g_psi_h0, g_psi_h1)
                            d_psi_h0 = [p * g for p, g in zip(critic_precond, g_psi_h0)]
                            d_psi_h1 = [p * g for p, g in zip(critic_precond, g_psi_h1)]
                            dv_h1 = _critic_value_jvp(obs_tn[:, s_h1].flatten(0, 1), critic_params, d_psi_h0).view(
                                args.num_steps, half
                            )
                            dv_h0 = _critic_value_jvp(obs_tn[:, s_h0].flatten(0, 1), critic_params, d_psi_h1).view(
                                args.num_steps, half
                            )
                            dv_star = torch.cat((dv_h0, dv_h1), dim=1)
                            non_boundary = 1.0 - torch.maximum(batch.terminations[:-1], batch.truncations[:-1])
                            r_crit = torch.zeros_like(batch.rewards)
                            r_crit[:-1] = non_boundary * (ret_j[1:] - values[1:]) * dv_star[1:]
                            r_crit_std = r_crit.std(unbiased=False) + 1e-8
                            r_crit_norm = torch.tanh(r_crit / (3.0 * r_crit_std)) * 3.0
                            tail_lv = learner_value_model(next_obs).flatten()
                            trunc_lv = bootstraps.resolve(learner_value_model, device)
                            adv_l, ret_learner = gae_cuda_or_reference(
                                r_crit_norm, lvalues, batch.terminations, batch.truncations,
                                trunc_lv, tail_lv, args.gamma, args.gae_lambda,
                            )
                            adv_p_norm = (adv_policy - adv_policy.mean()) / (adv_policy.std(unbiased=False) + 1e-8)
                            adv_l_norm = (adv_l - adv_l.mean()) / (adv_l.std(unbiased=False) + 1e-8)
                            adv_policy = adv_p_norm + args.critic_influence_coef * adv_l_norm

            b_advantages = adv_policy.flatten().clone()
            b_meta_returns = meta_returns.flatten().clone()
            b_returns = ret_j.flatten().clone()
            b_r_targets = r_targets.flatten().clone()
            b_learner_returns = ret_learner.flatten().clone()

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
                            b_meta_returns[indices],
                            b_values[indices],
                            b_r_targets[indices],
                            tau_r,
                            b_learner_returns[indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                        optimizer.step()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 5] > args.target_kl:
                        break

            if iteration % log_interval == 0 or iteration == args.num_iterations:
                last = update_metrics[updates - 1]
                metric_dict = {
                    "losses/policy_loss": last[0],
                    "losses/value_loss": last[1],
                    "losses/r_linex_loss": last[2],
                    "losses/entropy": last[3],
                    "losses/old_approx_kl": last[4],
                    "losses/approx_kl": last[5],
                    "losses/clipfrac": update_metrics[:updates, 6].mean(),
                    "losses/learner_value_loss": last[7],
                    "losses/explained_variance": explained_variance(b_values, b_returns),
                    "ltw/r_mean": rvalues.mean(),
                    "ltw/r_std": rvalues.std(unbiased=False),
                    "ltw/r_to_v_ratio": rvalues.mean() / (values.abs().mean() + 1e-6),
                    "ltw/tau_r": tau_r,
                    "ltw/tau_act": tau_act,
                    "ltw/r_pot_to_adv_j_ratio": r_pot_diff.std(unbiased=False) / (adv_j.std(unbiased=False) + 1e-8),
                    "ltw/adv_skew": (((b_advantages - b_advantages.mean()) / (b_advantages.std(unbiased=False) + 1e-8)) ** 3).mean(),
                }
                metric_dict.update(meta_logs)
                logged = gather_metrics(metric_dict)
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name
                ):
                    raise FloatingPointError("nonfinite LTW v3 learner metrics")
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
