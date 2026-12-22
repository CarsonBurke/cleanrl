# Learner-Time Value Gradient PPO (LTW v1): W(theta) = J(theta) + R(theta).
#
# Key ideas & hypothesis:
# - Standard Policy Gradient optimizes only immediate performance J(phi), missing
#   expected improvement-to-go R(phi, psi) where both actor weights phi and critic
#   weights psi determine future learning outcomes.
# - Using disjoint environment folds of the current rollout (zero lag, zero
#   self-correlation), we compute the exact differentiable 1-step out-of-sample
#   improvement R_1(phi, psi) through an Adam-preconditioned, KL-calibrated
#   virtual actor update evaluated with high-lambda (0.99) clipped PPO returns.
# - Via exact GAE-adjoint eligibility traces, grad_psi R_1(psi) reduces cleanly
#   to a dimensionally calibrated per-state critic target shift inside PPO's
#   compiled minibatch loss (so the critic learns for future policy improvement,
#   not only MSE on stale returns).
# - Using strictly independent 4-fold crossed out-of-sample slopes (grad_phi W,
#   grad_psi W), we evaluate next-state-shifted one-step learner-time advantage
#   points <grad W, u(t+1)> (eliminating both the z_t^2 bad-action artifact and
#   the 50% advantage sign-flip bug) and propagate them via episode GAE with a
#   decoupled auxiliary baseline V_L(s) to drive exploration toward states that
#   genuinely improve future actor and critic updates.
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
from cleanrl.shared.sampling import make_beta_sampler, sample_beta_actions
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
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8000000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4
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
    num_minibatches: int = 32
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function"""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float | None = None
    """the target KL divergence threshold"""

    # Learner-time W = J + R controls
    meta_critic_coef: float = 0.5
    """dimensionless strength of grad_psi R_1(psi) critic target shift"""
    critic_influence_coef: float = 0.1
    """weight of next-state shifted <grad_psi W, u_psi(t+1)> learner-time advantage"""
    actor_influence_coef: float = 0.0
    """weight of next-state shifted <grad_phi W, u_phi(t+1)> learner-time advantage"""
    meta_eval_lambda: float = 0.99
    """high-lambda GAE used on disjoint held-out folds as unbiased evaluation rubric"""
    meta_virtual_kl: float = 0.01
    """trust-region KL for the differentiable virtual actor step phi_src"""
    learner_gamma: float = 0.99
    """episode discount factor for propagating shifted learner-time rewards r_L(t)"""
    learner_gae_lambda: float = 0.95
    """GAE lambda for shifted learner-time rewards r_L(t)"""
    meta_target_clip_std: float = 2.0
    """symmetric cap (in units of adv std) on per-state critic meta-target shift"""

    # Execution controls
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync for other continuous environments"""
    env_threads: int = 2
    """maximum physics threads"""
    compile: bool = True
    """compile deterministic policy statistics, PPO loss and GAE"""
    compile_mode: str = "reduce-overhead"
    """PyTorch compilation mode for fixed-shape paths"""
    non_blocking_transfers: bool = False
    """opt into event-protected asynchronous pinned transfers"""
    staggered_starts: bool = True
    """stagger parallel environments; warmup counts toward total_timesteps"""

    # Runtime fields
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs):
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
        self.critic = nn.Sequential(
            layer_init(nn.Linear(observation_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(observation_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 2 * self.action_dim), std=0.01),
        )
        # Auxiliary baseline V_L(s) for shifted learner-time rewards r_L(t).
        # Completely decoupled from self.critic so it never perturbs env values.
        self.learner_critic = nn.Sequential(
            layer_init(nn.Linear(observation_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )

    def get_value(self, x):
        return self.critic(x)

    def get_learner_value(self, x):
        return self.learner_critic(x)

    def get_policy_and_value(self, x):
        alpha, beta = (F.softplus(self.actor(x)) + 1.0).chunk(2, dim=-1)
        return alpha, beta, self.critic(x)

    def action_logprob(self, alpha, beta, native_action):
        distribution = Beta(alpha, beta, validate_args=False)
        return (distribution.log_prob(native_action) - self.log_action_scale).sum(-1)

    def get_action_and_value(self, x, action=None):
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


def _functional_mlp(x, params):
    """Evaluate a 3-layer Tanh Sequential MLP with explicit parameter list."""
    h = torch.tanh(F.linear(x, params[0], params[1]))
    h = torch.tanh(F.linear(h, params[2], params[3]))
    return F.linear(h, params[4], params[5])


def _actor_logprob_functional(obs, native, params, log_action_scale):
    out = _functional_mlp(obs, params)
    alpha, beta = (F.softplus(out) + 1.0).chunk(2, dim=-1)
    distribution = Beta(alpha, beta, validate_args=False)
    return (distribution.log_prob(native) - log_action_scale).sum(-1)


def _adam_preconditioner(params, optimizer, fallback_grads=None):
    """Return detached Adam diagonal preconditioner 1 / (sqrt(v_hat) + eps)."""
    group = optimizer.param_groups[0]
    beta2 = group["betas"][1]
    eps = group["eps"]
    precond = []
    for idx, p in enumerate(params):
        state = optimizer.state.get(p)
        if state and "exp_avg_sq" in state and "step" in state:
            step = state["step"]
            bc2 = 1.0 - (beta2 ** step)
            v_hat = state["exp_avg_sq"] / bc2
            precond.append(1.0 / (v_hat.sqrt() + eps))
        else:
            if fallback_grads is not None:
                rms = fallback_grads[idx].pow(2).mean().sqrt()
                precond.append(torch.full_like(p, 1.0 / (rms + eps)))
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
    """Exact forward-mode directional derivative <direction, grad_phi log pi(a|s)>."""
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
    """Exact forward-mode directional derivative <direction, grad_psi V(s)>."""
    p_tup = tuple(p.detach() for p in params)
    d_tup = tuple(d.detach() for d in direction)
    with torch.no_grad():
        _, tangent = func_jvp(
            lambda p: _functional_mlp(obs, p).squeeze(-1),
            (p_tup,),
            (d_tup,),
        )
    return tangent


def gae_adjoint_to_values(w_adv, terminations, truncations, gamma, gae_lambda):
    """Exact transpose of compute_gae w.r.t. rollout values[0..T-1].

    Given w_adv = dS / dA of shape (T, N), returns c_val = dS / dV of shape (T, N)
    such that sum_{t,n} w_adv[t,n] * A[t,n] == sum_{t,n} c_val[t,n] * V[t,n] + boundary.
    Uses the shared Triton reverse_linear_scan kernel on flipped time for O(0.05ms) speed.
    """
    trace_nonterminal = 1.0 - torch.maximum(terminations, truncations)
    a_fwd = torch.zeros_like(w_adv)
    a_fwd[1:] = (gamma * gae_lambda) * trace_nonterminal[:-1]
    elig = reverse_linear_scan(w_adv.flip(0), a_fwd.flip(0)).flip(0)
    c_val = torch.empty_like(w_adv)
    c_val[0] = -elig[0]
    c_val[1:] = gamma * trace_nonterminal[:-1] * elig[:-1] - elig[1:]
    return c_val


def compute_directed_meta_pair(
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
    """Compute exact 1-step cross-fold out-of-sample improvement R_1(src -> dst) and its
    exact critic adjoint c_val on src plus post-step out-of-sample actor slope v_dst.
    """
    # Normalize source advantages and detached destination evaluation rubric.
    adv_src_mean = adv_src.mean()
    adv_src_std = adv_src.std(unbiased=False) + 1e-8
    adv_src_norm = (adv_src - adv_src_mean) / adv_src_std
    adv_eval_norm = (adv_eval_dst - adv_eval_dst.mean()) / (adv_eval_dst.std(unbiased=False) + 1e-8)

    obs_src_flat = obs_src.flatten(0, 1)
    native_src_flat = native_src.flatten(0, 1)
    adv_src_norm_flat = adv_src_norm.flatten()
    obs_dst_flat = obs_dst.flatten(0, 1)
    native_dst_flat = native_dst.flatten(0, 1)
    old_lp_dst_flat = old_lp_dst.flatten()
    adv_eval_flat = adv_eval_norm.flatten()

    # 1. Source policy gradient g_src = +grad_phi mean(A_src_norm * log pi_phi).
    lp_src = _actor_logprob_functional(obs_src_flat, native_src_flat, actor_params, log_action_scale)
    j_src = (adv_src_norm_flat * lp_src).mean()
    g_src = torch.autograd.grad(j_src, actor_params)

    # 2. Adam-preconditioned ascent direction and KL-calibrated trust-region step size.
    d_src = [p * g for p, g in zip(actor_precond, g_src)]
    d_norm = _flat_norm(d_src)
    d_lp = _actor_logprob_jvp(obs_src_flat, native_src_flat, actor_params, d_src, log_action_scale)
    fisher_quad = d_lp.pow(2).mean()
    alpha_eff = torch.sqrt(2.0 * args.meta_virtual_kl / (fisher_quad + 1e-12))
    # Cap extreme cold-start step sizes if Fisher norm is nearly degenerate.
    alpha_eff = torch.clamp(alpha_eff, max=0.5 / (d_norm + 1e-8))

    # 3. Virtual moved actor phi_src = phi + alpha_eff * P_phi * g_src.
    phi_src = [p.detach() + alpha_eff * d for p, d in zip(actor_params, d_src)]
    for p in phi_src:
        p.requires_grad_(True)

    # 4. Evaluate actual clipped PPO improvement at moved phi_src on disjoint dst fold.
    lp_dst_new = _actor_logprob_functional(obs_dst_flat, native_dst_flat, phi_src, log_action_scale)
    logratio = lp_dst_new - old_lp_dst_flat
    ratio = logratio.exp()
    surr1 = ratio * adv_eval_flat
    surr2 = torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef) * adv_eval_flat
    j_clip_dst = torch.minimum(surr1, surr2).mean()
    v_dst = torch.autograd.grad(j_clip_dst, phi_src)

    with torch.no_grad():
        virtual_kl = ((ratio - 1.0) - logratio).mean()
        r1_gain = j_clip_dst.detach()

    # 5. Exact chain rule back to A_src: score_align_t = <P_phi v_dst, grad_phi log pi(a_t|s_t)>.
    pv_dst = [p * v for p, v in zip(actor_precond, v_dst)]
    score_align_flat = _actor_logprob_jvp(
        obs_src_flat, native_src_flat, actor_params, pv_dst, log_action_scale
    )
    score_align = score_align_flat.view_as(adv_src)

    # Exact derivative of S = alpha_eff * mean(A_src_norm * score_align) w.r.t. A_src.
    # For a_n = (A - mu) / (sigma + eps) with unbiased=False:
    # d mean(a_n * s) / d A = (1 / (B * (sigma + eps))) * [ (s - mean(s)) - mean(a_n * s) * a_n * (sigma / (sigma + eps)) ]
    # Use exact autograd on the tiny scalar S(adv_src) to guarantee exactness to machine precision.
    adv_var = adv_src.detach().requires_grad_(True)
    adv_var_norm = (adv_var - adv_var.mean()) / (adv_var.std(unbiased=False) + 1e-8)
    s_scalar = alpha_eff.detach() * (adv_var_norm * score_align).mean()
    w_adv = torch.autograd.grad(s_scalar, adv_var)[0].detach()

    # 6. Exact GAE transpose to per-state value weights c_val = dS / dV(s_t).
    c_val = gae_adjoint_to_values(w_adv, terms_src, truncs_src, args.gamma, args.gae_lambda)

    # 7. Exact critic parameter slope g_psi = grad_psi [ sum(c_val * V_psi(s_t)) ].
    v_src = _functional_mlp(obs_src_flat, critic_params).squeeze(-1)
    g_psi = torch.autograd.grad((c_val.flatten() * v_src).sum(), critic_params)

    return {
        "c_val": c_val,
        "g_psi": [g.detach() for g in g_psi],
        "v_dst": [v.detach() for v in v_dst],
        "g_src": [g.detach() for g in g_src],
        "r1_gain": r1_gain,
        "virtual_kl": virtual_kl,
        "adv_src_std": adv_src_std.detach(),
    }


def ppo_loss(
    agent,
    observations,
    native_actions,
    old_logprobs,
    advantages,
    meta_returns,
    old_values,
    learner_returns,
    args,
):
    """Clipped PPO loss with learner-time critic target shift and decoupled V_L loss."""
    alpha, beta, newvalue = agent.get_policy_and_value(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    newlogprob = (distribution.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (distribution.entropy() + agent.log_action_scale).sum(-1)
    logratio = newlogprob - old_logprobs
    ratio = logratio.exp()
    with torch.no_grad():
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()
    if args.norm_adv:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()
    newvalue = newvalue.view(-1)
    if args.clip_vloss:
        v_loss_unclipped = (newvalue - meta_returns) ** 2
        v_clipped = old_values + torch.clamp(newvalue - old_values, -args.clip_coef, args.clip_coef)
        v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - meta_returns) ** 2).mean()
    else:
        v_loss = 0.5 * ((newvalue - meta_returns) ** 2).mean()
    vl_pred = agent.get_learner_value(observations).view(-1)
    vl_loss = 0.5 * ((vl_pred - learner_returns) ** 2).mean()
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss + (v_loss + vl_loss) * args.vf_coef
    metrics = torch.stack(
        (
            pg_loss.detach(),
            v_loss.detach(),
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
        raise ValueError("LTW requires num_envs divisible by 4 for disjoint 4-fold cross-validation")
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
            "LTW v1: Beta PPO + 4-fold cross-validated grad_psi R_1(psi) + shifted <grad W, u(t+1)>",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs).to(device)
        actor_params = list(agent.actor.parameters())
        critic_params = list(agent.critic.parameters())
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        value_model = agent.get_value
        learner_value_model = agent.get_learner_value

        def rollout_statistics(observations, native):
            alpha, beta, value = agent.get_policy_and_value(observations)
            lvalue = agent.get_learner_value(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native), lvalue.flatten()

        def loss_model(
            observations,
            native,
            old_logprobs,
            advantages,
            meta_returns,
            old_values,
            learner_returns,
        ):
            return ppo_loss(
                agent,
                observations,
                native,
                old_logprobs,
                advantages,
                meta_returns,
                old_values,
                learner_returns,
                args,
            )

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            value_model = torch.compile(
                value_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
            )
            learner_value_model = torch.compile(
                learner_value_model,
                fullgraph=True,
                dynamic=True,
                options={"triton.cudagraphs": False},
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
        update_metrics = torch.empty((max_updates, 7), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        half = args.num_envs // 2
        q = args.num_envs // 4
        s_h0 = slice(0, half)
        s_h1 = slice(half, args.num_envs)
        s_f0 = slice(0, q)
        s_f1 = slice(q, half)
        s_f2 = slice(half, half + q)
        s_f3 = slice(half + q, args.num_envs)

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

        need_critic_inf = args.critic_influence_coef != 0.0
        need_actor_inf = args.actor_influence_coef != 0.0
        need_any_meta = (args.meta_critic_coef != 0.0) or need_critic_inf or need_actor_inf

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
                b_values, b_logprobs, b_lvalues = rollout_statistics(b_obs, b_native)
                values = b_values.view(args.num_steps, args.num_envs)
                logprobs = b_logprobs.view(args.num_steps, args.num_envs)
                lvalues = b_lvalues.view(args.num_steps, args.num_envs)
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
                advantages = advantages.clone()
                returns = returns.clone()
                adv_eval, _ = gae_cuda_or_reference(
                    batch.rewards,
                    values,
                    batch.terminations,
                    batch.truncations,
                    truncation_values,
                    tail_value,
                    args.gamma,
                    args.meta_eval_lambda,
                )

            # Compute exact cross-validated learner-time value gradients and shifted influence points.
            meta_logs = {}
            with timer.span("meta"):
                actor_precond = _adam_preconditioner(actor_params, optimizer)
                critic_precond = _adam_preconditioner(critic_params, optimizer)

                # Always run half-split diagnostic & critic meta-target (fast: < 3ms on RTX 5090).
                res_01 = compute_directed_meta_pair(
                    actor_params,
                    critic_params,
                    actor_precond,
                    agent.log_action_scale,
                    obs_tn[:, s_h0],
                    native_tn[:, s_h0],
                    advantages[:, s_h0],
                    batch.terminations[:, s_h0],
                    batch.truncations[:, s_h0],
                    obs_tn[:, s_h1],
                    native_tn[:, s_h1],
                    logprobs[:, s_h1],
                    adv_eval[:, s_h1],
                    args,
                )
                res_10 = compute_directed_meta_pair(
                    actor_params,
                    critic_params,
                    actor_precond,
                    agent.log_action_scale,
                    obs_tn[:, s_h1],
                    native_tn[:, s_h1],
                    advantages[:, s_h1],
                    batch.terminations[:, s_h1],
                    batch.truncations[:, s_h1],
                    obs_tn[:, s_h0],
                    native_tn[:, s_h0],
                    logprobs[:, s_h0],
                    adv_eval[:, s_h0],
                    args,
                )

                with torch.no_grad():
                    # Combine per-state critic meta-target shifts across both disjoint halves.
                    b_half = float(args.num_steps * half)
                    c_all = torch.cat((res_01["c_val"], res_10["c_val"]), dim=1)
                    adv_std_global = advantages.std(unbiased=False) + 1e-8
                    # Dimensionally consistent shift: [adv_std^2 * (B_half * c_val)] has exact units of value.
                    raw_delta_v = (adv_std_global * adv_std_global) * (b_half * c_all)
                    if args.meta_critic_coef != 0.0:
                        scaled_delta_v = args.meta_critic_coef * raw_delta_v
                        if args.meta_target_clip_std > 0.0:
                            cap = args.meta_target_clip_std * adv_std_global
                            scaled_delta_v = torch.clamp(scaled_delta_v, -cap, cap)
                        meta_returns = returns + scaled_delta_v
                    else:
                        scaled_delta_v = torch.zeros_like(returns)
                        meta_returns = returns

                    meta_logs["meta/r1_gain"] = 0.5 * (res_01["r1_gain"] + res_10["r1_gain"])
                    meta_logs["meta/virtual_kl"] = 0.5 * (res_01["virtual_kl"] + res_10["virtual_kl"])
                    meta_logs["meta/grad_fold_cos"] = _flat_cosine(res_01["g_src"], res_10["g_src"])
                    meta_logs["meta/v_dst_fold_cos"] = _flat_cosine(res_01["v_dst"], res_10["v_dst"])
                    meta_logs["meta/g_psi_fold_cos"] = _flat_cosine(res_01["g_psi"], res_10["g_psi"])
                    meta_logs["meta/delta_v_rms"] = raw_delta_v.pow(2).mean().sqrt()
                    meta_logs["meta/delta_v_applied_rms"] = scaled_delta_v.pow(2).mean().sqrt()

                # Strictly out-of-sample 4-fold crossed influence points <grad W, u(t+1)>.
                r_learner = torch.zeros_like(batch.rewards)
                if need_critic_inf or need_actor_inf:
                    q01 = compute_directed_meta_pair(
                        actor_params,
                        critic_params,
                        actor_precond,
                        agent.log_action_scale,
                        obs_tn[:, s_f0],
                        native_tn[:, s_f0],
                        advantages[:, s_f0],
                        batch.terminations[:, s_f0],
                        batch.truncations[:, s_f0],
                        obs_tn[:, s_f1],
                        native_tn[:, s_f1],
                        logprobs[:, s_f1],
                        adv_eval[:, s_f1],
                        args,
                    )
                    q10 = compute_directed_meta_pair(
                        actor_params,
                        critic_params,
                        actor_precond,
                        agent.log_action_scale,
                        obs_tn[:, s_f1],
                        native_tn[:, s_f1],
                        advantages[:, s_f1],
                        batch.terminations[:, s_f1],
                        batch.truncations[:, s_f1],
                        obs_tn[:, s_f0],
                        native_tn[:, s_f0],
                        logprobs[:, s_f0],
                        adv_eval[:, s_f0],
                        args,
                    )
                    q23 = compute_directed_meta_pair(
                        actor_params,
                        critic_params,
                        actor_precond,
                        agent.log_action_scale,
                        obs_tn[:, s_f2],
                        native_tn[:, s_f2],
                        advantages[:, s_f2],
                        batch.terminations[:, s_f2],
                        batch.truncations[:, s_f2],
                        obs_tn[:, s_f3],
                        native_tn[:, s_f3],
                        logprobs[:, s_f3],
                        adv_eval[:, s_f3],
                        args,
                    )
                    q32 = compute_directed_meta_pair(
                        actor_params,
                        critic_params,
                        actor_precond,
                        agent.log_action_scale,
                        obs_tn[:, s_f3],
                        native_tn[:, s_f3],
                        advantages[:, s_f3],
                        batch.terminations[:, s_f3],
                        batch.truncations[:, s_f3],
                        obs_tn[:, s_f2],
                        native_tn[:, s_f2],
                        logprobs[:, s_f2],
                        adv_eval[:, s_f2],
                        args,
                    )
                    with torch.no_grad():
                        g_psi_h0 = [0.5 * (a + b) for a, b in zip(q01["g_psi"], q10["g_psi"])]
                        g_psi_h1 = [0.5 * (a + b) for a, b in zip(q23["g_psi"], q32["g_psi"])]
                        v_phi_h0 = [0.5 * (a + b) for a, b in zip(q01["v_dst"], q10["v_dst"])]
                        v_phi_h1 = [0.5 * (a + b) for a, b in zip(q23["v_dst"], q32["v_dst"])]
                        meta_logs["meta/q_g_psi_cos"] = _flat_cosine(g_psi_h0, g_psi_h1)
                        meta_logs["meta/q_v_phi_cos"] = _flat_cosine(v_phi_h0, v_phi_h1)

                        non_boundary = 1.0 - torch.maximum(batch.terminations[:-1], batch.truncations[:-1])
                        if need_critic_inf:
                            # Score H1 states with H0's g_psi, and H0 states with H1's g_psi (100% independent).
                            d_psi_h0 = [p * g for p, g in zip(critic_precond, g_psi_h0)]
                            d_psi_h1 = [p * g for p, g in zip(critic_precond, g_psi_h1)]
                            dv_h1 = _critic_value_jvp(
                                obs_tn[:, s_h1].flatten(0, 1), critic_params, d_psi_h0
                            ).view(args.num_steps, half)
                            dv_h0 = _critic_value_jvp(
                                obs_tn[:, s_h0].flatten(0, 1), critic_params, d_psi_h1
                            ).view(args.num_steps, half)
                            dv_star = torch.cat((dv_h0, dv_h1), dim=1)
                            # Strictly next-state attributed critic influence: (R_{t+1} - V(s_{t+1})) * dV*(s_{t+1}).
                            td_err_next = returns[1:] - values[1:]
                            r_crit = torch.zeros_like(batch.rewards)
                            r_crit[:-1] = non_boundary * td_err_next * dv_star[1:]
                            r_crit_std = r_crit.std(unbiased=False) + 1e-8
                            r_crit_norm = torch.tanh(r_crit / (3.0 * r_crit_std)) * 3.0
                            r_learner = r_learner + args.critic_influence_coef * r_crit_norm
                            meta_logs["meta/r_crit_mean"] = r_crit.mean()
                            meta_logs["meta/r_crit_std"] = r_crit_std

                        if need_actor_inf:
                            # Score H1 transitions with H0's v_phi, and H0 transitions with H1's v_phi.
                            d_phi_h0 = [p * v for p, v in zip(actor_precond, v_phi_h0)]
                            d_phi_h1 = [p * v for p, v in zip(actor_precond, v_phi_h1)]
                            sa_h1 = _actor_logprob_jvp(
                                obs_tn[:, s_h1].flatten(0, 1),
                                native_tn[:, s_h1].flatten(0, 1),
                                actor_params,
                                d_phi_h0,
                                agent.log_action_scale,
                            ).view(args.num_steps, half)
                            sa_h0 = _actor_logprob_jvp(
                                obs_tn[:, s_h0].flatten(0, 1),
                                native_tn[:, s_h0].flatten(0, 1),
                                actor_params,
                                d_phi_h1,
                                agent.log_action_scale,
                            ).view(args.num_steps, half)
                            sa_oos = torch.cat((sa_h0, sa_h1), dim=1)
                            adv_next_norm = (advantages[1:] - advantages.mean()) / adv_std_global
                            r_act = torch.zeros_like(batch.rewards)
                            r_act[:-1] = non_boundary * adv_next_norm * sa_oos[1:]
                            r_act_std = r_act.std(unbiased=False) + 1e-8
                            r_act_norm = torch.tanh(r_act / (3.0 * r_act_std)) * 3.0
                            r_learner = r_learner + args.actor_influence_coef * r_act_norm
                            meta_logs["meta/r_act_mean"] = r_act.mean()
                            meta_logs["meta/r_act_std"] = r_act_std

                with torch.no_grad():
                    if need_critic_inf or need_actor_inf:
                        tail_lvalue = learner_value_model(next_obs).flatten()
                        trunc_lvalues = bootstraps.resolve(learner_value_model, device)
                        adv_learner, ret_learner = gae_cuda_or_reference(
                            r_learner,
                            lvalues,
                            batch.terminations,
                            batch.truncations,
                            trunc_lvalues,
                            tail_lvalue,
                            args.learner_gamma,
                            args.learner_gae_lambda,
                        )
                        adv_learner = adv_learner.clone()
                        ret_learner = ret_learner.clone()
                        adv_env_norm = (advantages - advantages.mean()) / adv_std_global
                        adv_l_std = adv_learner.std(unbiased=False) + 1e-8
                        adv_l_norm = (adv_learner - adv_learner.mean()) / adv_l_std
                        # r_learner is already signed & weighted; scale normalized adv_l by RMS of coefs.
                        total_adv_scale = float(
                            np.hypot(args.critic_influence_coef, args.actor_influence_coef)
                        )
                        combined_advantages = adv_env_norm + total_adv_scale * adv_l_norm
                        meta_logs["meta/adv_l_env_corr"] = (adv_env_norm * adv_l_norm).mean()
                        meta_logs["meta/vl_explained_var"] = explained_variance(b_lvalues, ret_learner.flatten())
                    else:
                        combined_advantages = advantages
                        ret_learner = torch.zeros_like(returns)

                b_advantages = combined_advantages.flatten().clone()
                b_meta_returns = meta_returns.flatten().clone()
                b_returns = returns.flatten().clone()
                b_learner_returns = ret_learner.flatten().clone()

            # Snapshot actor before PPO update to log alignment with virtual step.
            with torch.no_grad():
                phi_before = [p.detach().clone() for p in actor_params]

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
                            b_learner_returns[indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                        optimizer.step()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            with torch.no_grad():
                delta_phi = [p.detach() - p0 for p, p0 in zip(actor_params, phi_before)]
                d_full = [
                    p * 0.5 * (g0 + g1) for p, g0, g1 in zip(actor_precond, res_01["g_src"], res_10["g_src"])
                ]
                meta_logs["meta/virtual_vs_real_step_cos"] = _flat_cosine(d_full, delta_phi)

            last = update_metrics[updates - 1]
            metric_dict = {
                "losses/policy_loss": last[0],
                "losses/value_loss": last[1],
                "losses/entropy": last[2],
                "losses/old_approx_kl": last[3],
                "losses/approx_kl": last[4],
                "losses/clipfrac": update_metrics[:updates, 5].mean(),
                "losses/learner_value_loss": last[6],
                "losses/explained_variance": explained_variance(b_values, b_returns),
            }
            metric_dict.update(meta_logs)
            logged = gather_metrics(metric_dict)
            if any(
                not np.isfinite(value)
                for name, value in logged.items()
                if not name.endswith("explained_variance") and not name.endswith("explained_var")
            ):
                raise FloatingPointError("nonfinite LTW PPO learner metrics")
            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)
            now = time.perf_counter()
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
