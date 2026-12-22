# Strictly On-Policy Learner-Time Value PPO (LTW v4):
# Orthogonal Persistent-Progress R-Spread (grad_sigma R) + Cross-Iteration Unclipped Critic Slope (grad_psi W).
#
# Key ideas & hypothesis:
# - Empirical diagnosis of ltw_v3_ctrl (9086 @8M) showed that while per-iter KL stayed ~0.010,
#   learning rate of return dJ/dsteps decayed 10x in exact lockstep with policy spread sigma
#   collapsing 9x (entropy +0.91 -> -6.18), because PG optimizes only J (dJ/dsigma < 0) without R.
# - Under KL-trust-region learner dynamics, W = J + R yields optimal spread sigma_j*(s) proportional
#   to remaining improvement slope |g_j(s)| / |h_j(s)|. We measure state- and joint-resolved
#   persistent learner progress directly from consecutive realized policy updates:
#     pers_j(s) = relu((mu_i(s) - mu_{i-1}(s))_j * (mu_{i-1}(s) - mu_{i-2}(s))_j)
#     s_pers_j(s) = sqrt(pers_j(s)) / (sigma_i(s)_j + 1e-4)
#   Using the host-fused orthogonal mode_softplus Beta head (z = mode logit, s = precision logit),
#   L_R_spread = c_spread * mean[ s_pers_j(s).detach() * log(precision_j(s) + 1) ] has strictly
#   ZERO gradient on the action mode z, sustains exploration only on actively climbing joints/states,
#   and vanishes automatically when a joint oscillates or converges.
# - For critic weights psi, we eliminate v1's J_clip pullback and quarter-split noise by computing
#   exact unclipped cross-iteration grad_psi J(phi_i; D_i) across consecutive real rollouts
#   (all 16 envs of D_{i-1} -> disjoint 8-env half-cross of fresh D_i), driving strictly independent
#   next-state shifted critic-learning points <grad_psi W, u_psi(t+1)> and critic meta-targets.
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
    """actor learning rate"""
    critic_lr: float = 1e-3
    """fast-tracking critic learning rate (fixes critic lag during rapid policy gains)"""
    num_envs: int = 16
    """parallel environments"""
    num_steps: int = 512
    """steps per environment per strictly on-policy rollout"""
    anneal_lr: bool = True
    """linearly anneal learning rate"""
    gamma: float = 0.99
    """discount factor gamma"""
    gae_lambda: float = 0.95
    """GAE lambda"""
    num_minibatches: int = 32
    """minibatches per epoch"""
    update_epochs: int = 10
    """epochs per rollout"""
    norm_adv: bool = True
    """normalize advantages per minibatch"""
    clip_coef: float = 0.2
    """PPO surrogate clip coefficient"""
    clip_vloss: bool = False
    """unclipped fast-tracking value loss (prevents 0.2 clip lag during steep return climbs)"""
    ent_coef: float = 0.0
    """entropy bonus (kept 0; exploration comes from learner-time R)"""
    vf_coef: float = 0.5
    """value loss coefficient"""
    max_grad_norm: float = 0.5
    """global gradient clip norm"""
    target_kl: float | None = 0.02
    """epoch early-stop KL threshold"""
    actor_hidden_dim: int = 64
    """hidden width of LN+SiLU actor"""
    critic_hidden_dim: int = 128
    """hidden width of LN+SiLU critic"""

    # Learner-time W = J + R controls
    r_spread_coef: float = 0.25
    """strength of orthogonal persistent-progress spread objective (grad_sigma R)"""
    r_spread_cap: float = 0.5
    """cap on per-(s,j) dimensionless persistence weight s_pers_j(s)"""
    r_spread_ema: float = 0.5
    """EMA smoothing across consecutive iterations for persistent action velocity"""
    critic_influence_coef: float = 0.15
    """weight of cross-iteration shifted <grad_psi W, u_psi(t+1)> learner-time advantage"""
    meta_critic_coef: float = 0.0
    """dimensionless strength of cross-iteration critic meta-target shift"""
    meta_eval_lambda: float = 0.99
    """high-lambda evaluation rubric on fresh rollout D_i"""
    meta_target_clip_std: float = 2.0
    """cap (in adv std units) on critic meta-target shift"""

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
    """Host-kernel-exact orthogonal Beta parameterization (matches sampling.py mode_softplus).

    logits = [z, s]:
      precision = 2 * softplus(s)
      alpha = 1 + precision * sigmoid(z)
      beta  = 1 + precision * (1 - sigmoid(z))
    """
    z, s = logits.chunk(2, dim=-1)
    precision = 2.0 * F.softplus(s)
    p = torch.sigmoid(z)
    alpha = 1.0 + precision * p
    beta = 1.0 + precision * (1.0 - p)
    return alpha, beta, precision


def beta_mean_std(alpha, beta):
    ab = alpha + beta
    mu = alpha / ab
    var = (alpha * beta) / (ab * ab * (ab + 1.0))
    return mu, var.sqrt()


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

        ah = args.actor_hidden_dim
        ch = args.critic_hidden_dim
        # Non-affine LayerNorm + SiLU is natively fused in host_graph.py!
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, ah)),
            nn.LayerNorm(ah, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ah, ah)),
            nn.LayerNorm(ah, elementwise_affine=False),
            nn.SiLU(),
            layer_init(nn.Linear(ah, 2 * self.action_dim), std=0.01),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, ch)),
            nn.LayerNorm(ch),
            nn.SiLU(),
            layer_init(nn.Linear(ch, 1), std=1.0),
        )
        self.learner_critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
            layer_init(nn.Linear(64, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )

    def get_value(self, x):
        return self.critic(x)

    def get_learner_value(self, x):
        return self.learner_critic(x)

    def get_policy_and_value(self, x):
        alpha, beta, precision = mode_softplus_params(self.actor(x))
        return alpha, beta, precision, self.critic(x)

    def action_logprob(self, alpha, beta, native_action):
        dist = Beta(alpha, beta, validate_args=False)
        return (dist.log_prob(native_action) - self.log_action_scale).sum(-1)


def _functional_actor(x, params):
    # params: [fc1.w, fc1.b, fc2.w, fc2.b, fc3.w, fc3.b] (non-affine LN has no params)
    h = F.linear(x, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    h = F.linear(h, params[2], params[3])
    h = F.silu(F.layer_norm(h, (h.shape[-1],)))
    return F.linear(h, params[4], params[5])


def _functional_critic(x, params):
    h = F.linear(x, params[0], params[1])
    h = F.silu(F.layer_norm(h, (h.shape[-1],), params[2], params[3]))
    h = F.linear(h, params[4], params[5])
    h = F.silu(F.layer_norm(h, (h.shape[-1],), params[6], params[7]))
    return F.linear(h, params[8], params[9])


def _actor_logprob_functional(obs, native, params, log_action_scale):
    alpha, beta, _ = mode_softplus_params(_functional_actor(obs, params))
    dist = Beta(alpha, beta, validate_args=False)
    return (dist.log_prob(native) - log_action_scale).sum(-1)


def _adam_preconditioner(params, optimizer):
    precond = []
    # Find param group owning params[0]
    beta2 = 0.999
    eps = 1e-5
    for group in optimizer.param_groups:
        if any(p is params[0] for p in group["params"]):
            beta2 = group["betas"][1]
            eps = group["eps"]
            break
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
            lambda p: _functional_critic(obs, p).squeeze(-1),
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


def backprop_fresh_v_to_prev_critic(
    v_fresh,
    prev_actor_params,
    prev_critic_params,
    prev_actor_precond,
    log_action_scale,
    prev_obs_tn,
    prev_native_tn,
    prev_adv_tn,
    prev_terms_tn,
    prev_truncs_tn,
    alpha_eff,
    args,
):
    """Exact cross-iteration critic slope grad_{psi_{i-1}} <v_fresh, u_phi(psi_{i-1}; D_{i-1})>
    using ALL 16 envs of D_{i-1} and unclipped fresh v_fresh from D_i.
    """
    obs_flat = prev_obs_tn.flatten(0, 1)
    native_flat = prev_native_tn.flatten(0, 1)
    pv = [p * v for p, v in zip(prev_actor_precond, v_fresh)]
    score_align = _actor_logprob_jvp(
        obs_flat, native_flat, prev_actor_params, pv, log_action_scale
    ).view_as(prev_adv_tn)

    adv_var = prev_adv_tn.detach().requires_grad_(True)
    adv_norm = (adv_var - adv_var.mean()) / (adv_var.std(unbiased=False) + 1e-8)
    s_scalar = alpha_eff * (adv_norm * score_align).mean()
    w_adv = torch.autograd.grad(s_scalar, adv_var)[0].detach()
    c_val = gae_adjoint_to_values(w_adv, prev_terms_tn, prev_truncs_tn, args.gamma, args.gae_lambda)

    p_crit_req = [p.detach().requires_grad_(True) for p in prev_critic_params]
    v_prev = _functional_critic(obs_flat, p_crit_req).squeeze(-1)
    g_psi = torch.autograd.grad((c_val.flatten() * v_prev).sum(), p_crit_req)
    return [g.detach() for g in g_psi], c_val


def ppo_ltw_v4_loss(
    agent,
    observations,
    native_actions,
    old_logprobs,
    advantages,
    meta_returns,
    old_values,
    learner_returns,
    s_pers_weights,
    args,
):
    """Compiled LTW v4 loss: clipped PPO + orthogonal persistent-progress R-spread + unclipped V + V_L."""
    alpha, beta, precision, newvalue = agent.get_policy_and_value(observations)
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

    # Exact orthogonal R-spread objective: reduces precision (widens sigma) ONLY on actively climbing
    # (s, j) pairs with ZERO gradient on the action mode logit z!
    r_spread_loss = (s_pers_weights * torch.log(precision + 1.0)).mean()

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
    loss = (
        pg_loss
        + args.r_spread_coef * r_spread_loss
        - args.ent_coef * entropy_loss
        + args.vf_coef * (v_loss + vl_loss)
    )
    metrics = torch.stack(
        (
            pg_loss.detach(),
            v_loss.detach(),
            entropy_loss.detach(),
            old_approx_kl,
            approx_kl,
            clipfrac,
            vl_loss.detach(),
            precision.detach().mean(),
        )
    )
    return loss, metrics


def validate_args(args):
    if min(args.num_envs, args.num_steps, args.num_minibatches, args.update_epochs) <= 0:
        raise ValueError("environment, rollout, minibatch and epoch counts must be positive")
    if args.num_envs < 2 or args.num_envs % 2 != 0:
        raise ValueError("LTW v4 requires even num_envs for disjoint half-cross independence")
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
            "LTW v4: Strictly on-policy mode_softplus LN+SiLU + orthogonal persistent R-spread + cross-iter unclipped grad_psi W",
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        actor_params = list(agent.actor.parameters())
        critic_params = list(agent.critic.parameters())
        lcritic_params = list(agent.learner_critic.parameters())
        optimizer = optim.Adam(
            [
                {"params": actor_params, "lr": args.learning_rate},
                {"params": critic_params + lcritic_params, "lr": args.critic_lr},
            ],
            eps=1e-5,
            fused=True,
        )
        value_model = agent.get_value
        learner_value_model = agent.get_learner_value

        def rollout_statistics(observations, native):
            alpha, beta, _, value = agent.get_policy_and_value(observations)
            lval = agent.get_learner_value(observations)
            return value.flatten(), agent.action_logprob(alpha, beta, native), lval.flatten(), alpha, beta

        def loss_model(
            observations,
            native,
            old_lp,
            advantages,
            meta_returns,
            old_values,
            learner_returns,
            s_pers,
        ):
            return ppo_ltw_v4_loss(
                agent,
                observations,
                native,
                old_lp,
                advantages,
                meta_returns,
                old_values,
                learner_returns,
                s_pers,
                args,
            )

        if args.compile:
            rollout_statistics = graph_compile(rollout_statistics)
            value_model = torch.compile(
                value_model, fullgraph=True, dynamic=True, options={"triton.cudagraphs": False}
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
        s_h0, s_h1 = slice(0, half), slice(half, args.num_envs)

        # Tiny 45KB parameter snapshots for persistent learner-time progress & cross-iteration adjoint.
        phi_prev2 = None
        phi_prev1 = None
        prev_rollout = None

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
                b_values, b_logprobs, b_lvalues, b_alpha, b_beta = rollout_statistics(b_obs, b_native)
                b_values = b_values.clone()
                b_logprobs = b_logprobs.clone()
                b_lvalues = b_lvalues.clone()
                b_alpha = b_alpha.clone()
                b_beta = b_beta.clone()
                values = b_values.view(args.num_steps, args.num_envs)
                lvalues = b_lvalues.view(args.num_steps, args.num_envs)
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
                advantages = advantages.clone()
                returns = returns.clone()
                adv_eval, _ = gae_cuda_or_reference(
                    batch.rewards,
                    values,
                    batch.terminations,
                    batch.truncations,
                    trunc_values,
                    tail_value,
                    args.gamma,
                    args.meta_eval_lambda,
                )

                # Piece B: Exact state- & joint-resolved persistent learner progress s_pers_j(s).
                mu_curr, sig_curr = beta_mean_std(b_alpha, b_beta)
                if phi_prev2 is not None and phi_prev1 is not None:
                    a1, b1, _ = mode_softplus_params(_functional_actor(b_obs, phi_prev1))
                    a2, b2, _ = mode_softplus_params(_functional_actor(b_obs, phi_prev2))
                    mu_1, _ = beta_mean_std(a1, b1)
                    mu_2, _ = beta_mean_std(a2, b2)
                    dmu_1 = mu_curr - mu_1
                    dmu_2 = mu_1 - mu_2
                    prod = dmu_1 * dmu_2
                    pers_pos = F.relu(prod)
                    s_pers = (pers_pos.sqrt() / (sig_curr + 1e-4)).clamp(max=args.r_spread_cap)
                    s_pers_pos_frac = (prod > 0.0).float().mean()
                    s_pers_mean = s_pers.mean()
                    dmu_cos = (dmu_1 * dmu_2).sum(-1).mean() / (
                        dmu_1.pow(2).sum(-1).mean().sqrt() * dmu_2.pow(2).sum(-1).mean().sqrt() + 1e-12
                    )
                else:
                    s_pers = torch.zeros_like(mu_curr)
                    s_pers_pos_frac = b_obs.new_zeros(())
                    s_pers_mean = b_obs.new_zeros(())
                    dmu_cos = b_obs.new_zeros(())

            # Piece C: Cross-iteration full-16-env unclipped critic slope grad_psi W & shifted <grad_psi W, u_psi(t+1)>.
            meta_logs = {
                "ltw/s_pers_mean": s_pers_mean,
                "ltw/s_pers_pos_frac": s_pers_pos_frac,
                "ltw/dmu_persist_cos": dmu_cos,
            }
            adv_policy = advantages
            meta_returns = returns
            ret_learner = torch.zeros_like(returns)

            if prev_rollout is not None:
                with timer.span("meta"):
                    actor_precond_now = _adam_preconditioner(actor_params, optimizer)
                    critic_precond_now = _adam_preconditioner(critic_params, optimizer)

                    # Compute unclipped fresh policy gradients at ACTUAL phi_i on disjoint H0 and H1 of D_i.
                    ae0 = adv_eval[:, s_h0]
                    ae0_n = (ae0 - ae0.mean()) / (ae0.std(unbiased=False) + 1e-8)
                    lp0 = _actor_logprob_functional(
                        obs_tn[:, s_h0].flatten(0, 1), native_tn[:, s_h0].flatten(0, 1), actor_params, agent.log_action_scale
                    )
                    v_h0 = torch.autograd.grad((ae0_n.flatten() * lp0).mean(), actor_params)

                    ae1 = adv_eval[:, s_h1]
                    ae1_n = (ae1 - ae1.mean()) / (ae1.std(unbiased=False) + 1e-8)
                    lp1 = _actor_logprob_functional(
                        obs_tn[:, s_h1].flatten(0, 1), native_tn[:, s_h1].flatten(0, 1), actor_params, agent.log_action_scale
                    )
                    v_h1 = torch.autograd.grad((ae1_n.flatten() * lp1).mean(), actor_params)

                    v_all = [0.5 * (a + b) for a, b in zip(v_h0, v_h1)]
                    with torch.no_grad():
                        delta_phi_prev = [p.detach() - p0 for p, p0 in zip(actor_params, prev_rollout["phi"])]
                        pv_all = [p * v for p, v in zip(actor_precond_now, v_all)]
                        meta_logs["meta/fresh_v_fold_cos"] = _flat_cosine(v_h0, v_h1)
                        meta_logs["meta/step_persist_cos"] = _flat_cosine(delta_phi_prev, pv_all)

                    if args.critic_influence_coef != 0.0 or args.meta_critic_coef != 0.0:
                        g_psi_h0, _ = backprop_fresh_v_to_prev_critic(
                            v_h0,
                            prev_rollout["phi"],
                            prev_rollout["psi"],
                            prev_rollout["actor_precond"],
                            agent.log_action_scale,
                            prev_rollout["obs_tn"],
                            prev_rollout["native_tn"],
                            prev_rollout["adv_tn"],
                            prev_rollout["terms_tn"],
                            prev_rollout["truncs_tn"],
                            prev_rollout["alpha_eff"],
                            args,
                        )
                        g_psi_h1, _ = backprop_fresh_v_to_prev_critic(
                            v_h1,
                            prev_rollout["phi"],
                            prev_rollout["psi"],
                            prev_rollout["actor_precond"],
                            agent.log_action_scale,
                            prev_rollout["obs_tn"],
                            prev_rollout["native_tn"],
                            prev_rollout["adv_tn"],
                            prev_rollout["terms_tn"],
                            prev_rollout["truncs_tn"],
                            prev_rollout["alpha_eff"],
                            args,
                        )
                        with torch.no_grad():
                            meta_logs["meta/cross_iter_g_psi_cos"] = _flat_cosine(g_psi_h0, g_psi_h1)
                            d_psi_h0 = [p * g for p, g in zip(critic_precond_now, g_psi_h0)]
                            d_psi_h1 = [p * g for p, g in zip(critic_precond_now, g_psi_h1)]
                            # Strictly independent half-cross scoring on D_i: H0's g_psi scores H1; H1's scores H0!
                            dv_h1 = _critic_value_jvp(obs_tn[:, s_h1].flatten(0, 1), critic_params, d_psi_h0).view(
                                args.num_steps, half
                            )
                            dv_h0 = _critic_value_jvp(obs_tn[:, s_h0].flatten(0, 1), critic_params, d_psi_h1).view(
                                args.num_steps, half
                            )
                            dv_star = torch.cat((dv_h0, dv_h1), dim=1)

                            if args.meta_critic_coef != 0.0:
                                # Shift current critic targets gently along the strictly out-of-sample cross-iter g_psi direction!
                                adv_std = advantages.std(unbiased=False) + 1e-8
                                dv_rms = dv_star.pow(2).mean().sqrt() + 1e-8
                                shift = (args.meta_critic_coef * 0.1 * adv_std) * (dv_star / dv_rms)
                                if args.meta_target_clip_std > 0.0:
                                    cap = args.meta_target_clip_std * adv_std
                                    shift = torch.clamp(shift, -cap, cap)
                                meta_returns = returns + shift

                            if args.critic_influence_coef != 0.0:
                                non_boundary = 1.0 - torch.maximum(batch.terminations[:-1], batch.truncations[:-1])
                                r_crit = torch.zeros_like(batch.rewards)
                                r_crit[:-1] = non_boundary * (returns[1:] - values[1:]) * dv_star[1:]
                                r_crit_std = r_crit.std(unbiased=False) + 1e-8
                                r_crit_norm = torch.tanh(r_crit / (3.0 * r_crit_std)) * 3.0
                                tail_lv = learner_value_model(next_obs).flatten()
                                trunc_lv = bootstraps.resolve(learner_value_model, device)
                                adv_l, ret_learner = gae_cuda_or_reference(
                                    r_crit_norm,
                                    lvalues,
                                    batch.terminations,
                                    batch.truncations,
                                    trunc_lv,
                                    tail_lv,
                                    args.gamma,
                                    args.gae_lambda,
                                )
                                adv_env_n = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
                                adv_l_n = (adv_l - adv_l.mean()) / (adv_l.std(unbiased=False) + 1e-8)
                                adv_policy = adv_env_n + args.critic_influence_coef * adv_l_n
                                meta_logs["meta/adv_l_env_corr"] = (adv_env_n * adv_l_n).mean()

            # Snapshot current state & rollout before PPO update for next iteration's persistence & adjoint.
            with torch.no_grad():
                phi_before = [p.detach().clone() for p in actor_params]
                psi_before = [p.detach().clone() for p in critic_params]
                actor_precond_before = _adam_preconditioner(actor_params, optimizer)

            b_advantages = adv_policy.flatten().clone()
            b_meta_returns = meta_returns.flatten().clone()
            b_returns = returns.flatten().clone()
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
                            b_learner_returns[indices],
                            s_pers[indices],
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                        optimizer.step()
                        update_metrics[updates].copy_(metrics)
                        updates += 1
                    if args.target_kl is not None and update_metrics[updates - 1, 4] > args.target_kl:
                        break

            # Advance parameter snapshots and cache rollout for next iteration's cross-iteration adjoint.
            with torch.no_grad():
                delta_phi = [p.detach() - p0 for p, p0 in zip(actor_params, phi_before)]
                alpha_eff_real = _flat_norm(delta_phi).clamp(min=1e-6)
                phi_prev2 = phi_prev1
                phi_prev1 = phi_before
                prev_rollout = {
                    "phi": phi_before,
                    "psi": psi_before,
                    "actor_precond": actor_precond_before,
                    "obs_tn": obs_tn.detach().clone(),
                    "native_tn": native_tn.detach().clone(),
                    "adv_tn": advantages.detach().clone(),
                    "terms_tn": batch.terminations.detach().clone(),
                    "truncs_tn": batch.truncations.detach().clone(),
                    "alpha_eff": alpha_eff_real,
                }

            if iteration % log_interval == 0 or iteration == args.num_iterations:
                last = update_metrics[updates - 1]
                metric_dict = {
                    "losses/policy_loss": last[0],
                    "losses/value_loss": last[1],
                    "losses/entropy": last[2],
                    "losses/old_approx_kl": last[3],
                    "losses/approx_kl": last[4],
                    "losses/clipfrac": update_metrics[:updates, 5].mean(),
                    "losses/learner_value_loss": last[6],
                    "ltw/precision_mean": last[7],
                    "losses/explained_variance": explained_variance(b_values, b_returns),
                }
                metric_dict.update(meta_logs)
                logged = gather_metrics(metric_dict)
                if any(
                    not np.isfinite(value)
                    for name, value in logged.items()
                    if "explained_variance" not in name
                ):
                    raise FloatingPointError("nonfinite LTW v4 learner metrics")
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
