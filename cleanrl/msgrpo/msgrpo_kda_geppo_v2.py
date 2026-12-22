# Multi-Span-Batch GRPO Fork 3 v2: Batch-History KDA-LSTD + Decoupled Beta-KL Mirror-Descent GePPO.
#
# Core innovations over v1 (9,661 final / 6,987 AUC at 54k SPS, 1.8G RAM):
# 1. Full-Horizon LOBO-GAE (Queeney et al. Exact GePPO): Eliminates c=min(1,is) trace-crushing on prior batches
#    and Round 2+ (which slashed HalfCheetah's 16.8-step stride horizon to 3.3-5.0 steps) while keeping exact
#    FP64 Leave-One-Batch-Out V_LSTD + w_is-mean-centering and full-trace GPU-renormalized KDA-LSTD(0.95).
# 2. Exact Analytical Per-State Decoupled Beta-KL Mirror Descent + Smooth SPO Surrogate: Decomposes exact
#    forward Beta KL(pi_anc || pi_theta) orthogonally into kl_mean (live mean, frozen kappa_0) + kl_conc (frozen
#    mean_0, live kappa), tethering premature concentration/entropy collapse 13x tighter than mean steps with
#    ZERO steady-state noise bias, paired with smooth SPO quadratic restoring force (zero extra networks!).
# 3. Pre-Step Exact Analytical KL Brake + Safe Round Gating: Evaluates exact zero-variance KL(pi_anc || pi_theta)
#    before actor_opt.step() (preserving fullgraph CUDAGraph fwd+bwd), skipping destructive overshoot steps and
#    remaining rounds to unlock clean 2-3 round re-anchored GePPO across 4-5 pooled batches (65k-82k transitions).
import math
import os
import random
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.awr.ppo_continuous_action_ppo_sepclip_control_v1 import ResidualHostMirror
from cleanrl.msgrpo.msgrpo_kda_geppo_v1 import (
    DeepKernelRetraceLSTD,
    _renorm_obs,
    compute_vtrace_targets_and_advantages,
)
from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import ActorOnlyAgent
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import (
    TruncationBootstrapCache,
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
from cleanrl.shared.vector_norm import PooledObsNorm, PooledRewardNorm

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    save_model: bool = False

    # Base matched apples-to-apples to msgrpo_kda_geppo_v1 & msgrpo_kda_lstd_ucb_v1
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    learning_rate: float = 0.0024
    phi_lr: float = 0.001
    lr_floor_frac: float = 0.30
    """minimum LR fraction at end of training when anneal_lr=True (sustains 6M-8M surge for both actor & phi)"""
    num_envs: int = 16
    num_steps: int = 1024
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    update_epochs: int = 4
    """epochs per GePPO round over the P-batch pool (mb=16,384 -> up to P * update_epochs steps/round)"""
    num_rounds: int = 2
    """outer GePPO re-anchoring rounds per iteration (2 or 3)"""
    norm_adv: bool = False
    surrogate: str = "spo"
    """policy surrogate: 'ppo' (clipped PPO) or 'spo' (smooth quadratic restoring SPO)"""
    clip_coef: float = 0.2
    clip_coef_upper: float = 0.2
    kl_mean_coef: float = 0.15
    """scale-invariant Mirror-Descent weight on orthogonal Beta kl_mean (multiplied by adv_scale)"""
    kl_conc_coef: float = 2.0
    """scale-invariant Mirror-Descent weight on orthogonal Beta kl_conc (tethers premature entropy collapse; 0 at convergence)"""
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.020
    """exact analytical KL(pi_anc || pi_theta) round budget; pre-step emergency brake trips at brake_mult * target_kl"""
    brake_mult: float = 1.5
    """pre-step emergency KL brake multiplier (skips destructive step & remaining rounds in iteration)"""

    # Batch-History KDA-LSTD(lambda) (full-trace GPU-renorm default: +1,208 pts over Retrace-LSTD!)
    kda_dim: int = 128
    kda_hidden: int = 128
    kda_span: int = 4
    kda_decay: float = 0.50
    lstd_lambda: float = 0.02
    phi_ridge_lambda: float = 0.1
    phi_steps: int = 4
    retrace_lstd: bool = False
    epistemic_coef: float = 0.05
    epistemic_lambda: float = 0.1

    # Multi-Span-Batch GePPO Actor Pool
    advantage_mode: str = "full_gae"
    """'full_gae' (Queeney et al. full-horizon LOBO-GAE) or 'vtrace' (IMPALA V-trace)"""
    actor_span: int = 3
    """M_act prior batches pooled with current batch k=0 (3 -> 4 batches = 65k; 4 -> 5 batches = 82k)"""
    actor_decay: float = 0.65
    """exponential inter-batch weight decay w_batch[k] = actor_decay^k"""
    ess_gate_floor: float = 0.0
    """optional non-distorting soft ESS gate: scales batch k by min(1.0, ess_k / ess_gate_floor) when > 0"""
    rho_bar_v: float = 1.0
    c_bar: float = 1.0
    rho_bar_pg: float = 1.5

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def exact_beta_kl(
    a0: torch.Tensor, b0: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """Exact analytical forward KL(Beta(a0, b0) || Beta(a, b)) summed over action dim.

    Pairs lgamma differences to cancel bit-exactly at identity even for high kappa (~2000), and omits
    per-sample clamp(min=0) so FP32 lgamma noise never zeroes digamma gradients in backward.
    Backprop w.r.t. (a, b) only touches lgamma -> digamma (no polygamma, fullgraph-compile safe).
    """
    k0 = a0 + b0
    k = a + b
    dig_k0 = torch.digamma(k0)
    kl_per_dim = (
        (torch.lgamma(k0) - torch.lgamma(k))
        + (torch.lgamma(a) - torch.lgamma(a0))
        + (torch.lgamma(b) - torch.lgamma(b0))
        + (a0 - a) * (torch.digamma(a0) - dig_k0)
        + (b0 - b) * (torch.digamma(b0) - dig_k0)
    )
    return kl_per_dim.sum(-1)


def decoupled_beta_kl(
    a0: torch.Tensor, b0: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Orthogonal Beta KL decomposition into (kl_exact, kl_mean, kl_conc).

    Uses exact concentration ratios rk=k/k0 and irk=k0/k (avoiding 1-m mantissa loss when a >> b):
    - kl_mean = KL(Beta(a0, b0) || Beta(a * k0/k, b * k0/k))  (pure mean shift)
    - kl_conc = KL(Beta(a0, b0) || Beta(a0 * k/k0, b0 * k/k0)) (pure concentration/entropy shift)
    Both are identically 0 (with 0 gradient) at (a, b) == (a0, b0).
    """
    k0 = a0 + b0
    k = a + b
    rk = k / k0
    irk = k0 / k
    a_m = (a * irk).clamp(min=1e-4)
    b_m = (b * irk).clamp(min=1e-4)
    a_c = (a0 * rk).clamp(min=1e-4)
    b_c = (b0 * rk).clamp(min=1e-4)
    kl_exact = exact_beta_kl(a0, b0, a, b)
    kl_mean = exact_beta_kl(a0, b0, a_m, b_m)
    kl_conc = exact_beta_kl(a0, b0, a_c, b_c)
    return kl_exact, kl_mean, kl_conc


def geppo_v2_actor_loss(
    agent: ActorOnlyAgent,
    observations: torch.Tensor,
    native_actions: torch.Tensor,
    anchor_logprobs: torch.Tensor,
    anchor_alpha: torch.Tensor,
    anchor_beta: torch.Tensor,
    advantages: torch.Tensor,
    pool_weights: torch.Tensor,
    adv_scale: torch.Tensor,
    args: Args,
):
    """Decoupled Beta-KL Mirror-Descent + SPO/PPO GePPO actor loss (static mb=16,384!)."""
    alpha, beta = agent.get_policy(observations)
    dist = Beta(alpha, beta, validate_args=False)
    newlogprob = (dist.log_prob(native_actions) - agent.log_action_scale).sum(-1)
    entropy = (dist.entropy() + agent.log_action_scale).sum(-1)
    logratio = (newlogprob - anchor_logprobs).clamp(-20.0, 20.0)
    ratio = logratio.exp()

    if args.surrogate == "spo":
        # Tighter [-1.5, 1.0] logratio clamp caps single-outlier SPO restoring pull at ~21*|A| (vs 229*|A| at +2.0)
        ratio_spo = logratio.clamp(-1.5, 1.0).exp()
        pg_per_sample = -(
            advantages * ratio_spo
            - (advantages.abs() / (2.0 * args.clip_coef)) * (ratio_spo - 1.0).pow(2)
        )
    else:
        pg_loss1 = -advantages * ratio
        pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef_upper)
        pg_per_sample = torch.max(pg_loss1, pg_loss2)

    kl_exact, kl_mean, kl_conc = decoupled_beta_kl(anchor_alpha, anchor_beta, alpha, beta)

    w_sum = pool_weights.sum().clamp(min=1e-8)
    pg_loss = (pool_weights * pg_per_sample).sum() / w_sum
    kl_mean_avg = (pool_weights * kl_mean).sum() / w_sum
    kl_conc_avg = (pool_weights * kl_conc).sum() / w_sum

    md_reg = torch.zeros((), dtype=pg_loss.dtype, device=pg_loss.device)
    if args.kl_mean_coef > 0.0:
        md_reg = md_reg + (args.kl_mean_coef * adv_scale) * kl_mean_avg
    if args.kl_conc_coef > 0.0:
        md_reg = md_reg + (args.kl_conc_coef * adv_scale) * kl_conc_avg

    with torch.no_grad():
        # Exact FP64 analytical KL for zero-drift pre-step brake & logging even at kappa > 2000
        kl_exact64 = exact_beta_kl(anchor_alpha.double(), anchor_beta.double(), alpha.double(), beta.double()).float()
        kl_exact_avg = ((pool_weights * kl_exact64).sum() / w_sum).clamp(min=0.0)
        approx_kl = (pool_weights * ((ratio - 1.0) - logratio)).sum() / w_sum
        clipped = ((ratio < 1.0 - args.clip_coef) | (ratio > 1.0 + args.clip_coef_upper)).float()
        clipfrac = (pool_weights * clipped).sum() / w_sum

    entropy_loss = entropy.mean()
    loss = pg_loss + md_reg - args.ent_coef * entropy_loss
    metrics = torch.stack(
        (pg_loss, entropy_loss, kl_exact_avg, approx_kl, clipfrac, kl_mean_avg.clamp(min=0.0), kl_conc_avg.clamp(min=0.0))
    ).detach()
    return loss, metrics


def make_training_env(args: Args):
    if args.env_backend not in ("auto", "native"):
        raise ValueError(f"msgrpo_kda_geppo_v2 requires env_backend in ('auto', 'native'), got {args.env_backend}")
    if args.env_id not in NATIVE_TASKS:
        raise ValueError(f"msgrpo_kda_geppo_v2 targets native MuJoCo tasks ({sorted(NATIVE_TASKS)})")
    return make_mujoco_vector_env(args.env_id, args.num_envs, num_threads=min(args.env_threads, args.num_envs))


def validate_args(args: Args) -> Args:
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size
    if args.minibatch_size == 0 or not args.cuda:
        raise ValueError("invalid batch/cuda configuration")
    if args.num_envs < 2:
        raise ValueError("LOO LSTD requires num_envs >= 2")
    if args.norm_adv:
        raise ValueError("msgrpo_kda_geppo_v2 requires --no-norm-adv")
    if args.surrogate not in ("ppo", "spo"):
        raise ValueError(f"surrogate must be 'ppo' or 'spo', got {args.surrogate}")
    if args.advantage_mode not in ("full_gae", "vtrace"):
        raise ValueError(f"advantage_mode must be 'full_gae' or 'vtrace', got {args.advantage_mode}")
    if args.actor_span < 0 or args.actor_span > args.kda_span:
        raise ValueError("actor_span must satisfy 0 <= actor_span <= kda_span")
    if args.num_rounds < 1 or args.update_epochs < 1 or not (0.0 <= args.lr_floor_frac <= 1.0):
        raise ValueError("invalid num_rounds / update_epochs / lr_floor_frac")
    return args


def main():
    args = validate_args(tyro.cli(Args))
    configure_runtime(cudnn_deterministic=args.torch_deterministic,
                      matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts else 0
    warmup_transitions = args.num_envs * horizon
    args.num_iterations = (args.total_timesteps - warmup_transitions) // args.batch_size

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    resources = ExitStack()
    resources.callback(writer.close)
    try:
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                        "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
        envs = make_training_env(args)
        resources.callback(envs.close)
        agent = ActorOnlyAgent(envs).to(device)
        kda_lstd = DeepKernelRetraceLSTD(
            obs_dim=agent.obs_dim,
            num_steps=args.num_steps,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            feat_dim=args.kda_dim,
            hidden_dim=args.kda_hidden,
            lstd_lambda=args.lstd_lambda,
            phi_ridge_lambda=args.phi_ridge_lambda,
        ).to(device)

        normalize_matrices = agent.normalize_matrices
        if args.compile:
            normalize_matrices = torch.compile(normalize_matrices, fullgraph=True,
                                               options={"triton.cudagraphs": False})
        normalize_matrices()

        actor_params = tuple(agent.parameters())
        phi_params = tuple(kda_lstd.parameters())
        actor_opt = optim.Adam(actor_params, lr=args.learning_rate, eps=1e-5, fused=True)
        phi_opt = optim.Adam(phi_params, lr=args.phi_lr, eps=1e-5, fused=True)

        def rollout_policy_stats(observations, native):
            alpha, beta = agent.get_policy(observations)
            lp = agent.action_logprob(alpha, beta, native)
            return lp, alpha, beta

        def loss_model(obs, nat, anc_lp, anc_a, anc_b, adv, w_pool, adv_scale):
            return geppo_v2_actor_loss(agent, obs, nat, anc_lp, anc_a, anc_b, adv, w_pool, adv_scale, args)

        # ONE compiled reduce-overhead fwd+bwd graph (exact static shape mb=16,384 -> ~1.8G CPU RAM!)
        if args.compile:
            rollout_policy_stats = graph_compile(rollout_policy_stats)
            loss_model = torch.compile(loss_model, mode=args.compile_mode, fullgraph=True, dynamic=False)
        gae_fn = get_gae_fn(compiled=args.compile, mode=args.compile_mode)

        obs_shape = envs.single_observation_space.shape
        host_actor = ResidualHostMirror(agent.actor, args.num_envs)
        action_low, action_high = (b.cpu().numpy() for b in (agent.action_low, agent.action_high))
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
            fields={
                "observations": obs_shape,
                "raw_observations": obs_shape,
                "native_actions": (agent.action_dim,),
                "raw_rewards": (),
            },
        )
        resources.callback(transfer.close)
        bootstraps = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        raw_trunc_cache = TruncationBootstrapCache(args.num_steps, args.num_envs, obs_shape)
        obs_norm = PooledObsNorm(args.num_envs, obs_shape)
        rew_norm = PooledRewardNorm(args.num_envs, args.gamma)
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed)
        max_pool_batches = 1 + args.actor_span
        max_updates = args.num_rounds * args.update_epochs * max_pool_batches
        update_metrics = torch.empty((max_updates, 7), device=device)
        grad_norms = torch.empty((max_updates,), device=device)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)

        def warmup_action(observations):
            return act(observations)[1]

        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm,
                act_fn=warmup_action, horizon=horizon, phase_offsets=phases, seed=args.seed,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
            raw_next_obs_np = (
                next_obs_np.astype(np.float64) * np.sqrt(obs_norm.variances[0] + obs_norm.epsilon) + obs_norm.means[0]
            ).astype(np.float32)
        else:
            raw_next_obs_np, _ = envs.reset(seed=args.seed)
            raw_next_obs_np = np.asarray(raw_next_obs_np, dtype=np.float32)
            next_obs_np, global_step = obs_norm.normalize(raw_next_obs_np), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        ring_buf: deque = deque()
        obs_clip = float(obs_norm.clip) if obs_norm.clip is not None else 10.0
        rew_clip = float(rew_norm.clip) if rew_norm.clip is not None else 10.0

        for iteration in range(1, args.num_iterations + 1):
            if args.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / args.num_iterations
                lr_mult = args.lr_floor_frac + (1.0 - args.lr_floor_frac) * frac
                actor_opt.param_groups[0]["lr"] = lr_mult * args.learning_rate
                phi_opt.param_groups[0]["lr"] = lr_mult * args.phi_lr
            bootstraps.reset()
            raw_trunc_cache.reset()
            host_actor.refresh()

            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    obs_step = next_obs_np
                    raw_obs_step = raw_next_obs_np
                    native, host_action = act(obs_step)
                with timer.span("env", use_cuda=False):
                    raw_obs, raw_reward, terms, truncs, infos = envs.step(host_action)
                with timer.span("normalize_transfer", use_cuda=False):
                    reward = rew_norm.normalize(raw_reward, terms)
                    next_obs_np, transition_obs = obs_norm.normalize_step(raw_obs, terms, truncs, infos)
                    bootstraps.push_normalized(step, truncs, transition_obs)
                    if np.count_nonzero(truncs):
                        raw_trans = np.array(raw_obs, dtype=np.float32, copy=True)
                        finals = infos.get("final_observation")
                        if finals is not None:
                            for idx_b in np.flatnonzero(truncs):
                                if finals[idx_b] is not None:
                                    raw_trans[idx_b] = np.asarray(finals[idx_b], dtype=np.float32)
                        raw_trunc_cache.push_normalized(step, truncs, raw_trans)
                    raw_next_obs_np = np.asarray(raw_obs, dtype=np.float32)
                    transfer.push(
                        step, reward, terms, truncs,
                        observations=obs_step,
                        raw_observations=raw_obs_step,
                        native_actions=native,
                        raw_rewards=np.asarray(raw_reward, dtype=np.float32),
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

            # 1. Batch-History KDA-LSTD(0.95) + Full-Horizon LOBO-GAE (or V-Trace) Advantage Construction
            with timer.span("kda_lstd"), torch.no_grad():
                batch = transfer.upload()
                obs_k0_tn = batch.fields["observations"].clone()
                raw_obs_k0_tn = batch.fields["raw_observations"].clone()
                native_k0_tn = batch.fields["native_actions"].clone()
                raw_rew_k0_tn = batch.fields["raw_rewards"].clone()
                terms_k0_tn = batch.terminations.clone()
                truncs_k0_tn = batch.truncations.clone()
                b_obs_k0 = obs_k0_tn.flatten(0, 1)
                b_nat_k0 = native_k0_tn.flatten(0, 1)
                b_behav_lp_k0, b_a_k0, b_b_k0 = rollout_policy_stats(b_obs_k0, b_nat_k0)
                b_behav_lp_k0 = b_behav_lp_k0.clone()
                b_a_k0 = b_a_k0.clone()
                b_b_k0 = b_b_k0.clone()

                tail_obs_k0 = transfer.observation(next_obs_np).clone()
                trunc_obs_k0, trunc_slots_k0 = bootstraps.entries(device)
                trunc_obs_k0 = trunc_obs_k0.clone()
                trunc_slots_k0 = trunc_slots_k0.clone()
                raw_tail_k0 = torch.as_tensor(raw_next_obs_np, dtype=torch.float32, device=device)
                raw_trunc_k0, _ = raw_trunc_cache.entries(device)
                raw_trunc_k0 = raw_trunc_k0.clone()

                mu_obs_t = torch.as_tensor(obs_norm.means[0], dtype=torch.float32, device=device)
                inv_std_obs_t = torch.as_tensor(
                    1.0 / np.sqrt(obs_norm.variances[0] + obs_norm.epsilon), dtype=torch.float32, device=device
                )
                cur_rew_inv_std = float(1.0 / math.sqrt(float(rew_norm.variances[0]) + rew_norm.epsilon))
                rew_k0_tn = (raw_rew_k0_tn * cur_rew_inv_std).clamp(-rew_clip, rew_clip)

                prior_views = []
                n_hist = len(ring_buf)
                for rec in ring_buf:
                    obs_p = _renorm_obs(rec["raw_obs"], mu_obs_t, inv_std_obs_t, obs_clip)
                    tail_p = _renorm_obs(rec["raw_tail_obs"], mu_obs_t, inv_std_obs_t, obs_clip)
                    trunc_p = (
                        _renorm_obs(rec["raw_trunc_obs"], mu_obs_t, inv_std_obs_t, obs_clip)
                        if rec["raw_trunc_obs"].numel() > 0 else rec["raw_trunc_obs"]
                    )
                    rew_p = (rec["raw_rewards"] * cur_rew_inv_std).clamp(-rew_clip, rew_clip)
                    lp_cur_p, a_cur_p, b_cur_p = rollout_policy_stats(
                        obs_p.flatten(0, 1), rec["native_actions"].flatten(0, 1)
                    )
                    lp_cur_p = lp_cur_p.clone()
                    a_cur_p = a_cur_p.clone()
                    b_cur_p = b_cur_p.clone()
                    log_is_p = (lp_cur_p - rec["behav_logprobs"]).clamp(-20.0, 20.0)
                    is_p_tn = log_is_p.exp().view(args.num_steps, args.num_envs)
                    prior_views.append({
                        "obs": obs_p,
                        "tail_obs": tail_p,
                        "trunc_obs": trunc_p,
                        "trunc_slots": rec["trunc_slots"],
                        "rewards": rew_p,
                        "terms": rec["terms"],
                        "truncs": rec["truncs"],
                        "native_actions": rec["native_actions"],
                        "behav_logprobs": rec["behav_logprobs"],
                        "cur_logprobs": lp_cur_p,
                        "cur_alpha": a_cur_p,
                        "cur_beta": b_cur_p,
                        "is_ratio": is_p_tn,
                        "gae_returns_orig": rec["gae_returns"] * (cur_rew_inv_std / max(rec["rew_inv_std"], 1e-8)),
                    })

                (values_k0, trunc_vals_k0, tail_val_k0, w_loo, min_sv), (r_int_tn, v_int_pack, u_mean, u_std), prior_v_packs = (
                    kda_lstd.solve_loo_and_lobo_lstd(
                        obs_k0_tn, tail_obs_k0, trunc_obs_k0, trunc_slots_k0,
                        rew_k0_tn, terms_k0_tn, truncs_k0_tn, prior_views, args.kda_decay,
                        retrace_lstd=args.retrace_lstd, rho_bar_v=args.rho_bar_v, c_bar=args.c_bar,
                        epistemic_coef=args.epistemic_coef, epistemic_lambda=args.epistemic_lambda,
                    )
                )

                if args.compile:
                    torch.compiler.cudagraph_mark_step_begin()
                advantages_ext_k0, gae_returns_ext_k0 = gae_fn(
                    rew_k0_tn, values_k0, terms_k0_tn, truncs_k0_tn,
                    trunc_vals_k0, tail_val_k0, args.gamma, args.gae_lambda,
                )
                advantages_ext_k0 = advantages_ext_k0.clone()
                gae_returns_ext_k0 = gae_returns_ext_k0.clone()

                if r_int_tn is not None and v_int_pack is not None:
                    v_int_tn, v_int_trunc, v_int_tail = v_int_pack
                    if args.compile:
                        torch.compiler.cudagraph_mark_step_begin()
                    advantages_int_k0, _ = gae_fn(
                        r_int_tn, v_int_tn, terms_k0_tn, truncs_k0_tn,
                        v_int_trunc, v_int_tail, args.gamma, args.gae_lambda,
                    )
                    advantages_int_k0 = advantages_int_k0.clone()
                    int_adv_std = advantages_int_k0.std(unbiased=False)
                else:
                    advantages_int_k0 = torch.zeros_like(advantages_ext_k0)
                    int_adv_std = torch.zeros((), device=device)

                # Compute exact Full-Horizon LOBO-GAE (default) or LOBO V-trace on prior batches
                for pv, (vp, vtrp, vtp) in zip(prior_views, prior_v_packs):
                    if args.advantage_mode == "full_gae":
                        if args.compile:
                            torch.compiler.cudagraph_mark_step_begin()
                        adv_p, ret_p = gae_fn(
                            pv["rewards"], vp, pv["terms"], pv["truncs"],
                            vtrp, vtp, args.gamma, args.gae_lambda,
                        )
                        pv["adv_prior"] = adv_p.clone()
                        pv["v_target"] = ret_p.clone()
                    else:
                        adv_p, ret_p = compute_vtrace_targets_and_advantages(
                            pv["rewards"], vp, vtrp, vtp, pv["terms"], pv["truncs"],
                            pv["is_ratio"], args.gamma, args.gae_lambda, args.rho_bar_v, args.c_bar,
                        )
                        pv["adv_prior"] = adv_p
                        pv["v_target"] = ret_p
                    pv["v_lobo_pack"] = (vp, vtrp, vtp)
                    pv["phi_targets"] = pv["v_target"] if args.retrace_lstd else pv["gae_returns_orig"]

                ev_k0 = explained_variance(values_k0.flatten(), gae_returns_ext_k0.flatten())
                w_norm = torch.linalg.vector_norm(w_loo, dim=-1).mean()
                ext_adv_std = advantages_ext_k0.std(unbiased=False)

                geppo_diag = {}
                for age in (1, 2, 3, 4):
                    if n_hist >= age:
                        is_age = prior_views[n_hist - age]["is_ratio"].reshape(-1)
                        w_age = is_age.clamp(max=float(args.rho_bar_pg))
                        ess_age = (w_age.sum().pow(2)) / (w_age.numel() * w_age.pow(2).sum().clamp(min=1e-12))
                        geppo_diag[f"geppo/ess_k{age}"] = ess_age
                        geppo_diag[f"geppo/is_mean_k{age}"] = w_age.mean()
                    else:
                        geppo_diag[f"geppo/ess_k{age}"] = torch.zeros((), device=device)
                        geppo_diag[f"geppo/is_mean_k{age}"] = torch.zeros((), device=device)

            # 2. Multi-Span-Batch Decoupled Mirror-Descent GePPO Actor Update (2 or 3 Re-Anchored Rounds!)
            n_act_prior = min(n_hist, args.actor_span)
            act_prior_views = prior_views[n_hist - n_act_prior :]  # oldest -> newest
            P = 1 + n_act_prior
            pool_obs = torch.cat([b_obs_k0] + [pv["obs"].flatten(0, 1) for pv in act_prior_views], dim=0)
            pool_nat = torch.cat([b_nat_k0] + [pv["native_actions"].flatten(0, 1) for pv in act_prior_views], dim=0)

            updates = 0
            brake_trips = 0
            round_kls = [torch.zeros((), device=device) for _ in range(3)]
            total_kl_accum = torch.zeros((), device=device)
            last_round_kl = torch.zeros((), device=device)
            with timer.span("update"):
                for rnd in range(args.num_rounds):
                    with torch.no_grad():
                        if rnd == 0:
                            anc_lp_list = [b_behav_lp_k0] + [pv["cur_logprobs"] for pv in act_prior_views]
                            anc_a_list = [b_a_k0] + [pv["cur_alpha"] for pv in act_prior_views]
                            anc_b_list = [b_b_k0] + [pv["cur_beta"] for pv in act_prior_views]
                            is_list = [torch.ones((args.batch_size,), dtype=torch.float32, device=device)] + [
                                pv["is_ratio"].reshape(-1) for pv in act_prior_views
                            ]
                            adv_ext_list = [advantages_ext_k0.reshape(-1)] + [
                                pv["adv_prior"].reshape(-1) for pv in act_prior_views
                            ]
                        else:
                            # Round 2+ re-anchoring: recompute anchor (lp, alpha, beta) and exact IS ratios under pi^{(rnd)}
                            lp_k0_r, a_k0_r, b_k0_r = rollout_policy_stats(b_obs_k0, b_nat_k0)
                            lp_k0_r, a_k0_r, b_k0_r = lp_k0_r.clone(), a_k0_r.clone(), b_k0_r.clone()
                            is_k0_r = (lp_k0_r - b_behav_lp_k0).clamp(-20.0, 20.0).exp()
                            if args.advantage_mode == "full_gae":
                                adv_k0_r = advantages_ext_k0.reshape(-1)
                            else:
                                adv_k0_r, _ = compute_vtrace_targets_and_advantages(
                                    rew_k0_tn, values_k0, trunc_vals_k0, tail_val_k0, terms_k0_tn, truncs_k0_tn,
                                    is_k0_r.view(args.num_steps, args.num_envs), args.gamma, args.gae_lambda,
                                    args.rho_bar_v, args.c_bar,
                                )
                                adv_k0_r = adv_k0_r.reshape(-1)
                            anc_lp_list = [lp_k0_r]
                            anc_a_list = [a_k0_r]
                            anc_b_list = [b_k0_r]
                            is_list = [is_k0_r]
                            adv_ext_list = [adv_k0_r]
                            for pv in act_prior_views:
                                lp_p_r, a_p_r, b_p_r = rollout_policy_stats(
                                    pv["obs"].flatten(0, 1), pv["native_actions"].flatten(0, 1)
                                )
                                lp_p_r, a_p_r, b_p_r = lp_p_r.clone(), a_p_r.clone(), b_p_r.clone()
                                is_p_r = (lp_p_r - pv["behav_logprobs"]).clamp(-20.0, 20.0).exp()
                                if args.advantage_mode == "full_gae":
                                    adv_p_r = pv["adv_prior"].reshape(-1)
                                else:
                                    vp, vtrp, vtp = pv["v_lobo_pack"]
                                    adv_p_r, _ = compute_vtrace_targets_and_advantages(
                                        pv["rewards"], vp, vtrp, vtp, pv["terms"], pv["truncs"],
                                        is_p_r.view(args.num_steps, args.num_envs), args.gamma, args.gae_lambda,
                                        args.rho_bar_v, args.c_bar,
                                    )
                                    adv_p_r = adv_p_r.reshape(-1)
                                anc_lp_list.append(lp_p_r)
                                anc_a_list.append(a_p_r)
                                anc_b_list.append(b_p_r)
                                is_list.append(is_p_r)
                                adv_ext_list.append(adv_p_r)

                        w_pool_list = []
                        adv_final_list = []
                        w_is_k0 = is_list[0].clamp(max=float(args.rho_bar_pg))
                        w_pool_list.append(w_is_k0)
                        adv_k0_ext = adv_ext_list[0]
                        if rnd > 0:
                            adv_k0_ext = adv_k0_ext - (w_is_k0 * adv_k0_ext).sum() / (w_is_k0.sum() + 1e-8)
                        adv_final_list.append(adv_k0_ext)

                        for j in range(n_act_prior):
                            age = n_act_prior - j
                            w_is_j = is_list[1 + j].clamp(max=float(args.rho_bar_pg))
                            w_batch = float(args.actor_decay ** age)
                            if args.ess_gate_floor > 0.0:
                                ess_j = (w_is_j.sum().pow(2)) / (w_is_j.numel() * w_is_j.pow(2).sum().clamp(min=1e-12))
                                w_batch = w_batch * (ess_j / float(args.ess_gate_floor)).clamp(max=1.0)
                            adv_j = adv_ext_list[1 + j]
                            adv_j = adv_j - (w_is_j * adv_j).sum() / (w_is_j.sum() + 1e-8)
                            w_pool_list.append(w_batch * w_is_j)
                            adv_final_list.append(adv_j)

                        pool_w = torch.cat(w_pool_list, dim=0)
                        if rnd == 0 and args.epistemic_coef > 0.0:
                            frac_k0 = w_pool_list[0].sum() / pool_w.sum().clamp(min=1e-8)
                            adv_final_list[0] = adv_final_list[0] + (
                                advantages_int_k0.reshape(-1) / frac_k0.clamp(min=0.35)
                            )

                        pool_anc_lp = torch.cat(anc_lp_list, dim=0)
                        pool_anc_a = torch.cat(anc_a_list, dim=0)
                        pool_anc_b = torch.cat(anc_b_list, dim=0)
                        pool_adv = torch.cat(adv_final_list, dim=0)
                        adv_scale = pool_adv.std(unbiased=False).clamp(min=1e-4)

                    rnd_start = updates
                    mb_in_round = 0
                    round_tripped_brake = False
                    brake_kl = torch.zeros((), device=device)
                    last_mb_kl_val = 0.0
                    for _ in range(args.update_epochs):
                        perm = torch.randperm(P * args.batch_size, generator=shuffle_generator, device=device)
                        for mb_idx in range(P):
                            sl = perm[mb_idx * args.batch_size : (mb_idx + 1) * args.batch_size]
                            if args.compile:
                                torch.compiler.cudagraph_mark_step_begin()
                            loss, metrics = loss_model(
                                pool_obs[sl], pool_nat[sl], pool_anc_lp[sl],
                                pool_anc_a[sl], pool_anc_b[sl], pool_adv[sl], pool_w[sl], adv_scale,
                            )
                            actor_opt.zero_grad(set_to_none=True)
                            loss.backward()
                            # Exact pre-step analytical Beta KL brake (zero variance, skips destructive overshoot!)
                            if args.target_kl is not None:
                                mb_kl_val = metrics[2].item()
                                last_mb_kl_val = mb_kl_val
                                if mb_in_round > 0 and mb_kl_val > args.brake_mult * args.target_kl:
                                    actor_opt.zero_grad(set_to_none=True)
                                    brake_kl = metrics[2].detach().clone()
                                    round_tripped_brake = True
                                    brake_trips += 1
                                    break
                            grad_norms[updates] = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm, foreach=True)
                            actor_opt.step()
                            normalize_matrices()
                            update_metrics[updates].copy_(metrics)
                            updates += 1
                            mb_in_round += 1
                        if round_tripped_brake:
                            break
                        # Terminal-KL epoch guard (avoids Epoch-0 zero-KL dilution!)
                        if args.target_kl is not None and last_mb_kl_val > args.target_kl:
                            break
                    rnd_kl = brake_kl if round_tripped_brake else (
                        update_metrics[updates - 1, 2] if updates > rnd_start else torch.zeros((), device=device)
                    )
                    if rnd < 3:
                        round_kls[rnd] = rnd_kl
                    total_kl_accum = total_kl_accum + rnd_kl
                    last_round_kl = rnd_kl
                    # Skip remaining rounds if this round hit the emergency brake (prevents Adam overshoot compounding)
                    if round_tripped_brake:
                        break

            # 3. Strictly CAUSAL Option (ii) update of V_LSTD phi_theta
            with timer.span("phi_update"):
                phi_loss_last = torch.zeros((), device=device)
                phi_grad_last = torch.zeros((), device=device)
                for _ in range(args.phi_steps):
                    phi_loss = kda_lstd.meta_loo_ridge_loss_views(
                        obs_k0_tn, gae_returns_ext_k0, prior_views, args.kda_decay
                    )
                    phi_opt.zero_grad(set_to_none=True)
                    phi_loss.backward()
                    phi_grad_last = nn.utils.clip_grad_norm_(phi_params, args.max_grad_norm, foreach=True)
                    phi_opt.step()
                    phi_loss_last = phi_loss.detach()
                del prior_views, act_prior_views, pool_obs, pool_nat

            ring_buf.append({
                "raw_obs": raw_obs_k0_tn,
                "raw_tail_obs": raw_tail_k0,
                "raw_trunc_obs": raw_trunc_k0,
                "trunc_slots": trunc_slots_k0,
                "raw_rewards": raw_rew_k0_tn,
                "terms": terms_k0_tn,
                "truncs": truncs_k0_tn,
                "native_actions": native_k0_tn,
                "behav_logprobs": b_behav_lp_k0,
                "gae_returns": gae_returns_ext_k0,
                "rew_inv_std": cur_rew_inv_std,
            })
            if len(ring_buf) > args.kda_span:
                ring_buf.popleft()

            last = update_metrics[max(updates - 1, 0)]
            metrics_dict = {
                "losses/policy_loss": last[0],
                "losses/entropy": last[1],
                "losses/kl_exact": last_round_kl,
                "losses/approx_kl": last[3],
                "losses/clipfrac": update_metrics[:max(updates, 1), 4].mean(),
                "losses/explained_variance": ev_k0,
                "grad/actor_preclip_norm": grad_norms[:max(updates, 1)].mean(),
                "grad/phi_preclip_norm": phi_grad_last,
                "kda/w_norm": w_norm,
                "kda/lstd_min_sv": min_sv,
                "kda/phi_loss": phi_loss_last,
                "kda/ext_adv_std": ext_adv_std,
                "kda/int_adv_std": int_adv_std,
                "kda/u_mean": u_mean,
                "kda/u_std": u_std,
                "geppo/r1_kl": round_kls[0],
                "geppo/r2_kl": round_kls[1],
                "geppo/r3_kl": round_kls[2],
                "geppo/total_kl": total_kl_accum,
                "geppo/kl_mean": update_metrics[:max(updates, 1), 5].mean(),
                "geppo/kl_conc": update_metrics[:max(updates, 1), 6].mean(),
            }
            metrics_dict.update(geppo_diag)
            logged = gather_metrics(metrics_dict)
            if any(not np.isfinite(val) for name, val in logged.items() if name != "losses/explained_variance"):
                raise FloatingPointError("nonfinite kda_geppo_v2 learner metrics")
            for name, val in logged.items():
                writer.add_scalar(name, val, global_step)
            now = time.perf_counter()
            writer.add_scalar("geppo/actual_updates", float(updates), global_step)
            writer.add_scalar("geppo/brake_trips", float(brake_trips), global_step)
            writer.add_scalar("charts/learning_rate", actor_opt.param_groups[0]["lr"], global_step)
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
