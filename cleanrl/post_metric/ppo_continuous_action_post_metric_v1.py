# Posterior-Risk Riemannian Metric Natural Policy Gradient (v1).
#
# Reformulates the actor's Fisher trust-region metric on top of the ROCm-paced
# q_sale_hist_v2 chassis (matched to shared control mrg_astra_rank_pair_v1):
#   M_{i,j} = I_Beta(phi_{i,j}) + (kappa / s_Q^2) * Sigma_{u,i,j},
# where u_{i,j}^{(k)} = grad_{phi_{i,j}} E_pi[Q_k(s_i, a)] is accumulated with
# common random numbers across the actor's 10 pathwise passes, Sigma_{u,i,j} is
# the unbiased twin-critic epistemic covariance 2 * delta_u * delta_u^T, and
# s_Q^2 = mean_{i,j}(||u_bar||_{I^-1}^2 + ||delta_u||_{I^-1}^2).
#
# Key properties:
# 1. 100% reward-scale invariant and Beta-reparameterization invariant (true
#    Riemannian metric on the policy manifold), with kappa=1.0 parameter-free.
# 2. Exact directional Kalman shrinkage (1 / (1 + kappa * r^2) along critic
#    disagreement, 1.0 orthogonal to it) with ZERO LCB pessimistic bias.
# 3. Reallocates the full exact Beta KL budget (eps=0.03) onto high-SNR agreed
#    states/action coordinates, at zero extra CG/HVP cost and zero extra params.
import math
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    Agent,
    TrackingObsNorm,
    ZsHostActor,
    canonical_observation_pairs,
    exact_beta_kl,
    exact_beta_kl_dimensions,
    flat_actor,
    make_gae_fn,
    make_training_env,
    normalized_gae_inputs,
    raw_transition_observations,
)
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import PacedGraph
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import (
    HistoryCriticTrainer,
    RecencyLAPBuffer,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import (
    Args as HistoryArgs,
    PolyakDistillActorTrainer,
    validate_args,
)
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(HistoryArgs):
    exp_name: str = Path(__file__).stem
    next_policy_samples: int = 2
    """matched to shared control mrg_astra_rank_pair_v1"""
    critic_graph_block_size: int = 2
    """ROCm-safe graph block size matched to shared control"""
    posterior_metric_kappa: float = 1.0
    """weight on unbiased epistemic covariance Sigma_u / s_Q^2 in M (0.0 = exact standard Fisher)"""


def compute_posterior_metric_blocks(
    aa: torch.Tensor,
    bb: torch.Tensor,
    cross: torch.Tensor,
    u_a_mean: torch.Tensor,
    u_b_mean: torch.Tensor,
    u_a_diff: torch.Tensor,
    u_b_diff: torch.Tensor,
    kappa: float,
    eps: float = 1e-18,
):
    """Build M_{i,j} = I_Beta + (kappa / s_Q^2) * (2 * delta_u * delta_u^T) in float64.

    All inputs have shape (N, d) in float64. Returns updated (m_aa, m_bb, m_cross)
    plus a dict of scalar diagnostics.
    """
    det = (aa * bb - cross * cross).clamp_min(1e-30)
    inv_det = 1.0 / det
    sig_sq = (bb * u_a_mean.square() - 2.0 * cross * u_a_mean * u_b_mean + aa * u_b_mean.square()) * inv_det
    diff_sq = (bb * u_a_diff.square() - 2.0 * cross * u_a_diff * u_b_diff + aa * u_b_diff.square()) * inv_det
    # Unbiased K=2 sample covariance is 2 * delta_u * delta_u^T, so its Fisher norm^2 is 2 * diff_sq.
    epi_sq = 2.0 * diff_sq
    sig_power = sig_sq.mean()
    epi_power = epi_sq.mean()
    total_power = (sig_power + epi_power).clamp_min(eps)
    r_sq = epi_sq / total_power
    kalman_gain = 1.0 / (1.0 + kappa * r_sq)
    if kappa > 0.0:
        coeff = (2.0 * kappa) / total_power
        m_aa = aa + coeff * u_a_diff.square()
        m_bb = bb + coeff * u_b_diff.square()
        m_cross = cross + coeff * (u_a_diff * u_b_diff)
    else:
        m_aa, m_bb, m_cross = aa, bb, cross
    stats = {
        "signal_power": sig_power,
        "epistemic_power": epi_power,
        "epistemic_share": epi_power / total_power,
        "kalman_gain_mean": kalman_gain.mean(),
        "kalman_gain_std": kalman_gain.std(unbiased=False),
        "kalman_gain_p10": torch.quantile(kalman_gain.reshape(-1), 0.10),
        "kalman_gain_p90": torch.quantile(kalman_gain.reshape(-1), 0.90),
        "r_sq_mean": r_sq.mean(),
        "r_sq_p90": torch.quantile(r_sq.reshape(-1), 0.90),
    }
    return m_aa, m_bb, m_cross, stats


def pathwise_q_pair(agent, alpha, beta, critic_observations, old_native, old_logprobs, args, critic_view):
    """Compiled forward returning sum(Q_bar) and sum(0.5*(Q1-Q2)) on the SAME Beta rsample (CRN)."""
    distribution = Beta(alpha, beta, validate_args=False)
    native = distribution.rsample((args.pathwise_samples,)).clamp(1e-6, 1.0 - 1e-6)
    samples, batch, dim = native.shape
    repeated = critic_observations.unsqueeze(0).expand(samples, -1, -1).reshape(samples * batch, -1)
    q = critic_view(repeated, (2.0 * native - 1.0).reshape(samples * batch, dim)).view(samples, batch, 2)
    q_mean = q.mean(-1).mean(0)
    q_half_diff = (0.5 * (q[..., 0] - q[..., 1])).mean(0)
    with torch.no_grad():
        loss = -q_mean.mean()
        entropy = (distribution.entropy() + agent.log_action_scale).sum(-1).mean()
        logprobs = (distribution.log_prob(old_native) - agent.log_action_scale).sum(-1)
        logratio = logprobs - old_logprobs
        ratio = logratio.exp()
        approximate_kl = ((ratio - 1.0) - logratio).mean()
        outside_ratio_band = ((ratio - 1.0).abs() > args.clip_coef).float().mean()
    metrics = torch.stack((loss.detach(), entropy, approximate_kl, outside_ratio_band))
    return q_mean.sum(), q_half_diff.sum(), metrics


class PacedCriticTrainer(HistoryCriticTrainer):
    def capture(self):
        super().capture()
        if torch.version.hip:
            self.graph = PacedGraph(self.graph)
            if self.block_graph is not None:
                self.block_graph = PacedGraph(self.block_graph)


class PosteriorMetricActorTrainer(PolyakDistillActorTrainer):
    """PolyakDistillActorTrainer with Posterior-Risk Riemannian Metric M in Q-step CG and ROCm pacing."""

    def __init__(self, agent: Agent, args: Args, device):
        super().__init__(agent, args, device)
        self.u_a_mean = torch.zeros_like(self.aa)
        self.u_b_mean = torch.zeros_like(self.aa)
        self.u_a_diff = torch.zeros_like(self.aa)
        self.u_b_diff = torch.zeros_like(self.aa)
        self.pure_aa = torch.empty_like(self.aa)
        self.pure_bb = torch.empty_like(self.aa)
        self.pure_cross = torch.empty_like(self.aa)
        self.prev_round_direction = None
        self.posterior_report = {}

        def q_pair_fn(alpha, beta, critic_obs, native, old_logprobs):
            return pathwise_q_pair(agent, alpha, beta, critic_obs, native, old_logprobs, args, self.critic_view)

        self.q_pair_fn = graph_compile(q_pair_fn) if args.compile else q_pair_fn

    @torch.no_grad()
    def load_rollout(self, observations, native_actions, old_logprobs, critic_observations=None):
        super().load_rollout(observations, native_actions, old_logprobs, critic_observations)
        self.u_a_mean.zero_()
        self.u_b_mean.zero_()
        self.u_a_diff.zero_()
        self.u_b_diff.zero_()

    def _gradient_step(self):
        policy_obs = self.observations.index_select(0, self.indices)
        critic_obs = self.critic_observations.index_select(0, self.indices)
        native = self.native_actions.index_select(0, self.indices)
        logprob = self.old_logprobs.index_select(0, self.indices)
        zs = self.actor_zs.index_select(0, self.indices)
        alpha_raw, beta_raw = self.policy_statistics(policy_obs, zs)
        alpha = alpha_raw.detach().requires_grad_(True)
        beta = beta_raw.detach().requires_grad_(True)
        q_mean_sum, q_half_diff_sum, metrics = self.q_pair_fn(alpha, beta, critic_obs, native, logprob)
        ga_mean, gb_mean = torch.autograd.grad(q_mean_sum, (alpha, beta), retain_graph=True)
        ga_diff, gb_diff = torch.autograd.grad(q_half_diff_sum, (alpha, beta), retain_graph=False)
        inv_batch = -1.0 / float(self.args.minibatch_size)
        gradient = flat_actor(
            torch.autograd.grad(
                (alpha_raw, beta_raw),
                self.parameters,
                grad_outputs=(ga_mean * inv_batch, gb_mean * inv_batch),
            )
        )
        passes = float(self.args.actor_gradient_passes)
        chunks = passes * (self.args.batch_size // self.args.minibatch_size)
        with torch.no_grad():
            self.gradient_sum.add_(gradient.double(), alpha=-1.0 / chunks)
            self.metrics_history.add_(metrics.double().unsqueeze(0) / chunks)
            inv_passes = 1.0 / passes
            self.u_a_mean.index_add_(0, self.indices, ga_mean.double(), alpha=inv_passes)
            self.u_b_mean.index_add_(0, self.indices, gb_mean.double(), alpha=inv_passes)
            self.u_a_diff.index_add_(0, self.indices, ga_diff.double(), alpha=inv_passes)
            self.u_b_diff.index_add_(0, self.indices, gb_diff.double(), alpha=inv_passes)

    def capture(self):
        self.graphs = capture_steps(
            [self._gradient_step, self._cg_step, self._probe_step],
            optimizers=[],
            state_tensors=[
                self.gradient_sum,
                self.metrics_history,
                self.gradient_norms,
                self.u_a_mean,
                self.u_b_mean,
                self.u_a_diff,
                self.u_b_diff,
                self.cg_x,
                self.cg_residual,
                self.cg_direction,
                self.cg_squared,
                self.cg_initial_squared,
                self.cg_active,
                self.cg_failed,
                self.cg_count,
                self.probe_vector,
                self.probe_result,
            ],
        )
        if torch.version.hip:
            self.graphs = [PacedGraph(g) for g in self.graphs]

    def train_rollout(
        self,
        observations,
        native_actions,
        old_logprobs,
        generator,
        *,
        critic_observations=None,
        old_alpha=None,
        old_beta=None,
        encoder_version=None,
        skip_distill: bool = False,
    ):
        self.load_rollout(observations, native_actions, old_logprobs, critic_observations)
        with torch.no_grad():
            if old_alpha is None or old_beta is None:
                old_alpha, old_beta = (x.clone() for x in self._policy())
            limit = self.args.actor_kl_target - self.args.actor_kl_margin
            initial_alpha, initial_beta = self._policy()
            initial_kl = float(exact_beta_kl(old_alpha, old_beta, initial_alpha, initial_beta))
            if not math.isfinite(initial_kl) or initial_kl > limit:
                raise ValueError(f"stored behavior law outside KL budget at init: {initial_kl:.6f} > {limit:.6f}")
            for saved, parameter in zip(self.behavior_weights, self.parameters):
                saved.copy_(parameter)
        if self.graphs is None:
            self.capture()
        with torch.no_grad():
            mode = "frozen_init" if skip_distill else self.args.zs_snapshot
            distill_before = distill_after = distill_steps = fallback = math.nan
            self.distill_cg_residual = None
            if mode == "distill":
                # Pure Beta Fisher is installed here for KL-matching zs_distill.
                distill_before, distill_after, distill_steps, switched = self._distill_switch(old_alpha, old_beta, limit)
                switch_kl, fallback = distill_before, float(not switched)
                start_kl = distill_after if switched else 0.0
            else:
                switch_kl, switched, start_kl = math.nan, False, 0.0
            budget = limit - start_kl
            for saved, parameter in zip(self.rollback_weights, self.parameters):
                saved.copy_(parameter)

        for _ in range(self.args.actor_gradient_passes):
            for indices in device_minibatches(self.args.batch_size, self.args.minibatch_size, self.device, generator):
                self.indices.copy_(indices)
                self.graphs[0].replay()

        with torch.no_grad():
            raw_norm = self.gradient_sum.norm()
            self.gradient_norms[0].copy_(raw_norm)
            multiplier = (self.args.max_grad_norm / (raw_norm + 1e-6)).clamp(max=1)
            gradient = self.gradient_sum * multiplier
            # Save pure Beta Fisher, then install Posterior-Risk Metric M for the Q-step CG solve.
            self.pure_aa.copy_(self.aa)
            self.pure_bb.copy_(self.bb)
            self.pure_cross.copy_(self.cross)
            m_aa, m_bb, m_cross, p_stats = compute_posterior_metric_blocks(
                self.pure_aa,
                self.pure_bb,
                self.pure_cross,
                self.u_a_mean,
                self.u_b_mean,
                self.u_a_diff,
                self.u_b_diff,
                self.args.posterior_metric_kappa,
            )
            self.aa.copy_(m_aa)
            self.bb.copy_(m_bb)
            self.cross.copy_(m_cross)

        direction, metric_direction, residual = self.solve(gradient)

        with torch.no_grad():
            # Measure pure Fisher quadratic form alongside M quadratic form for exact line-search init & telemetry.
            metric_quad = float(direction @ metric_direction)
            self.aa.copy_(self.pure_aa)
            self.bb.copy_(self.pure_bb)
            self.cross.copy_(self.pure_cross)
            self.probe_vector.copy_(direction)
            self.graphs[2].replay()
            fisher_quad = float(direction @ self.probe_result)
            metric_inflation = metric_quad / max(fisher_quad, 1e-30)

            dir_norm = direction.norm()
            if not skip_distill:
                self.prev_round_direction = direction.clone()
                round_dir_cos = math.nan
            elif self.prev_round_direction is not None:
                denom = (dir_norm * self.prev_round_direction.norm()).clamp_min(1e-30)
                round_dir_cos = float((direction @ self.prev_round_direction) / denom)
            else:
                round_dir_cos = math.nan

            quadratic = fisher_quad if (math.isfinite(fisher_quad) and fisher_quad > 0.0) else metric_quad
            linear = float(gradient @ direction)
            residual_value = float(residual)
            accepted, scale, gain, sem = False, 0.0, 0.0, 0.0
            valid_direction = math.isfinite(quadratic) and quadratic > 0 and math.isfinite(linear) and linear > 0 and budget > 0
            seed = self.args.seed + 1700003 + 1009 * self.burst_number
            self.burst_number += 1
            if valid_direction:
                proposed = math.sqrt(2 * budget / quadratic)
                feasible, upper = None, None
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(direction, proposed, old_alpha, old_beta)
                    if math.isfinite(measured) and measured <= limit:
                        feasible = proposed
                        break
                    upper = proposed
                    excess = measured - start_kl
                    proposed *= min(0.9, math.sqrt(budget / excess)) if math.isfinite(measured) and excess > 0 else 0.5
                if feasible is not None and upper is None:
                    for _ in range(4):
                        proposed = feasible * 2
                        measured = self._candidate_kl(direction, proposed, old_alpha, old_beta)
                        if not math.isfinite(measured) or measured > limit:
                            upper = proposed
                            break
                        feasible = proposed
                if feasible is not None and upper is not None:
                    for _ in range(self.args.actor_kl_refinements):
                        midpoint = (feasible + upper) / 2
                        measured = self._candidate_kl(direction, midpoint, old_alpha, old_beta)
                        if math.isfinite(measured) and measured <= limit:
                            feasible = midpoint
                        else:
                            upper = midpoint
                if feasible is not None:
                    scale = feasible
                    for _ in range(self.args.actor_gain_trials):
                        measured = self._candidate_kl(direction, scale, old_alpha, old_beta)
                        alpha, beta = self._policy()
                        if math.isfinite(measured) and measured <= limit:
                            gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                            gain, sem = float(gain_tensor), float(sem_tensor)
                        else:
                            gain, sem = math.nan, math.nan
                        good = math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem
                        if good and math.isfinite(measured) and measured <= limit:
                            final_alpha, final_beta = self._policy()
                            final_kl = float(exact_beta_kl(old_alpha, old_beta, final_alpha, final_beta))
                            if math.isfinite(final_kl) and final_kl <= limit:
                                accepted = True
                                break
                        scale *= 0.5
            if not accepted:
                self._restore_actor()
                scale, gain, sem = 0.0, 0.0, 0.0
                if switched:
                    alpha, beta = self._policy()
                    gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                    gain, sem = float(gain_tensor), float(sem_tensor)
                    if not (math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem):
                        self._restore_behavior()
                        switched, gain, sem = False, 0.0, 0.0
            if switched and encoder_version is not None:
                self.snapshot_version = encoder_version
            alpha, beta = self.policy_statistics(self.observations)
            joint = float(exact_beta_kl(old_alpha, old_beta, alpha, beta))
            if not skip_distill:
                self.zs_report = {
                    "zs_switch_kl": switch_kl,
                    "zs_switch_accepted": int(switched),
                    "zs_snapshot_lag": (encoder_version - self.snapshot_version) if encoder_version is not None else 0,
                    "zs_distill_kl_before": distill_before,
                    "zs_distill_kl_after": distill_after,
                    "zs_distill_steps": distill_steps,
                    "zs_distill_fallback": fallback,
                }
            self.last_report = {
                "accepted": int(accepted),
                "joint_kl": joint,
                "budget_utilization": joint / self.args.actor_kl_target,
                "accepted_scale": scale,
                "estimated_q_gain": gain,
                "paired_action_mc_se": sem,
                "cg_iterations": int(self.cg_count),
                "cg_true_relative_residual": residual_value,
                "raw_gradient_norm": float(raw_norm),
            }
            self.posterior_report = {
                **{k: float(v) for k, v in p_stats.items()},
                "metric_inflation": float(metric_inflation),
                "round_dir_cos": float(round_dir_cos),
            }
        return int(accepted)


def main():
    args = validate_args(tyro.cli(Args))
    if args.posterior_metric_kappa < 0.0:
        raise ValueError("posterior_metric_kappa must be non-negative")
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and at least one full rollout")
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for number, handler in previous_handlers.items():
            resources.callback(signal.signal, number, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = PacedCriticTrainer(agent, buffer, args, device)
        actor_trainer = PosteriorMetricActorTrainer(agent, args, device)
        actor_trainer._last_distill_tau = 0.0
        expected_value = graph_compile(agent.get_value) if args.compile else agent.get_value
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        host_actor = ZsHostActor(agent.actor, agent.actor_encoder, args.num_envs)
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        sample_actions = make_beta_sampler(args.num_envs, d, low, high, parameterization=args.beta_head)
        sampling_generator = np.random.default_rng(args.seed)

        def act(observations):
            logits = host_actor(observations)
            behavior_alpha, behavior_beta = beta_concentrations_host(logits, args.beta_head)
            native, actions = sample_actions(logits, sampling_generator)
            if not np.isfinite(actions).all():
                raise FloatingPointError("actor produced nonfinite actions")
            return native, actions.reshape((args.num_envs,) + agent.action_shape), behavior_alpha, behavior_beta

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=True,
            non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape,
                "native_actions": (d,),
                "behavior_alpha": (d,),
                "behavior_beta": (d,),
                "raw_observations": obs_shape,
                "raw_next": obs_shape,
                "raw_rewards": (1,),
                "env_ids": (1,),
            },
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        env_ids = np.arange(args.num_envs, dtype=np.float32)[:, None]
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed + 1)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda obs: act(obs)[1], horizon=horizon, phase_offsets=phases, seed=args.seed
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    observations = next_obs_np
                    raw_observations = obs_norm.raw.copy()
                    native, actions, behavior_alpha, behavior_beta = act(observations)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_transition = raw_transition_observations(raw_next, terminated, truncated, infos)
                    rewards = rew_norm.normalize(raw_rewards, terminated)
                    next_obs_np, transition = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    transfer.push(
                        step,
                        rewards,
                        terminated,
                        truncated,
                        transition_observations=transition,
                        observations=observations,
                        native_actions=native,
                        behavior_alpha=behavior_alpha,
                        behavior_beta=behavior_beta,
                        raw_observations=raw_observations,
                        raw_next=raw_transition,
                        raw_rewards=np.asarray(raw_rewards)[:, None],
                        env_ids=env_ids,
                    )
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        value = float(info["episode"]["r"])
                        writer.add_scalar("charts/episodic_return", value, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        print(f"global_step={global_step}, episodic_return={value}")

            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1).clone()
                b_native = batch.fields["native_actions"].flatten(0, 1).clone()
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                b_logprobs = (Beta(b_alpha, b_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale).sum(-1)
                trainer.set_normalizers(obs_norm, rew_norm)
                b_critic_obs, b_critic_next_obs = canonical_observation_pairs(
                    batch.fields["raw_observations"].flatten(0, 1),
                    batch.fields["raw_next"].flatten(0, 1),
                    batch.fields["env_ids"].flatten(0, 1),
                    trainer.obs_means,
                    trainer.obs_scales,
                )
                b_values = expected_value(b_obs, b_critic_obs).clone()
                next_values = expected_value(batch.transition_observations.flatten(0, 1), b_critic_next_obs).clone()
                reward_scale_snapshot = torch.as_tensor(np.sqrt(rew_norm.variances + rew_norm.epsilon), device=device, dtype=torch.float32)
                b_gae_values, b_gae_next_values, b_gae_rewards, _, _ = normalized_gae_inputs(
                    b_values, next_values, batch.fields["raw_rewards"], batch.fields["env_ids"], reward_scale_snapshot
                )
                _, returns = gae_fn(
                    b_gae_rewards.view(args.num_steps, args.num_envs),
                    b_gae_values.view(args.num_steps, args.num_envs),
                    batch.terminations,
                    batch.truncations,
                    b_gae_next_values.view(args.num_steps, args.num_envs),
                    args.gamma,
                    args.gae_lambda,
                )
                b_returns = returns.flatten().clone()
                buffer.add(batch.fields, batch.terminations, batch.truncations)
            if stopping["signal"] is not None:
                break

            actor_ready = trainer.updates > 0
            total_actor_updates = 0
            total_round_kl = 0.0
            round_kls = [0.0, 0.0, 0.0]
            round_gains = [0.0, 0.0, 0.0]
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True)
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    if actor_ready:
                        if rnd == 0:
                            acc = actor_trainer.train_rollout(
                                b_obs,
                                b_native,
                                b_logprobs,
                                shuffle_generator,
                                critic_observations=b_critic_obs,
                                old_alpha=b_alpha,
                                old_beta=b_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=False,
                            )
                        else:
                            with torch.no_grad():
                                r_alpha, r_beta = (x.clone() for x in policy_statistics(b_critic_obs))
                                r_logprobs = (
                                    Beta(r_alpha, r_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale
                                ).sum(-1)
                            acc = actor_trainer.train_rollout(
                                b_critic_obs,
                                b_native,
                                r_logprobs,
                                shuffle_generator,
                                critic_observations=b_critic_obs,
                                old_alpha=r_alpha,
                                old_beta=r_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=True,
                            )
                        total_actor_updates += acc
                        r_kl = actor_trainer.last_report.get("joint_kl", 0.0)
                        r_gain = actor_trainer.last_report.get("estimated_q_gain", 0.0)
                        total_round_kl += r_kl
                        if rnd < 3:
                            round_kls[rnd] = r_kl
                            round_gains[rnd] = r_gain

            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dims = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                post_kl = post_kl_dims.sum()
                total_conc = alpha + beta
                physical_std = 2 * (alpha * beta / (total_conc.square() * (total_conc + 1))).sqrt()
                selection = b_obs[:: max(1, args.batch_size // 1024)]
                latent = agent.encoder.zs(selection)
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(1e-12)
                logged = gather_metrics({
                    **{f"critic/{name}": value for name, value in zip(trainer.metric_names, critic_metrics_acc)},
                    "losses/entropy": (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean(),
                    "losses/post_update_kl": post_kl,
                    "losses/explained_variance": explained_variance(b_gae_values, b_returns),
                    "policy/std_mean": physical_std.mean(),
                    "policy/concentration_mean": total_conc.mean(),
                    "sale/latent_participation_rank": latent_rank,
                    "sale/fixed_encoder_lag": (latent - fixed_latent).square().mean(),
                    "sale/actor_encoder_lag": (fixed_latent - actor_latent).square().mean(),
                    "history/k0_mass_fraction": buffer.k0_mass_fraction(),
                    "history/priority_ess": priority_ess,
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("training/actor_updates", total_actor_updates, global_step)
            writer.add_scalar("training/total_round_kl", total_round_kl, global_step)
            writer.add_scalar("actor_trust/r1_kl", round_kls[0], global_step)
            writer.add_scalar("actor_trust/r2_kl", round_kls[1], global_step)
            writer.add_scalar("actor_trust/r3_kl", round_kls[2], global_step)
            writer.add_scalar("actor_trust/r1_gain", round_gains[0], global_step)
            writer.add_scalar("actor_trust/r2_gain", round_gains[1], global_step)
            writer.add_scalar("actor_trust/r3_gain", round_gains[2], global_step)
            writer.add_scalar("actor/zs_distill_tau", actor_trainer._last_distill_tau, global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            for name, value in actor_trainer.zs_report.items():
                if math.isfinite(value):
                    writer.add_scalar(f"actor/{name}", value, global_step)
            for name, value in actor_trainer.last_report.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    writer.add_scalar(f"actor_trust/{name}", value, global_step)
            for name, value in actor_trainer.posterior_report.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    writer.add_scalar(f"post_metric/{name}", value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", global_step / (now - start_time), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (now - start_time))}", flush=True)
            interval_start, interval_step = time.perf_counter(), global_step


if __name__ == "__main__":
    main()
