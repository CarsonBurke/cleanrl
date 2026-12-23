# qsd_retrace_v7: qsd_fast_ens_speed_v1 with multi-step Retrace(lambda) critic targets; nothing else changes.
# - Why: in simulation (benchmarks/critic_truth_v1) the critic's state values are within ~4% of truth, but the gains it
#   predicts for actor steps average zero in reality. A one-step target learns an action's effect only through the
#   network's own value of the next state, so it can fit values well while blurring effects of actions.
# - Target: G_t = r_t + gamma [V(s') + lambda c' (G_{t+1} - Q(s', a'))], c' = min(1, pi(a'|s') / mu(a'|s')). s', a' are the
#   next stored state and action, pi the current mean policy, mu the policy that acted, V and Q the target critic with
#   the base's ensemble rule. Traces stop at episode ends and at the end of each stored rollout.
# - Cost: one more critic draw per target row and a 9-pass parallel solve of the backward recursion. lambda = 0 is the base.
# Hypothesis: real rewards along the trajectory sharpen the critic's action differences, so predicted gains come true.
# Checkpoints as in qsd_checkpoint_v1. TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
import math
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import (
    _base_validate_args,
)
from cleanrl.ppo_continuous_action_q_sale_delight_v1 import rank_option
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    canonical_observation_pairs,
    exact_beta_kl_dimensions,
    make_gae_fn,
    make_training_env,
    normalize_rows,
    normalized_gae_inputs,
    raw_transition_observations,
)
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import Args as SpeedArgs
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import (
    FastEnsActorV1,
    FastEnsAgent,
    FastEnsCriticV1,
    FusedCheetahRollout,
    FusedCheetahRolloutIndexed,
    HindsightTrust,
    eval_heads_from_terms,
    fast_diagnostic_values_ens,
    physical_mean_action,
    resolve_rollout_threads,
    sample_centered_gaussian_z,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.fast_zs_host_actor import FastZsHostActor
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(SpeedArgs):
    exp_name: str = Path(__file__).stem
    retrace_lambda: float = 0.9
    checkpoint_steps: str = "1,2,4,6,7.9"
    """millions of steps; each is saved at the first accepted actor step past it"""


class RetraceBuffer(RecencyLAPBuffer):
    """RecencyLAPBuffer that also keeps each stored action's log-density under the policy that took it."""

    def __init__(self, *args):
        super().__init__(*args)
        self.behavior_logprob = torch.zeros(self.capacity, device=self.data.device)

    @torch.no_grad()
    def add(self, fields, terminations, truncations):
        start = self.ptr
        super().add(fields, terminations, truncations)
        law = Beta(fields["behavior_alpha"], fields["behavior_beta"], validate_args=False)
        self.behavior_logprob[start : start + self.batch_size] = law.log_prob(fields["native_actions"]).sum(-1).flatten()


def solve_backward(delta, weight):
    """x_t = delta_t + weight_t x_{t+1} along dim 0 (weight_T = 0), by doubling: ceil(log2 T) passes."""
    x, w, shift = delta, weight, 1
    while shift < len(delta):
        x = x + w * F.pad(x[shift:], (0, 0, 0, shift))
        w = w * F.pad(w[shift:], (0, 0, 0, shift))
        shift *= 2
    return x


class RetraceCritic(FastEnsCriticV1):
    """Row t of a stored rollout is [step, env] flattened, so the same env's next row is t + num_envs."""

    def __init__(self, agent, buffer, args, device):
        super().__init__(agent, buffer, args, device)
        cap = buffer.capacity
        self.cached_next_act = torch.zeros(cap, self.a_dim, device=device)
        self.cached_next_native = torch.zeros(cap, self.a_dim, device=device)
        self.cached_next_logprob = torch.zeros(cap, device=device)
        self.cached_continue = torch.zeros(cap, device=device)
        self.cached_trace = torch.zeros(cap, device=device)
        self.cached_next_q = torch.zeros(cap, device=device)
        self.trace_mean = torch.zeros((), device=device)
        self.correction_rms = torch.zeros((), device=device)

    def _eval_target_chunk(self, next_obs_bf, target_zs_bf, alpha, beta, rew, term, next_action):
        """The base's one-step target, plus the same target critic at the stored next action."""
        agent, args = self.agent, self.args
        dt = torch.float16
        enc_t, crit_t = agent.fixed_encoder_target, agent.critic_target
        sd, zd = self.s_dim, self.z_dim
        no_dt, tzs_dt = next_obs_bf.to(dt), target_zs_bf.to(dt)
        zsa1_base = F.linear(tzs_dt, enc_t.zsa1.weight[:, :zd].to(dt), enc_t.zsa1.bias.to(dt))
        q0_s = torch.bmm(no_dt.unsqueeze(0).expand(self.heads, -1, -1), crit_t.q0_w[:, :sd, :].to(dt)) + crit_t.q0_b.to(dt)
        q1_zs = torch.bmm(tzs_dt.unsqueeze(0).expand(self.heads, -1, -1), crit_t.q1_w[:, 2 * zd :, :].to(dt)) + crit_t.q1_b.to(dt)

        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1.0 - 1e-6)
        physical = torch.cat((2.0 * native - 1.0, next_action.unsqueeze(0)))
        q = eval_heads_from_terms(enc_t, crit_t, physical, zsa1_base, q0_s, q1_zs, state_dim=sd, zs_dim=zd, dtype=dt)
        if crit_t.prior_coef:
            q = q + crit_t.prior_scale() * crit_t.prior(next_obs_bf.float().unsqueeze(0), physical)
        twin = q[..., :2]
        option, reversal = rank_option(twin[:-1])
        values, sigma = twin.amin(-1), q.std(-1)
        if args.target == "ens_pess":
            values = torch.lerp(values, q.mean(-1) - self.pess_beta * sigma, self.pess_gate)
        base, next_q_stored = values[:-1].mean(0), values[-1]
        next_q = base + option if args.rank_credit else base
        clipped, bounded_base = next_q, base
        if args.target_range:
            clipped, bounded_base = (x.clamp(self.min_target, self.max_target) for x in (next_q, base))
        discount = args.gamma * (1.0 - term)
        targets = (rew + discount * clipped[:, None]).squeeze(-1)
        stats = torch.stack((
            (clipped != next_q).float().mean(), reversal.float().mean(), option.mean(),
            (discount * (clipped - bounded_base)[:, None]).mean(), sigma[:-1].mean(),
            0.5 * (twin[:-1, :, 0] - twin[:-1, :, 1]).abs().mean(),
        ))
        return targets, next_q_stored, stats

    def _cache_successors(self):
        """Stored next action, its behavior log-density and whether the trace may continue, for every row."""
        n, fields, size = self.args.num_envs, self.buffer.fields, self.buffer.size
        data = self.buffer.data[:size].view(-1, self.args.num_steps, n, self.buffer.data.shape[1])
        native = data[..., fields["native_actions"]].roll(-1, 1)
        go = 1.0 - torch.maximum(data[..., fields["terminations"]], data[..., fields["truncations"]]).squeeze(-1)
        go[:, -1] = 0.0
        logprob = self.buffer.behavior_logprob[:size].view(go.shape).roll(-1, 1)
        self.cached_next_native[:size].copy_(native.flatten(0, 2))
        self.cached_next_act[:size].copy_(2.0 * native.flatten(0, 2) - 1.0)
        self.cached_next_logprob[:size].copy_(logprob.flatten())
        self.cached_continue[:size].copy_(go.flatten())

    def _refresh_body(self, *, refresh_policy: bool, refresh_norm: bool, need_features: bool | None = None):
        if need_features is None:
            need_features = refresh_norm or (self._cached_enc_version != self.target_version)
        size, chunk, stat_sum = self.buffer.size, self.buffer.batch_size, 0.0
        if refresh_norm:
            self._cache_successors()
        for start in range(0, size, chunk):
            rows = slice(start, start + chunk)
            if refresh_norm:
                obs, act, next_obs_f32, rew, term = normalize_rows(
                    self.buffer.data[rows], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
                )
                oano_bf = torch.cat((obs.bfloat16(), act.bfloat16(), next_obs_f32.bfloat16()), -1)
                self.cached_oano[rows].copy_(oano_bf)
                self.cached_sa_emb[rows, : self.sa_dim].copy_(oano_bf[:, : self.sa_dim])
                self.cached_rew[rows].copy_(rew)
                self.cached_term[rows].copy_(term)
                self.cached_prior[rows].copy_(self.agent.critic.prior(obs, act))
            else:
                oano_bf = self.cached_oano[rows]
                next_obs_f32 = oano_bf[:, self.sa_dim :].float() if refresh_policy else None
            if need_features:
                emb_bf, tzs_bf = self.cache_feature_fn(oano_bf)
                self.cached_sa_emb[rows, self.sa_dim :].copy_(emb_bf)
                self.cached_target_zs[rows].copy_(tzs_bf)
            if refresh_policy:
                alpha, beta = self.cache_policy_fn(next_obs_f32)
                self.cached_alpha[rows].copy_(alpha)
                self.cached_beta[rows].copy_(beta)
                logprob = Beta(alpha, beta, validate_args=False).log_prob(self.cached_next_native[rows]).sum(-1)
                ratio = (logprob - self.cached_next_logprob[rows]).clamp_max(0.0).exp()
                self.cached_trace[rows].copy_(self.args.retrace_lambda * ratio * self.cached_continue[rows])
            targets, next_q, stats = self.target_chunk_fn(
                oano_bf[:, self.sa_dim :], self.cached_target_zs[rows], self.cached_alpha[rows], self.cached_beta[rows],
                self.cached_rew[rows], self.cached_term[rows], self.cached_next_act[rows],
            )
            self.cached_targets[rows].copy_(targets)
            self.cached_next_q[rows].copy_(next_q)
            stat_sum = stat_sum + stats

        # G_t - T_t = w_t (T_{t+1} - Q_{t+1}) + w_t (G_{t+1} - T_{t+1}), T the one-step target, w = gamma lambda c'
        lanes = lambda x: x[:size].view(-1, self.args.num_steps, self.args.num_envs).transpose(0, 1).flatten(1)  # noqa: E731
        one_step, weight = lanes(self.cached_targets), self.args.gamma * lanes(self.cached_trace)
        correction = solve_backward(weight * (one_step.roll(-1, 0) - lanes(self.cached_next_q)), weight)
        slots = correction.view(self.args.num_steps, -1, self.args.num_envs).transpose(0, 1)
        self.cached_targets[:size].add_(slots.flatten())
        self.trace_mean.copy_(self.cached_trace[:size].mean())
        self.correction_rms.copy_(correction.square().mean().sqrt())

        for dst, value in zip(
            (self.cached_clip_frac, self.cached_reversal, self.cached_option, self.cached_option_after_clip,
             self.cached_pess_sigma, self.cached_twin_gap),
            (stat_sum * (chunk / size)).unbind(0),
        ):
            dst.copy_(value)
        if need_features:
            self._cached_enc_version = self.target_version
        self.cache_generation += 1


def save_checkpoint(path, args, global_step, agent, critic_trainer, actor_trainer, batch):
    torch.save({
        "args": vars(args), "global_step": global_step, "agent": agent.state_dict(),
        "actor_before_step": [w.clone() for w in actor_trainer.rollback_weights],
        "obs_means": critic_trainer.obs_means, "obs_scales": critic_trainer.obs_scales,
        "reward_scales": critic_trainer.reward_scales,
        "raw_observations": batch.fields["raw_observations"].flatten(0, 1).clone(),
        "env_ids": batch.fields["env_ids"].flatten(0, 1).clone(),
        "estimated_q_gain": actor_trainer.last_report["estimated_q_gain"],
    }, path)


def main():
    args = _base_validate_args(tyro.cli(Args))
    if args.estimator != "pathwise_fisher":
        raise ValueError("qsd_retrace_v7 implements the pathwise_fisher estimator only")
    if args.ensemble_heads < 2:
        raise ValueError("ensemble_heads must be >= 2")
    if not (0 < args.trust_min_kl <= args.actor_kl_target <= args.trust_max_kl and args.trust_growth >= 1.0):
        raise ValueError("need 0 < trust_min_kl <= actor_kl_target <= trust_max_kl and trust_growth >= 1")
    if not args.critic_feature_cache or args.next_policy_samples != 2:
        raise ValueError("Rank option requires cached features and exactly two next-policy samples")
    if args.batch_size % args.fisher_chunks != 0 or args.fisher_chunks % 2:
        raise ValueError("batch_size must be divisible by an even fisher_chunks (2N rows split at chunk C/2)")
    if args.indexed and not (args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4"):
        raise ValueError("qsd_fast_ens_v4's indexed behavior runs in the fused C rollout (HalfCheetah-v4 only)")

    if args.rollout_threads <= 0:
        args.rollout_threads = resolve_rollout_threads(args.num_envs)
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="high" if not args.torch_deterministic else "highest",
        allow_tf32=not args.torch_deterministic,
    )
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
        agent = FastEnsAgent(envs, args).to(device)
        buffer = RetraceBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = RetraceCritic(agent, buffer, args, device)
        actor_trainer = FastEnsActorV1(agent, args, device)
        pess_sigma_index = trainer.metric_names.index("pess_sigma")
        trust = HindsightTrust(args)
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        diagnostic_generator = torch.Generator(device=device).manual_seed(args.seed + 7919)

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        host_actor = FastZsHostActor(
            agent.actor, agent.actor_encoder, args.num_envs, low, high,
            beta_head=args.beta_head, seed=args.seed, num_threads=args.host_actor_threads,
        )
        resources.callback(host_actor.close)

        def act(observations):
            native, actions, ba, bb = host_actor.act(observations)
            return native, actions.reshape((args.num_envs,) + agent.action_shape), ba, bb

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

        # Bind 16-core zero-Python fused C rollout for HalfCheetah-v4 after staggered warmup!
        # The index head's output weight starts at zero, so the warmup's base-actor host draws are the
        # indexed policy's exactly. From here every env acts with its own sphere z, redrawn at each reset in C.
        if args.indexed:
            if not hasattr(envs, "_models"):
                raise ValueError("the indexed fused rollout needs the native MuJoCo vector env")
            fused_rollout = FusedCheetahRolloutIndexed(
                envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
                next_obs_np, suppress, low, high,
                beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
                heads=args.ensemble_heads, index_width=args.index_width, z_seed=args.seed + 31,
            )
            resources.callback(fused_rollout.close)
        else:  # ens_v3's engine (the base stem/trunk/head; the actor's index head is never read)
            fused_rollout = None
            if args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4" and hasattr(envs, "_models"):
                fused_rollout = FusedCheetahRollout(
                    envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
                    next_obs_np, suppress, low, high,
                    beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
                )
                resources.callback(fused_rollout.close)

        interval_start, interval_step = time.perf_counter(), global_step
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds

        @torch.no_grad()
        def trust_record(rnd, b_obs, b_critic_obs, batch):
            """Keep the accepted last-round move's old/half/new laws (lerp of rollback -> current weights, exact
            restore) plus G_hat and the seed of the step-time paired-gain draws. No host sync."""
            policy_obs = b_critic_obs if rnd else b_obs
            current = tuple(p.detach().clone() for p in actor_trainer.parameters)
            points = []
            for weight in (0.0, 0.5, 1.0):
                for parameter, base, moved in zip(actor_trainer.parameters, actor_trainer.rollback_weights, current):
                    parameter.copy_(torch.lerp(base, moved, weight))
                points.append(tuple(x.clone() for x in policy_statistics(policy_obs)))
            for parameter, moved in zip(actor_trainer.parameters, current):
                parameter.copy_(moved)
            seed = args.seed + 1700003 + 1009 * (actor_trainer.burst_number - 1)  # train_rollout's last draw seed
            trust.record(
                batch.fields["raw_observations"].flatten(0, 1).clone(),
                batch.fields["env_ids"].flatten(0, 1).clone(),
                *points,
                actor_trainer.last_report.get("estimated_q_gain", math.nan),
                seed,
                actor_trainer.predicted_head_gains(points[0], points[2], seed),
                actor_trainer.last_report.get("joint_kl", math.nan),
            )

        checkpoints = sorted(float(x) for x in args.checkpoint_steps.split(","))
        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            if fused_rollout is not None:
                with timer.span("rollout", use_cuda=False):
                    fused_rollout.refresh_weights()
                with timer.span("env", use_cuda=False):
                    n_eps, ep_steps, ep_envs, ep_rets, ep_lens = fused_rollout.run(args.num_steps)
                base_step = global_step
                global_step += args.num_steps * args.num_envs
                for k in range(n_eps):
                    ep_gstep = base_step + (int(ep_steps[k]) + 1) * args.num_envs
                    val = float(ep_rets[k])
                    writer.add_scalar("charts/episodic_return", val, ep_gstep)
                    writer.add_scalar("charts/episodic_length", float(ep_lens[k]), ep_gstep)
                    print(f"global_step={ep_gstep}, episodic_return={val}")
            else:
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
                b_values, next_values = fast_diagnostic_values_ens(
                    agent, actor_trainer.q_diag_fn, actor_trainer.diag_chunk, b_obs, b_critic_obs,
                    batch.transition_observations.flatten(0, 1), b_critic_next_obs,
                    batch.terminations, batch.truncations,
                    baseline_samples=args.baseline_samples, dtype=actor_trainer.q_dtype,
                )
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

            with torch.no_grad():  # behavior (per-env z) vs the mean head at the same, pre-update weights
                behavior_kl_from_mean = exact_beta_kl_dimensions(b_alpha, b_beta, *policy_statistics(b_obs)).sum(-1).mean()
            actor_ready = trainer.updates > 0
            total_actor_updates = 0
            total_round_kl = 0.0
            round_kls = [0.0, 0.0, 0.0]
            round_gains = [0.0, 0.0, 0.0]
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True, refresh_norm=(rnd == 0))
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    last_round = rnd == args.num_rounds - 1
                    if last_round:
                        trust.update(actor_trainer, trainer, seg_metrics[pess_sigma_index])
                        if args.target == "ens_pess":
                            pess_beta, pess_gate = trust.pessimism()
                            trainer.pess_beta.fill_(pess_beta)
                            trainer.pess_gate.fill_(pess_gate)
                    if actor_ready:
                        actor_trainer.c_cal = trust.c_cal
                        if rnd == 0:
                            acc = actor_trainer.train_rollout(
                                b_obs,
                                b_native,
                                b_logprobs,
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
                                critic_observations=b_critic_obs,
                                old_alpha=r_alpha,
                                old_beta=r_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=True,
                            )
                        total_actor_updates += acc
                        if last_round and acc:
                            trust_record(rnd, b_obs, b_critic_obs, batch)
                            if checkpoints and global_step >= checkpoints[0] * 1e6:
                                path = run_dir / f"checkpoint_{checkpoints.pop(0):g}M.pt"
                                save_checkpoint(path, args, global_step, agent, trainer, actor_trainer, batch)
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
                physical_std = 2.0 * (alpha * beta / (total_conc.square() * (total_conc + 1.0))).sqrt()
                selection = b_obs[:: max(1, args.batch_size // 1024)]
                latent = agent.encoder.zs(selection.bfloat16()).float()
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(1e-12)
                index_z = sample_centered_gaussian_z(
                    (selection.shape[0],), args.ensemble_heads, device=device, generator=diagnostic_generator
                )
                index_alpha, index_beta = agent.policy(selection, None, index_z)
                mean_alpha, mean_beta = policy_statistics(selection)
                index_shift = (physical_mean_action(index_alpha, index_beta) - physical_mean_action(mean_alpha, mean_beta)).abs().mean()
                logged = gather_metrics({
                    "policy/index_mean_shift": index_shift,
                    "policy/behavior_kl_from_mean": behavior_kl_from_mean,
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
                    "retrace/trace_mean": trainer.trace_mean,
                    "retrace/correction_rms": trainer.correction_rms,
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("trust/eps", args.actor_kl_target, global_step)
            writer.add_scalar("trust/zs_distill_budget", args.zs_distill_budget, global_step)
            for name, value in trust.report.items():
                if math.isfinite(value):
                    writer.add_scalar(name, value, global_step)
            trust.report = {}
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
