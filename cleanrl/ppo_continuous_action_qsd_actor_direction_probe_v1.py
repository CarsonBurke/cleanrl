# qsd_actor_direction_probe_v1: a measurement on qsd_fast_ens_speed_v1; learning is unchanged.
# Question: one KL radius limits the whole actor step. Do some weight directions keep their predicted gain after the
#   critic refits on the next rollout while others lose it? Only then can a per-direction weight std help the actor.
# - Record: the last round's step delta, its gradient g (old critic, old policy) and the states.
# - Refit, one rollout later: the gradient of the refit critic at the old policy (g_a) and at the stepped policy (g_b),
#   on the same states with fresh action draws.
# - Per direction i of each layer's Kronecker eigenbasis: predicted g_i delta_i, held g_a,i delta_i, end g_b,i delta_i.
#   held / predicted = 1 means the gain survived the refit; end / held is the slope left after the step (<= 0: overshot).
# - Bins hold equal |predicted| mass, sorted low to high by: `agree`, m^2 / v of g_i over PREVIOUS rollouts (what a
#   belief would know in advance); `stiff`, |g_i / delta_i| (Fisher curvature); `random`, the null spread.
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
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
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    canonical_observation_pairs,
    exact_beta_kl_dimensions,
    make_gae_fn,
    make_training_env,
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
    beta_shapes,
    fast_diagnostic_values_ens,
    physical_mean_action,
    resolve_rollout_threads,
    sample_centered_gaussian_z,
    split_actor,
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
    probe_bins: int = 5
    probe_decay: float = 0.9
    """per-rollout decay of the gradient history behind the `agree` score"""


class DirectionBasis:
    """Kronecker eigenbasis of the actor's three base layers, with each coefficient's gradient history."""

    def __init__(self, shapes, decay, device):
        """shapes: (n_out, n_in) per layer; coefficients are [n_in + 1, n_out], the bias being the last input row."""
        self.shapes, self.decay, self.weight = shapes, decay, 0.0
        self.bases = [tuple(torch.eye(n, device=device) for n in (n_in + 1, n_out)) for n_out, n_in in shapes]
        self.mean, self.square = (
            [torch.zeros(n_in + 1, n_out, device=device) for n_out, n_in in shapes] for _ in range(2)
        )

    def project(self, parts):
        """(weight, bias) tensors of each layer -> eigenbasis coefficients."""
        pairs = zip(parts[0::2], parts[1::2])
        return [
            u_in.mT @ torch.cat((w.mT, b[None])).float() @ u_out for (w, b), (u_in, u_out) in zip(pairs, self.bases)
        ]

    def agreement(self):
        """m^2 / v per coefficient in [0, 1]: 1 = the same gradient every rollout."""
        return [m.square() / v.clamp_min(1e-30) for m, v in zip(self.mean, self.square)]

    def observe(self, coefficients):
        norm = torch.stack([c.square().sum() for c in coefficients]).sum().sqrt().clamp_min(1e-30)
        self.weight = self.decay * self.weight + 1.0 - self.decay
        blend = (1.0 - self.decay) / self.weight  # bias-corrected EMA
        for m, v, c in zip(self.mean, self.square, coefficients):
            m.lerp_(c / norm, blend)
            v.lerp_((c / norm).square(), blend)

    def set_basis(self, factors):
        """New eigenbases from each layer's (input, output) second moments; the history's mean and variance follow."""
        for i, (moments, old) in enumerate(zip(factors, self.bases)):
            new = tuple(torch.linalg.eigh(x.double()).eigenvectors.float() for x in moments)
            turn_in, turn_out = new[0].mT @ old[0], old[1].mT @ new[1]
            variance = (self.square[i] - self.mean[i].square()).clamp_min(0.0)
            self.mean[i] = turn_in @ self.mean[i] @ turn_out
            self.square[i] = turn_in.square() @ variance @ turn_out.square() + self.mean[i].square()
            self.bases[i] = new


def mass_bins(key, mass, bins):
    """Bin index per entry: entries sorted by key, cut into `bins` groups of equal total mass."""
    order = key.argsort()
    cumulative = mass[order].double().cumsum(0)
    index = torch.empty_like(order)
    index[order] = (cumulative / cumulative[-1].clamp_min(1e-300) * bins).long().clamp_max(bins - 1)
    return index


class ProbedActor(FastEnsActorV1):
    """speed_v1's actor engine plus the refit probe. The probe restores the weights and the CUDA RNG."""

    def __init__(self, agent, args, device):
        super().__init__(agent, args, device)
        self.basis = DirectionBasis([tuple(p.shape) for p in self.parameters[0:6:2]], args.probe_decay, device)
        self.bin_generator = torch.Generator(device=device).manual_seed(args.seed + 4243)
        self.pending = None

    def _factors(self):
        """Input and score second moments of each base layer on the mean rows (sampled scores: the true Fisher)."""
        n, actor = self.N0, self.agent.actor
        obs, zs = self.observations[:n], self.actor_zs[:n]
        with torch.enable_grad():
            p1 = actor.stem[0](obs)
            joint = torch.cat((torch.tanh(p1), zs), -1)
            p2 = actor.trunk[0](joint)
            hidden = torch.tanh(p2)
            p3 = actor.head(hidden)
            law = Beta(*beta_shapes(p3, actor.beta_head), validate_args=False)
            score = law.log_prob(law.sample().clamp(1e-6, 1.0 - 1e-6)).sum()
            scores = torch.autograd.grad(score, (p1, p2, p3))
        inputs = [F.pad(x.detach(), (0, 1), value=1.0) for x in (obs, joint, hidden)]
        return [(x.mT @ x / n, s.mT @ s / n) for x, s in zip(inputs, scores)]

    @torch.no_grad()
    def probe_record(self, raw_observations, env_ids):
        """After an accepted last-round step: keep the step, its gradient, both policies and the states."""
        rng = torch.cuda.get_rng_state(self.device)
        self.basis.set_basis(self._factors())
        torch.cuda.set_rng_state(rng, self.device)
        gradient = split_actor(self.gradient_sum, self.parameters)
        step = tuple(p - base for p, base in zip(self.parameters, self.rollback_weights))
        coefficients = self.basis.project(gradient[:6])
        self.pending = {
            "raw": raw_observations.clone(), "env_ids": env_ids.clone(),
            "old": tuple(x.clone() for x in self.rollback_weights), "new": tuple(p.detach().clone() for p in self.parameters),
            "rows": tuple(x.clone() for x in (self.observations, self.actor_zs, self.state_z, self.row_weights)),
            "agree": self.basis.agreement() if self.basis.weight else None,
            "bases": list(self.basis.bases), "gradient": coefficients, "step": self.basis.project(step[:6]),
            "index": sum((g * s).sum() for g, s in zip(gradient[6:], step[6:])), "index_step": step[6:],
        }
        self.basis.observe(coefficients)

    @torch.no_grad()
    def probe_refit(self, critic_trainer):
        """Score the pending step under the current (refit) critic; returns scalars, or nothing on the first call."""
        if self.pending is None or self.pending["agree"] is None:
            self.pending = None
            return {}
        saved, self.pending = self.pending, None
        states, _ = canonical_observation_pairs(
            saved["raw"], saved["raw"], saved["env_ids"], critic_trainer.obs_means, critic_trainer.obs_scales
        )
        rng = torch.cuda.get_rng_state(self.device)
        current = tuple(p.detach().clone() for p in self.parameters)
        for buffer, rows in zip((self.observations, self.actor_zs, self.state_z, self.row_weights), saved["rows"]):
            buffer.copy_(rows)
        self.critic_observations.copy_(states.repeat(self.N // self.N0, 1))
        self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs = self.state_terms(self.critic_observations)
        bases, self.basis.bases = self.basis.bases, saved["bases"]
        refit, index = [], []
        for weights in (saved["old"], saved["new"]):
            for parameter, value in zip(self.parameters, weights):
                parameter.copy_(value)
            with torch.enable_grad():
                self._compute_actor_gradient()
            parts = split_actor(self.gradient_sum, self.parameters)
            refit.append(self.basis.project(parts[:6]))
            index.append(sum((g * s).sum() for g, s in zip(parts[6:], saved["index_step"])))
        self.basis.bases = bases
        for parameter, value in zip(self.parameters, current):
            parameter.copy_(value)
        torch.cuda.set_rng_state(rng, self.device)

        flat = lambda layers: torch.cat([x.flatten() for x in layers])  # noqa: E731
        step, gradient = flat(saved["step"]), flat(saved["gradient"])
        terms = torch.stack([x.double() * step for x in (gradient, flat(refit[0]), flat(refit[1]))])
        keys = {
            "agree": flat(saved["agree"]),
            "stiff": gradient.abs() / step.abs().clamp_min(1e-30),
            "random": torch.rand(step.shape, device=self.device, generator=self.bin_generator),
        }
        bins, table = self.args.probe_bins, []
        for key in keys.values():
            index_of = mass_bins(key, terms[0].abs(), bins)
            table.append(torch.zeros(3, bins, device=self.device, dtype=torch.float64).index_add_(1, index_of, terms))
        blocks = torch.stack((saved["index"].double(), index[0].double(), index[1].double()))
        table = torch.stack(table).tolist()
        blocks = blocks.tolist()
        names = ("predicted", "held", "end")
        report = {f"probe/index_{name}": value for name, value in zip(names, blocks)}
        for key, rows in zip(keys, table):
            for name, row in zip(names, rows):
                report.update({f"probe/{key}{b}_{name}": value for b, value in enumerate(row)})
        report.update({f"probe/base_{name}": sum(row) for name, row in zip(names, table[0])})
        return report


def main():
    args = _base_validate_args(tyro.cli(Args))
    if args.estimator != "pathwise_fisher":
        raise ValueError("qsd_actor_direction_probe_v1 implements the pathwise_fisher estimator only")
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
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = FastEnsCriticV1(agent, buffer, args, device)
        actor_trainer = ProbedActor(agent, args, device)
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
                        for name, value in actor_trainer.probe_refit(trainer).items():
                            writer.add_scalar(name, value, global_step)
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
                            actor_trainer.probe_record(
                                batch.fields["raw_observations"].flatten(0, 1), batch.fields["env_ids"].flatten(0, 1)
                            )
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
