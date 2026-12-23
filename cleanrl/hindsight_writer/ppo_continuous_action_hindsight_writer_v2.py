"""hindsight_writer_v2: a network that edits the critic's proposed policy update, taught by fresh real returns.

Idea. The critic proposes a per-state cotangent u0 = grad_(alpha,beta) E_a Q. A small writer turns it into
u = u0 (1 + m) + F_a^(1/2) r. Both go through the same damped natural-gradient solve and the same KL. At rollout n
the critic has seen rollouts < n only, so the returns of one env half are an unbiased (up to bootstrapping) judge
g_real of a step formed on the other half. The writer ascends that judged value.

Hypothesis. If the critic's action-gradient errors are predictable when an update is written, the writer's
held-out score beats the ordinary step's at equal KL. If it does not, they are not predictable from these inputs.

--deploy ordinary: the baseline; everything else is a shadow measurement on its own RNG streams.
--deploy writer / greal: deploy the writer's step, or g_real itself.
v2 against v1: (1) the shadow solves use a dense preconditioner and run to convergence, which v1's adjoint
solve did not; (2) the encoder switch keeps halving its step until it fits the KL
budget, because one failed switch froze v1's actor encoder for good; (3) stronger positive controls (hw_shadow_v2);
(4) every rollout's policies are saved for exact replay, and headroom arms start from the deployed step's own base.
Engine: qsd_fast_ens_speed_v1 (hw_engine_v1), no indexed heads, fixed trust, no prior, twin-min targets."""
import math
import os
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.hindsight_writer.hw_core_v1 import CriticSnapshot, FisherSystems, exact_kl, policy_shapes, split_step
from cleanrl.hindsight_writer.hw_engine_v1 import FastEnsCriticV1, HWActorStep, HWAgent
from cleanrl.hindsight_writer.hw_fused_rollout_v1 import FusedCheetahRollout
from cleanrl.hindsight_writer.hw_host_actor_v1 import FastZsHostActor
from cleanrl.hindsight_writer.hw_shadow_v2 import Rollout, Shadow, by_half
from cleanrl.hindsight_writer.hw_small_critic_v1 import HalfCritics
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import TrackingObsNorm, make_training_env
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import Args as HistoryArgs
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import validate_args
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(HistoryArgs):
    exp_name: str = Path(__file__).stem
    # --- engine (values of the qsd_speed_v1 "utd4" run except where the brief fixes them) ---
    torch_deterministic: bool = False
    non_blocking_transfers: bool = True
    next_policy_samples: int = 2
    actor_gradient_batch_size: int = 1024
    num_steps: int = 512
    history_span: int = 8
    history_decay: float = 0.7071
    num_rounds: int = 1
    critic_updates_per_rollout: int = 2048
    critic_graph_block_size: int = 32
    actor_kl_target: float = 0.01
    zs_distill_budget: float = 0.01 * 0.008 / 0.03
    """the engine's distill share of the KL budget"""
    beta_head: Literal["softplus", "mode_softplus"] = "mode_softplus"
    ensemble_heads: int = 8
    prior_coef: float = 0.0
    prior_width: int = 64
    td_rms_decay: float = 0.99
    target: Literal["twin_min", "ens_pess"] = "twin_min"
    rank_credit: bool = False
    critic_adam_beta1: float = 0.9
    critic_adam_beta2: float = 0.999
    encoder_dual_stream: bool = True
    capture_target_refresh: bool = True
    fisher_chunks: int = 64
    actor_cg_block_size: int = 20
    host_actor_threads: int = 4
    rollout_threads: int = 0
    """fused C rollout threads; 0 = min(num_envs, CPUs granted). Per-env RNG: results do not depend on it."""
    # --- the writer ---
    deploy: Literal["ordinary", "writer", "greal"] = "ordinary"
    writer_lr: float = 3e-4
    judge_lambda: float = 0.97
    gradient_draws: int = 10
    relative_damping: float = 1e-3
    """rho_d over the mean diagonal of the Fisher matrix"""
    solver_tolerance: float = 1e-3
    solver_iterations: int = 1000
    inverse_inflation: float = 30.0
    """damping of the dense preconditioner over rho_d"""
    audit_tolerance: float = 5e-3
    adjoint_tolerance: float = 1e-2
    adjoint_iterations: int = 600
    refresh_iterations: int = 250
    """rebuild the dense preconditioner once a forward solve needed more iterations than this"""
    solver_audit_every: int = 50
    planted_size: float = 3.0
    """size of the additive planted critic error ("swamp"), in RMS units of the whitened u0"""
    audits: bool = True
    """later-critic audits, the half-critics and the headroom checkpoints"""
    small_width: int = 256
    small_updates: int = 512
    small_batch: int = 512
    headroom_checkpoints: int = 16
    headroom_ahead: int = 10


def flat_step(shapes, vector):
    return torch.cat([t.flatten() for t in split_step(shapes, vector)])


STEP_LAGS = (1, 2, 5, 10, 20)


def cpu(tensors):
    return [t.detach().cpu().clone() for t in tensors]


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def obs_stats(norm):
    """The pooled observation statistics (one row; every env row is the same)."""
    return norm.means[0].copy(), norm.variances[0].copy(), norm.counts[:1].copy()


class Headroom:
    """Saves equal-KL policy variants of one rollout; nothing here is ever fed back into training."""

    def __init__(self, args, shadow, folder):
        self.args, self.shadow, self.folder, self.pending = args, shadow, folder, {}
        last = args.num_iterations - args.headroom_ahead
        self.rollouts = set(np.linspace(40, last, args.headroom_checkpoints).round().astype(int).tolist())
        folder.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def variant(self, item, arm, new, before):
        """An equal-KL alternative to the deployed step: same base, states, solver and KL reference (the behavior law)."""
        roll, systems = item["roll"], item["systems"]
        u = self.shadow.proposal(arm, new, before, roll.raw, systems.alpha, systems.beta, roll.number, judge=item["judge"])
        step, quadratic, _ = self.shadow.full_step(systems, u)
        pieces, target = split_step(systems.shapes, step), self.args.actor_kl_target - self.args.actor_kl_margin
        moved = lambda scale: [w + scale * s.to(w.dtype) for w, s in zip(item["base"], pieces)]  # noqa: E731
        kl = lambda scale: float(exact_kl(roll.alpha, roll.beta, *policy_shapes(moved(scale), roll.observations, item["zs"])))  # noqa: E731
        low, high = 0.0, math.sqrt(2 * target / quadratic)
        while kl(high) < target:
            low, high = high, 2 * high
        for _ in range(24):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if kl(middle) <= target else (low, middle)
        return [w.cpu() for w in moved(low)], kl(low)

    def open(self, roll, judge, new, before, base, zs, systems, deployed, encoder, obs_norm, step):
        item = {"roll": roll, "judge": judge, "systems": systems, "base": base, "zs": zs.clone()}
        item["policies"] = {arm: self.variant(item, arm, new, before) for arm in ("ordinary", "writer", "greal")}
        item["policies"]["none"] = ([w.cpu() for w in base], 0.0)
        gap = max(float((a - b.cpu()).abs().max()) for a, b in zip(item["policies"]["ordinary"][0], deployed))
        item["meta"] = {
            "rollout": roll.number, "global_step": step, "encoder": {k: v.cpu().clone() for k, v in encoder.items()},
            "obs_mean": obs_norm.means.copy(), "obs_var": obs_norm.variances.copy(), "obs_count": obs_norm.counts.copy(),
            "gap_to_deployed": gap,
        }
        self.pending[roll.number] = item

    def close(self, number, newest):
        item = self.pending.pop(number - self.args.headroom_ahead, None)
        if item is not None:
            item["policies"]["future"] = self.variant(item, "ordinary", newest, None)
            torch.save({**item["meta"], "policies": item["policies"]}, self.folder / f"rollout_{item['roll'].number:04d}.pt")


def main():
    args = validate_args(tyro.cli(Args))
    if args.env_id != "HalfCheetah-v4":
        raise ValueError("the fused C rollout supports HalfCheetah-v4 only")
    if args.num_rounds != 1 or args.beta_head != "mode_softplus" or args.actor_arch != "tanh":
        raise ValueError("hindsight_writer_v2 takes one policy step per rollout with the mode_softplus tanh actor")
    if args.num_envs % 2 or args.num_steps % 64:
        raise ValueError("the env halves and 32-step shuffle blocks need an even env count and num_steps % 64 == 0")
    if args.rollout_threads <= 0:
        args.rollout_threads = max(1, min(args.num_envs, len(os.sched_getaffinity(0))))
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="high", allow_tf32=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts else 0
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
        print(f"run_dir={run_dir}", flush=True)

        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = HWAgent(envs, args).to(device)
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = FastEnsCriticV1(agent, buffer, args, device)
        actor_step = HWActorStep(agent, args, device)
        actor_step.switch_fractions = tuple(0.5**k for k in range(13))
        shadow = Shadow(args, agent.actor_encoder.zs, device)
        small = HalfCritics(args, agent.state_dim, agent.action_dim, buffer.capacity, device) if args.audits else None
        headroom = Headroom(args, shadow, run_dir / "headroom") if args.audits else None

        obs_shape, d = envs.single_observation_space.shape, agent.action_dim
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, obs_shape, device, store_transition_observations=True,
            non_blocking=args.non_blocking_transfers,
            fields={"observations": obs_shape, "native_actions": (d,), "behavior_alpha": (d,), "behavior_beta": (d,),
                    "raw_observations": obs_shape, "raw_next": obs_shape, "raw_rewards": (1,), "env_ids": (1,)},
        )
        resources.callback(transfer.close)
        obs_norm, rew_norm = TrackingObsNorm(args.num_envs, obs_shape), VectorRewardNorm(args.num_envs, args.gamma)
        timer, start_time = PhaseTimer(), time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            host_actor = FastZsHostActor(agent.actor, agent.actor_encoder, args.num_envs, low, high,
                                         beta_head=args.beta_head, seed=args.seed, num_threads=args.host_actor_threads)
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm, horizon=horizon, phase_offsets=phases, seed=args.seed,
                act_fn=lambda obs: host_actor.act(obs)[1].reshape((args.num_envs,) + agent.action_shape),
            )
            host_actor.close()
            next_obs, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs, global_step = obs_norm.normalize(raw), 0
        fused = FusedCheetahRollout(
            envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer, next_obs, suppress, low, high,
            beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
        )
        resources.callback(fused.close)

        half = lambda x: by_half(x.flatten(0, 1), args.num_steps, args.num_envs)  # noqa: E731
        weights = lambda: tuple(p.detach().clone() for p in actor_step.parameters)  # noqa: E731
        snapshots, records = [], []  # critics after each rollout's training, newest last
        interval_start, interval_step = time.perf_counter(), global_step

        replay, steps = [], {}
        (run_dir / "replay").mkdir(parents=True, exist_ok=True)

        def save_replay():
            if replay:
                torch.save(list(replay), run_dir / "replay" / f"upto_{replay[-1]['rollout']:04d}.pt")
                replay.clear()

        def save_records():
            keys = sorted({k for record in records for k in record})
            np.savez(run_dir / "hw_records.npz", **{k: np.array([record.get(k, math.nan) for record in records]) for k in keys})

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            # 1. Collect with pi_n. No trainable component has seen this rollout.
            stats_before = obs_stats(obs_norm)
            with timer.span("env", use_cuda=False):
                fused.refresh_weights()
                count, ep_steps, _, ep_returns, ep_lengths = fused.run(args.num_steps)
            for k in range(count):
                at = global_step + (int(ep_steps[k]) + 1) * args.num_envs
                writer.add_scalar("charts/episodic_return", float(ep_returns[k]), at)
                writer.add_scalar("charts/episodic_length", float(ep_lengths[k]), at)
                print(f"global_step={at}, episodic_return={float(ep_returns[k])}")
            global_step += args.batch_size
            report = {}
            with timer.span("rollout"), torch.no_grad():
                batch = transfer.upload()
                fields = {k: half(v).clone() for k, v in batch.fields.items()}
                roll = Rollout(
                    number=iteration, weights=weights(), observations=fields["observations"],
                    zs=agent.actor_encoder.zs(fields["observations"]), raw=fields["raw_observations"],
                    native=fields["native_actions"], alpha=fields["behavior_alpha"], beta=fields["behavior_beta"],
                    rewards=fields["raw_rewards"].flatten(), terminations=half(batch.terminations).clone(),
                    truncations=half(batch.truncations).clone(), next_raw=fields["raw_next"],
                    next_observations=half(batch.transition_observations).clone(),
                )
            # 2-3. Judge the shadow steps with the untouched data, log, then take the writer's Adam step.
            judge = None
            if len(snapshots) == 2:
                with timer.span("shadow"):
                    report.update(shadow.run(roll, snapshots[-1], snapshots[-2], small) or {})
                    judge = shadow.roll_judge
                if args.audits:
                    with timer.span("audit"):
                        report.update(shadow.audit(iteration, snapshots[-1], small))
            # 4. Only now does the critic see the rollout.
            with timer.span("critic"), torch.no_grad():
                trainer.set_normalizers(obs_norm, rew_norm)
                buffer.add(batch.fields, batch.terminations, batch.truncations)
                critic_ready = trainer.updates > 0
                critic_metrics = trainer.train_segment(args.critic_updates_per_rollout)
                newest = CriticSnapshot.take(agent.fixed_encoder, agent.critic, trainer.obs_means[0], trainer.obs_scales[0])
            if small is not None:
                with timer.span("small_critic"):
                    small.train(trainer)
            if critic_ready:
                with timer.span("update"), torch.no_grad():
                    actor_step.begin(roll.observations, roll.alpha, roll.beta, trainer.target_version)
                    zs = actor_step.actor_zs
                    switched = weights()
                    systems = FisherSystems.build(switched, roll.observations, zs, args.relative_damping)
                    arm = args.deploy if judge is not None else "ordinary"
                    cotangent = shadow.proposal(arm, newest, snapshots[-1], roll.raw, systems.alpha, systems.beta, iteration, judge=judge)
                    step, quadratic, residual = shadow.full_step(systems, cotangent)
                    direction = flat_step(systems.shapes, step)
                    actor_step.finish(direction, quadratic)
                    deployed = weights()
                    # Do consecutive steps repeat, or undo, each other? Cosines in the current Fisher metric.
                    steps[iteration] = step
                    past = [k for k in STEP_LAGS if iteration - k in steps]
                    if past:
                        family = torch.stack([step, *(steps[iteration - k] for k in past)])[None]
                        size, inner = systems.quadratic(family)[0], (family[0] @ systems.product(step[None, None])[0, 0])
                        report.update({f"step_cosine/lag{k}": inner[i] / (size[0] * size[i]).sqrt() for i, k in enumerate(past, 1)})
                    steps.pop(iteration - max(STEP_LAGS), None)
                report.update({f"actor/{k}": float(v) for k, v in actor_step.report.items()})
                report["actor/residual"] = residual
                replay.append({"rollout": iteration, "global_step": global_step, "stats_before": stats_before,
                               "stats_after": obs_stats(obs_norm), "start": cpu(roll.weights), "switched": cpu(switched),
                               "deployed": cpu(deployed), "encoder": cpu_state(agent.actor_encoder)})
                if headroom is not None:
                    with timer.span("headroom"):
                        if iteration in headroom.rollouts and judge is not None:
                            headroom.open(roll, judge, newest, snapshots[-1], switched, zs, systems, deployed,
                                          agent.actor_encoder.state_dict(), obs_norm, global_step)
                        headroom.close(iteration, newest)
            shadow.end_rollout()
            snapshots = [*snapshots, newest][-2:]

            # One gather per rollout.
            with torch.no_grad():
                total = roll.alpha + roll.beta
                report["policy/entropy"] = (Beta(roll.alpha, roll.beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean()
                report["policy/concentration_mean"] = total.mean()
                report.update({f"critic/{name}": value for name, value in zip(trainer.metric_names, critic_metrics)})
                if small is not None:
                    report["critic/small_loss"] = small.loss
                tensors = {k: v for k, v in report.items() if isinstance(v, torch.Tensor)}
                values = torch.stack([v.detach().double().to(device) for v in tensors.values()]).tolist()
                report.update(zip(tensors, values))
            for phase, timing in timer.summary().items():
                report[f"timing/{phase}_s"] = timing["total_s"]
            timer.reset()
            now = time.perf_counter()
            report["charts/SPS"] = global_step / (now - start_time)
            report["charts/interval_SPS"] = (global_step - interval_step) / (now - interval_start)
            interval_start, interval_step = now, global_step
            for name, value in report.items():
                if name.startswith(("critic/", "score/", "policy/")) and not math.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name if "/" in name else f"writer/{name}", value, global_step)
            records.append({"iteration": iteration, "global_step": global_step, **report})
            if iteration % 25 == 0:
                save_records()
                save_replay()
                peak = torch.cuda.max_memory_reserved() / 2**30
                print(f"iteration={iteration} SPS={int(report['charts/SPS'])} reserved_gib={peak:.2f}", flush=True)
        save_records()
        save_replay()
        torch.save({"writer": shadow.writer.state_dict(), **{k: w.state_dict() for k, w in shadow.planted_writers.items()}}, run_dir / "writers.pt")


if __name__ == "__main__":
    main()
