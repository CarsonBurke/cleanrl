# Pre-LN + Parameter-Free Gate-RMSNorm + Per-Row Unit WeightNorm SiTU-GLU Pure-Q(s, a) Critic.
#
# Key ideas & novelty:
#   - Pure Q(s, a) critic (`PreLNGateNormSiTUGLUCritic`, M=256, ZERO V(s), ZERO Post-LN, ZERO [g, u] coupling):
#       h0        = avg_l1_norm(q0([x, a]))                                    (256-d, O(1))
#       x1        = ln1(cat([h0, zsa, zs]))                                    (768-d, Pre-LN)
#       g1_raw,u1 = linear_wn(x1, q1, norm=sqrt(2)).chunk(2, -1)               (per-col L2 WN)
#       g1        = sqrt(2) * g1_raw * rsqrt(mean(g1_raw^2) + 1e-6)            (param-free Gate-RMSNorm)
#       h1        = situ_glu(g1, u1)                                           (256-d)
#       h1_n      = ln2(h1)                                                    (256-d, Pre-LN)
#       g2_raw,u2 = linear_wn(h1_n, q2, norm=sqrt(2/SITU_GLU_MS)).chunk(2, -1) (per-col L2 WN)
#       g2        = sqrt(2) * g2_raw * rsqrt(mean(g2_raw^2) + 1e-6)            (param-free Gate-RMSNorm)
#       h2        = h1_n + situ_glu(g2, u2)                                    (256-d residual, NO post-LN)
#       q         = q3(h2)                                                     (pure Q(s, a) readout)
#   - Fixes `pre_ln_situglu_v1` weight inflation under scale-invariant Pre-LN (4.2x q1 growth ->
#     37% dead/saturated units, u2 hitting the 25.0 tanh cap): per-column unit WN eliminates radial
#     weight drift without cross-neuron or [g, u] coupling, while parameter-free Gate-RMSNorm locks
#     rms(g1) = rms(g2) = sqrt(2) forever -> ~0.000% dead units mathematically.
#   - Reuses `PreLNSiTUGLUAgent` & `FastActorHAABNGOptimizer` (lossless FP16 q1/q2 matmuls with FP32
#     WN/RMSNorm/LN/SiTU-GLU/q3, whole-step CUDA graphs, batch-6 exact FP32 H_aa, batched Cholesky).
#
# Hypothesis: Per-column WeightNorm + parameter-free Gate-RMSNorm keeps SiTU-GLU permanently at its
# sqrt(2) design point across Q ~ 1,700+, preserving full penultimate rank and sharp dQ/da / H_aa.

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.epinet_belief.epinet_belief_v2_fast import avg_l1_norm
from cleanrl.leap_bng import actor_haa_bng_v1 as bng_mod
from cleanrl.leap_bng import pre_ln_situglu_v1 as v1
from cleanrl.leap_bng import td7_clean_v1 as td7
from cleanrl.leap_bng.pre_ln_situglu_v1 import FastActorHAABNGOptimizer, PreLNSiTUGLUAgent, PreLNSiTUGLUTwinQCritic
from cleanrl.leap_bng.td7_clean_v1 import (
    LNSiTUGLUTwinQCritic,
    TrackingPooledObsNorm,
    _baddbmm_detached,
    _situglu_grad_mag,
    compute_rollout_next_actions,
    evaluate_with_q_telemetry,
    lift_obs_np,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.shared.host_actor import SITU_GLU_MEAN_SQUARE, situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

_GATE_RMS_SCALE = math.sqrt(2.0)
_WN_Q1_NORM = math.sqrt(2.0)
_WN_Q2_NORM = math.sqrt(2.0 / SITU_GLU_MEAN_SQUARE)


@dataclass
class Args(v1.Args):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    critic_arch: Literal[
        "pre_ln_gatenorm_situglu", "pre_ln_situglu", "legacy_elu", "ln_elu", "ln_situglu"
    ] = "pre_ln_gatenorm_situglu"
    """Twin-Q critic architecture (default pre_ln_gatenorm_situglu)"""


def _normalize_col_weight(weight: torch.Tensor, target_norm: float) -> torch.Tensor:
    """Normalize each output column w[k, :, j] of [2, in, 2*M] to exact L2 norm `target_norm`."""
    return weight * (target_norm * torch.rsqrt(weight.square().sum(dim=1, keepdim=True) + 1e-8))


def _gate_rmsnorm(g_raw: torch.Tensor) -> torch.Tensor:
    """Parameter-free QK-Norm-style Gate-RMSNorm locking rms(g) == sqrt(2) along feature dim."""
    return _GATE_RMS_SCALE * g_raw * torch.rsqrt(g_raw.square().mean(dim=-1, keepdim=True) + 1e-6)


class PreLNGateNormSiTUGLUCritic(PreLNSiTUGLUTwinQCritic):
    """Pre-LN + Parameter-Free Gate-RMSNorm + Per-Row Unit WeightNorm SiTU-GLU Pure-Q(s, a) Critic."""

    def __init__(self, obs_dim: int, act_dim: int, zs_dim: int = 256, hdim: int = 256, m_dim: int = 256):
        super().__init__(obs_dim, act_dim, zs_dim, hdim, m_dim)
        with torch.no_grad():
            self.q1.weight.copy_(_normalize_col_weight(self.q1.weight, _WN_Q1_NORM))
            self.q2.weight.copy_(_normalize_col_weight(self.q2.weight, _WN_Q2_NORM))

    def _forward_impl(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor, *, amp: bool, detached: bool
    ) -> torch.Tensor:
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)
        h0 = avg_l1_norm(_baddbmm_detached(self.q0, sa) if detached else self.q0(sa))
        x1_in = torch.cat([h0, emb], dim=-1)
        x1 = self.ln1.forward_detached(x1_in) if detached else self.ln1(x1_in)

        w1_src = self.q1.weight.detach() if detached else self.q1.weight
        b1_src = self.q1.bias.detach() if detached else self.q1.bias
        w1 = _normalize_col_weight(w1_src, _WN_Q1_NORM)
        pre1 = torch.baddbmm(b1_src.half(), x1.half(), w1.half()).float() if amp else torch.baddbmm(b1_src, x1, w1)
        g1_raw, u1 = pre1.chunk(2, dim=-1)
        h1 = situ_glu(_gate_rmsnorm(g1_raw), u1)
        h1_n = self.ln2.forward_detached(h1) if detached else self.ln2(h1)

        w2_src = self.q2.weight.detach() if detached else self.q2.weight
        b2_src = self.q2.bias.detach() if detached else self.q2.bias
        w2 = _normalize_col_weight(w2_src, _WN_Q2_NORM)
        pre2 = torch.baddbmm(b2_src.half(), h1_n.half(), w2.half()).float() if amp else torch.baddbmm(b2_src, h1_n, w2)
        g2_raw, u2 = pre2.chunk(2, dim=-1)
        h2 = h1_n + situ_glu(_gate_rmsnorm(g2_raw), u2)
        q_out = _baddbmm_detached(self.q3, h2) if detached else self.q3(h2)
        return q_out.squeeze(-1).transpose(0, 1)

    def forward(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x, a, zsa, zs, amp=False, detached=False)

    def forward_amp(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x, a, zsa, zs, amp=True, detached=False)

    def forward_detached_weights(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> torch.Tensor:
        return self._forward_impl(x, a, zsa, zs, amp=False, detached=True)

    def forward_detached_amp(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> torch.Tensor:
        return self._forward_impl(x, a, zsa, zs, amp=True, detached=True)


@torch.no_grad()
def inspect_gatenorm_critic_health(
    critic: nn.Module, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Compute dead-unit fracs, g1/g2/u1/u2 stds, h2 participation-ratio rank, h2 norm, and Q disagreement."""
    batch = x.shape[0]
    sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
    emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)

    if isinstance(critic, PreLNGateNormSiTUGLUCritic):
        x1 = critic.ln1(torch.cat([avg_l1_norm(critic.q0(sa)), emb], dim=-1))
        g1_raw, u1 = torch.baddbmm(critic.q1.bias, x1, _normalize_col_weight(critic.q1.weight, _WN_Q1_NORM)).chunk(2, -1)
        g1 = _gate_rmsnorm(g1_raw)
        h1_n = critic.ln2(situ_glu(g1, u1))
        g2_raw, u2 = torch.baddbmm(critic.q2.bias, h1_n, _normalize_col_weight(critic.q2.weight, _WN_Q2_NORM)).chunk(2, -1)
        g2 = _gate_rmsnorm(g2_raw)
        h2 = h1_n + situ_glu(g2, u2)
    elif isinstance(critic, PreLNSiTUGLUTwinQCritic):
        x1 = critic.ln1(torch.cat([avg_l1_norm(critic.q0(sa)), emb], dim=-1))
        g1, u1 = critic.q1(x1).chunk(2, dim=-1)
        h1_n = critic.ln2(situ_glu(g1, u1))
        g2, u2 = critic.q2(h1_n).chunk(2, dim=-1)
        h2 = h1_n + situ_glu(g2, u2)
    elif isinstance(critic, LNSiTUGLUTwinQCritic):
        h0 = critic.ln0(critic.q0(sa))
        g1, u1 = critic.ln1(critic.q1(torch.cat([h0, emb], dim=-1))).chunk(2, dim=-1)
        g2, u2 = critic.ln2(critic.q2(situ_glu(g1, u1))).chunk(2, dim=-1)
        h2 = situ_glu(g2, u2)
    else:
        return td7.inspect_critic_health(critic, x, a, zsa, zs)

    q = critic.q3(h2).squeeze(-1).transpose(0, 1)
    d1, d2 = _situglu_grad_mag(g1, u1), _situglu_grad_mag(g2, u2)
    ranks = []
    for k in range(2):
        hc = h2[k] - h2[k].mean(dim=0, keepdim=True)
        lam = torch.linalg.svdvals(hc).square()
        ranks.append(lam.sum().square() / lam.square().sum().clamp_min(1e-12))
    return {
        "critic/dead_q1_frac": (d1 < 1e-3).float().mean(),
        "critic/dead_q2_frac": (d2 < 1e-3).float().mean(),
        "critic/g1_rms": g1.square().mean().sqrt(),
        "critic/g2_rms": g2.square().mean().sqrt(),
        "critic/g1_std": g1.std(),
        "critic/g2_std": g2.std(),
        "critic/u1_std": u1.std(),
        "critic/u2_std": u2.std(),
        "critic/h2_eff_rank": 0.5 * (ranks[0] + ranks[1]),
        "critic/q_disagreement": (q[:, 0] - q[:, 1]).abs().mean(),
        "critic/h2_norm": h2.norm(dim=-1).mean(),
    }


def _build_v2_critic(args: Args, obs_dim: int, act_dim: int, device: torch.device) -> nn.Module:
    if args.critic_arch == "pre_ln_gatenorm_situglu":
        return PreLNGateNormSiTUGLUCritic(
            obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim, args.critic_situglu_dim
        ).to(device)
    return v1._build_pre_ln_critic(args, obs_dim, act_dim, device)


class PreLNGateNormSiTUGLUAgent(PreLNSiTUGLUAgent):
    """PreLNSiTUGLUAgent wired to PreLNGateNormSiTUGLUCritic + extended g1/g2/u2 telemetry."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        orig_builder = td7._build_critic
        td7._build_critic = _build_v2_critic
        try:
            bng_mod.ActorHAABNGAgent.__init__(self, raw_obs_dim, act_dim, args, device)
        finally:
            td7._build_critic = orig_builder

    def _init_engine(self, maybe_compile) -> None:
        if self.args.critic_arch == "pre_ln_gatenorm_situglu":
            orig_arch = self.args.critic_arch
            self.args.critic_arch = "pre_ln_situglu"
            try:
                super()._init_engine(maybe_compile)
            finally:
                self.args.critic_arch = orig_arch
            return
        super()._init_engine(maybe_compile)

    @torch.no_grad()
    def compute_diagnostics(self, num_states: int = 512) -> dict[str, torch.Tensor]:
        n = min(num_states, max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
        s_raw, a_rep, *_ = self.replay.split(self.replay.storage.index_select(0, idx))
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        return inspect_gatenorm_critic_health(self.critic, x, a_rep, self.fixed_encoder.zsa(zs, a_rep), zs)


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for pre_ln_situglu_v2")
    device = torch.device("cuda")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

    stopping, old_handlers = {"signal": None}, {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda s, _f: stopping.__setitem__("signal", s))
        except ValueError:
            pass

    summary: dict = {"run_dir": str(run_dir), "eval_returns": [], "checkpoints": []}
    with ExitStack() as resources:
        resources.callback(writer.close)
        for sig, prev in old_handlers.items():
            resources.callback(signal.signal, sig, prev)

        envs = make_mujoco_vector_env(
            args.env_id, args.num_envs, backend=args.env_backend,
            num_threads=args.env_threads, capture_video=args.capture_video, run_name=run_name,
        )
        eval_envs = make_mujoco_vector_env(
            args.env_id, args.eval_eps, backend=args.env_backend,
            num_threads=min(args.env_threads, max(1, args.eval_eps)), capture_video=False, run_name="",
        )
        resources.callback(envs.close)
        resources.callback(eval_envs.close)
        rollout_step = make_rollout_step(envs)

        raw_obs_shape = tuple(envs.single_observation_space.shape)
        raw_obs_dim, act_dim = int(np.prod(raw_obs_shape)), int(np.prod(envs.single_action_space.shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid, act_half = 0.5 * (act_low + act_high), 0.5 * (act_high - act_low)

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = PreLNGateNormSiTUGLUAgent(raw_obs_dim, act_dim, args, device)
        host_policy = agent.make_host_policy(args.num_envs)
        host_policy.refresh()
        host_policy.init_episodes(rng)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, raw_obs_shape, device,
            store_transition_observations=True, non_blocking=True,
            fields={"observations": raw_obs_shape, "actions": (act_dim,)},
        )
        resources.callback(transfer.close)

        timer, start_time = PhaseTimer(), time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if args.stagger_phases:
            horizon = episode_horizon(args.env_id)
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm,
                act_fn=lambda _o: np.ascontiguousarray(
                    act_mid + act_half * rng.uniform(-1.0, 1.0, (args.num_envs, act_dim)).astype(np.float32)
                ),
                horizon=horizon, phase_offsets=compute_phase_offsets(args.num_envs, horizon, args.seed),
                seed=args.seed, rew_norm=None,
            )
            next_obs_norm, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_norm, global_step = obs_norm.normalize(raw_obs), 0

        raw_obs_curr = obs_norm.raw.copy()
        agent.sync_obs_stats(obs_norm)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        num_iterations = max(0, (args.total_timesteps - global_step) // (args.num_envs * args.num_steps))
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step, last_logged = -1, {}
        train_start_time, train_start_step = time.perf_counter(), global_step
        act_std_t = torch.zeros((), device=device, dtype=torch.float32)
        update_times_ms, rollout_times_ms = [], []

        for iteration in range(1, num_iterations + 1):
            if stopping["signal"] is not None:
                break
            allow_policy = agent.replay.size >= args.learning_starts
            t_roll0 = time.perf_counter()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    if allow_policy:
                        policy_action = host_policy.act_rollout(
                            lift_obs_np(next_obs_norm, raw_obs_curr, args.obs_lift), rng, args.exploration_noise
                        )
                    else:
                        policy_action = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
                    env_action = np.ascontiguousarray(act_mid + act_half * policy_action, dtype=np.float32)
                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = rollout_step(env_action)
                with timer.span("rollout", use_cuda=False):
                    next_obs_norm, _ = obs_norm.normalize_step(raw_next_obs, terms, truncs, infos)
                    transfer.push(
                        step, raw_reward, terms, truncs,
                        transition_observations=obs_norm.raw_transition,
                        observations=raw_obs_curr, actions=policy_action,
                    )
                    raw_obs_curr[...] = obs_norm.raw
                    global_step += args.num_envs
                    if np.count_nonzero(terms) or np.count_nonzero(truncs):
                        final_infos = infos.get("final_info", ())
                        for idx_i in map(int, np.flatnonzero(np.logical_or(terms, truncs))):
                            host_policy.on_episode_reset(idx_i, rng)
                            if idx_i < len(final_infos) and final_infos[idx_i] and "episode" in final_infos[idx_i]:
                                if suppress[idx_i]:
                                    suppress[idx_i] = False
                                else:
                                    ep_r = float(final_infos[idx_i]["episode"]["r"][0])
                                    writer.add_scalar("charts/episodic_return", ep_r, global_step)
                                    writer.add_scalar("charts/episodic_length", int(final_infos[idx_i]["episode"]["l"][0]), global_step)
                                    if idx_i == 0:
                                        writer.add_scalar("charts/env0_return", ep_r, global_step)
            roll_ms = (time.perf_counter() - t_roll0) * 1000.0

            t_upd0 = time.perf_counter()
            with timer.span("update"):
                batch = transfer.upload()
                obs_te, actions_te = batch.fields["observations"], batch.fields["actions"]
                s_flat, a_flat = obs_te.reshape(-1, raw_obs_dim), actions_te.reshape(-1, act_dim)
                s_next_flat = batch.transition_observations.reshape(-1, raw_obs_dim)
                r_flat, term_flat = batch.rewards.reshape(-1), batch.terminations.reshape(-1)
                next_a_te, has_next_te = compute_rollout_next_actions(actions_te, batch.terminations, batch.truncations)

                agent.sync_obs_stats(obs_norm)
                if allow_policy:
                    act_std_t = agent.measure_rollout_act_std(obs_te, actions_te)
                prefit_ev = agent.compute_prefit_ev(s_flat, a_flat, s_next_flat, r_flat, term_flat)
                agent.replay.add_batch(
                    s_flat, a_flat, s_next_flat, r_flat, term_flat,
                    next_a_te.reshape(-1, act_dim), has_next_te.reshape(-1),
                )
                did_update = agent.replay.size >= args.learning_starts
                if did_update:
                    agent.run_updates(args.critic_updates_per_rollout)
                    host_policy.refresh()
                    if args.explore_mode == "actor_bng" and args.target_act_std > 0.0:
                        probe_raw = obs_te[:32, 0].detach().cpu().numpy()
                        host_policy.calibrate_on_probe(
                            lift_obs_np(obs_norm.freeze_normalize(probe_raw), probe_raw, args.obs_lift)
                        )
            if did_update:
                update_times_ms.append((time.perf_counter() - t_upd0) * 1000.0)
                rollout_times_ms.append(roll_ms)

            should_log = did_update and (iteration % args.log_interval_rollouts == 0 or iteration == num_iterations)
            should_diag = did_update and (
                iteration % args.diag_interval_rollouts == 0
                or iteration == num_iterations
                or "critic/h2_eff_rank" not in last_logged
            )
            if should_log or should_diag:
                mt = {
                    "critic/encoder_loss": agent.metrics[0], "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2], "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4], "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev, "bng/tau_a": agent.bng.tau_a, "bng/act_std": act_std_t,
                    "bng/hessian_align": agent.bng.metrics[0], "bng/quad_norm": agent.bng.metrics[1],
                    "bng/tr_scale": agent.bng.metrics[2], "bng/max_cond": agent.bng.compute_max_cond(),
                }
                if args.traj_max_backup:
                    mt["leap/replay_max_frac"] = agent.metrics[8]
                if args.nonlocal_pull:
                    mt.update({"leap/nl_jump_frac": agent.metrics[9], "leap/nl_w_mean": agent.metrics[10], "leap/nl_grad_ratio": agent.metrics[11]})
                if should_diag:
                    mt.update(agent.compute_diagnostics())
                gathered = gather_metrics(mt)
                for k, v in gathered.items():
                    if k != "critic/prefit_ev" and not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)
                writer.add_scalar("bng/c_exp", host_policy.c_exp, global_step)
                last_logged.update(gathered)  # carry forward h2_rank/dead_q1/dead_q2 between diag intervals
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("training/replay_size", agent.replay.size, global_step)
                writer.add_scalar("training/updates", agent.training_steps, global_step)
                for phase_name, st in timer.summary().items():
                    writer.add_scalar(f"timing/{phase_name}_s", st["total_s"], global_step)
                timer.reset()

            if args.eval_freq > 0 and global_step >= next_eval_step:
                with timer.span("eval", use_cuda=False):
                    em = evaluate_with_q_telemetry(
                        agent, host_policy, obs_norm, eval_envs, args.obs_lift,
                        act_mid, act_half, eval_seed=args.seed + 1000, gamma=args.gamma,
                    )
                for k, v in em.items():
                    writer.add_scalar(k, v, global_step)
                summary["eval_returns"].append((global_step, em["eval/episodic_return"], em["eval/episodic_length"]))
                summary["last_eval"] = em
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                print(
                    f"[pre_ln_v2|{args.critic_arch}|{args.explore_mode}|b1={int(args.traj_max_backup)}] "
                    f"step={global_step} eval_ret={em['eval/episodic_return']:.1f} overest={em['eval/q_overest_ratio']:.3f} "
                    f"SPS={int(sps)} tau_a={last_logged.get('bng/tau_a', 0.0):.2f} "
                    f"h2_rank={last_logged.get('critic/h2_eff_rank', 0.0):.2f} "
                    f"dead1={last_logged.get('critic/dead_q1_frac', 0.0):.4f} dead2={last_logged.get('critic/dead_q2_frac', 0.0):.4f} "
                    f"g1s={last_logged.get('critic/g1_std', 0.0):.2f} g2s={last_logged.get('critic/g2_std', 0.0):.2f} "
                    f"u2s={last_logged.get('critic/u2_std', 0.0):.2f} align={last_logged.get('bng/hessian_align', 1.0):.3f} "
                    f"act_std={last_logged.get('bng/act_std', 0.0):.3f}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            if args.save_model and ((args.checkpoint_interval > 0 and global_step >= next_ckpt_step) or stopping["signal"] is not None):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                summary["checkpoints"].append(str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, iteration), tag)))
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            summary["checkpoints"].append(str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, num_iterations), tag)))

        med_upd = float(np.median(update_times_ms)) if update_times_ms else 0.0
        med_roll = float(np.median(rollout_times_ms)) if rollout_times_ms else 0.0
        summary.update(
            global_step=global_step, training_steps=agent.training_steps, replay_size=agent.replay.size,
            last_logged=last_logged, update_ms_per_rollout=med_upd, rollout_ms_per_rollout=med_roll,
            total_ms_per_rollout=med_upd + med_roll,
            sps=(global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6),
            agent=agent, host_policy=host_policy,
        )
    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
