# Rung 2: Target-Lag & max_target-Ratchet Elimination on Pre-RMSNorm Residual SiTU-GLU + H_aa-BNG.
#
# Key ideas & novelty:
#   - Isolates removing TD7's 256-step hard-target freeze and [min_target, max_target] ratchet
#     (which physically caps Bellman horizon to ~1 hop per 1,024 env steps) while keeping pure
#     Q(s, a) `PreRMSNormResSiTUGLUCritic`, FP32 Adam, `FastActorHAABNGOptimizer`, and `traj_max_backup`.
#   - Three orthogonal target-tracking modes (`--target-mode`):
#       1. `polyak` (default, tau=0.05): per-step in-graph `_foreach_lerp_` on `critic_target` and
#          `actor_target_w`, plus race-free post-join compound Polyak on `fixed_encoder` (`tau_enc=0.05`)
#          and `fixed_encoder_target` (`tau_critic=0.05`).
#       2. `target_free`: evaluates Q(s', a') directly with live `critic`, live `mu`, and smoothly
#          tracked `fixed_encoder` (`tau_enc=0.05`) under `torch.no_grad()`, zero target copy.
#       3. `hard_legacy`: legacy TD7 periodic `hard_update()` every `target_update_rate=256` steps.
#   - Orthogonal `--clamp-target` flag (default `False`) removes the `[0, 0]` initial `max_target`
#     ratchet while allowing exact A/B toggles; `max_prio_refresh_rate=256` refreshes LAP `max_priority`
#     outside CUDA graphs.
#   - Zero-race, overlapped CUDA-graphed block execution: overlaps Triton SALE encoder steps on
#     `_enc_stream` with fresh per-step critic/actor/target-Polyak updates on the main stream, then
#     joins `_enc_join_evt` before updating `fixed_encoder` & `fixed_encoder_target`.
#
# Hypothesis: Removing the 256-step target lag and `max_target` ratchet eliminates early Bellman
# under-estimation and dramatically accelerates value propagation & sample efficiency without Q-explosion.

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

from cleanrl.leap_bng import pre_rmsnorm_res_v1 as rms_mod
from cleanrl.leap_bng.td7_clean_v1 import (
    TrackingPooledObsNorm,
    _capture_hybrid_graphs,
    compute_rollout_next_actions,
    evaluate_with_q_telemetry,
    lift_obs_np,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.shared.graph_step import ReplayWindow
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Args(rms_mod.Args):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    target_mode: Literal["polyak", "target_free", "hard_legacy"] = "polyak"
    """Target tracking mode: polyak (default) | target_free | hard_legacy"""
    tau_critic: float = 0.05
    """Polyak rate for critic_target & fixed_encoder_target in polyak mode (ignored in target_free)"""
    tau_actor: float = 0.05
    """Polyak rate for actor_target_w in polyak mode (ignored in target_free)"""
    tau_enc: float = 0.05
    """Polyak rate for fixed_encoder <- encoder in polyak and target_free modes"""
    clamp_target: bool = False
    """Apply TD7 q_next.clamp(min_target, max_target) ratchet (default False)"""
    max_prio_refresh_rate: int = 256
    """Periodic interval (in critic steps) to refresh replay.max_priority outside CUDA graphs"""


# ---------------------------------------------------------------------------
# No-Target-Lag Agent (Race-Free Fresh Per-Step CUDA-Graphed Updates)
# ---------------------------------------------------------------------------


class NoTargetLagAgent(rms_mod.PreRMSNormResAgent):
    """PreRMSNormResAgent with fresh per-step targets, in-graph Polyak tracking, and optional clamp."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        if args.critic_arch == "legacy_elu":
            raise ValueError("no_target_lag_v1 requires a PyTorch critic arch (not legacy_elu Triton path)")
        if args.target_mode not in ("polyak", "target_free", "hard_legacy"):
            raise ValueError(f"unknown target_mode: {args.target_mode!r}")
        for name, val in (
            ("tau_critic", args.tau_critic),
            ("tau_actor", args.tau_actor),
            ("tau_enc", args.tau_enc),
        ):
            if not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"{name} must lie in [0, 1], got {val}")
        super().__init__(raw_obs_dim, act_dim, args, device)

    def _init_engine(self, maybe_compile) -> None:
        want_graphs = self.args.use_cuda_graphs
        orig_arch = self.args.critic_arch
        orig_amp = self.args.critic_amp_fp16
        self._critic_has_amp = hasattr(self.critic, "forward_amp") and bool(orig_amp)

        # Build FastActorHAABNGOptimizer + in-graph FP32 critic Adam without capturing graphs yet.
        self.args.use_cuda_graphs = False
        if not self._critic_has_amp:
            self.args.critic_amp_fp16 = False
        if orig_arch in ("ln_elu", "ln_situglu"):
            self.args.critic_arch = "pre_ln_situglu"
        try:
            super()._init_engine(maybe_compile)
        finally:
            self.args.use_cuda_graphs = want_graphs
            self.args.critic_arch = orig_arch

        # Collect parameter views AFTER FlatMasterShadowState binds encoder.parameters() -> master_views.
        self._enc_params = list(self.encoder.parameters())
        self._fixed_enc_params = list(self.fixed_encoder.parameters())
        self._fixed_enc_target_params = list(self.fixed_encoder_target.parameters())
        self._critic_target_params = list(self.critic_target.parameters())

        # Separate compiled prep functions for single (B) vs block (block_size * B) shapes (dynamic=False).
        self._prep_inputs_single = maybe_compile(self._prep_inputs_fn)
        self._prep_inputs_block = maybe_compile(self._prep_inputs_fn)
        # Single compiled fresh-target evaluator (always shape B -> zero recompilation).
        self._fast_fresh_targets = maybe_compile(self._fast_fresh_targets_fn)

        self.graph_block_size = max(1, int(self.args.curv_freq) * int(self.args.policy_freq))
        self._step_critic = self._make_single_step(update_actor=False)
        self._step_both = self._make_single_step(update_actor=True)
        self._step_block = self._make_fast_block_step(self.graph_block_size)

        if want_graphs:
            custom_objs = [self.encoder_opt] if self.use_triton_encoder else []
            torch_opts = [] if self.use_triton_encoder else [self.encoder_optimizer]
            state_tensors = [
                self.replay.priority,
                self.replay.max_priority,
                self.running_max,
                self.running_min,
                self.max_target,
                self.min_target,
                self.tau_a,
                self.metrics,
                self._curv_x,
                self._curv_fzs,
                self._cg_grad_a,
                self._cg_H_aa,
                self._cg_u_sub,
                self._cg_dg1,
                self._cg_du1,
                self._cg_dg2,
                self._cg_du2,
                *self._cg_A_hats,
                *self._cg_x_acts_sub,
                *self._critic_params,
                *self._critic_m,
                *self._critic_v,
                self._critic_adam_step,
                *self._critic_target_params,
                *self._fixed_enc_params,
                *self._fixed_enc_target_params,
                self.actor_target_w,
                *self.bng.state_tensors(),
            ]
            step_fns = [self._step_critic, self._step_both] + ([self._step_block] if self.graph_block_size > 1 else [])
            self._graphs = _capture_hybrid_graphs(step_fns, custom_objs, torch_opts, state_tensors, warmup=3)
            self._replay_window = ReplayWindow(depth=2) if torch.version.hip else None
        else:
            self._graphs = None
            self._replay_window = None

    # ---- Fresh Per-Step Input Prep, Targets & In-Graph Polyak Updates -----

    def _prep_inputs_fn(
        self, s_raw: torch.Tensor, a: torch.Tensor, s_next_raw: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Transform observations + batch-compute fixed_encoder/fixed_encoder_target zs & zsa once per block."""
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        x_bf = x.clamp(-65000.0, 65000.0).half()
        a_bf = a.clamp(-65000.0, 65000.0).half()
        xn_bf = x_next.clamp(-65000.0, 65000.0).half()
        oano = torch.cat([x_bf, a_bf, xn_bf], dim=-1)

        use_amp = self._critic_has_amp
        is_target_free = self.args.target_mode == "target_free"
        enc_targ = self.fixed_encoder if is_target_free else self.fixed_encoder_target
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            if is_target_free:
                f_zs_t, ft_zs_t = self.fixed_encoder.zs(torch.cat([x, x_next], dim=0)).chunk(2, dim=0)
            else:
                f_zs_t = self.fixed_encoder.zs(x)
                ft_zs_t = enc_targ.zs(x_next)
            f_zsa_t = self.fixed_encoder.zsa(f_zs_t, a)

        return oano, x, x_next, a.contiguous(), f_zs_t.float(), f_zsa_t.float(), ft_zs_t, ft_zs_t.float()

    def _fast_fresh_targets_fn(
        self,
        x_next: torch.Tensor,
        r: torch.Tensor,
        not_done: torch.Tensor,
        next_a_rep: torch.Tensor,
        has_next_a: torch.Tensor,
        n1: torch.Tensor,
        n2: torch.Tensor,
        ft_zs_fp16: torch.Tensor,
        ft_zs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure inference fresh per-step Bellman target evaluation (called under torch.no_grad())."""
        args = self.args
        use_amp = self._critic_has_amp
        is_target_free = args.target_mode == "target_free"
        enc_targ = self.fixed_encoder if is_target_free else self.fixed_encoder_target
        crit_targ = self.critic if is_target_free else self.critic_target
        actor_w_targ = self.mu.detach() if is_target_free else self.actor_target_w

        next_mu = self.layout.forward_single(x_next, actor_w_targ, "proj_box")
        eps_1 = (n1 * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
        next_a_mu = (next_mu + eps_1).clamp(-1.0, 1.0)

        if args.traj_max_backup:
            eps_2 = (n2 * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
            next_a_rep_s = (next_a_rep + eps_2).clamp(-1.0, 1.0)
            a_next_2 = torch.cat([next_a_mu, next_a_rep_s], dim=0)
            ft_zs_fp16_2 = torch.cat([ft_zs_fp16, ft_zs_fp16], dim=0)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                ft_zsa_2 = enc_targ.zsa(ft_zs_fp16_2, a_next_2)
            x_next_2 = torch.cat([x_next, x_next], dim=0)
            ft_zs_2 = torch.cat([ft_zs, ft_zs], dim=0)
            q_twin_2 = (
                crit_targ.forward_amp(x_next_2, a_next_2, ft_zsa_2.float(), ft_zs_2)
                if use_amp
                else crit_targ(x_next_2, a_next_2, ft_zsa_2.float(), ft_zs_2)
            )
            q_min_2 = q_twin_2.min(dim=1, keepdim=True)[0]
            q_next_mu, q_next_rep = q_min_2.chunk(2, dim=0)
            valid = has_next_a > 0.5
            q_next = torch.where(valid, torch.maximum(q_next_mu, q_next_rep), q_next_mu)
            valid_f = valid.float()
            replay_max_frac = ((q_next_rep > q_next_mu).float() * valid_f).sum() / valid_f.sum().clamp_min(1.0)
        else:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                ft_zsa_mu = enc_targ.zsa(ft_zs_fp16, next_a_mu)
            q_twin_mu = (
                crit_targ.forward_amp(x_next, next_a_mu, ft_zsa_mu.float(), ft_zs)
                if use_amp
                else crit_targ(x_next, next_a_mu, ft_zsa_mu.float(), ft_zs)
            )
            q_next = q_twin_mu.min(dim=1, keepdim=True)[0]
            replay_max_frac = torch.zeros((), device=x_next.device, dtype=torch.float32)

        q_targ_next = q_next.clamp(self.min_target, self.max_target) if args.clamp_target else q_next
        q_targ = (r + args.gamma * not_done * q_targ_next).squeeze(-1)
        return q_targ, replay_max_frac, q_targ.max(), q_targ.min()

    @torch.no_grad()
    def _apply_step_target_polyak(self) -> None:
        """Per-step in-graph Polyak for critic_target & actor_target_w (zero Python overhead)."""
        if self.args.target_mode != "polyak":
            return

        tau_c = float(self.args.tau_critic)
        if tau_c >= 1.0:
            torch._foreach_copy_(self._critic_target_params, self._critic_params)
        elif tau_c > 0.0:
            torch._foreach_lerp_(self._critic_target_params, self._critic_params, tau_c)

        tau_a = float(self.args.tau_actor)
        if tau_a >= 1.0:
            self.actor_target_w.copy_(self.mu.detach())
        elif tau_a > 0.0:
            self.actor_target_w.lerp_(self.mu.detach(), tau_a)

    @torch.no_grad()
    def _apply_encoder_polyak(self, steps: int) -> None:
        """Race-free compound Polyak for fixed_encoder (and fixed_encoder_target) AFTER _enc_join_evt."""
        mode = self.args.target_mode
        if mode == "hard_legacy":
            return

        tau_enc = float(self.args.tau_enc)
        if tau_enc >= 1.0:
            torch._foreach_copy_(self._fixed_enc_params, self._enc_params)
        elif tau_enc > 0.0:
            eff_tau_enc = 1.0 - (1.0 - tau_enc) ** int(steps)
            torch._foreach_lerp_(self._fixed_enc_params, self._enc_params, eff_tau_enc)

        if mode == "polyak":
            tau_c = float(self.args.tau_critic)
            if tau_c >= 1.0:
                torch._foreach_copy_(self._fixed_enc_target_params, self._fixed_enc_params)
            elif tau_c > 0.0:
                eff_tau_c = 1.0 - (1.0 - tau_c) ** int(steps)
                torch._foreach_lerp_(self._fixed_enc_target_params, self._fixed_enc_params, eff_tau_c)

    def _run_encoder_step_on_current_stream(
        self,
        oano: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        x_next: torch.Tensor,
        enc_step_off: int,
        *,
        log_loss: bool,
    ) -> None:
        if self.use_triton_encoder:
            with torch.no_grad():
                self._run_enc_step_triton(oano, enc_step_off, log_loss=log_loss)
        else:
            self.encoder_optimizer.zero_grad(set_to_none=False)
            enc_loss = self._encoder_loss_compiled(x, a, x_next)
            enc_loss.backward()
            self.encoder_optimizer.step()
            if log_loss:
                self.metrics[0].copy_(enc_loss.detach())

    def _execute_critic_actor_slice(
        self,
        ind: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        x_next: torch.Tensor,
        r: torch.Tensor,
        nd: torch.Tensor,
        next_a: torch.Tensor,
        has_na: torch.Tensor,
        n1: torch.Tensor,
        n2: torch.Tensor,
        f_zs: torch.Tensor,
        f_zsa: torch.Tensor,
        ft_zs_fp16: torch.Tensor,
        ft_zs: torch.Tensor,
        *,
        update_actor: bool,
        record_metrics: bool,
    ) -> None:
        # 1. Fresh Bellman targets from live/Polyak critic & actor weights (NO stale target precompute).
        with torch.no_grad():
            q_targ, rmax_frac, qt_max, qt_min = self._fast_fresh_targets(
                x_next, r, nd, next_a, has_na, n1, n2, ft_zs_fp16, ft_zs
            )
            torch.maximum(self.running_max, qt_max, out=self.running_max)
            torch.minimum(self.running_min, qt_min, out=self.running_min)
            if self.args.clamp_target and self.args.target_mode != "hard_legacy":
                self.max_target.copy_(self.running_max)
                self.min_target.copy_(self.running_min)

        # 2. Critic forward + LAP Huber + autograd.grad + in-graph FP32 Adam + LAP priority update.
        c_loss, q_mean, td_mean, floor_frac = self._fast_critic_step(ind, x, a, f_zsa, f_zs, q_targ)

        # 3. Delayed actor H_aa-BNG mean update (uses the exact same fixed_encoder snapshot as critic).
        if update_actor:
            act_loss, jf, wm, gr = self._fast_actor_step(x, a, f_zs, f_zsa)

        # 4. Per-step in-graph Polyak for critic_target & actor_target_w (no-op in target_free/hard_legacy).
        self._apply_step_target_polyak()

        # 5. Record metrics & save curvature probe x on final step.
        if record_metrics:
            self.metrics[1].copy_(c_loss)
            self.metrics[2].copy_(q_mean)
            self.metrics[3].copy_(td_mean)
            self.metrics[4].copy_(floor_frac)
            self.metrics[8].copy_(rmax_frac)
            if update_actor:
                self.metrics[6].copy_(act_loss)
                if self.args.nonlocal_pull:
                    self.metrics[9].copy_(jf)
                    self.metrics[10].copy_(wm)
                    self.metrics[11].copy_(gr)
                self._curv_x.copy_(x)

    def _execute_single_from_tensors(
        self,
        ind: torch.Tensor,
        batch: torch.Tensor,
        n1: torch.Tensor,
        n2: torch.Tensor,
        *,
        update_actor: bool,
    ) -> None:
        s_raw, a, s_next_raw, r, nd, next_a, has_na = self.replay.split(batch)
        with torch.no_grad():
            oano, x, x_next, a_c, f_zs, f_zsa, ft_zs_fp16, ft_zs = self._prep_inputs_single(s_raw, a, s_next_raw)
        self._run_encoder_step_on_current_stream(oano, x, a_c, x_next, 1, log_loss=True)
        if self.use_triton_encoder:
            with torch.no_grad():
                self.encoder_opt.advance_step(1)
        self._execute_critic_actor_slice(
            ind, x, a_c, x_next, r, nd, next_a, has_na, n1, n2, f_zs, f_zsa, ft_zs_fp16, ft_zs,
            update_actor=update_actor, record_metrics=True,
        )
        self._apply_encoder_polyak(steps=1)
        if update_actor:
            with torch.no_grad():
                self._curv_fzs.copy_(self.fixed_encoder.zs(self._curv_x))

    def _execute_block_from_tensors(
        self,
        ind_all: torch.Tensor,
        batch_all: torch.Tensor,
        n1_all: torch.Tensor,
        n2_all: torch.Tensor,
        block_size: int,
    ) -> None:
        B = self.args.batch_size
        pf = self.args.policy_freq
        s_raw, a_all, s_next_raw, r_all, nd_all, next_a_all, has_na_all = self.replay.split(batch_all)
        with torch.no_grad():
            (
                oano_all, x_all, x_next_all, a_c_all, f_zs_all, f_zsa_all, ft_zs_fp16_all, ft_zs_all
            ) = self._prep_inputs_block(s_raw, a_all, s_next_raw)

        # Overlap block_size SALE encoder steps on _enc_stream with fresh critic/actor steps on main stream!
        # Zero race: main stream never reads self.encoder until after cur.wait_event(_enc_join_evt).
        cur = torch.cuda.current_stream(self.device)
        self._enc_fork_evt.record(cur)
        self._enc_stream.wait_event(self._enc_fork_evt)
        with torch.cuda.stream(self._enc_stream):
            for i in range(block_size):
                sl = slice(i * B, (i + 1) * B)
                self._run_encoder_step_on_current_stream(
                    oano_all[sl], x_all[sl], a_c_all[sl], x_next_all[sl], i + 1, log_loss=(i == block_size - 1)
                )
            if self.use_triton_encoder:
                with torch.no_grad():
                    self.encoder_opt.advance_step(block_size)
        self._enc_join_evt.record(self._enc_stream)

        for i in range(block_size):
            sl = slice(i * B, (i + 1) * B)
            self._execute_critic_actor_slice(
                ind_all[sl], x_all[sl], a_c_all[sl], x_next_all[sl],
                r_all[sl], nd_all[sl], next_a_all[sl], has_na_all[sl], n1_all[sl], n2_all[sl],
                f_zs_all[sl], f_zsa_all[sl], ft_zs_fp16_all[sl], ft_zs_all[sl],
                update_actor=((i + 1) % pf == 0),
                record_metrics=(i == block_size - 1),
            )

        # Synchronize encoder stream before updating fixed_encoder & fixed_encoder_target (100% race-free).
        cur.wait_event(self._enc_join_evt)
        del oano_all, x_all, a_c_all, x_next_all

        self._apply_encoder_polyak(steps=block_size)
        with torch.no_grad():
            self._curv_fzs.copy_(self.fixed_encoder.zs(self._curv_x))

        # Capture batch-6 exact FP32 H_aa + actor A_hats directly inside the block CUDA graph.
        self._fast_curv_part1(self._curv_x, self._curv_fzs)

    def _make_single_step(self, update_actor: bool):
        B = self.args.batch_size

        def step():
            ind, batch = self.replay.sample_graph_safe(B)
            n1, n2 = self._draw_noises(B)
            self._execute_single_from_tensors(ind, batch, n1, n2, update_actor=update_actor)

        return step

    def _make_fast_block_step(self, block_size: int):
        total_b = block_size * self.args.batch_size

        def step():
            ind_all, batch_all = self.replay.sample_graph_safe(total_b)
            n1_all, n2_all = self._draw_noises(total_b)
            self._execute_block_from_tensors(ind_all, batch_all, n1_all, n2_all, block_size)

        return step

    # ---- Public Update Loop, Telemetry & Prefit EV ------------------------

    @torch.no_grad()
    def refresh_max_priority(self) -> None:
        self.replay.max_priority.copy_(self.replay.priority.max().clamp_min(1.0))

    def run_updates(self, num_updates: int) -> None:
        if self.bng.curv_step == 0 and self.replay.size >= self.args.batch_size:
            with torch.no_grad():
                s_raw = self.replay.split(self.replay.sample_graph_safe(self.args.batch_size)[1])[0]
                x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
                f_zs = self.fixed_encoder.zs(x)
            self.bng.update_curvature(x, f_zs, self.critic, self.fixed_encoder, init_tau_if_zero=True)

        remaining = int(num_updates)
        is_hard = self.args.target_mode == "hard_legacy"
        sync_rate = int(self.args.target_update_rate) if is_hard else int(self.args.max_prio_refresh_rate)
        pf = self.args.policy_freq
        bs = self.graph_block_size

        while remaining > 0:
            until_sync = (sync_rate - (self.training_steps % sync_rate)) if sync_rate > 0 else remaining
            if bs > 1 and remaining >= bs and until_sync >= bs and (self.training_steps % pf == 0):
                self._replay_graph(self._graphs[2]) if self._graphs is not None else self._step_block()
                self.bng.finish_curvature_from_precomp(
                    self._cg_grad_a,
                    self._cg_H_aa,
                    self._cg_u_sub,
                    self._cg_dg1,
                    self._cg_du1,
                    self._cg_dg2,
                    self._cg_du2,
                    tuple(self._cg_A_hats),
                    tuple(self._cg_x_acts_sub),
                    compute_align=(remaining <= bs),
                )
                self.training_steps += bs
                remaining -= bs
            else:
                self.training_steps += 1
                do_actor = (self.training_steps % pf == 0)
                if self._graphs is not None:
                    self._replay_graph(self._graphs[int(do_actor)])
                else:
                    (self._step_both if do_actor else self._step_critic)()
                if do_actor:
                    self._single_actor_since_curv += 1
                    if self._single_actor_since_curv >= self.args.curv_freq:
                        self.bng.update_curvature(self._curv_x, self._curv_fzs, self.critic, self.fixed_encoder)
                        self._single_actor_since_curv = 0
                remaining -= 1

            if sync_rate > 0 and self.training_steps % sync_rate == 0:
                if is_hard:
                    self.hard_update()
                else:
                    self.refresh_max_priority()

    def _compute_prefit_ev_fn(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
    ) -> torch.Tensor:
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        zsa = self.fixed_encoder.zsa(zs, actions)
        q_pred = self.critic(x, actions, zsa, zs).mean(dim=1)

        if self.args.target_mode == "target_free":
            zs_next = self.fixed_encoder.zs(x_next)
            a_next = self.layout.forward_single(x_next, self.mu.detach(), "proj_box")
            zsa_next = self.fixed_encoder.zsa(zs_next, a_next)
            q_next = self.critic(x_next, a_next, zsa_next, zs_next).min(dim=1)[0]
        else:
            zs_next = self.fixed_encoder_target.zs(x_next)
            a_next = self.actor_target_eval(x_next)
            zsa_next = self.fixed_encoder_target.zsa(zs_next, a_next)
            q_next = self.critic_target(x_next, a_next, zsa_next, zs_next).min(dim=1)[0]

        if self.args.clamp_target:
            q_next = q_next.clamp(self.min_target, self.max_target)
        q_targ = rewards + self.args.gamma * (1.0 - terminations) * q_next
        return explained_variance(q_pred, q_targ)

    @torch.no_grad()
    def compute_diagnostics(self, num_states: int = 512) -> dict[str, torch.Tensor]:
        n = min(num_states, max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
        s_raw, a_rep, *_ = self.replay.split(self.replay.storage.index_select(0, idx))
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        zsa = self.fixed_encoder.zsa(zs, a_rep)
        out = rms_mod.inspect_pre_rmsnorm_critic_health(self.critic, x, a_rep, zsa, zs)

        enc_zs = self.encoder.zs(x)
        out["critic/enc_fixed_diff"] = (enc_zs - zs).norm(dim=-1).mean()
        if self.args.target_mode == "target_free":
            out["critic/target_q_diff"] = torch.zeros((), device=self.device, dtype=torch.float32)
        else:
            q_live = self.critic(x, a_rep, zsa, zs)
            zs_t = self.fixed_encoder_target.zs(x)
            zsa_t = self.fixed_encoder_target.zsa(zs_t, a_rep)
            q_targ = self.critic_target(x, a_rep, zsa_t, zs_t)
            out["critic/target_q_diff"] = (q_live - q_targ).abs().mean()
        return out


# ---------------------------------------------------------------------------
# Standalone Trainer
# ---------------------------------------------------------------------------


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for no_target_lag_v1")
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

    summary: dict = {"run_dir": str(run_dir), "eval_returns": [], "eval_history": [], "checkpoints": []}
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
        agent = NoTargetLagAgent(raw_obs_dim, act_dim, args, device)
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
                    "critic/encoder_loss": agent.metrics[0],
                    "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2],
                    "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4],
                    "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev,
                    "critic/running_max": agent.running_max,
                    "critic/max_target": agent.max_target,
                    "bng/tau_a": agent.bng.tau_a,
                    "bng/act_std": act_std_t,
                    "bng/hessian_align": agent.bng.metrics[0],
                    "bng/quad_norm": agent.bng.metrics[1],
                    "bng/tr_scale": agent.bng.metrics[2],
                    "bng/max_cond": agent.bng.compute_max_cond(),
                }
                if args.traj_max_backup:
                    mt["leap/replay_max_frac"] = agent.metrics[8]
                if args.nonlocal_pull:
                    mt.update({
                        "leap/nl_jump_frac": agent.metrics[9],
                        "leap/nl_w_mean": agent.metrics[10],
                        "leap/nl_grad_ratio": agent.metrics[11],
                    })
                if should_diag:
                    mt.update(agent.compute_diagnostics())
                gathered = gather_metrics(mt)
                for k, v in gathered.items():
                    if k != "critic/prefit_ev" and not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)
                writer.add_scalar("bng/c_exp", host_policy.c_exp, global_step)
                last_logged.update(gathered)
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
                summary["eval_history"].append((global_step, dict(em), dict(last_logged)))
                summary["last_eval"] = em
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                print(
                    f"[ntl|{args.target_mode}|tc={args.tau_critic:.2f}|te={args.tau_enc:.2f}|"
                    f"clamp={int(args.clamp_target)}|b1={int(args.traj_max_backup)}] "
                    f"step={global_step} eval_ret={em['eval/episodic_return']:.1f} "
                    f"overest={em['eval/q_overest_ratio']:.3f} q_eval={em['eval/q_mean']:.1f} "
                    f"SPS={int(sps)} tau_a={last_logged.get('bng/tau_a', 0.0):.2f} "
                    f"h2_rank={last_logged.get('critic/h2_eff_rank', 0.0):.2f} "
                    f"dead=({last_logged.get('critic/dead_q1_frac', 0.0):.4f},{last_logged.get('critic/dead_q2_frac', 0.0):.4f}) "
                    f"t_lag={last_logged.get('critic/target_q_diff', 0.0):.2f} "
                    f"enc_lag={last_logged.get('critic/enc_fixed_diff', 0.0):.3f} "
                    f"align={last_logged.get('bng/hessian_align', 1.0):.3f} "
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
