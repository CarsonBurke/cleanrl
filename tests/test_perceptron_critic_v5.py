"""Rigorous GPU unit tests for Per-Trajectory Weight-Sampled Detached Per-Perceptron Critic v5.

Covers:
1. Rollout persistence, async cross-step antithetic episode pairing, exact
   ``delta_u_loc`` parity (< 1e-5), exact truncation ``u_next`` parity (< 1e-5,
   OLD ``W_e`` on ``final_observation`` before reset), ``sync_from_actor``,
   exact ``slot_sigma`` storage/retrieval across wrap-around (0.0 error),
   AND exact ``v4`` parity under ``--step-mode kl --sigma-mode curv_only
   --no-critic-rescale --min-sigma 0.01``.
2. Plain critic ``encode_state_cache`` parity (< 1e-6), zero ``V(s)`` /
   ``g_lin`` / ``du=0`` extrapolation, synthetic nonlinear ``Q*(x, du)`` +
   ``du_next`` recovery, AND Change 3 (``maybe_rescale_du_input``) exact
   function-preserving parity (< 1e-6 on ``Q``, ``dQ/d du``, ``critic_target``,
   Adam ``exp_avg``/``exp_avg_sq``), in-place GPU pointer preservation, and
   exact eager vs CUDA-graphed ``CriticLearner.step()`` parity AFTER multiple
   in-place rescales.
3. Change 1 (``step_mode=phys``) math: detached graph isolation (``mu_l.grad is None``),
   exact ``F_raw_u`` scale-invariance under ``h_l -> 2 * h_l`` (``du_unit``,
   ``du_step``, and ``shrink_i`` invariant to < 1e-6), exact ``delta_u`` and
   ``c_shell`` clamping, exact reward-scale invariance (``Q -> 100 * Q`` gives
   identical ``Delta mu`` and ``sigma_new`` to < 1e-6), plus CRN line-search
   backtracking and rejection.
4. Change 2 (``kalman_1step`` & ``curv_only``) equilibrium & convergence:
   on synthetic concave quadratic ``Q(du) = g^T du - 0.5 * sum c_i du_i^2``
   with ``min_sigma=0.001``, verifies ``kalman_1step`` converges to the exact
   analytical floor-free fixed point ``sigma_i* = sqrt(step_var_sigma_i / (1 - exp(-shrink_i)))``
   from BOTH above (``0.25``) AND below (``0.002``, bootstrapping out of the
   ``c_shell`` regime), verifies ``curv_only`` shrinks monotonically to
   ``min_sigma`` when ``q_u = 0``, and verifies ``kl + kalman_1step`` isolation.
5. Replay wrap-around outlier eviction, compiled+graphed HalfCheetah E2E
   (with ``critic_rescale`` firing smoothly under CUDA graphs), timing,
   checkpoint save/load roundtrip (including ``const_scale`` and ``num_rescales``),
   deterministic ``act_mean`` parity, and real ``SIGTERM`` graceful checkpointing.
"""

from __future__ import annotations

import math
import os
import signal
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
import tyro

import cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v4 as pc_v4
import cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v5 as pc_v5
from cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v5 import (
    Args,
    CriticLearner,
    PerceptronActor,
    PlainPerceptronCritic,
    TrackingPooledObsNorm,
    TrajectoryReplayBuffer,
    TrajectoryWeightRolloutEngine,
    collect_rollout,
    compute_detached_actor_gradients,
    compute_prefit_ev,
    detached_actor_update,
    load_checkpoint,
    run_interleaved_rounds,
    save_checkpoint,
    solve_phys_natural_step,
)
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics, get_gae_fn
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unit tests require CUDA")
    return torch.device("cuda")


class _ConcaveQuadCritic(PlainPerceptronCritic):
    """Exact quadratic landscape Q(x, du) = g^T du - 0.5 * sum_i c_i du_i^2."""

    def __init__(
        self,
        obs_d: int,
        n_p: int,
        hidden_dim: int,
        g_vec: torch.Tensor,
        c_vec: torch.Tensor,
    ):
        super().__init__(obs_d, n_p, actor_hidden_dim=hidden_dim)
        self.register_buffer("_g_vec", g_vec.clone())
        self.register_buffer("_c_vec", c_vec.clone())

    @torch.no_grad()
    def encode_state_cache(self, x_in: torch.Tensor):
        return (self._g_vec, self._c_vec)

    def q_from_state_cache(self, delta_u, state_cache):
        g_v, c_v = state_cache
        return (g_v * delta_u).sum(dim=-1) - 0.5 * (c_v * delta_u.square()).sum(dim=-1)


def test_1_rollout_and_v4_parity():
    device = _require_cuda()
    torch.manual_seed(1)
    np.random.seed(1)

    num_envs = 4
    num_steps = 40
    horizon = 16
    envs = make_mujoco_vector_env(
        "HalfCheetah-v4",
        num_envs,
        backend="native",
        num_threads=2,
        max_episode_steps=horizon,
    )
    try:
        obs_dim = int(np.prod(envs.single_observation_space.shape))
        act_dim = int(np.prod(envs.single_action_space.shape))
        actor = PerceptronActor(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=64,
            init_sigma_hidden=0.25,
            init_sigma_out=0.50,
            action_low=envs.single_action_space.low,
            action_high=envs.single_action_space.high,
        ).to(device)
        obs_norm = TrackingPooledObsNorm(num_envs, (obs_dim,))
        engine = TrajectoryWeightRolloutEngine(
            actor, num_envs=num_envs, seed=1, antithetic_episodes=True
        )

        # Initial antithetic episode pairing
        for pair_idx in range(0, num_envs, 2):
            for l in range(3):
                err = np.max(np.abs(engine.eps[l][pair_idx] + engine.eps[l][pair_idx + 1]))
                assert err < 1e-7, f"Initial antithetic pair mismatch on layer {l}: {err}"

        phase_offsets = compute_phase_offsets(num_envs, horizon, seed=1)
        warm = run_phase_warmup(
            envs,
            obs_norm=obs_norm,
            act_fn=engine.act_normalized,
            horizon=horizon,
            phase_offsets=phase_offsets,
            seed=1,
        )
        raw_obs_f32 = obs_norm.last_raw_obs.copy()
        frame_mean, frame_std = obs_norm.snapshot()
        re_norm = obs_norm.normalize_raw_numpy(raw_obs_f32, frame_mean, frame_std)
        assert np.all(np.isfinite(raw_obs_f32)) and np.max(np.abs(re_norm - warm.next_obs)) < 0.2

        engine.reset_all_weights()
        engine.set_obs_frame(frame_mean, frame_std)
        obs_mean_t, obs_std_t = obs_norm.device_frame(device, (frame_mean, frame_std))

        drawn_eps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        orig_draw = engine._draw_one_eps

        def _tracked_draw():
            e = orig_draw()
            drawn_eps.append(tuple(arr.copy() for arr in e))
            return e

        engine._draw_one_eps = _tracked_draw  # type: ignore[method-assign]

        raw_env_step = make_rollout_step(envs)
        w_used_hist: list[list[np.ndarray]] = []
        w_after_hist: list[list[np.ndarray]] = []
        finals_hist: list[dict[int, np.ndarray]] = []
        done_hist: list[np.ndarray] = []
        trunc_hist: list[np.ndarray] = []

        def _auditing_env_step(action):
            w_used_hist.append([w.copy() for w in engine.W])
            obs, rew, term, trunc, infos = raw_env_step(action)
            done = np.logical_or(term, trunc).copy()
            done_hist.append(done)
            trunc_hist.append(np.asarray(trunc, dtype=bool).copy())
            step_finals: dict[int, np.ndarray] = {}
            if np.any(done):
                for idx in np.flatnonzero(done):
                    i = int(idx)
                    step_finals[i] = np.asarray(infos["final_observation"][i], dtype=np.float32).copy()
            finals_hist.append(step_finals)
            return obs, rew, term, trunc, infos

        orig_redraw = engine.redraw_envs

        def _auditing_redraw(indices):
            orig_redraw(indices)
            w_after_hist.append([w.copy() for w in engine.W])

        engine.redraw_envs = _auditing_redraw  # type: ignore[method-assign]

        transfer = RolloutTransfer(
            num_steps,
            num_envs,
            (obs_dim,),
            device,
            fields={
                "raw_obs": (obs_dim,),
                "raw_next": (obs_dim,),
                "u_exec": (actor.num_perceptrons,),
                "u_next": (actor.num_perceptrons,),
            },
        )
        raw_obs_collector = np.empty((num_steps, num_envs, obs_dim), dtype=np.float32)

        batch, _, final_step, reset_obs_list = collect_rollout(
            _auditing_env_step,
            engine,
            transfer,
            raw_obs_f32,
            num_steps,
            num_envs,
            raw_obs_collector=raw_obs_collector,
        )
        transfer.close()
        assert final_step == num_steps * num_envs
        assert len(reset_obs_list) >= 4

        done_arr = np.stack(done_hist, axis=0)
        trunc_arr = np.stack(trunc_hist, axis=0)
        steps_with_resets = np.flatnonzero(done_arr.any(axis=1))
        assert len(steps_with_resets) >= 8

        # Trajectory weight persistence
        for step in range(1, num_steps):
            for i in range(num_envs):
                if not done_arr[step - 1, i]:
                    for l in range(3):
                        np.testing.assert_array_equal(w_used_hist[step][l][i], w_used_hist[step - 1][l][i])
                else:
                    assert np.max(np.abs(w_used_hist[step][0][i] - w_used_hist[step - 1][0][i])) > 1e-6

        # Async cross-step antithetic pairing
        assert len(drawn_eps) >= 8
        for pair_idx in range(0, (len(drawn_eps) // 2) * 2, 2):
            for l in range(3):
                assert np.max(np.abs(drawn_eps[pair_idx][l] + drawn_eps[pair_idx + 1][l])) < 1e-7

        # Exact delta_u_loc (< 1e-5) and truncation u_next (< 1e-5, OLD W_e on final_observation)
        total = num_steps * num_envs
        b_raw_obs = batch.fields["raw_obs"].reshape(total, obs_dim)
        b_u_exec = batch.fields["u_exec"].reshape(total, actor.num_perceptrons)
        b_raw_next = batch.fields["raw_next"].reshape(total, obs_dim)
        b_u_next = batch.fields["u_next"].reshape(total, actor.num_perceptrons)

        x_gpu, du_gpu, _, _ = actor.compute_local_perturbations(b_raw_obs, b_u_exec, obs_mean_t, obs_std_t)
        x_next_gpu, du_next_gpu, _, _ = actor.compute_local_perturbations(
            b_raw_next, b_u_next, obs_mean_t, obs_std_t
        )

        du_gpu_np = du_gpu.reshape(num_steps, num_envs, -1).cpu().numpy()
        du_next_gpu_np = du_next_gpu.reshape(num_steps, num_envs, -1).cpu().numpy()
        x_np = x_gpu.reshape(num_steps, num_envs, obs_dim).cpu().numpy()
        x_next_np = x_next_gpu.reshape(num_steps, num_envs, obs_dim).cpu().numpy()
        u_exec_np = b_u_exec.reshape(num_steps, num_envs, -1).cpu().numpy()
        u_next_np = b_u_next.reshape(num_steps, num_envs, -1).cpu().numpy()
        raw_next_np = b_raw_next.reshape(num_steps, num_envs, obs_dim).cpu().numpy()
        raw_obs_np = b_raw_obs.reshape(num_steps, num_envs, obs_dim).cpu().numpy()

        np.testing.assert_allclose(raw_obs_collector, raw_next_np, atol=1e-7)

        mu_np = [p.detach().cpu().numpy() for p in actor.mus]
        max_du_err = 0.0
        max_u_next_trunc_err = 0.0
        max_du_next_trunc_err = 0.0
        min_wrong_w_diff = float("inf")
        trunc_count = 0
        redraw_cursor = 0

        for t in range(num_steps):
            w_after = w_after_hist[redraw_cursor] if done_arr[t].any() else None
            if done_arr[t].any():
                redraw_cursor += 1
            for i in range(num_envs):
                h0 = np.concatenate([x_np[t, i], [1.0]])
                h1 = np.concatenate([np.tanh(u_exec_np[t, i, :64]), [1.0]])
                h2 = np.concatenate([np.tanh(u_exec_np[t, i, 64:128]), [1.0]])
                dw0 = w_used_hist[t][0][i] - mu_np[0]
                dw1 = w_used_hist[t][1][i] - mu_np[1]
                dw2 = w_used_hist[t][2][i] - mu_np[2]
                du_ref = np.concatenate([dw0 @ h0, dw1 @ h1, dw2 @ h2])
                max_du_err = max(max_du_err, float(np.max(np.abs(du_gpu_np[t, i] - du_ref))))

                if trunc_arr[t, i]:
                    trunc_count += 1
                    np.testing.assert_allclose(raw_next_np[t, i], finals_hist[t][i], atol=1e-6)
                    if t + 1 < num_steps:
                        assert np.max(np.abs(raw_next_np[t, i] - raw_obs_np[t + 1, i])) > 1e-3

                    hn0 = np.concatenate([x_next_np[t, i], [1.0]])
                    u1_old = w_used_hist[t][0][i] @ hn0
                    hn1 = np.concatenate([np.tanh(u1_old), [1.0]])
                    u2_old = w_used_hist[t][1][i] @ hn1
                    hn2 = np.concatenate([np.tanh(u2_old), [1.0]])
                    u3_old = w_used_hist[t][2][i] @ hn2
                    u_old_ref = np.concatenate([u1_old, u2_old, u3_old])
                    max_u_next_trunc_err = max(
                        max_u_next_trunc_err, float(np.max(np.abs(u_next_np[t, i] - u_old_ref)))
                    )

                    assert w_after is not None
                    u1_new = w_after[0][i] @ hn0
                    u2_new = w_after[1][i] @ np.concatenate([np.tanh(u1_new), [1.0]])
                    u3_new = w_after[2][i] @ np.concatenate([np.tanh(u2_new), [1.0]])
                    u_new_ref = np.concatenate([u1_new, u2_new, u3_new])
                    min_wrong_w_diff = min(
                        min_wrong_w_diff, float(np.max(np.abs(u_next_np[t, i] - u_new_ref)))
                    )

                    du_next_ref = np.concatenate([dw0 @ hn0, dw1 @ hn1, dw2 @ hn2])
                    max_du_next_trunc_err = max(
                        max_du_next_trunc_err,
                        float(np.max(np.abs(du_next_gpu_np[t, i] - du_next_ref))),
                    )

        assert trunc_count >= num_envs * 2
        assert max_du_err < 1e-5, f"delta_u_loc parity failed: {max_du_err}"
        assert max_u_next_trunc_err < 1e-5, f"truncation u_next parity failed: {max_u_next_trunc_err}"
        assert max_du_next_trunc_err < 1e-5, f"truncation du_next parity failed: {max_du_next_trunc_err}"
        assert min_wrong_w_diff > 1e-2

        # Exact slot_sigma retrieval across wrap-around (0.0 error)
        replay = TrajectoryReplayBuffer(
            history_span=3,
            rollout_size=total,
            obs_dim=obs_dim,
            num_perceptrons=actor.num_perceptrons,
            device=device,
            use_lap=True,
            recency_decay=0.7071,
        )
        sigmas = [
            torch.linspace(0.05 + 0.08 * s, 0.45 + 0.08 * s, actor.num_perceptrons, device=device)
            for s in range(5)
        ]
        for s in range(5):
            replay.add_rollout(
                batch.fields["raw_obs"],
                batch.fields["raw_next"],
                batch.fields["u_exec"],
                batch.fields["u_next"],
                batch.rewards,
                batch.terminations,
                batch.truncations,
                sigmas[s],
            )
        expected_by_slot = [sigmas[3], sigmas[4], sigmas[2]]
        probe_idx = torch.tensor(
            [0, total - 1, total, 2 * total - 1, 2 * total, 3 * total - 1],
            device=device,
            dtype=torch.long,
        )
        gathered_sigma = replay.gather(probe_idx)[-1]
        expected_sigma = torch.stack(
            [
                expected_by_slot[0],
                expected_by_slot[0],
                expected_by_slot[1],
                expected_by_slot[1],
                expected_by_slot[2],
                expected_by_slot[2],
            ],
            dim=0,
        )
        slot_sigma_err = float((gathered_sigma - expected_sigma).abs().max().item())
        assert slot_sigma_err == 0.0

        # Exact v4 parity via CLI flags:
        # --step-mode kl --sigma-mode curv_only --no-critic-rescale --min-sigma 0.01
        parsed_v4_compat = tyro.cli(
            Args,
            args=["--step-mode", "kl", "--sigma-mode", "curv_only", "--no-critic-rescale", "--min-sigma", "0.01"],
        )
        assert parsed_v4_compat.step_mode == "kl"
        assert parsed_v4_compat.sigma_mode == "curv_only"
        assert parsed_v4_compat.critic_rescale is False
        assert abs(parsed_v4_compat.min_sigma - 0.01) < 1e-12

        actor_v4 = pc_v4.PerceptronActor(
            obs_dim=obs_dim, act_dim=act_dim, hidden_dim=64
        ).to(device)
        actor_v5 = pc_v5.PerceptronActor(
            obs_dim=obs_dim, act_dim=act_dim, hidden_dim=64
        ).to(device)
        actor_v5.load_state_dict(actor_v4.state_dict())

        critic_v4 = pc_v4.PlainPerceptronCritic(
            obs_dim=obs_dim, num_perceptrons=actor_v4.num_perceptrons, actor_hidden_dim=64
        ).to(device)
        critic_v5 = pc_v5.PlainPerceptronCritic(
            obs_dim=obs_dim, num_perceptrons=actor_v5.num_perceptrons, actor_hidden_dim=64
        ).to(device)
        critic_v5.load_state_dict(critic_v4.state_dict())

        # Verify critic_rescale=False is a strict no-op even on extreme sigma drift
        learner_no_rs = CriticLearner(critic_v5, actor_v5, parsed_v4_compat, device)
        did_rs = learner_no_rs.maybe_rescale_du_input(
            torch.full((actor_v5.num_perceptrons,), 0.01, device=device)
        )
        assert did_rs is False and learner_no_rs.num_rescales == 0

        # Run 3 consecutive actor updates with identical RNG seeds & compare v4 vs v5(kl, curv_only)
        args_v4 = pc_v4.Args(actor_kl_target=0.09, min_sigma=0.01, actor_eval_pairs=4, ls_pairs=2)
        args_v5 = pc_v5.Args(
            step_mode="kl",
            sigma_mode="curv_only",
            critic_rescale=False,
            actor_kl_target=0.09,
            min_sigma=0.01,
            actor_eval_pairs=4,
            ls_pairs=2,
        )
        x_obs = torch.randn((256, obs_dim), device=device)
        z_m, o_s = torch.zeros(obs_dim, device=device), torch.ones(obs_dim, device=device)
        max_v4_param_err = 0.0
        max_v4_metric_err = 0.0
        for step_k in range(3):
            seed_k = 700 + step_k
            torch.manual_seed(seed_k)
            pm4, cr4 = pc_v4.detached_actor_update(actor_v4, critic_v4, x_obs, z_m, o_s, args_v4)
            torch.manual_seed(seed_k)
            pm5, cr5 = pc_v5.detached_actor_update(actor_v5, critic_v5, x_obs, z_m, o_s, args_v5)
            for p4, p5 in zip(actor_v4.parameters(), actor_v5.parameters()):
                max_v4_param_err = max(max_v4_param_err, float((p4 - p5).abs().max().item()))
            for k, v4_val in {**pm4, **cr4}.items():
                max_v4_metric_err = max(
                    max_v4_metric_err, abs(float(v4_val.item()) - float({**pm5, **cr5}[k].item()))
                )

        assert max_v4_param_err < 1e-6, f"v4 parity actor parameter mismatch: {max_v4_param_err:.2e}"
        assert max_v4_metric_err < 1e-6, f"v4 parity metric mismatch: {max_v4_metric_err:.2e}"

        print(
            f"[PASS Test 1] async_reset_steps={len(steps_with_resets)} truncs={trunc_count} "
            f"max_du_err={max_du_err:.2e} max_trunc_unext_err={max_u_next_trunc_err:.2e} "
            f"slot_sigma_err={slot_sigma_err:.1f} v4_parity=(param={max_v4_param_err:.2e},metric={max_v4_metric_err:.2e})"
        )
    finally:
        envs.close()


def test_2_critic_and_change3_function_preserving_rescaling():
    device = _require_cuda()
    torch.manual_seed(2)

    obs_dim, hidden_dim, act_dim = 17, 64, 6
    m = 2 * hidden_dim + act_dim  # 134
    critic = PlainPerceptronCritic(
        obs_dim=obs_dim,
        num_perceptrons=m,
        actor_hidden_dim=hidden_dim,
        init_sigma_hidden=0.25,
        init_sigma_out=0.50,
    ).to(device)

    # 1) Plain critic invariants + encode_state_cache parity (< 1e-6)
    for forbidden in ("v1", "v2", "g1", "g2", "state_value", "head_c_raw", "head_L_raw"):
        assert not hasattr(critic, forbidden)
    x_probe = torch.randn((256, obs_dim), device=device)
    du_probe = torch.randn((256, m), device=device) * critic.const_scale
    with torch.no_grad():
        q_direct = critic.q_value(x_probe, du_probe)
        cache = critic.encode_state_cache(x_probe)
        q_cached = critic.q_from_state_cache(du_probe, cache)
        cache_err = float((q_direct - q_cached).abs().max().item())
        assert cache_err < 1e-6, f"encode_state_cache parity failed: {cache_err:.2e}"

    # 2) Synthetic nonlinear quadratic + cubic Q*(x, du) & du_next recovery
    n_train, n_val = 49_152, 2048
    rank_nl = 12
    w_v = torch.randn((obs_dim,), device=device) * 0.8
    w_v2 = torch.randn((obs_dim,), device=device) * 0.15
    a_g = torch.randn((obs_dim, m), device=device) * (0.45 / math.sqrt(obs_dim))
    b_g = torch.randn((m,), device=device) * 0.6
    p_quad = torch.randn((m, rank_nl), device=device) / math.sqrt(m)
    w_quad = torch.linspace(0.5, 1.2, rank_nl, device=device)
    p_cubic = torch.randn((m, rank_nl), device=device) / math.sqrt(m)
    w_cubic = torch.linspace(-0.5, 0.5, rank_nl, device=device)
    cs = critic.const_scale.clone()
    scale_beh = cs * torch.linspace(0.8, 1.2, m, device=device)

    f_x = 0.85 * torch.eye(obs_dim, device=device) + 0.05 * torch.randn((obs_dim, obs_dim), device=device)
    a_du = 0.85 * torch.eye(m, device=device) + (0.10 / math.sqrt(m)) * torch.randn((m, m), device=device)
    b_du = (0.30 / math.sqrt(obs_dim)) * torch.randn((obs_dim, m), device=device)

    def _eval_q_star_and_grad(x: torch.Tensor, du: torch.Tensor):
        du_s = du / cs
        g_lin = x @ a_g + b_g
        v_part = x @ w_v + (x.square() @ w_v2)
        proj_q = du_s @ p_quad
        proj_c = du_s @ p_cubic
        q_star = (
            v_part
            + (g_lin * du_s).sum(dim=-1)
            - 0.5 * (w_quad * proj_q.square()).sum(dim=-1)
            + (1.0 / 3.0) * (w_cubic * proj_c.pow(3)).sum(dim=-1)
        )
        dq_d_dus = g_lin - (proj_q * w_quad) @ p_quad.T + (proj_c.square() * w_cubic) @ p_cubic.T
        return q_star, dq_d_dus / cs

    def _sample_synth(n: int):
        x = torch.randn((n, obs_dim), device=device)
        du_norm = torch.randn((n, m), device=device)
        r_state = (x.square().mean(dim=-1, keepdim=True) + 0.25).sqrt()
        scale_u = (r_state * scale_beh.unsqueeze(0)).clamp_min(1e-3)
        du = du_norm * scale_u
        q_star, grad_star = _eval_q_star_and_grad(x, du)
        x_next = x @ f_x.T + 0.12 * torch.randn((n, obs_dim), device=device)
        du_next_norm = du_norm @ a_du.T + x_next @ b_du + 0.12 * torch.randn((n, m), device=device)
        return x, du, scale_u, q_star, grad_star, x_next, du_next_norm

    x_tr, du_tr, _, q_tr, _, xn_tr, dun_tr = _sample_synth(n_train)
    x_va, du_va, sc_va, q_va, _, xn_va, dun_va = _sample_synth(n_val)

    opt = torch.optim.Adam(critic.parameters(), lr=1.5e-3, eps=1e-5)
    n_steps = 1800
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    for _ in range(n_steps):
        idx = torch.randint(0, n_train, (512,), device=device)
        xb, dub, qb, xnb, dunb = x_tr[idx], du_tr[idx], q_tr[idx], xn_tr[idx], dun_tr[idx]
        with torch.no_grad():
            zs_next_sg = critic.encode_state(xnb)
        q_pred, _, z_su = critic.forward_full(xb, dub)
        hat_zs_next, hat_du_next = critic.predict_aux(z_su, zs_next_sg)
        loss = (
            F.huber_loss(q_pred, qb, delta=1.0)
            + F.mse_loss(hat_zs_next, zs_next_sg)
            + F.mse_loss(hat_du_next, dunb)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0, foreach=True)
        opt.step()
        sched.step()

    cache_va = critic.encode_state_cache(x_va)
    g_hat_mc = torch.zeros((n_val, m), device=device)
    g_star_mc = torch.zeros((n_val, m), device=device)
    for _ in range(4):
        xi = torch.randn((n_val, m), device=device)
        for sign in (1.0, -1.0):
            du_q = (sign * sc_va * xi).detach().requires_grad_(True)
            q_eval = critic.q_from_state_cache(du_q, cache_va)
            g_hat_mc.add_(torch.autograd.grad(q_eval.sum(), du_q)[0].detach())
            _, g_s_q = _eval_q_star_and_grad(x_va, du_q.detach())
            g_star_mc.add_(g_s_q)
    synth_cos = float(F.cosine_similarity(g_hat_mc.reshape(-1), g_star_mc.reshape(-1), dim=0).item())
    with torch.no_grad():
        q_va_pred, _, z_su_va = critic.forward_full(x_va, du_va)
        _, hat_du_va = critic.predict_aux(z_su_va, critic.encode_state(xn_va))
        q_r2 = float((1.0 - (q_va_pred - q_va).square().mean() / q_va.var(unbiased=False)).item())
        du_r2 = float((1.0 - (hat_du_va - dun_va).square().mean() / dun_va.var(unbiased=False)).item())
    assert synth_cos > 0.90 and q_r2 > 0.95 and du_r2 > 0.90, (
        f"Nonlinear recovery failed: cos={synth_cos:.4f}, q_r2={q_r2:.4f}, du_r2={du_r2:.4f}"
    )

    # 3) Change 3: Exact Function-Preserving Critic Input Rescaling (Q, dQ/d du, target, Adam moments, CUDA graph)
    torch.manual_seed(202)
    actor = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    critic_e = PlainPerceptronCritic(obs_dim=obs_dim, num_perceptrons=m, actor_hidden_dim=hidden_dim).to(device)
    critic_g = PlainPerceptronCritic(obs_dim=obs_dim, num_perceptrons=m, actor_hidden_dim=hidden_dim).to(device)
    critic_g.load_state_dict(critic_e.state_dict())

    args_e = Args(compile=False, capture_update=False, critic_rescale=True, critic_rescale_thresh=1.25, min_sigma=0.001)
    args_g = Args(compile=True, capture_update=True, critic_rescale=True, critic_rescale_thresh=1.25, min_sigma=0.001)
    learner_e = CriticLearner(critic_e, actor, args_e, device)
    learner_g = CriticLearner(critic_g, actor, args_g, device)

    obs_mean = torch.zeros(obs_dim, device=device)
    obs_std = torch.ones(obs_dim, device=device)
    learner_e._stage_iteration_state(actor, obs_mean, obs_std)
    learner_g._stage_iteration_state(actor, obs_mean, obs_std)

    def _make_batch(seed_b: int):
        gen = torch.Generator(device=device).manual_seed(seed_b)
        return (
            torch.randn((256, obs_dim), device=device, generator=gen),
            torch.randn((256, obs_dim), device=device, generator=gen),
            torch.randn((256, m), device=device, generator=gen) * 0.25,
            torch.randn((256, m), device=device, generator=gen) * 0.25,
            torch.randn((256,), device=device, generator=gen),
            torch.zeros((256,), device=device),
            torch.zeros((256,), device=device),
            torch.rand((256, m), device=device, generator=gen) * 0.25 + 0.05,
        )

    # Capture CUDA graph and populate Adam exp_avg / exp_avg_sq via 3 steps
    for s_i in range(3):
        b = _make_batch(300 + s_i)
        learner_e.step(b)
        learner_g.step(b)
    assert learner_g._captured is not None

    # Record GPU addresses before rescaling (must stay strictly identical in-place!)
    ptrs_before = {
        "cs": learner_g.critic.const_scale.data_ptr(),
        "cs_tgt": learner_g.critic_target.const_scale.data_ptr(),
        "zsu1_w": learner_g.critic.zsu1.weight.data_ptr(),
        "q1_w": learner_g.critic.q1.weight.data_ptr(),
        "zsu1_w_tgt": learner_g.critic_target.zsu1.weight.data_ptr(),
        "q1_w_tgt": learner_g.critic_target.q1.weight.data_ptr(),
        "zsu1_m": learner_g.optimizer.state[learner_g.critic.zsu1.weight]["exp_avg"].data_ptr(),
        "zsu1_v": learner_g.optimizer.state[learner_g.critic.zsu1.weight]["exp_avg_sq"].data_ptr(),
        "q1_m": learner_g.optimizer.state[learner_g.critic.q1.weight]["exp_avg"].data_ptr(),
        "q1_v": learner_g.optimizer.state[learner_g.critic.q1.weight]["exp_avg_sq"].data_ptr(),
    }

    # Sub-threshold drift (< 1.25) must NOT trigger rescale
    small_drift = learner_e.critic.const_scale * 1.15
    assert learner_e.maybe_rescale_du_input(small_drift) is False
    assert learner_g.maybe_rescale_du_input(small_drift) is False
    assert learner_e.num_rescales == 0 and learner_g.num_rescales == 0

    # Snapshot Q, dQ/d du, target Q, and Adam moments BEFORE non-uniform multi-scale rescale
    x_test = torch.randn((128, obs_dim), device=device)
    du_test = torch.randn((128, m), device=device) * 0.15
    du_req_before = du_test.detach().clone().requires_grad_(True)
    q_before = learner_e.critic.q_value(x_test, du_req_before)
    grad_before = torch.autograd.grad(q_before.sum(), du_req_before)[0].detach()
    with torch.no_grad():
        q_before_det = q_before.detach().clone()
        q_tgt_before = learner_e.critic_target.q_value(x_test, du_test).clone()
        s_old_snap = learner_e.critic.const_scale.clone()
        zsu1_m_before = learner_e.optimizer.state[learner_e.critic.zsu1.weight]["exp_avg"].clone()
        zsu1_v_before = learner_e.optimizer.state[learner_e.critic.zsu1.weight]["exp_avg_sq"].clone()
        q1_m_before = learner_e.optimizer.state[learner_e.critic.q1.weight]["exp_avg"].clone()
        q1_v_before = learner_e.optimizer.state[learner_e.critic.q1.weight]["exp_avg_sq"].clone()

    # Non-uniform sigma_live including values below 0.005 (to test min clamp=0.005) and mixed scales
    sigma_rescale_1 = torch.cat(
        [
            torch.full((16,), 0.002, device=device),  # must clamp to 0.005!
            torch.linspace(0.015, 0.08, hidden_dim - 16, device=device),
            torch.linspace(0.04, 0.35, hidden_dim, device=device),
            torch.linspace(0.06, 0.18, act_dim, device=device),
        ]
    )
    assert learner_e.maybe_rescale_du_input(sigma_rescale_1) is True
    assert learner_g.maybe_rescale_du_input(sigma_rescale_1) is True
    assert learner_e.num_rescales == 1 and learner_g.num_rescales == 1
    # Immediate second call with same sigma must NOT re-trigger
    assert learner_e.maybe_rescale_du_input(sigma_rescale_1) is False
    assert learner_g.maybe_rescale_du_input(sigma_rescale_1) is False

    # Verify clamp floor at 0.005 and exact target const_scale
    expected_s1 = sigma_rescale_1.clamp(min=0.005, max=args_e.max_sigma)
    torch.testing.assert_close(learner_e.critic.const_scale, expected_s1, rtol=0, atol=0)
    torch.testing.assert_close(learner_e.critic_target.const_scale, expected_s1, rtol=0, atol=0)

    # Verify Q, dQ/d du, cached Q, target Q parity (< 1e-6)
    du_req_after = du_test.detach().clone().requires_grad_(True)
    q_after = learner_e.critic.q_value(x_test, du_req_after)
    grad_after = torch.autograd.grad(q_after.sum(), du_req_after)[0].detach()
    with torch.no_grad():
        q_cache_after = learner_e.critic.q_from_state_cache(
            du_test, learner_e.critic.encode_state_cache(x_test)
        )
        q_tgt_after = learner_e.critic_target.q_value(x_test, du_test)
        q_rescale_err = float((q_after.detach() - q_before_det).abs().max().item())
        q_cache_rescale_err = float((q_cache_after - q_before_det).abs().max().item())
        grad_rescale_err = float((grad_after - grad_before).abs().max().item())
        tgt_rescale_err = float((q_tgt_after - q_tgt_before).abs().max().item())

    assert q_rescale_err < 1e-6, f"Rescale Q mismatch: {q_rescale_err:.2e}"
    assert q_cache_rescale_err < 1e-6, f"Rescale cached Q mismatch: {q_cache_rescale_err:.2e}"
    assert grad_rescale_err < 1e-6, f"Rescale dQ/d du mismatch: {grad_rescale_err:.2e}"
    assert tgt_rescale_err < 1e-6, f"Rescale target Q mismatch: {tgt_rescale_err:.2e}"

    # Verify exact Adam exp_avg & exp_avg_sq scaling (du cols scaled by inv_ratio / inv_ratio^2, state cols untouched)
    inv_r = (s_old_snap.double() / expected_s1.double()).to(torch.float32)
    inv_r_sq = (s_old_snap.double() / expected_s1.double()).square().to(torch.float32)
    zsu1_m_after = learner_e.optimizer.state[learner_e.critic.zsu1.weight]["exp_avg"]
    zsu1_v_after = learner_e.optimizer.state[learner_e.critic.zsu1.weight]["exp_avg_sq"]
    q1_m_after = learner_e.optimizer.state[learner_e.critic.q1.weight]["exp_avg"]
    q1_v_after = learner_e.optimizer.state[learner_e.critic.q1.weight]["exp_avg_sq"]

    torch.testing.assert_close(zsu1_m_after[:, : learner_e.critic.zs_dim], zsu1_m_before[:, : learner_e.critic.zs_dim], rtol=0, atol=0)
    torch.testing.assert_close(zsu1_v_after[:, : learner_e.critic.zs_dim], zsu1_v_before[:, : learner_e.critic.zs_dim], rtol=0, atol=0)
    torch.testing.assert_close(q1_m_after[:, : obs_dim], q1_m_before[:, : obs_dim], rtol=0, atol=0)
    torch.testing.assert_close(q1_v_after[:, : obs_dim], q1_v_before[:, : obs_dim], rtol=0, atol=0)
    torch.testing.assert_close(
        zsu1_m_after[:, learner_e.critic.zs_dim :],
        zsu1_m_before[:, learner_e.critic.zs_dim :] * inv_r,
        rtol=1e-5,
        atol=1e-7,
    )
    torch.testing.assert_close(
        zsu1_v_after[:, learner_e.critic.zs_dim :],
        zsu1_v_before[:, learner_e.critic.zs_dim :] * inv_r_sq,
        rtol=1e-5,
        atol=1e-7,
    )
    torch.testing.assert_close(
        q1_m_after[:, obs_dim:], q1_m_before[:, obs_dim:] * inv_r, rtol=1e-5, atol=1e-7
    )
    torch.testing.assert_close(
        q1_v_after[:, obs_dim:], q1_v_before[:, obs_dim:] * inv_r_sq, rtol=1e-5, atol=1e-7
    )

    # Verify in-place GPU pointers unchanged for CUDA graph
    assert learner_g.critic.const_scale.data_ptr() == ptrs_before["cs"]
    assert learner_g.critic_target.const_scale.data_ptr() == ptrs_before["cs_tgt"]
    assert learner_g.critic.zsu1.weight.data_ptr() == ptrs_before["zsu1_w"]
    assert learner_g.critic.q1.weight.data_ptr() == ptrs_before["q1_w"]
    assert learner_g.critic_target.zsu1.weight.data_ptr() == ptrs_before["zsu1_w_tgt"]
    assert learner_g.critic_target.q1.weight.data_ptr() == ptrs_before["q1_w_tgt"]
    assert learner_g.optimizer.state[learner_g.critic.zsu1.weight]["exp_avg"].data_ptr() == ptrs_before["zsu1_m"]
    assert learner_g.optimizer.state[learner_g.critic.zsu1.weight]["exp_avg_sq"].data_ptr() == ptrs_before["zsu1_v"]
    assert learner_g.optimizer.state[learner_g.critic.q1.weight]["exp_avg"].data_ptr() == ptrs_before["q1_m"]
    assert learner_g.optimizer.state[learner_g.critic.q1.weight]["exp_avg_sq"].data_ptr() == ptrs_before["q1_v"]

    # Run steps AFTER rescale #1, then trigger rescale #2 (upward ~4x) and run steps AFTER rescale #2!
    max_graph_metric_diff = 0.0
    for s_i in range(4):
        b = _make_batch(400 + s_i)
        _, me, ge = learner_e.step(b)
        _, mg, gg = learner_g.step(b)
        max_graph_metric_diff = max(max_graph_metric_diff, float((me - mg).abs().max().item()))
        assert abs(float((ge - gg).item())) < 1e-3

    sigma_rescale_2 = torch.linspace(0.08, 0.90, m, device=device)
    assert learner_e.maybe_rescale_du_input(sigma_rescale_2) is True
    assert learner_g.maybe_rescale_du_input(sigma_rescale_2) is True
    assert learner_e.num_rescales == 2 and learner_g.num_rescales == 2
    assert learner_g.critic.const_scale.data_ptr() == ptrs_before["cs"]

    for s_i in range(4):
        b = _make_batch(500 + s_i)
        _, me, ge = learner_e.step(b)
        _, mg, gg = learner_g.step(b)
        max_graph_metric_diff = max(max_graph_metric_diff, float((me - mg).abs().max().item()))
        assert abs(float((ge - gg).item())) < 1e-3

    max_graph_param_diff = max(
        float((pe - pg).abs().max().item())
        for pe, pg in zip(learner_e.critic.parameters(), learner_g.critic.parameters())
    )
    max_graph_tgt_diff = max(
        float((pe - pg).abs().max().item())
        for pe, pg in zip(learner_e.critic_target.parameters(), learner_g.critic_target.parameters())
    )
    assert max_graph_metric_diff < 1e-4, f"Eager vs graphed post-rescale metric diff: {max_graph_metric_diff:.2e}"
    assert max_graph_param_diff < 1e-5, f"Eager vs graphed post-rescale param diff: {max_graph_param_diff:.2e}"
    assert max_graph_tgt_diff < 1e-5, f"Eager vs graphed post-rescale target diff: {max_graph_tgt_diff:.2e}"

    print(
        f"[PASS Test 2] cache_err={cache_err:.2e} synth=(cos={synth_cos:.4f},qR2={q_r2:.4f},duR2={du_r2:.4f}) "
        f"rescale=(q={q_rescale_err:.2e},dq={grad_rescale_err:.2e},tgt={tgt_rescale_err:.2e}) "
        f"graph_post_2rescales=(param={max_graph_param_diff:.2e},metric={max_graph_metric_diff:.2e})"
    )


def test_3_change1_phys_step_math_invariances_and_clamping():
    device = _require_cuda()
    torch.manual_seed(3)

    obs_dim, hidden_dim, act_dim = 17, 64, 6
    actor = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    critic = PlainPerceptronCritic(
        obs_dim=obs_dim, num_perceptrons=actor.num_perceptrons, actor_hidden_dim=hidden_dim
    ).to(device)
    m = actor.num_perceptrons
    x = torch.randn((512, obs_dim), device=device)
    obs_z = torch.zeros(obs_dim, device=device)
    obs_o = torch.ones(obs_dim, device=device)

    # 1) Detached graph isolation (mu_1..3 untouched by autograd)
    for mu in actor.mus:
        assert mu.requires_grad
        mu.grad = None
    actor.log_sigma.grad = None
    g_u, _, g_ls_q, mean_cache, _ = compute_detached_actor_gradients(
        actor, critic, x, actor_eval_pairs=4, ent_coef=0.0
    )
    for mu in actor.mus:
        assert mu.grad is None, "compute_detached_actor_gradients leaked into mu.grad!"

    # 2) Exact F_raw_u scale-invariance under h_l -> 2 * h_l (du_unit, du_step, shrink_i invariant to < 1e-6!)
    h_augs = mean_cache["h_augs"]
    r_layers = mean_cache["r_layers"]
    base_scale = mean_cache["base_scale"]
    var_u = mean_cache["var_u"]

    h_augs_2x = tuple(2.0 * h for h in h_augs)
    r_layers_2x = tuple(2.0 * r for r in r_layers)
    # Use a synthetic curvature g_ls_q representing fixed physical curvature c_u in u-space
    c_true = torch.linspace(2.0, 20.0, m, device=device, dtype=torch.float64)
    g_ls_q_phys = -(c_true * var_u.double().mean(dim=0)).to(torch.float32)

    si_1x = solve_phys_natural_step(
        h_augs, g_u, base_scale, actor.layer_slices, r_layers, delta_u=0.005, c_shell=0.50, layer_damp_rel=1e-3
    )
    # Test BOTH: (a) same u-space base_scale (i.e. sigma_2x = 0.5 * sigma_1x so u-noise identical)
    # AND (b) scaled base_scale = 2 * base_scale where delta_u binds!
    si_2x_same_u = solve_phys_natural_step(
        h_augs_2x, g_u, base_scale, actor.layer_slices, r_layers_2x, delta_u=0.005, c_shell=0.50, layer_damp_rel=1e-3
    )
    si_2x_scaled_bs = solve_phys_natural_step(
        h_augs_2x, g_u, 2.0 * base_scale, actor.layer_slices, r_layers_2x, delta_u=0.005, c_shell=0.50, layer_damp_rel=1e-3
    )

    du_unit_inv_err = float((si_1x["du_unit"] - si_2x_same_u["du_unit"]).abs().max().item())
    du_step_inv_err_a = float((si_1x["du_step"] - si_2x_same_u["du_step"]).abs().max().item())
    du_step_inv_err_b = float((si_1x["du_step"] - si_2x_scaled_bs["du_step"]).abs().max().item())
    d_scale_err = max(
        float((0.5 * si_1x["d_mats"][l] - si_2x_same_u["d_mats"][l]).abs().max().item())
        for l in range(3)
    )
    # Check shrink_i invariance under h_l -> 2 * h_l
    c_u_1x = -g_ls_q_phys.double() / var_u.double().mean(dim=0).clamp_min(1e-10)
    shrink_1x = (float(si_1x["eta_func"]) * c_u_1x).clamp(-0.10, 0.25)
    shrink_2x = (float(si_2x_scaled_bs["eta_func"]) * c_u_1x).clamp(-0.10, 0.25)
    shrink_inv_err = float((shrink_1x - shrink_2x).abs().max().item())

    assert du_unit_inv_err < 1e-6, f"du_unit not scale-invariant under h->2h: {du_unit_inv_err:.2e}"
    assert du_step_inv_err_a < 1e-6 and du_step_inv_err_b < 1e-6, (
        f"du_step not scale-invariant under h->2h: {du_step_inv_err_a:.2e}, {du_step_inv_err_b:.2e}"
    )
    assert d_scale_err < 1e-6, f"D_l did not scale by 1/2 under h->2h: {d_scale_err:.2e}"
    assert shrink_inv_err < 1e-6, f"shrink_i not scale-invariant under h->2h: {shrink_inv_err:.2e}"

    # 3) Exact delta_u and c_shell clamping + layer_step_share
    # Case 3a: Large sigma (0.25/0.50) -> delta_u binds exactly!
    si_delta = solve_phys_natural_step(
        h_augs, g_u, base_scale, actor.layer_slices, r_layers, delta_u=0.005, c_shell=0.50
    )
    rms_delta = float(si_delta["du_step"].double().square().mean().sqrt().item())
    sh_delta = float((si_delta["du_step"].double() / base_scale.double()).square().mean().sqrt().item())
    assert abs(rms_delta - 0.005) < 1e-6, f"Expected delta_u=0.005 binding, got {rms_delta:.8f}"
    assert sh_delta < 0.50

    # Case 3b: Tiny sigma (0.002) -> c_shell=0.50 binds exactly!
    tiny_base_scale = mean_cache["r_prev"] * 0.002
    si_shell = solve_phys_natural_step(
        h_augs, g_u, tiny_base_scale, actor.layer_slices, r_layers, delta_u=0.005, c_shell=0.50
    )
    rms_shell = float(si_shell["du_step"].double().square().mean().sqrt().item())
    sh_shell = float((si_shell["du_step"].double() / tiny_base_scale.double()).square().mean().sqrt().item())
    assert abs(sh_shell - 0.50) < 1e-6, f"Expected c_shell=0.50 binding, got {sh_shell:.8f}"
    assert rms_shell < 0.005

    # Case 3c: Signal-proportional layer_step_share when g_3 >> g_1, g_2
    g_dom3 = torch.empty((m,), device=device)
    g_dom3[: 2 * hidden_dim].fill_(0.05)
    g_dom3[2 * hidden_dim :].fill_(12.0)
    dom3_critic = _ConcaveQuadCritic(obs_dim, m, hidden_dim, g_dom3, torch.full((m,), 1.0, device=device)).to(device)
    mu_snap = [p.detach().clone() for p in actor.mus]
    ls_snap = actor.log_sigma.detach().clone()

    def _restore():
        with torch.no_grad():
            for p, s in zip(actor.mus, mu_snap):
                p.copy_(s)
            actor.log_sigma.copy_(ls_snap)

    _restore()
    pm_dom3, _ = detached_actor_update(
        actor, dom3_critic, x, obs_z, obs_o, Args(step_mode="phys", sigma_mode="kalman_1step", delta_u=0.005, c_shell=0.50)
    )
    shares = [
        float(pm_dom3["policy/layer_step_share_l1"].item()),
        float(pm_dom3["policy/layer_step_share_l2"].item()),
        float(pm_dom3["policy/layer_step_share_l3"].item()),
    ]
    assert abs(sum(shares) - 1.0) < 1e-6
    assert shares[2] > 0.85, f"Expected layer_step_share_l3 > 0.85 when g_3 >> g_1,2, got {shares}"

    # 4) Exact reward-scale invariance: Q -> 100 * Q gives identical Delta mu and sigma_new to < 1e-6!
    class _ScaledQuadCubicCritic(PlainPerceptronCritic):
        def __init__(self, obs_d: int, n_p: int, scale: float, g_v: torch.Tensor, c_v: torch.Tensor, k3_v: torch.Tensor):
            super().__init__(obs_d, n_p, actor_hidden_dim=hidden_dim)
            self._scale = float(scale)
            self.register_buffer("_g", g_v.clone())
            self.register_buffer("_c", c_v.clone())
            self.register_buffer("_k3", k3_v.clone())

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            return (self._g, self._c, self._k3)

        def q_from_state_cache(self, delta_u, state_cache):
            g_v, c_v, k3_v = state_cache
            val = (
                (g_v * delta_u).sum(dim=-1)
                - 0.5 * (c_v * delta_u.square()).sum(dim=-1)
                + (1.0 / 3.0) * (k3_v * delta_u.pow(3)).sum(dim=-1)
            )
            return self._scale * val

    g_r = torch.randn((m,), device=device) * 0.5 + 0.8
    c_r = torch.linspace(4.0, 28.0, m, device=device)
    k3_r = torch.linspace(-0.5, 0.5, m, device=device)
    crit_1x = _ScaledQuadCubicCritic(obs_dim, m, 1.0, g_r, c_r, k3_r).to(device)
    crit_100x = _ScaledQuadCubicCritic(obs_dim, m, 100.0, g_r, c_r, k3_r).to(device)

    phys_args = Args(
        step_mode="phys",
        sigma_mode="kalman_1step",
        delta_u=0.005,
        c_shell=0.50,
        shrink_clip_min=-0.10,
        shrink_clip_max=0.25,
        min_sigma=0.001,
        actor_eval_pairs=4,
        ls_pairs=2,
    )

    _restore()
    torch.manual_seed(909)
    pm_1x, _ = detached_actor_update(actor, crit_1x, x, obs_z, obs_o, phys_args)
    dmu_1x = [p.detach().clone() - s for p, s in zip(actor.mus, mu_snap)]
    sig_1x = actor.log_sigma.detach().exp().clone()

    _restore()
    torch.manual_seed(909)
    pm_100x, _ = detached_actor_update(actor, crit_100x, x, obs_z, obs_o, phys_args)
    dmu_100x = [p.detach().clone() - s for p, s in zip(actor.mus, mu_snap)]
    sig_100x = actor.log_sigma.detach().exp().clone()

    rew_dmu_err = max(float((a - b).abs().max().item()) for a, b in zip(dmu_1x, dmu_100x))
    rew_sig_err = float((sig_1x - sig_100x).abs().max().item())
    rew_shrink_err = abs(float(pm_1x["policy/shrink_mean"].item()) - float(pm_100x["policy/shrink_mean"].item()))
    assert float(pm_1x["policy/alpha_ls"].item()) == 1.0 and float(pm_100x["policy/alpha_ls"].item()) == 1.0
    assert rew_dmu_err < 1e-6, f"Reward-scale invariance Delta mu failed: {rew_dmu_err:.2e}"
    assert rew_sig_err < 1e-6, f"Reward-scale invariance sigma_new failed: {rew_sig_err:.2e}"
    assert rew_shrink_err < 1e-6, f"Reward-scale invariance shrink failed: {rew_shrink_err:.2e}"
    for mu in actor.mus:
        assert mu.grad is None

    # 5) CRN line-search backtracking & clean rejection under step_mode='phys'
    class _WallCritic(PlainPerceptronCritic):
        def __init__(self, obs_d: int, n_p: int, u_dir: torch.Tensor, wall_z: float):
            super().__init__(obs_d, n_p, actor_hidden_dim=hidden_dim)
            self.register_buffer("_u_dir", u_dir / u_dir.norm())
            self._wall_z = float(wall_z)

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            return (self._u_dir,)

        def q_from_state_cache(self, delta_u, state_cache):
            z = (delta_u * state_cache[0]).sum(dim=-1)
            return 2.0 * z - 5e3 * F.relu(z - self._wall_z).square()

    u_dir = torch.ones((m,), device=device)
    # Backtracking: wall at z=1.5 (well outside ~0.26 noise std), delta_u=0.20 -> z_step ~ 2.31 overshoots;
    # smaller alpha (0.25 or 0.125) stays safely inside the wall with positive Q gain!
    _restore()
    bt_crit = _WallCritic(obs_dim, m, u_dir, wall_z=1.5).to(device)
    pm_bt, _ = detached_actor_update(
        actor, bt_crit, x, obs_z, obs_o, Args(step_mode="phys", delta_u=0.20, c_shell=10.0, actor_eval_pairs=2, ls_pairs=1)
    )
    bt_alpha = float(pm_bt["policy/alpha_ls"].item())
    assert 0.0 < bt_alpha < 1.0, f"Expected phys CRN backtracking in (0, 1), got alpha={bt_alpha}"
    assert float(pm_bt["policy/val_gain_q"].item()) >= 0.0

    # Rejection: wall at z=1.5, delta_u=3.0 -> even alpha=0.0625 lands at z ~ 2.17 > 1.5 and overshoots!
    _restore()
    rej_crit = _WallCritic(obs_dim, m, u_dir, wall_z=1.5).to(device)
    pm_rej, _ = detached_actor_update(
        actor, rej_crit, x, obs_z, obs_o, Args(step_mode="phys", delta_u=3.0, c_shell=1000.0, actor_eval_pairs=2, ls_pairs=1)
    )
    assert float(pm_rej["policy/alpha_ls"].item()) == 0.0
    assert float(pm_rej["policy/du_step_rms"].item()) == 0.0
    for p, s in zip(actor.mus, mu_snap):
        torch.testing.assert_close(p.detach(), s, rtol=0, atol=0)
    torch.testing.assert_close(actor.log_sigma.detach(), ls_snap, rtol=0, atol=0)

    print(
        f"[PASS Test 3] h->2h_inv=(du_unit={du_unit_inv_err:.2e},du_step={du_step_inv_err_b:.2e},shrink={shrink_inv_err:.2e}) "
        f"clamp=(du={rms_delta:.4f},sh={sh_shell:.3f}) "
        f"rew100x=(dmu={rew_dmu_err:.2e},sig={rew_sig_err:.2e}) bt_alpha={bt_alpha:.4f}"
    )


def test_4_change2_kalman_1step_equilibrium_and_curv_only():
    device = _require_cuda()
    torch.manual_seed(4)

    obs_dim, hidden_dim, act_dim = 17, 64, 6
    actor = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    m = actor.num_perceptrons
    obs_z = torch.zeros(obs_dim, device=device)
    obs_o = torch.ones(obs_dim, device=device)
    x = torch.randn((1024, obs_dim), device=device)

    # Concave quadratic Q(du) = g^T du - 0.5 * sum_i c_i du_i^2 with heterogeneous (g_i, c_i) across all 134 perceptrons
    g_vec = torch.linspace(0.6, 1.6, m, device=device)
    c_vec = torch.linspace(45.0, 10.0, m, device=device)  # shrink_i ~ [0.044, 0.198], strictly inside [-0.10, 0.25]
    quad_critic = _ConcaveQuadCritic(obs_dim, m, hidden_dim, g_vec, c_vec).to(device)

    mu_snap = [p.detach().clone() for p in actor.mus]

    # Compute exact analytical fixed point sigma_i* = sqrt(step_var_sigma_i / (1 - exp(-shrink_i)))
    with torch.no_grad():
        actor.log_sigma.fill_(math.log(0.25))
        mc_ref = actor.forward_mean_detached(x)
        g_u_exact = g_vec.unsqueeze(0).expand(x.shape[0], m)
        si_ref = solve_phys_natural_step(
            mc_ref["h_augs"],
            g_u_exact,
            mc_ref["base_scale"],
            actor.layer_slices,
            mc_ref["r_layers"],
            delta_u=0.005,
            c_shell=0.50,
            layer_damp_rel=1e-3,
        )
        eta_ref = float(si_ref["eta_func"])
        du_acc_ref = eta_ref * si_ref["du_unit"]
        v_step_u_ref = du_acc_ref.square().mean(dim=0)
        r2_per_unit = torch.cat(
            [
                mc_ref["r_layers"][l].to(torch.float64).square().mean().expand(actor.layer_dims[l])
                for l in range(3)
            ]
        )
        step_var_sigma_ref = v_step_u_ref / r2_per_unit
        shrink_ref = (eta_ref * c_vec.to(torch.float64)).clamp(-0.10, 0.25)
        sigma_star = torch.sqrt(step_var_sigma_ref / (-torch.expm1(-shrink_ref))).to(torch.float32)

    # Verify analytical fixed point is strictly floor-free and spans a real heterogeneous range
    assert float(sigma_star.min().item()) > 0.005
    assert float(sigma_star.max().item()) / float(sigma_star.min().item()) > 2.0

    kalman_args = Args(
        step_mode="phys",
        sigma_mode="kalman_1step",
        delta_u=0.005,
        c_shell=0.50,
        shrink_clip_min=-0.10,
        shrink_clip_max=0.25,
        min_sigma=0.001,
        max_sigma=1.50,
        actor_eval_pairs=8,
        ls_pairs=1,
    )

    def _converge_from(init_sigma: float, n_iters: int, *, freeze_mu: bool) -> tuple[torch.Tensor, list[float]]:
        with torch.no_grad():
            for p, s in zip(actor.mus, mu_snap):
                p.copy_(s)
            actor.log_sigma.fill_(math.log(init_sigma))
        hist = [float(actor.log_sigma.detach().exp().mean().item())]
        for _ in range(n_iters):
            pm, _ = detached_actor_update(actor, quad_critic, x, obs_z, obs_o, kalman_args)
            assert float(pm["policy/alpha_ls"].item()) == 1.0
            if freeze_mu:
                with torch.no_grad():
                    for p, s in zip(actor.mus, mu_snap):
                        p.copy_(s)
            hist.append(float(actor.log_sigma.detach().exp().mean().item()))
        return actor.log_sigma.detach().exp().clone(), hist

    # 1) Converge to exact analytical sigma_i* from ABOVE (0.25) AND BELOW (0.002)
    sig_from_hi, hist_hi = _converge_from(0.25, 220, freeze_mu=True)
    sig_from_lo, hist_lo = _converge_from(0.002, 240, freeze_mu=True)

    rel_err_hi = ((sig_from_hi - sigma_star).abs() / sigma_star)
    rel_err_lo = ((sig_from_lo - sigma_star).abs() / sigma_star)
    hi_vs_lo_err = ((sig_from_hi - sig_from_lo).abs() / sigma_star)

    max_rel_hi = float(rel_err_hi.max().item())
    mean_rel_hi = float(rel_err_hi.mean().item())
    max_rel_lo = float(rel_err_lo.max().item())
    mean_rel_lo = float(rel_err_lo.mean().item())
    max_meet_err = float(hi_vs_lo_err.max().item())

    assert hist_hi[-1] < hist_hi[0] and hist_lo[-1] > hist_lo[0]
    assert float(sig_from_hi.min().item()) > 5.0 * kalman_args.min_sigma
    assert float(sig_from_lo.min().item()) > 5.0 * kalman_args.min_sigma
    assert max_rel_hi < 0.03 and mean_rel_hi < 0.01, (
        f"From-above equilibrium error too high: max={max_rel_hi:.4f}, mean={mean_rel_hi:.4f}"
    )
    assert max_rel_lo < 0.03 and mean_rel_lo < 0.01, (
        f"From-below equilibrium error too high: max={max_rel_lo:.4f}, mean={mean_rel_lo:.4f}"
    )
    assert max_meet_err < 0.03, f"Above vs below trajectories failed to meet: {max_meet_err:.4f}"

    # 2) Also verify un-frozen mu (realistic joint evolution) stays strictly floor-free from both 0.25 & 0.002
    sig_free_hi, _ = _converge_from(0.25, 80, freeze_mu=False)
    sig_free_lo, _ = _converge_from(0.002, 100, freeze_mu=False)
    assert float(sig_free_hi.min().item()) > 3.0 * kalman_args.min_sigma
    assert float(sig_free_lo.min().item()) > 3.0 * kalman_args.min_sigma

    # 3) Verify curv_only (q_u = 0) shrinks monotonically to min_sigma=0.001
    curv_args = Args(
        step_mode="phys",
        sigma_mode="curv_only",
        delta_u=0.005,
        c_shell=0.50,
        shrink_clip_min=-0.10,
        shrink_clip_max=0.25,
        min_sigma=0.001,
        max_sigma=1.50,
        actor_eval_pairs=4,
        ls_pairs=1,
    )
    with torch.no_grad():
        for p, s in zip(actor.mus, mu_snap):
            p.copy_(s)
        actor.log_sigma.fill_(math.log(0.25))
    curv_means = [float(actor.log_sigma.detach().exp().mean().item())]
    for _ in range(180):
        pm_c, _ = detached_actor_update(actor, quad_critic, x, obs_z, obs_o, curv_args)
        assert float(pm_c["policy/alpha_ls"].item()) == 1.0
        with torch.no_grad():
            for p, s in zip(actor.mus, mu_snap):
                p.copy_(s)
        curv_means.append(float(actor.log_sigma.detach().exp().mean().item()))
    sig_curv_final = actor.log_sigma.detach().exp().clone()
    assert all(curv_means[k + 1] <= curv_means[k] + 1e-7 for k in range(len(curv_means) - 1)), (
        "curv_only did not shrink monotonically!"
    )
    assert float(sig_curv_final.min().item()) <= 0.00105, (
        f"Expected curv_only to collapse to min_sigma=0.001, got min={sig_curv_final.min().item():.5f}"
    )

    # 4) Verify step_mode='kl' + sigma_mode='kalman_1step' cleanly isolates Change 2 over v4's KL step
    def _run_kl_mode(sig_mode: str, n_steps: int, seed_base: int = 444) -> torch.Tensor:
        with torch.no_grad():
            for p, s in zip(actor.mus, mu_snap):
                p.copy_(s)
            actor.log_sigma.fill_(math.log(0.05))
        a_kl = Args(
            step_mode="kl",
            sigma_mode=sig_mode,
            actor_kl_target=0.25,
            min_sigma=0.001,
            actor_eval_pairs=4,
            ls_pairs=1,
        )
        for k_i in range(n_steps):
            torch.manual_seed(seed_base + k_i)
            pm_k, _ = detached_actor_update(actor, quad_critic, x, obs_z, obs_o, a_kl)
            assert float(pm_k["policy/alpha_ls"].item()) > 0.0
            with torch.no_grad():
                for p, s in zip(actor.mus, mu_snap):
                    p.copy_(s)
        return actor.log_sigma.detach().exp().clone()

    # Exact 1-step strictly larger variance per neuron + 40-step sustained higher sigma
    sig_kl_curv_1 = _run_kl_mode("curv_only", 1)
    sig_kl_kal_1 = _run_kl_mode("kalman_1step", 1)
    assert bool((sig_kl_kal_1 > sig_kl_curv_1).all()), (
        "Expected 1-step kl+kalman_1step sigma > kl+curv_only on every perceptron"
    )
    kl_curv_mean = float(_run_kl_mode("curv_only", 40).mean().item())
    kl_kalman_mean = float(_run_kl_mode("kalman_1step", 40).mean().item())
    assert kl_kalman_mean > kl_curv_mean * 1.03, (
        f"Expected kl+kalman_1step ({kl_kalman_mean:.4f}) > kl+curv_only ({kl_curv_mean:.4f})"
    )

    print(
        f"[PASS Test 4] sigma*=[{sigma_star.min().item():.4f}..{sigma_star.max().item():.4f}] "
        f"from_0.25=(mean={mean_rel_hi:.3%},max={max_rel_hi:.3%}) "
        f"from_0.002=(mean={mean_rel_lo:.3%},max={max_rel_lo:.3%}) "
        f"curv_only_min={sig_curv_final.min().item():.4f} "
        f"kl_isolation=(curv={kl_curv_mean:.4f},kalman={kl_kalman_mean:.4f})"
    )


def _test_replay_eviction(device: torch.device) -> None:
    """Verify ring-buffer wrap-around evicts stale outlier priorities instead of propagating them."""
    buf = TrajectoryReplayBuffer(
        history_span=2, rollout_size=64, obs_dim=4, num_perceptrons=8, device=device, use_lap=True
    )
    zeros = lambda *shape: torch.zeros(shape, device=device)
    sig = torch.full((8,), 0.25, device=device)
    buf.add_rollout(zeros(64, 4), zeros(64, 4), zeros(64, 8), zeros(64, 8), zeros(64), zeros(64), zeros(64), sig)
    buf.update_priorities(torch.tensor([3], device=device), torch.tensor([10_000.0], device=device))
    assert float(buf.max_priority.item()) > 30.0

    buf.add_rollout(zeros(64, 4), zeros(64, 4), zeros(64, 8), zeros(64, 8), zeros(64), zeros(64), zeros(64), sig)
    buf.update_priorities(torch.arange(64, 128, device=device), torch.ones(64, device=device))

    buf.add_rollout(zeros(64, 4), zeros(64, 4), zeros(64, 8), zeros(64, 8), zeros(64), zeros(64), zeros(64), sig)
    assert float(buf.max_priority.item()) <= 1.0 + 1e-5
    assert float(buf.priorities[:64].max().item()) <= 1.0 + 1e-5


def _run_e2e_v5(
    *, compile_flag: bool, capture_flag: bool, device: torch.device
) -> tuple[float, dict[str, float], dict[str, float], dict[str, float]]:
    torch.manual_seed(1)
    np.random.seed(1)
    args = Args(
        env_id="HalfCheetah-v4",
        num_envs=16,
        num_steps=128,
        history_span=3,
        num_rounds=2,
        critic_batch_size=256,
        critic_updates=64,  # 32 per round x 2 rounds
        step_mode="phys",
        delta_u=0.005,
        c_shell=0.50,
        sigma_mode="kalman_1step",
        min_sigma=0.001,
        critic_rescale=True,
        critic_rescale_thresh=1.25,
        actor_eval_pairs=4,
        ls_pairs=2,
        use_lap=True,
        recency_decay=0.7071,
        compile=compile_flag,
        capture_update=capture_flag,
        env_threads=2,
        seed=1,
    )
    args.batch_size = args.num_envs * args.num_steps

    envs = make_mujoco_vector_env(
        args.env_id,
        args.num_envs,
        backend="native",
        num_threads=args.env_threads,
        max_episode_steps=64,
    )
    try:
        obs_shape = tuple(envs.single_observation_space.shape)
        obs_dim = int(np.prod(obs_shape))
        act_dim = int(np.prod(envs.single_action_space.shape))

        obs_norm = TrackingPooledObsNorm(args.num_envs, obs_shape, clip=args.obs_clip)
        actor = PerceptronActor(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=args.hidden_dim,
            action_low=envs.single_action_space.low,
            action_high=envs.single_action_space.high,
            obs_clip=args.obs_clip,
        ).to(device)
        critic = PlainPerceptronCritic(
            obs_dim=obs_dim,
            num_perceptrons=actor.num_perceptrons,
            actor_hidden_dim=args.hidden_dim,
            init_sigma_hidden=args.init_sigma_hidden,
            init_sigma_out=args.init_sigma_out,
        ).to(device)
        learner = CriticLearner(critic, actor, args, device)
        engine = TrajectoryWeightRolloutEngine(actor, args.num_envs, seed=args.seed)
        replay = TrajectoryReplayBuffer(
            history_span=args.history_span,
            rollout_size=args.batch_size,
            obs_dim=obs_dim,
            num_perceptrons=actor.num_perceptrons,
            device=device,
            use_lap=args.use_lap,
            recency_decay=args.recency_decay,
        )
        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            fields={
                "raw_obs": (obs_dim,),
                "raw_next": (obs_dim,),
                "u_exec": (actor.num_perceptrons,),
                "u_next": (actor.num_perceptrons,),
            },
        )
        env_step = make_rollout_step(envs)
        gae_fn = get_gae_fn(compiled=args.compile, mode="default", explicit_next_values=True)
        raw_obs_collector = np.empty((args.num_steps, args.num_envs, obs_dim), dtype=np.float32)
        timer = PhaseTimer()

        phase_offsets = compute_phase_offsets(args.num_envs, 64, args.seed)
        warm = run_phase_warmup(
            envs,
            obs_norm=obs_norm,
            act_fn=engine.act_normalized,
            horizon=64,
            phase_offsets=phase_offsets,
            seed=args.seed,
        )
        raw_obs_f32 = obs_norm.last_raw_obs.copy()
        global_step = warm.transitions
        engine.reset_all_weights()

        mu1_init = actor.mu_1.detach().clone()
        critic_w_init = critic.zs1.weight.detach().clone()
        logged: dict[str, float] = {}
        iter1_logged: dict[str, float] = {}
        accepted_any = False

        required_metrics = (
            "critic/td_loss",
            "critic/sigma_td",
            "critic/prefit_ev",
            "critic/zs_next_loss",
            "critic/du_next_loss",
            "critic/du_next_r2",
            "critic/q_mean",
            "critic/grad_norm",
            "critic/zsu1_wdu_rms",
            "critic/du_scale_mean",
            "critic/num_rescales",
            "credit/g_norm_l1",
            "credit/g_norm_l2",
            "credit/g_norm_l3",
            "credit/cos_l1_vs_chain",
            "credit/cos_l2_vs_chain",
            "credit/curv_l1",
            "credit/curv_l2",
            "credit/curv_l3",
            "policy/sigma_mean_l1",
            "policy/sigma_mean_l2",
            "policy/sigma_mean_l3",
            "policy/sigma_cv_l1",
            "policy/sigma_cv_l2",
            "policy/sigma_cv_l3",
            "policy/sigma_min",
            "policy/sigma_max",
            "policy/du_step_rms",
            "policy/shell_ratio",
            "policy/shrink_mean",
            "policy/layer_step_share_l1",
            "policy/layer_step_share_l2",
            "policy/layer_step_share_l3",
            "policy/action_std",
            "policy/kl_total",
            "policy/kl_mu_l1",
            "policy/kl_mu_l2",
            "policy/kl_mu_l3",
            "policy/kl_sig_l1",
            "policy/kl_sig_l2",
            "policy/kl_sig_l3",
            "policy/kl_share_l1",
            "policy/kl_share_l2",
            "policy/kl_share_l3",
            "policy/kl_share_sigma",
            "policy/val_gain_q",
            "policy/alpha_ls",
        )

        n_iters = 7
        t_iter_start = 0.0
        for it in range(1, n_iters + 1):
            if it == 2:
                torch.cuda.synchronize(device)
                t_iter_start = time.perf_counter()
                timer.reset()
            # Ensure critic_rescale triggers at least once AFTER CUDA graph capture (on iter 4)
            # even if natural sigma drift over 3 short iterations hasn't crossed 1.25x yet.
            if it == 4 and learner.num_rescales == 0:
                with torch.no_grad():
                    actor.log_sigma[:8].add_(-0.35)

            frame = obs_norm.snapshot()
            engine.set_obs_frame(*frame)
            obs_mean_t, obs_std_t = obs_norm.device_frame(device, frame)

            batch, raw_obs_f32, global_step, reset_obs_list = collect_rollout(
                env_step,
                engine,
                transfer,
                raw_obs_f32,
                args.num_steps,
                args.num_envs,
                timer=timer,
                global_step=global_step,
                raw_obs_collector=raw_obs_collector,
            )
            with timer.span("diagnostics", use_cuda=True):
                prefit_ev, action_std = compute_prefit_ev(
                    learner.critic, actor, batch, obs_mean_t, obs_std_t, args.gamma, gae_fn=gae_fn
                )
            sigma_beh = actor.log_sigma.detach().exp()
            with timer.span("rollout", use_cuda=True):
                replay.add_rollout(
                    batch.fields["raw_obs"],
                    batch.fields["raw_next"],
                    batch.fields["u_exec"],
                    batch.fields["u_next"],
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                    sigma_beh,
                )
            c_metrics, p_metrics, cr_metrics, rounds_done = run_interleaved_rounds(
                learner,
                replay,
                actor,
                batch.fields["raw_obs"].reshape(args.batch_size, obs_dim),
                obs_mean_t,
                obs_std_t,
                args,
                timer=timer,
            )
            assert rounds_done == 2
            with timer.span("update", use_cuda=True):
                engine.sync_from_actor(actor, recompute_weights=True)

            obs_norm.update_raw(raw_obs_collector)
            if reset_obs_list:
                obs_norm.update_raw(np.concatenate(reset_obs_list, axis=0))

            logged = gather_metrics(
                {**c_metrics, **p_metrics, **cr_metrics, "critic/prefit_ev": prefit_ev, "policy/action_std": action_std}
            )
            if it == 1:
                iter1_logged = dict(logged)
            for req in required_metrics:
                assert req in logged, f"Missing required metric: {req}"
            for k, v in logged.items():
                assert np.isfinite(v), f"Non-finite metric {k}={v} (compile={compile_flag})"
            assert logged["policy/du_step_rms"] <= args.delta_u + 1e-5
            assert logged["policy/shell_ratio"] <= args.c_shell + 1e-5
            if logged["policy/alpha_ls"] > 0.0:
                accepted_any = True

        torch.cuda.synchronize(device)
        steady_ms = (time.perf_counter() - t_iter_start) * 1000.0 / float(n_iters - 1)
        summary = timer.summary()
        phase_ms = {k: v["total_s"] * 1000.0 / float(n_iters - 1) for k, v in summary.items()}

        assert learner.total_critic_steps == n_iters * args.critic_updates
        assert learner.num_rescales >= 1, "Expected critic_rescale to fire under CUDA graph"
        assert (critic.zs1.weight.detach() - critic_w_init).abs().max().item() > 1e-5
        assert accepted_any and (actor.mu_1.detach() - mu1_init).abs().max().item() > 1e-6

        # Checkpoint save/load roundtrip (including rescaled const_scale & num_rescales, re-capture, cross-mode)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "checkpoint.pt")
            save_checkpoint(ckpt_path, actor, learner, obs_norm, global_step, args, reason="periodic")

            actor_re = PerceptronActor(
                obs_dim=obs_dim,
                act_dim=act_dim,
                hidden_dim=args.hidden_dim,
                action_low=envs.single_action_space.low,
                action_high=envs.single_action_space.high,
                obs_clip=args.obs_clip,
            ).to(device)
            critic_re = PlainPerceptronCritic(
                obs_dim=obs_dim,
                num_perceptrons=actor_re.num_perceptrons,
                actor_hidden_dim=args.hidden_dim,
                init_sigma_hidden=args.init_sigma_hidden,
                init_sigma_out=args.init_sigma_out,
            ).to(device)
            learner_re = CriticLearner(critic_re, actor_re, args, device)
            obs_norm_re = TrackingPooledObsNorm(args.num_envs, obs_shape, clip=args.obs_clip)

            step_re = load_checkpoint(ckpt_path, actor_re, learner_re, obs_norm_re, device)
            assert step_re == global_step
            assert learner_re.num_rescales == learner.num_rescales
            for k, v in actor.state_dict().items():
                torch.testing.assert_close(actor_re.state_dict()[k], v, rtol=0, atol=0)
            for k, v in learner.critic.state_dict().items():
                torch.testing.assert_close(learner_re.critic.state_dict()[k], v, rtol=0, atol=0)
            for k, v in learner.critic_target.state_dict().items():
                torch.testing.assert_close(learner_re.critic_target.state_dict()[k], v, rtol=0, atol=0)
            torch.testing.assert_close(learner_re.critic.const_scale, learner.critic.const_scale, rtol=0, atol=0)

            probe_obs = batch.fields["raw_obs"][0]
            m_t, s_t = obs_norm.device_frame(device)
            m_re, s_re = obs_norm_re.device_frame(device)
            torch.testing.assert_close(
                actor.act_mean(probe_obs, m_t, s_t),
                actor_re.act_mean(probe_obs, m_re, s_re),
                rtol=0,
                atol=0,
            )

            # Already-graphed reload & re-capture
            post1 = learner_re.train_iteration(replay, actor_re, m_re, s_re, num_updates=4)
            assert all(np.isfinite(v) for v in gather_metrics(post1).values())
            load_checkpoint(ckpt_path, actor_re, learner_re, obs_norm_re, device)
            assert learner_re._captured is None
            post2 = learner_re.train_iteration(replay, actor_re, m_re, s_re, num_updates=4)
            assert all(np.isfinite(v) for v in gather_metrics(post2).values())

            # Cross-mode reload (graphed -> eager)
            learner_eager = CriticLearner(
                PlainPerceptronCritic(
                    obs_dim=obs_dim,
                    num_perceptrons=actor_re.num_perceptrons,
                    actor_hidden_dim=args.hidden_dim,
                ).to(device),
                actor_re,
                Args(compile=False, capture_update=False, critic_batch_size=args.critic_batch_size),
                device,
            )
            load_checkpoint(ckpt_path, actor_re, learner_eager, obs_norm_re, device)
            post_e = learner_eager.train_iteration(replay, actor_re, m_re, s_re, num_updates=2)
            assert all(np.isfinite(v) for v in gather_metrics(post_e).values())

        transfer.close()
        return steady_ms, logged, iter1_logged, phase_ms
    finally:
        envs.close()


def _test_sigterm_graceful_checkpoint(device: torch.device) -> tuple[int, str]:
    """Verify real SIGTERM delivery during main() exits cleanly and saves valid checkpoint.pt."""
    orig_collect = pc_v5.collect_rollout
    calls = {"n": 0}

    def _sigterm_on_iter_2(*args, **kwargs):
        calls["n"] += 1
        res = orig_collect(*args, **kwargs)
        if calls["n"] == 2:
            signal.raise_signal(signal.SIGTERM)
        return res

    with tempfile.TemporaryDirectory() as tmpdir:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        pc_v5.collect_rollout = _sigterm_on_iter_2  # type: ignore[assignment]
        try:
            args = Args(
                env_id="HalfCheetah-v4",
                total_timesteps=20_000,
                num_envs=4,
                num_steps=32,
                history_span=2,
                num_rounds=2,
                critic_batch_size=32,
                critic_updates=8,
                compile=False,
                capture_update=False,
                staggered_starts=False,
                save_model=True,
                checkpoint_interval=10_000_000,
                env_threads=2,
                seed=1,
            )
            pc_v5.main(args, run_dir=tmpdir)
        finally:
            pc_v5.collect_rollout = orig_collect  # type: ignore[assignment]

        assert signal.getsignal(signal.SIGTERM) == prev_sigterm
        assert calls["n"] == 2, f"Expected SIGTERM stop on iter 2, ran {calls['n']} iters"

        ckpt_path = os.path.join(tmpdir, "checkpoint.pt")
        assert os.path.isfile(ckpt_path), "SIGTERM handler failed to write checkpoint.pt!"
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        assert payload["checkpoint_reason"] == "signal"
        saved_step = int(payload["global_step"])
        assert saved_step == 2 * 4 * 32, f"Unexpected SIGTERM saved step: {saved_step}"

        actor_eval = PerceptronActor(obs_dim=17, act_dim=6, hidden_dim=args.hidden_dim).to(device)
        actor_eval.load_state_dict(payload["actor"])
        obs_norm_eval = TrackingPooledObsNorm(1, (17,))
        obs_norm_eval.load_state_dict_np(payload["obs_norm"])
        m_t, s_t = obs_norm_eval.device_frame(device)
        det_act = actor_eval.act_mean(torch.randn((8, 17), device=device), m_t, s_t)
        assert det_act.shape == (8, 6) and torch.isfinite(det_act).all()
        return saved_step, payload["checkpoint_reason"]


def test_5_e2e_compiled_graphed_checkpoint_and_sigterm():
    device = _require_cuda()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)

    _test_replay_eviction(device)
    eager_ms, _, eager_iter1, _ = _run_e2e_v5(compile_flag=False, capture_flag=False, device=device)
    compiled_ms, compiled_metrics, comp_iter1, comp_phases = _run_e2e_v5(
        compile_flag=True, capture_flag=True, device=device
    )
    sig_step, sig_reason = _test_sigterm_graceful_checkpoint(device)

    # On iter 1 (identical rollout), eager vs compiled+graphed metrics must match tightly (< 1e-4)
    iter1_parity_keys = (
        "critic/td_loss",
        "critic/du_next_r2",
        "critic/q_mean",
        "policy/du_step_rms",
        "policy/sigma_mean_l1",
        "policy/sigma_mean_l3",
    )
    iter1_max_diff = max(abs(eager_iter1[k] - comp_iter1[k]) for k in iter1_parity_keys)
    assert iter1_max_diff < 1e-4, f"Eager vs compiled iter-1 parity diverged: {iter1_max_diff:.4e}"
    assert eager_ms < 5000.0 and compiled_ms < 5000.0

    phase_str = " ".join(
        f"{k}={comp_phases.get(k, 0.0):.1f}ms"
        for k in ("env", "rollout", "critic", "update", "diagnostics")
    )
    print(
        f"[PASS Test 5] eager={eager_ms:.1f}ms/iter compiled+graphed={compiled_ms:.1f}ms/iter "
        f"(speedup={eager_ms / max(1e-3, compiled_ms):.2f}x) [{phase_str}] "
        f"iter1_diff={iter1_max_diff:.2e} rescales={int(compiled_metrics['critic/num_rescales'])} "
        f"wdu={compiled_metrics['critic/zsu1_wdu_rms']:.3f} "
        f"du={compiled_metrics['policy/du_step_rms']:.4f} sh={compiled_metrics['policy/shell_ratio']:.2f} "
        f"sigterm=({sig_reason}@{sig_step})"
    )


def main():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    test_1_rollout_and_v4_parity()
    test_2_critic_and_change3_function_preserving_rescaling()
    test_3_change1_phys_step_math_invariances_and_clamping()
    test_4_change2_kalman_1step_equilibrium_and_curv_only()
    test_5_e2e_compiled_graphed_checkpoint_and_sigterm()
    print("ALL 5 GPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
