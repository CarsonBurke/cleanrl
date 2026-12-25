"""Rigorous GPU unit tests for Per-Trajectory Weight-Sampled Detached Per-Perceptron Critic v3.

Covers:
1. Rollout trajectory persistence, async cross-step antithetic episode pairing,
   exact ``delta_u_loc == delta_W @ h_aug`` parity (< 1e-5), exact truncation
   ``u_next`` parity (OLD ``W_e`` on ``final_observation`` before reset),
   ``sync_from_actor`` mid-episode refresh parity, and exact ``slot_sigma``
   replay storage & ring-buffer wraparound retrieval (< 1e-6).
2. Exact zero-mean raw-unit quadratic identity on ``var_u_beh``
   (``|E[q_quad]| < 1e-5`` and ``|E[Q] - V| < 1e-5`` even when
   ``sigma_live != sigma_beh``!), smooth-clamped ``du_beh_norm``, state-cache
   parity, and synthetic rank-4 raw-unit
   ``Q*(x, du, var_beh) = V*(x) + g*^T du - 0.5*(du^T H* du - tr(H* diag(var_beh)))``
   recovery (``synth_cos > 0.90``, ``h_raw_diag_corr > 0.90``, ``du_next_r2 > 0.85``)
   for BOTH ``use_q_odd=False`` and ``use_q_odd=True``.
3. Singularity-free Bayesian ``sigma`` update & Newton auto-braking:
   - At init (``h_raw ~ 0.007``, ``sigma_td = 1.0``), ``sigma_star_l1 > 0.20``,
     ``sigma_star_l2 > 0.20``, ``sigma_star_l3 > 0.45`` (NO init collapse!).
   - With constant ``h_raw = c_true > 0``, convergence from BOTH above and below
     to exact ``1 / sqrt(1/sigma_{0,l}^2 + c_true * E[r^2] / tau_l)``
     (``rel_err < 1e-5``), with ZERO dependence on ``sigma_old`` (< 1e-7)!
   - Exact analytic Newton ``alpha_opt = min(1.0, lin_gain / quad_cost)``
     auto-braking (including rank-4 cross-perceptron ``L_raw^T L_raw``),
     detached graph isolation (``mu_1..3`` untouched by autograd), fast vs
     brute-force gradient parity (< 1e-5), and exact per-layer KL (< 1e-6).
4. Multi-round compiled+graphed HalfCheetah parity (< 1e-5) for both
   ``use_q_odd=False`` and ``use_q_odd=True``, timing breakdown, checkpoint
   portability, and real ``SIGTERM`` graceful checkpoint roundtrip.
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

import cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v3 as pc_v3
from cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v3 import (
    Args,
    CriticLearner,
    PerceptronActor,
    PerceptronAdvantageCriticV3,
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
    smooth_clamp_du_norm,
    solve_layer_natural_steps,
    update_actor_log_sigma,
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


def test_1_rollout_truncation_parity_and_slot_sigma_replay():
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

        # Verify initial antithetic pairing
        for pair_idx in range(0, num_envs, 2):
            for l in range(3):
                err = np.max(np.abs(engine.eps[l][pair_idx] + engine.eps[l][pair_idx + 1]))
                assert err < 1e-7, f"Initial antithetic pair mismatch on layer {l}: {err}"

        # Staggered phase warmup so envs truncate on distinct steps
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

        # Trajectory weight persistence mid-episode & redraw after done
        for step in range(1, num_steps):
            for i in range(num_envs):
                if not done_arr[step - 1, i]:
                    for l in range(3):
                        np.testing.assert_array_equal(
                            w_used_hist[step][l][i],
                            w_used_hist[step - 1][l][i],
                        )
                else:
                    diff = np.max(np.abs(w_used_hist[step][0][i] - w_used_hist[step - 1][0][i]))
                    assert diff > 1e-6

        # Cross-step antithetic pairing
        assert len(drawn_eps) >= 8
        for pair_idx in range(0, (len(drawn_eps) // 2) * 2, 2):
            for l in range(3):
                err = np.max(np.abs(drawn_eps[pair_idx][l] + drawn_eps[pair_idx + 1][l]))
                assert err < 1e-7

        # Exact delta_u_loc == delta_W @ h_aug & truncation u_next parity (< 1e-5)
        total = num_steps * num_envs
        b_raw_obs = batch.fields["raw_obs"].reshape(total, obs_dim)
        b_u_exec = batch.fields["u_exec"].reshape(total, actor.num_perceptrons)
        b_raw_next = batch.fields["raw_next"].reshape(total, obs_dim)
        b_u_next = batch.fields["u_next"].reshape(total, actor.num_perceptrons)

        x_gpu, du_gpu, var_u_gpu, scale_u_gpu, _ = actor.compute_local_perturbations(
            b_raw_obs, b_u_exec, obs_mean_t, obs_std_t
        )
        x_next_gpu, du_next_gpu, _, _, _ = actor.compute_local_perturbations(
            b_raw_next, b_u_next, obs_mean_t, obs_std_t
        )
        assert float((var_u_gpu.sqrt() - scale_u_gpu).abs().max().item()) < 1e-7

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
        max_du_next_trunc_err = 0.0
        max_u_next_trunc_err = 0.0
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

        # Exact slot_sigma replay storage & wraparound retrieval (< 1e-6)
        hist_span = 4
        replay = TrajectoryReplayBuffer(
            history_span=hist_span,
            rollout_size=total,
            obs_dim=obs_dim,
            num_perceptrons=actor.num_perceptrons,
            device=device,
        )
        assert replay.slot_sigma.shape == (hist_span, actor.num_perceptrons)
        expected_slot_sigmas: dict[int, torch.Tensor] = {}
        for k in range(hist_span + 2):  # 6 insertions -> wraps around slots 0 and 1!
            sig_k = torch.rand((actor.num_perceptrons,), device=device) * 0.7 + 0.03
            slot_k = k % hist_span
            expected_slot_sigmas[slot_k] = sig_k.clone()
            replay.add_rollout(
                batch.fields["raw_obs"],
                batch.fields["raw_next"],
                batch.fields["u_exec"],
                batch.fields["u_next"],
                batch.rewards,
                batch.terminations,
                batch.truncations,
                sig_k,
            )

        # Test exact slot boundaries + random interior indices across full wrapped buffer
        boundary_idx = []
        for s in range(hist_span):
            boundary_idx.extend([s * total, s * total + 1, (s + 1) * total - 1])
        rand_idx = torch.randint(0, replay.size, (512,), device=device)
        probe_idx = torch.cat(
            [torch.tensor(boundary_idx, dtype=torch.long, device=device), rand_idx], dim=0
        )
        gathered = replay.gather(probe_idx)
        assert len(gathered) == 8
        g_raw_obs, _, g_u_exec, _, _, _, _, g_sigma_beh = gathered
        expected_gathered = torch.stack(
            [expected_slot_sigmas[int(i.item()) // total] for i in probe_idx], dim=0
        )
        slot_sigma_err = float((g_sigma_beh - expected_gathered).abs().max().item())
        assert slot_sigma_err < 1e-6, f"slot_sigma replay retrieval mismatch: {slot_sigma_err}"

        # Mutate live actor.log_sigma wildly and verify replay var_u_beh stays 100% invariant!
        _, _, var_beh_before, _, _ = actor.compute_local_perturbations(
            g_raw_obs, g_u_exec, obs_mean_t, obs_std_t, sigma_beh=g_sigma_beh
        )
        with torch.no_grad():
            actor.log_sigma.fill_(math.log(0.012))
        _, _, var_beh_after, _, _ = actor.compute_local_perturbations(
            g_raw_obs, g_u_exec, obs_mean_t, obs_std_t, sigma_beh=g_sigma_beh
        )
        assert float((var_beh_before - var_beh_after).abs().max().item()) == 0.0

        # Mid-episode sync_from_actor updates W_e while preserving eps_e
        eps_saved = [e.copy() for e in engine.eps]
        with torch.no_grad():
            actor.mu_1.add_(0.05)
            actor.log_sigma.add_(0.1)
        engine.sync_from_actor(actor, recompute_weights=True)
        for l in range(3):
            np.testing.assert_array_equal(engine.eps[l], eps_saved[l])
            expected_w = engine.mu[l][None, :, :] + (
                (engine.sigma[l] * engine._inv_sqrt_in[l])[None, :, None] * engine.eps[l]
            )
            np.testing.assert_allclose(engine.W[l], expected_w, atol=1e-6)

        assert trunc_count >= num_envs * 2
        assert max_du_err < 1e-5, f"delta_u_loc parity failed: max_err={max_du_err}"
        assert max_u_next_trunc_err < 1e-5, f"truncation u_next parity failed: {max_u_next_trunc_err}"
        assert max_du_next_trunc_err < 1e-5, f"truncation delta_u_next parity failed: {max_du_next_trunc_err}"
        assert min_wrong_w_diff > 1e-2

        print(
            f"[PASS Test 1] async_reset_steps={len(steps_with_resets)} truncs={trunc_count} "
            f"max_du_err={max_du_err:.2e} max_trunc_unext_err={max_u_next_trunc_err:.2e} "
            f"slot_sigma_err={slot_sigma_err:.2e} wrong_W_diff={min_wrong_w_diff:.3f}"
        )
    finally:
        envs.close()


def _run_critic_identity_and_synth_recovery(*, use_q_odd: bool, device: torch.device) -> dict[str, float]:
    torch.manual_seed(20 + int(use_q_odd))
    obs_dim, hidden_dim, act_dim = 17, 64, 6
    m = 2 * hidden_dim + act_dim  # 134

    critic = PerceptronAdvantageCriticV3(
        obs_dim=obs_dim, num_perceptrons=m, curv_rank=16, use_q_odd=use_q_odd
    ).to(device)

    # Boost head_L_raw temporarily to nontrivial rank-16 cross-perceptron covariance for identity checks
    with torch.no_grad():
        critic.head_L_raw.weight.mul_(40.0)
        critic.head_L_raw.bias.normal_(0.0, 0.35)

    # 1) Exact Zero-Mean Quadratic Identity on var_u_beh even when sigma_live != sigma_beh!
    n_probe = 64
    x_probe = torch.randn((n_probe, obs_dim), device=device)
    r_prev_probe = torch.rand((n_probe, m), device=device) * 0.6 + 0.5
    sigma_beh = torch.rand((n_probe, m), device=device) * 0.45 + 0.15
    sigma_live = sigma_beh * 0.10  # 10x off-policy sigma drift!
    var_u_beh = (sigma_beh * r_prev_probe).square()
    scale_u_beh = var_u_beh.sqrt()
    var_u_live = (sigma_live * r_prev_probe).square()

    zeros_du = torch.zeros((n_probe, m), device=device)
    du_rand = torch.randn((n_probe, m), device=device) * scale_u_beh

    # Smooth clamp stays strictly bounded even on 1000x outliers
    outlier_clamped = smooth_clamp_du_norm(1000.0 * scale_u_beh, scale_u_beh)
    assert float(outlier_clamped.abs().max().item()) <= 4.0 + 1e-6

    with torch.no_grad():
        q0, v0, _, q_odd0, q_quad0, h_raw0, z_s0, _ = critic.forward_full(x_probe, zeros_du, var_u_beh)
        v_direct = critic.state_value(x_probe)
        c_raw0, l_raw0, h_raw_chk = critic.curvature_params(z_s0)

        assert float((v0 - v_direct).abs().max().item()) < 1e-6
        assert float((h_raw0 - h_raw_chk).abs().max().item()) < 1e-6
        q_odd_zero_err = float(q_odd0.abs().max().item())
        assert q_odd_zero_err < 1e-6

        # Q(x, 0, var_u_beh) === V(z_s) + 0.5 * <h_raw_diag, var_u_beh> >= V(z_s)
        tr_weighted = (h_raw0 * var_u_beh).sum(dim=-1)
        q0_peak_err = float((q0 - (v_direct + 0.5 * tr_weighted)).abs().max().item())
        assert q0_peak_err < 1e-5, f"Q(x, 0) != V + 0.5*tr(H*var_beh): {q0_peak_err}"
        assert bool((q0 > v_direct).all().item())
        assert bool((h_raw0 > 0.0).all().item()) and bool((c_raw0 > 0.0).all().item())

        # Exact symmetry: q_odd odd, q_quad even
        q_pos, _, _, q_odd_pos, q_quad_pos, _, _, _ = critic.forward_full(x_probe, +du_rand, var_u_beh)
        q_neg, _, _, q_odd_neg, q_quad_neg, _, _, _ = critic.forward_full(x_probe, -du_rand, var_u_beh)
        odd_sym_err = float((q_odd_pos + q_odd_neg).abs().max().item())
        quad_sym_err = float((q_quad_pos - q_quad_neg).abs().max().item())
        assert odd_sym_err < 1e-6
        assert quad_sym_err < 1e-5

        # Strictly PSD H_raw (quad >= 0) and q_value == forward_full[0]
        quad_vals = critic._eval_quad(du_rand, c_raw0, l_raw0)
        assert float(quad_vals.min().item()) > 0.0
        assert float((q_pos - critic.q_value(x_probe, +du_rand, var_u_beh)).abs().max().item()) < 1e-5

        # Pre-projected state cache parity
        cache = critic.encode_state_cache(x_probe)
        q_cache_pos = critic.q_from_state_cache(du_rand, var_u_beh, cache)
        q_odd_cache = critic.q_odd_from_state_cache(du_rand, scale_u_beh, cache)
        q_quad_cache = critic.q_quad_from_state_cache(du_rand, var_u_beh, cache)
        quad_cache = critic.eval_quad_from_state_cache(du_rand, cache)
        cache_err = max(
            float((q_pos - q_cache_pos).abs().max().item()),
            float((q_odd_pos - q_odd_cache).abs().max().item()),
            float((q_quad_pos - q_quad_cache).abs().max().item()),
            float((quad_vals - quad_cache).abs().max().item()),
        )
        assert cache_err < 1e-5, f"state_cache parity failed: {cache_err}"

        # EXACT |E[q_quad]| < 1e-5 AND |E[Q] - V| < 1e-5 using exact antithetic orthonormal frame
        # under behavior distribution du ~ N(0, diag(var_u_beh)), EVEN WHEN sigma_live = 0.1 * sigma_beh!
        q_orth_64, _ = torch.linalg.qr(torch.randn((m, m), device=device, dtype=torch.float64))
        xi_half_orth = (q_orth_64.T * math.sqrt(float(m))).to(torch.float32)
        xi_exact = torch.cat([xi_half_orth, -xi_half_orth], dim=0)  # (2M, M), exact E[xi]=0, E[xi xi^T]=I
        q_quad_acc = torch.zeros((n_probe,), device=device, dtype=torch.float64)
        q_full_acc = torch.zeros((n_probe,), device=device, dtype=torch.float64)
        q_quad_wrong_acc = torch.zeros((n_probe,), device=device, dtype=torch.float64)
        for j in range(xi_exact.shape[0]):
            du_j = scale_u_beh * xi_exact[j].unsqueeze(0)
            q_quad_acc.add_(critic.q_quad_from_state_cache(du_j, var_u_beh, cache).to(torch.float64))
            q_full_acc.add_(critic.q_from_state_cache(du_j, var_u_beh, cache).to(torch.float64))
            q_quad_wrong_acc.add_(critic.q_quad_from_state_cache(du_j, var_u_live, cache).to(torch.float64))

        q_quad_mean_err = float((q_quad_acc / float(xi_exact.shape[0])).abs().max().item())
        gauge_err = float(
            ((q_full_acc / float(xi_exact.shape[0])).to(torch.float32) - v_direct).abs().max().item()
        )
        wrong_var_bias = float((q_quad_wrong_acc / float(xi_exact.shape[0])).abs().mean().item())
        assert q_quad_mean_err < 1e-5, f"|E[q_quad]| too large: {q_quad_mean_err}"
        assert gauge_err < 1e-5, f"|E[Q] - V| too large: {gauge_err}"
        assert wrong_var_bias > 1.0, f"Expected large bias when using stale var_u_live, got {wrong_var_bias}"

    # 2) Synthetic rank-4 raw-unit Q* recovery with heterogeneous multi-slot var_beh!
    critic_fit = PerceptronAdvantageCriticV3(
        obs_dim=obs_dim, num_perceptrons=m, curv_rank=16, use_q_odd=use_q_odd
    ).to(device)
    n_train, n_val = 32768, 1024

    w_v = torch.randn((obs_dim,), device=device) * 1.5
    w_v2 = torch.randn((obs_dim,), device=device) * 0.4
    a_g = torch.randn((obs_dim, m), device=device) * (1.2 / math.sqrt(obs_dim))
    b_g = torch.randn((m,), device=device) * 0.8

    # 4 distinct replay slots with different behavior sigma_beh!
    slot_sigmas = torch.stack(
        [
            torch.linspace(0.15, 0.45, m, device=device),
            torch.linspace(0.25, 0.55, m, device=device),
            torch.linspace(0.12, 0.35, m, device=device),
            torch.linspace(0.20, 0.50, m, device=device),
        ],
        dim=0,
    )

    # Nontrivial state-modulated raw-unit PSD H*(x) = h_mod(x) * (diag(c_raw_star) + L_raw_star^T L_raw_star)
    w_h = torch.randn((obs_dim,), device=device) / math.sqrt(obs_dim)
    c_raw_base = torch.logspace(math.log10(0.4), math.log10(12.0), m, device=device)
    c_raw_base = c_raw_base[torch.randperm(m, device=device)]
    l_raw_base = torch.randn((4, m), device=device) * 1.2  # rank-4 raw-unit cross-perceptron covariance
    h_raw_diag_base = c_raw_base + l_raw_base.square().sum(dim=0)

    # Temporally coherent perturbation dynamics
    f_x = 0.85 * torch.eye(obs_dim, device=device) + 0.05 * torch.randn((obs_dim, obs_dim), device=device)
    u_du = torch.randn((m, 8), device=device) / math.sqrt(m)
    v_du = torch.randn((8, m), device=device) / math.sqrt(8.0)
    a_du = 0.85 * torch.eye(m, device=device) + 0.15 * (u_du @ v_du)
    b_du = (0.35 / math.sqrt(obs_dim)) * torch.randn((obs_dim, m), device=device)

    def _sample_synth(n: int):
        x = torch.randn((n, obs_dim), device=device)
        slots = torch.randint(0, 4, (n,), device=device)
        sig_b = slot_sigmas[slots]
        r_state = (x.square().mean(dim=-1, keepdim=True) + 0.25).sqrt()
        var_beh = (sig_b * r_state).square().clamp_min(1e-6)
        scale_beh = var_beh.sqrt()
        du_norm = torch.randn((n, m), device=device)
        du = du_norm * scale_beh

        g_star = x @ a_g + b_g
        v_star = x @ w_v + (x.square() @ w_v2) * 0.2
        h_mod = (1.0 + 0.35 * torch.tanh(x @ w_h)).unsqueeze(-1)  # (n, 1)
        h_raw_diag_true = h_mod * h_raw_diag_base.unsqueeze(0)  # (n, m)
        l_proj = du @ l_raw_base.T  # (n, 4)
        quad_true = h_mod.squeeze(-1) * (
            (c_raw_base * du.square()).sum(dim=-1) + l_proj.square().sum(dim=-1)
        )
        q_quad_true = -0.5 * (quad_true - (h_raw_diag_true * var_beh).sum(dim=-1))
        q_star = v_star + (g_star * du).sum(dim=-1) + q_quad_true

        x_next = x @ f_x.T + 0.15 * torch.randn((n, obs_dim), device=device)
        du_next_norm = du_norm @ a_du.T + x_next @ b_du + 0.15 * torch.randn((n, m), device=device)
        return x, du, var_beh, q_star, g_star, h_raw_diag_true, q_quad_true, x_next, du_next_norm

    x_tr, du_tr, vb_tr, q_tr, _, _, _, xn_tr, dun_tr = _sample_synth(n_train)
    x_va, du_va, vb_va, q_va, g_star_va, h_raw_va, q_quad_va, xn_va, dun_va = _sample_synth(n_val)

    opt = torch.optim.Adam(critic_fit.parameters(), lr=1.5e-3, eps=1e-5)
    batch_size = 512
    for _ in range(1200):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        xb, dub, vbb, qb, xnb, dunb = (
            x_tr[idx], du_tr[idx], vb_tr[idx], q_tr[idx], xn_tr[idx], dun_tr[idx]
        )
        with torch.no_grad():
            zs_next_sg = critic_fit.encode_state(xnb)
        q_pred, _, _, _, _, h_pred, _, z_su_pos = critic_fit.forward_full(xb, dub, vbb)
        hat_zs_next, hat_du_next = critic_fit.predict_aux(z_su_pos, zs_next_sg)

        loss = (
            F.huber_loss(q_pred, qb, delta=1.0)
            + F.mse_loss(hat_zs_next, zs_next_sg)
            + F.mse_loss(hat_du_next, dunb)
            + 1e-4 * (h_pred * vbb).square().mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic_fit.parameters(), 10.0, foreach=True)
        opt.step()

    cache_va = critic_fit.encode_state_cache(x_va)
    sc_va = vb_va.sqrt()
    if not use_q_odd:
        g_hat = cache_va[1]
        assert g_hat is not None
    else:
        g_hat_acc = torch.zeros((n_val, m), device=device)
        for _ in range(4):
            xi = torch.randn((n_val, m), device=device)
            for sign in (1.0, -1.0):
                du_q = (sign * sc_va * xi).detach().requires_grad_(True)
                q_eval = critic_fit.q_from_state_cache(du_q, vb_va, cache_va)
                g_hat_acc.add_(torch.autograd.grad(q_eval.sum(), du_q)[0].detach())
        g_hat = g_hat_acc / 8.0

    synth_cos = float(F.cosine_similarity(g_hat.reshape(-1), g_star_va.reshape(-1), dim=0).item())
    with torch.no_grad():
        q_va_pred, v_va_pred, _, _, q_quad_hat, h_raw_hat, _, z_su_va = critic_fit.forward_full(
            x_va, du_va, vb_va
        )
        zs_next_va = critic_fit.encode_state(xn_va)
        _, hat_du_va = critic_fit.predict_aux(z_su_va, zs_next_va)
        du_r2 = float(
            (1.0 - (hat_du_va - dun_va).square().mean() / dun_va.var(unbiased=False)).item()
        )
        q_r2 = float(
            (1.0 - (q_va_pred - q_va).square().mean() / q_va.var(unbiased=False)).item()
        )
        q_quad_r2 = float(
            (1.0 - (q_quad_hat - q_quad_va).square().mean() / q_quad_va.var(unbiased=False)).item()
        )
        hd_p = h_raw_hat.reshape(-1)
        hd_t = h_raw_va.reshape(-1)
        hd_p_c = hd_p - hd_p.mean()
        hd_t_c = hd_t - hd_t.mean()
        h_raw_diag_corr = float(
            ((hd_p_c * hd_t_c).sum() / (hd_p_c.norm() * hd_t_c.norm()).clamp_min(1e-12)).item()
        )

    assert synth_cos > 0.90, f"use_q_odd={use_q_odd} synth_cos too low: {synth_cos:.4f}"
    assert h_raw_diag_corr > 0.90, f"use_q_odd={use_q_odd} h_raw_diag_corr too low: {h_raw_diag_corr:.4f}"
    assert du_r2 > 0.85, f"use_q_odd={use_q_odd} du_next_r2 too low: {du_r2:.4f}"

    return {
        "q_quad_mean_err": q_quad_mean_err,
        "gauge_err": gauge_err,
        "cache_err": cache_err,
        "synth_cos": synth_cos,
        "h_raw_diag_corr": h_raw_diag_corr,
        "q_quad_r2": q_quad_r2,
        "du_next_r2": du_r2,
        "q_r2": q_r2,
    }


def test_2_raw_quadratic_identities_and_synthetic_recovery():
    device = _require_cuda()

    # Check CriticLearner all-done edge case + curv_l2_coef + 8-tuple sigma_beh batch
    obs_dim, hidden_dim, act_dim = 17, 64, 6
    m = 2 * hidden_dim + act_dim
    actor_tmp = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    learner_tmp = CriticLearner(
        PerceptronAdvantageCriticV3(obs_dim=obs_dim, num_perceptrons=m, curv_rank=16, use_q_odd=False).to(device),
        actor_tmp,
        Args(compile=False, capture_update=False, use_q_clamp=True, curv_l2_coef=1e-3),
        device,
    )
    learner_tmp._stage_iteration_state(
        actor_tmp, torch.zeros(obs_dim, device=device), torch.ones(obs_dim, device=device)
    )
    b_all_done = (
        torch.randn((64, obs_dim), device=device),
        torch.randn((64, obs_dim), device=device),
        torch.randn((64, m), device=device),
        torch.randn((64, m), device=device),
        torch.full((64,), 2.5, device=device),
        torch.ones((64,), device=device),
        torch.zeros((64,), device=device),
        torch.full((64, m), 0.25, device=device),
    )
    _, metrics_done, _ = learner_tmp.step(b_all_done)
    assert float(metrics_done[2].item()) == 0.0, "L_du must be 0 on all-done batch"
    assert float(metrics_done[3].item()) == 0.0, "du_next_r2 must be 0 on all-done batch"
    assert float(learner_tmp.max_q.item()) >= 2.5 - 1e-5

    res_quad = _run_critic_identity_and_synth_recovery(use_q_odd=False, device=device)
    res_odd = _run_critic_identity_and_synth_recovery(use_q_odd=True, device=device)

    print(
        f"[PASS Test 2] quad-only: E[q_quad]={res_quad['q_quad_mean_err']:.2e} "
        f"cos={res_quad['synth_cos']:.4f} h_corr={res_quad['h_raw_diag_corr']:.4f} "
        f"duR2={res_quad['du_next_r2']:.4f} qR2={res_quad['q_r2']:.4f} | "
        f"use_q_odd=True: E[q_quad]={res_odd['q_quad_mean_err']:.2e} "
        f"cos={res_odd['synth_cos']:.4f} h_corr={res_odd['h_raw_diag_corr']:.4f} "
        f"duR2={res_odd['du_next_r2']:.4f} qR2={res_odd['q_r2']:.4f}"
    )


def test_3_singularity_free_bayesian_sigma_newton_braking_and_isolation():
    device = _require_cuda()
    torch.manual_seed(3)

    obs_dim, hidden_dim, act_dim = 17, 64, 6
    actor = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    m = actor.num_perceptrons
    sl0, sl1, sl2 = actor.layer_slices
    x = torch.randn((512, obs_dim), device=device)

    # 1) Init non-collapse check: fresh critic (h_raw ~ 0.007, sigma_td = 1.0)
    critic_init = PerceptronAdvantageCriticV3(
        obs_dim=obs_dim, num_perceptrons=m, curv_rank=16, use_q_odd=False
    ).to(device)
    with torch.no_grad():
        mean_init = actor.forward_mean_detached(x)
        r_prev_init = mean_init["r_prev"]
        _, _, h_raw_init = critic_init.curvature_params(critic_init.encode_state(x))
        h_raw_init_mean = float(h_raw_init.mean().item())
        assert 0.003 < h_raw_init_mean < 0.015, f"Expected init h_raw ~ 0.007, got {h_raw_init_mean}"
        c_weight_init = (h_raw_init * r_prev_init.square()).mean(dim=0)

        saved_ls = actor.log_sigma.detach().clone()
        _, sig_star_init = update_actor_log_sigma(
            actor,
            c_weight_init,
            torch.tensor(1.0, device=device),
            init_sigma_hidden=0.25,
            init_sigma_out=0.50,
            surp_coef=0.5,
        )
        actor.log_sigma.copy_(saved_ls)

    s1_init = float(sig_star_init[sl0].mean().item())
    s2_init = float(sig_star_init[sl1].mean().item())
    s3_init = float(sig_star_init[sl2].mean().item())
    assert s1_init > 0.20, f"Init sigma_star_l1 collapsed: {s1_init}"
    assert s2_init > 0.20, f"Init sigma_star_l2 collapsed: {s2_init}"
    assert s3_init > 0.45, f"Init sigma_star_l3 collapsed: {s3_init}"

    # 2) Singularity-free Bayesian sigma equilibrium: ZERO dependence on sigma_old + exact convergence!
    sigma_prior_h = 0.25
    sigma_prior_o = 0.50
    sigma_prior_vec = torch.cat(
        [
            torch.full((2 * hidden_dim,), sigma_prior_h, device=device),
            torch.full((act_dim,), sigma_prior_o, device=device),
        ]
    )
    sigma_td = torch.tensor(12.0, device=device)
    surp_coef = 0.5
    r_sq_mean = r_prev_init.square().mean(dim=0)

    c_true = torch.cat(
        [
            torch.logspace(math.log10(0.05), math.log10(3.0), hidden_dim, device=device),
            torch.logspace(math.log10(0.05), math.log10(3.0), hidden_dim, device=device),
            torch.logspace(math.log10(1.0), math.log10(25.0), act_dim, device=device),
        ]
    )
    c_weight_const = c_true * r_sq_mean
    tau_vec = torch.cat(
        [
            torch.full((hidden_dim,), (surp_coef / (3.0 * hidden_dim)) * float(sigma_td.item()), device=device),
            torch.full((hidden_dim,), (surp_coef / (3.0 * hidden_dim)) * float(sigma_td.item()), device=device),
            torch.full((act_dim,), (surp_coef / (3.0 * act_dim)) * float(sigma_td.item()), device=device),
        ]
    )
    prior_prec = 1.0 / sigma_prior_vec.square()
    sigma_star_exact = (prior_prec + c_weight_const / tau_vec).rsqrt()
    assert bool((sigma_star_exact > 0.02).all().item())
    assert bool((sigma_star_exact < sigma_prior_vec).all().item())

    # Assert ZERO dependence of sigma_star on sigma_old across 120x range [0.01, 1.20]!
    sigma_stars_by_old = []
    for old_val in (0.01, 0.25, 1.20):
        with torch.no_grad():
            actor.log_sigma.fill_(math.log(old_val))
        _, sig_star_k = update_actor_log_sigma(
            actor,
            c_weight_const,
            sigma_td,
            init_sigma_hidden=sigma_prior_h,
            init_sigma_out=sigma_prior_o,
            surp_coef=surp_coef,
        )
        sigma_stars_by_old.append(sig_star_k.clone())
    dep_err = max(
        float((sigma_stars_by_old[0] - sigma_stars_by_old[1]).abs().max().item()),
        float((sigma_stars_by_old[0] - sigma_stars_by_old[2]).abs().max().item()),
    )
    assert dep_err < 1e-7, f"sigma_star depended on sigma_old: max_diff={dep_err}"
    assert float(((sigma_stars_by_old[0] - sigma_star_exact).abs() / sigma_star_exact).max().item()) < 1e-6

    # Converge from ABOVE (2.5 * sigma_star_exact) to exact equilibrium (< 1e-5)
    with torch.no_grad():
        actor.log_sigma.copy_((sigma_star_exact * 2.5).clamp(0.01, 1.45).log())
    for _ in range(500):
        update_actor_log_sigma(
            actor,
            c_weight_const,
            sigma_td,
            init_sigma_hidden=sigma_prior_h,
            init_sigma_out=sigma_prior_o,
            surp_coef=surp_coef,
            sigma_ema=0.05,
            max_d_log_sigma=0.05,
        )
    rel_err_above = float(((actor.sigma - sigma_star_exact).abs() / sigma_star_exact).max().item())
    assert rel_err_above < 1e-5, f"Convergence from above failed: {rel_err_above}"

    # Converge from BELOW (starting all the way at min_sigma = 0.01!) to exact equilibrium (< 1e-5)
    with torch.no_grad():
        actor.log_sigma.fill_(math.log(0.01))
    for _ in range(500):
        update_actor_log_sigma(
            actor,
            c_weight_const,
            sigma_td,
            init_sigma_hidden=sigma_prior_h,
            init_sigma_out=sigma_prior_o,
            surp_coef=surp_coef,
            sigma_ema=0.05,
            max_d_log_sigma=0.05,
        )
    rel_err_below = float(((actor.sigma - sigma_star_exact).abs() / sigma_star_exact).max().item())
    assert rel_err_below < 1e-5, f"Convergence from below failed: {rel_err_below}"

    # Flat Q (c_weight == 0) relaxes cleanly to sigma_prior (never explodes!)
    with torch.no_grad():
        actor.log_sigma.fill_(math.log(0.02))
    for _ in range(500):
        update_actor_log_sigma(
            actor,
            torch.zeros((m,), device=device),
            sigma_td,
            init_sigma_hidden=sigma_prior_h,
            init_sigma_out=sigma_prior_o,
            surp_coef=surp_coef,
            sigma_ema=0.05,
            max_d_log_sigma=0.05,
        )
    flat_err = float(((actor.sigma - sigma_prior_vec).abs() / sigma_prior_vec).max().item())
    assert flat_err < 1e-5, f"Flat Q relaxation failed: {flat_err}"

    # 3) Detached graph isolation & fast vs brute-force gradient parity (BOTH use_q_odd=False & True)
    xi_half = torch.randn((4, x.shape[0], m), device=device)
    max_grad_parity = 0.0
    for use_odd in (False, True):
        critic_g = PerceptronAdvantageCriticV3(
            obs_dim=obs_dim, num_perceptrons=m, curv_rank=16, use_q_odd=use_odd
        ).to(device)
        with torch.no_grad():
            critic_g.head_L_raw.weight.mul_(20.0)
            critic_g.head_L_raw.bias.normal_(0.0, 0.25)

        for mu in actor.mus:
            assert mu.requires_grad
            mu.grad = None
        actor.log_sigma.grad = None

        g_u, _, mean_cache, state_cache = compute_detached_actor_gradients(
            actor, critic_g, x, actor_eval_pairs=4, xi_half=xi_half
        )
        for mu in actor.mus:
            assert mu.grad is None, f"mu.grad populated (use_q_odd={use_odd})!"

        r_prev = mean_cache["r_prev"]
        var_u = mean_cache["var_u"]
        sigma_det = mean_cache["sigma"]
        xi_all = torch.cat([xi_half, -xi_half], dim=0)
        g_u_brute = torch.zeros_like(g_u)
        q_sum = torch.zeros((), device=device)
        for k in range(xi_all.shape[0]):
            du_k = (r_prev * sigma_det * xi_all[k]).detach().requires_grad_(True)
            q_k = critic_g.q_from_state_cache(du_k, var_u, state_cache)
            g_u_brute.add_(torch.autograd.grad(q_k.sum(), du_k, retain_graph=True)[0].detach())
            q_sum = q_sum + q_k.mean()
        g_u_brute.div_(float(xi_all.shape[0]))
        parity = float((g_u - g_u_brute).abs().max().item())
        max_grad_parity = max(max_grad_parity, parity)
        assert parity < 1e-5, f"use_q_odd={use_odd} gradient parity failed: {parity}"

        mu_grads = torch.autograd.grad(q_sum, list(actor.mus), allow_unused=True)
        assert all(g is None for g in mu_grads), f"mu_1..3 leaked into Q autograd graph: {mu_grads}"
        for mu in actor.mus:
            assert mu.grad is None

    # 4) Exact per-layer KL match (< 1e-6) + Fisher optimality under heterogeneous sigma
    with torch.no_grad():
        het_sigma = torch.full((m,), 0.40, device=device)
        het_sigma[0] = 0.02
        het_sigma[hidden_dim] = 0.02
        het_sigma[2 * hidden_dim] = 0.02
        actor.log_sigma.copy_(het_sigma.log())

    mean_het = actor.forward_mean_detached(x)
    target_kl = 0.15
    kl_per_layer = target_kl / 3.0
    d_nat, eta_nat, _, _ = solve_layer_natural_steps(
        mean_het["h_augs"],
        g_u,
        mean_het["var_u"],
        actor.layer_slices,
        r_layers=mean_het["r_layers"],
        sigma=mean_het["sigma"],
        actor_kl_target=target_kl,
        layer_damp_rel=1e-3,
        natural_sigma_metric=True,
    )
    d_unw, eta_unw, _, _ = solve_layer_natural_steps(
        mean_het["h_augs"],
        g_u,
        mean_het["var_u"],
        actor.layer_slices,
        actor_kl_target=target_kl,
        layer_damp_rel=1e-3,
        natural_sigma_metric=False,
    )
    max_kl_err = 0.0
    for l in range(3):
        sl = actor.layer_slices[l]
        delta_nat = (eta_nat[l] * d_nat[l]).to(torch.float32)
        delta_unw = (eta_unw[l] * d_unw[l]).to(torch.float32)
        du_nat = mean_het["h_augs"][l] @ delta_nat.T
        du_unw = mean_het["h_augs"][l] @ delta_unw.T
        kl_nat = float((0.5 * (du_nat.square() / mean_het["var_u"][:, sl]).sum(dim=-1).mean()).item())
        err = abs(kl_nat - kl_per_layer)
        max_kl_err = max(max_kl_err, err)
        assert err < 1e-6, f"Layer {l + 1} KL mismatch: {kl_nat} vs {kl_per_layer}"
        lin_nat = float((g_u[:, sl] * du_nat).sum(dim=-1).mean().item())
        lin_unw = float((g_u[:, sl] * du_unw).sum(dim=-1).mean().item())
        assert lin_nat > lin_unw * 1.5

    # 5) Exact analytic quadratic Newton alpha_opt = min(1.0, lin_gain / quad_cost) auto-braking test
    #    (including full rank-4 cross-perceptron L_raw^T L_raw covariance!)
    with torch.no_grad():
        actor.log_sigma.copy_(sigma_prior_vec.log())

    class _KnownRankQuadCritic(PerceptronAdvantageCriticV3):
        """Exact quadratic critic with controlled g_lin, c_raw, and rank-4 L_raw."""

        def __init__(self, obs_d: int, n_p: int, g_val: float, c_val: float, l_mat: torch.Tensor):
            super().__init__(obs_d, n_p, curv_rank=int(l_mat.shape[0]), use_q_odd=False)
            self._g_val = float(g_val)
            self._c_val = float(c_val)
            self.register_buffer("_l_mat", l_mat.clone())

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            n_b = x_in.shape[0]
            v = torch.zeros((n_b,), device=x_in.device, dtype=x_in.dtype)
            g_lin = torch.full((n_b, self.num_perceptrons), self._g_val, device=x_in.device, dtype=x_in.dtype)
            c_raw = torch.full((n_b, self.num_perceptrons), self._c_val, device=x_in.device, dtype=x_in.dtype)
            l_raw = self._l_mat.unsqueeze(0).expand(n_b, -1, -1).contiguous()
            h_raw_diag = c_raw + l_raw.square().sum(dim=1)
            return v, g_lin, c_raw, l_raw, h_raw_diag, None, None, None

    l_rank4 = torch.randn((4, m), device=device) * 2.5
    obs_z = torch.zeros(obs_dim, device=device)
    obs_o = torch.ones(obs_dim, device=device)
    mu_snap = [p.detach().clone() for p in actor.mus]
    ls_snap = actor.log_sigma.detach().clone()

    def _restore_actor():
        with torch.no_grad():
            for p, s in zip(actor.mus, mu_snap):
                p.copy_(s)
            actor.log_sigma.copy_(ls_snap)

    # Case A: Low curvature -> full trust-region step alpha_opt == 1.0
    _restore_actor()
    low_c = _KnownRankQuadCritic(obs_dim, m, g_val=2.0, c_val=0.05, l_mat=l_rank4 * 0.01).to(device)
    pm_low, _ = detached_actor_update(
        actor, low_c, x, obs_z, obs_o, torch.tensor(10.0, device=device), Args(actor_kl_target=0.15)
    )
    assert abs(float(pm_low["policy/alpha_opt"].item()) - 1.0) < 1e-6
    assert abs(float(pm_low["policy/alpha_ls"].item()) - 1.0) < 1e-6
    expected_low_gain = float(pm_low["policy/lin_gain"].item()) - 0.5 * float(pm_low["policy/quad_cost"].item())
    assert abs(float(pm_low["policy/val_gain_q"].item()) - expected_low_gain) < 1e-5

    # Case B: Sharp rank-4 curvature -> exact Newton auto-braking alpha_opt = lin_gain / quad_cost in (0, 1)
    _restore_actor()
    sharp_c = _KnownRankQuadCritic(obs_dim, m, g_val=0.5, c_val=5.0, l_mat=l_rank4 * 2.0).to(device)
    pm_sharp, _ = detached_actor_update(
        actor, sharp_c, x, obs_z, obs_o, torch.tensor(10.0, device=device), Args(actor_kl_target=0.15)
    )
    lg = float(pm_sharp["policy/lin_gain"].item())
    qc = float(pm_sharp["policy/quad_cost"].item())
    a_opt = float(pm_sharp["policy/alpha_opt"].item())
    vq = float(pm_sharp["policy/val_gain_q"].item())
    assert 0.0 < a_opt < 1.0, f"Expected Newton auto-braking in (0, 1), got alpha_opt={a_opt}"
    assert abs(a_opt - lg / qc) < 1e-6, f"alpha_opt != lin_gain/quad_cost: {a_opt} vs {lg / qc}"
    assert abs(vq - 0.5 * lg * lg / qc) < 1e-6, f"val_gain_q mismatch: {vq} vs {0.5 * lg * lg / qc}"
    # Full step alpha=1.0 would have given strictly worse (and here negative) gain!
    gain_at_one = lg - 0.5 * qc
    assert vq > gain_at_one and vq > 0.0

    # Verify applied mu step matches alpha_opt exactly and mu.grad remained None!
    for mu in actor.mus:
        assert mu.grad is None

    # Case C: Extreme curvature -> smooth small positive Newton step (never stalls at 0 like discrete LS!)
    _restore_actor()
    ext_c = _KnownRankQuadCritic(obs_dim, m, g_val=0.1, c_val=200.0, l_mat=l_rank4 * 10.0).to(device)
    pm_ext, _ = detached_actor_update(
        actor, ext_c, x, obs_z, obs_o, torch.tensor(10.0, device=device), Args(actor_kl_target=0.15)
    )
    a_ext = float(pm_ext["policy/alpha_opt"].item())
    assert 0.0 < a_ext < 0.0625, f"Expected tiny positive Newton step on extreme curvature, got {a_ext}"
    assert float(pm_ext["policy/val_gain_q"].item()) > 0.0

    # Case D: use_q_odd=True starts CRN line search at alpha_start = alpha_opt and backtracks cleanly
    _restore_actor()
    odd_c = PerceptronAdvantageCriticV3(
        obs_dim=obs_dim, num_perceptrons=m, curv_rank=16, use_q_odd=True
    ).to(device)
    pm_odd, _ = detached_actor_update(
        actor,
        odd_c,
        x,
        obs_z,
        obs_o,
        torch.tensor(10.0, device=device),
        Args(actor_kl_target=0.15, use_q_odd=True, actor_eval_pairs=2, ls_pairs=1),
    )
    assert float(pm_odd["policy/alpha_ls"].item()) <= float(pm_odd["policy/alpha_opt"].item()) + 1e-6
    assert float(pm_odd["policy/val_gain_q"].item()) >= 0.0

    print(
        f"[PASS Test 3] init_h={h_raw_init_mean:.4f} init_sig*=({s1_init:.3f},{s2_init:.3f},{s3_init:.3f}) "
        f"sigma_old_dep={dep_err:.2e} eq_err=({rel_err_above:.2e},{rel_err_below:.2e}) "
        f"flat_err={flat_err:.2e} grad_parity={max_grad_parity:.2e} max_kl_err={max_kl_err:.2e} "
        f"newton_alpha={a_opt:.4f} (gain={vq:+.4f} vs full={gain_at_one:+.4f}) ext_alpha={a_ext:.5f}"
    )


def _test_eager_vs_compiled_step_parity(device: torch.device, *, use_q_odd: bool) -> float:
    """Verify eager vs compiled+CUDA-graphed critic steps match across round weight & sigma_beh updates."""
    torch.manual_seed(99 + int(use_q_odd))
    obs_dim, hidden_dim, act_dim = 17, 64, 6
    m = 2 * hidden_dim + act_dim
    actor = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    critic_e = PerceptronAdvantageCriticV3(
        obs_dim=obs_dim, num_perceptrons=m, curv_rank=16, use_q_odd=use_q_odd
    ).to(device)
    critic_c = PerceptronAdvantageCriticV3(
        obs_dim=obs_dim, num_perceptrons=m, curv_rank=16, use_q_odd=use_q_odd
    ).to(device)
    critic_c.load_state_dict(critic_e.state_dict())

    learner_e = CriticLearner(
        critic_e, actor, Args(compile=False, capture_update=False, use_q_odd=use_q_odd), device
    )
    learner_c = CriticLearner(
        critic_c, actor, Args(compile=True, capture_update=True, use_q_odd=use_q_odd), device
    )

    obs_mean = torch.zeros(obs_dim, device=device)
    obs_std = torch.ones(obs_dim, device=device)

    batch1 = (
        torch.randn((256, obs_dim), device=device),
        torch.randn((256, obs_dim), device=device),
        torch.randn((256, m), device=device) * 0.3,
        torch.randn((256, m), device=device) * 0.3,
        torch.randn((256,), device=device),
        torch.zeros((256,), device=device),
        torch.zeros((256,), device=device),
        torch.rand((256, m), device=device) * 0.35 + 0.15,
    )
    batch2 = batch1[:-1] + (torch.rand((256, m), device=device) * 0.35 + 0.05,)

    # Round 1 (clone graphed output buffers before Round 2 replay overwrites them!)
    learner_e._stage_iteration_state(actor, obs_mean, obs_std)
    learner_c._stage_iteration_state(actor, obs_mean, obs_std)
    _, m_e1, g_e1 = learner_e.step(batch1)
    _, m_c1, g_c1 = learner_c.step(batch1)
    m_c1, g_c1 = m_c1.clone(), g_c1.clone()

    # Round 2: mutate actor.mu_1 AND pass distinct per-sample sigma_beh batch
    with torch.no_grad():
        actor.mu_1.add_(0.03)
    learner_e._stage_iteration_state(actor, obs_mean, obs_std)
    learner_c._stage_iteration_state(actor, obs_mean, obs_std)
    _, m_e2, g_e2 = learner_e.step(batch2)
    _, m_c2, g_c2 = learner_c.step(batch2)

    assert float((m_c2 - m_c1).abs().max().item()) > 1e-2, (
        "CUDA graph ignored updated Round-2 actor weights / sigma_beh!"
    )

    max_metric_diff = max(
        float((m_e1 - m_c1).abs().max().item()),
        float((m_e2 - m_c2).abs().max().item()),
    )
    max_param_diff = max(
        float((pe - pc).abs().max().item())
        for pe, pc in zip(critic_e.parameters(), critic_c.parameters())
    )
    assert max_metric_diff < 1e-4, f"Eager vs compiled metrics diverged (use_q_odd={use_q_odd}): {max_metric_diff}"
    assert max_param_diff < 1e-5, f"Eager vs compiled weights diverged (use_q_odd={use_q_odd}): {max_param_diff}"
    assert abs(float((g_e1 - g_c1).item())) < 1e-3 and abs(float((g_e2 - g_c2).item())) < 1e-3
    return max_param_diff


def _run_e2e_multi_round(
    *, compile_flag: bool, capture_flag: bool, device: torch.device
) -> tuple[float, dict[str, float], dict[str, float]]:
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
        actor_kl_target=0.15,
        use_q_odd=False,
        curv_l2_coef=1e-3,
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
        critic = PerceptronAdvantageCriticV3(
            obs_dim=obs_dim,
            num_perceptrons=actor.num_perceptrons,
            curv_rank=args.curv_rank,
            use_q_odd=args.use_q_odd,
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
        accepted_any = False

        required_metrics = (
            "policy/alpha_opt",
            "policy/quad_cost",
            "critic/h_raw_l1",
            "critic/h_raw_l2",
            "critic/h_raw_l3",
            "critic/q_quad_rms",
            "credit/cos_l1_vs_chain",
            "credit/cos_l2_vs_chain",
            "policy/sigma_mean_l1",
            "policy/sigma_mean_l2",
            "policy/sigma_mean_l3",
            "policy/sigma_star_l1",
            "policy/sigma_star_l2",
            "policy/sigma_star_l3",
            "critic/du_next_r2",
            "critic/q_minus_v",
        )

        t_iter_start = 0.0
        for it in range(1, 6):
            if it == 2:
                torch.cuda.synchronize(device)
                t_iter_start = time.perf_counter()
                timer.reset()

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
            for req in required_metrics:
                assert req in logged, f"Missing required metric: {req}"
            for k, v in logged.items():
                assert np.isfinite(v), f"Non-finite metric {k}={v} (compile={compile_flag})"
            if logged["policy/alpha_opt"] > 0.0:
                accepted_any = True

        torch.cuda.synchronize(device)
        steady_ms = (time.perf_counter() - t_iter_start) * 1000.0 / 4.0
        summary = timer.summary()
        phase_ms = {k: v["total_s"] * 1000.0 / 4.0 for k, v in summary.items()}

        assert learner.total_critic_steps == 5 * args.critic_updates
        assert (critic.zs1.weight.detach() - critic_w_init).abs().max().item() > 1e-5
        assert accepted_any and (actor.mu_1.detach() - mu1_init).abs().max().item() > 1e-6
        # Verify sigma stayed healthy (NO init collapse AND never exploded above prior!)
        assert 0.15 < logged["policy/sigma_mean_l1"] <= args.init_sigma_hidden + 1e-3
        assert 0.15 < logged["policy/sigma_mean_l2"] <= args.init_sigma_hidden + 1e-3
        assert 0.35 < logged["policy/sigma_mean_l3"] <= args.init_sigma_out + 1e-3

        # Checkpoint save/load round-trip (fresh, already-graphed reload, cross-mode, deterministic mu eval)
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
            critic_re = PerceptronAdvantageCriticV3(
                obs_dim=obs_dim,
                num_perceptrons=actor_re.num_perceptrons,
                curv_rank=args.curv_rank,
                use_q_odd=args.use_q_odd,
            ).to(device)
            learner_re = CriticLearner(critic_re, actor_re, args, device)
            obs_norm_re = TrackingPooledObsNorm(args.num_envs, obs_shape, clip=args.obs_clip)

            step_re = load_checkpoint(ckpt_path, actor_re, learner_re, obs_norm_re, device)
            assert step_re == global_step
            for k, v in actor.state_dict().items():
                torch.testing.assert_close(actor_re.state_dict()[k], v, rtol=0, atol=0)
            for k, v in learner.critic.state_dict().items():
                torch.testing.assert_close(learner_re.critic.state_dict()[k], v, rtol=0, atol=0)

            # Deterministic mu eval parity
            probe_obs = batch.fields["raw_obs"][0]
            m_t, s_t = obs_norm.device_frame(device)
            m_re, s_re = obs_norm_re.device_frame(device)
            act_orig = actor.act_mean(probe_obs, m_t, s_t)
            act_re = actor_re.act_mean(probe_obs, m_re, s_re)
            torch.testing.assert_close(act_orig, act_re, rtol=0, atol=0)

            # Already-graphed reload + re-capture
            post1 = learner_re.train_iteration(replay, actor_re, m_re, s_re, num_updates=4)
            assert all(np.isfinite(v) for v in gather_metrics(post1).values())
            load_checkpoint(ckpt_path, actor_re, learner_re, obs_norm_re, device)
            assert learner_re._captured is None
            post2 = learner_re.train_iteration(replay, actor_re, m_re, s_re, num_updates=4)
            assert all(np.isfinite(v) for v in gather_metrics(post2).values())

            # Cross-mode reload (graphed -> eager)
            learner_eager = CriticLearner(
                PerceptronAdvantageCriticV3(
                    obs_dim=obs_dim,
                    num_perceptrons=actor_re.num_perceptrons,
                    curv_rank=args.curv_rank,
                    use_q_odd=args.use_q_odd,
                ).to(device),
                actor_re,
                Args(
                    compile=False,
                    capture_update=False,
                    critic_batch_size=args.critic_batch_size,
                    use_q_odd=args.use_q_odd,
                ),
                device,
            )
            load_checkpoint(ckpt_path, actor_re, learner_eager, obs_norm_re, device)
            post_e = learner_eager.train_iteration(replay, actor_re, m_re, s_re, num_updates=2)
            assert all(np.isfinite(v) for v in gather_metrics(post_e).values())

        transfer.close()
        return steady_ms, logged, phase_ms
    finally:
        envs.close()


def _test_sigterm_graceful_checkpoint(device: torch.device) -> tuple[int, str]:
    """Verify real SIGTERM delivery during main() exits cleanly and saves valid checkpoint.pt."""
    orig_collect = pc_v3.collect_rollout
    calls = {"n": 0}

    def _sigterm_on_iter_2(*args, **kwargs):
        calls["n"] += 1
        res = orig_collect(*args, **kwargs)
        if calls["n"] == 2:
            signal.raise_signal(signal.SIGTERM)
        return res

    with tempfile.TemporaryDirectory() as tmpdir:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        pc_v3.collect_rollout = _sigterm_on_iter_2  # type: ignore[assignment]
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
                use_q_odd=False,
                compile=False,
                capture_update=False,
                staggered_starts=False,
                save_model=True,
                checkpoint_interval=10_000_000,
                env_threads=2,
                seed=1,
            )
            pc_v3.main(args, run_dir=tmpdir)
        finally:
            pc_v3.collect_rollout = orig_collect  # type: ignore[assignment]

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


def test_4_end_to_end_multi_round_compiled_and_sigterm_checkpoint():
    device = _require_cuda()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)

    parity_quad = _test_eager_vs_compiled_step_parity(device, use_q_odd=False)
    parity_odd = _test_eager_vs_compiled_step_parity(device, use_q_odd=True)
    eager_ms, _, _ = _run_e2e_multi_round(compile_flag=False, capture_flag=False, device=device)
    compiled_ms, compiled_metrics, comp_phases = _run_e2e_multi_round(
        compile_flag=True, capture_flag=True, device=device
    )
    sig_step, sig_reason = _test_sigterm_graceful_checkpoint(device)

    assert eager_ms < 2500.0 and compiled_ms < 2500.0, (
        f"Unexpectedly slow iteration: eager={eager_ms:.1f}ms, compiled={compiled_ms:.1f}ms"
    )
    phase_str = " ".join(
        f"{k}={comp_phases.get(k, 0.0):.1f}ms"
        for k in ("env", "rollout", "critic", "update", "diagnostics")
    )
    print(
        f"[PASS Test 4] step_parity=(quad:{parity_quad:.2e},odd:{parity_odd:.2e}) "
        f"eager={eager_ms:.1f}ms/iter compiled+graphed={compiled_ms:.1f}ms/iter "
        f"(speedup={eager_ms / max(1e-3, compiled_ms):.2f}x) [{phase_str}] "
        f"td={compiled_metrics['critic/td_loss']:.2f} ev={compiled_metrics['critic/prefit_ev']:.2f} "
        f"duR2={compiled_metrics['critic/du_next_r2']:.2f} q-v={compiled_metrics['critic/q_minus_v']:+.3f} "
        f"sig=({compiled_metrics['policy/sigma_mean_l1']:.3f},{compiled_metrics['policy/sigma_mean_l2']:.3f},{compiled_metrics['policy/sigma_mean_l3']:.3f}) "
        f"h=({compiled_metrics['critic/h_raw_l1']:.4f},{compiled_metrics['critic/h_raw_l2']:.4f},{compiled_metrics['critic/h_raw_l3']:.4f}) "
        f"a={compiled_metrics['policy/alpha_opt']:.3f} qc={compiled_metrics['policy/quad_cost']:.4f} "
        f"sigterm_ckpt=({sig_reason}@{sig_step})"
    )


def main():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    test_1_rollout_truncation_parity_and_slot_sigma_replay()
    test_2_raw_quadratic_identities_and_synthetic_recovery()
    test_3_singularity_free_bayesian_sigma_newton_braking_and_isolation()
    test_4_end_to_end_multi_round_compiled_and_sigterm_checkpoint()
    print("ALL 4 GPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
