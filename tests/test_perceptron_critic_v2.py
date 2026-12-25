"""Rigorous GPU unit tests for Per-Trajectory Weight-Sampled Detached Per-Perceptron Critic v2.

Covers:
1. Rollout trajectory persistence, async cross-step antithetic episode pairing,
   exact ``delta_u_loc == delta_W @ h_aug`` parity (< 1e-5), exact truncation
   ``u_next`` parity (OLD ``W_e`` on ``final_observation`` before reset), and
   ``sync_from_actor`` mid-episode weight refresh parity.
2. Gauge-free odd-even orthogonal critic identities & synthetic recovery:
   - ``q_odd(x, 0) === 0``, ``q_odd(x, +du) == -q_odd(x, -du)`` (< 1e-6),
   - exact ``|E_xi[Q(x, du)] - V(z_s)| < 1e-5`` (zero gauge bowl!),
   - ``Q(x, 0) == V(z_s) + 0.5 * tr(H_norm) >= V(z_s)``,
   - strictly PSD ``H_norm`` (``quad >= 0``), pre-projected state cache parity,
   - synthetic fit of ``Q*(x, du) = V*(x) + g*^T du - 0.5 * (du_norm^T H* du_norm - tr(H*))``
     with nontrivial rank-4 cross-perceptron covariance ``L*^T L*`` verifying
     ``synth_cos(g_hat, g*) > 0.85``, ``corr(h_diag_hat, diag(H*)) > 0.75``,
     and ``du_next_r2 > 0.85``.
3. Detached graph isolation + exact Bayesian ``sigma`` precision equilibrium:
   - ZERO autograd connection to ``mu_1..3`` in actor gradient pass,
   - fast odd-even ``compute_detached_actor_gradients`` matches brute-force 2K
     antithetic ``q_from_state_cache`` gradients (< 1e-5),
   - exact per-layer KL match (< 1e-6) + Fisher optimality under heterogeneous ``sigma``,
   - CRN line search quadratic overshoot backtracking via ``q_quad``,
   - when ``h_diag = 0``, ``sigma`` converges to ``sigma_prior_l`` (NEVER explodes),
   - when ``c_true > 0``, ``sigma`` converges to exact closed-form
     ``1 / sqrt(1/sigma_{0,l}^2 + c_true * E[r^2] / tau_l)`` from BOTH above
     and below (``rel_err < 1e-4``).
4. End-to-end multi-round compiled+graphed HalfCheetah test + SIGTERM &
   checkpoint roundtrip (including deterministic ``mu`` eval verification).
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

import cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v2 as pc_v2
from cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v2 import (
    Args,
    CriticLearner,
    PerceptronActor,
    PerceptronAdvantageCriticV2,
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


def test_1_rollout_persistence_antithetic_and_truncation_parity():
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

        # Audit collect_rollout + make_rollout_step directly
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
        assert len(reset_obs_list) >= 4, "Expected async episode resets across distinct steps"

        done_arr = np.stack(done_hist, axis=0)
        trunc_arr = np.stack(trunc_hist, axis=0)
        steps_with_resets = np.flatnonzero(done_arr.any(axis=1))
        assert len(steps_with_resets) >= 8, f"Resets were not staggered across steps: {steps_with_resets}"

        # Trajectory weight persistence mid-episode & redraw after done
        for step in range(1, num_steps):
            for i in range(num_envs):
                if not done_arr[step - 1, i]:
                    for l in range(3):
                        np.testing.assert_array_equal(
                            w_used_hist[step][l][i],
                            w_used_hist[step - 1][l][i],
                            err_msg=f"W changed mid-episode at step={step}, env={i}, layer={l}",
                        )
                else:
                    diff = np.max(np.abs(w_used_hist[step][0][i] - w_used_hist[step - 1][0][i]))
                    assert diff > 1e-6, f"W failed to redraw after done at step={step}, env={i}"

        # Cross-step antithetic pairing
        assert len(drawn_eps) >= 8
        for pair_idx in range(0, (len(drawn_eps) // 2) * 2, 2):
            for l in range(3):
                err = np.max(np.abs(drawn_eps[pair_idx][l] + drawn_eps[pair_idx + 1][l]))
                assert err < 1e-7, f"Async reset antithetic pair {pair_idx} mismatch on layer {l}: {err}"

        # Exact delta_u_loc == delta_W @ h_aug & truncation u_next parity (< 1e-5)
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
            f"wrong_W_diff={min_wrong_w_diff:.3f}"
        )
    finally:
        envs.close()


def test_2_odd_even_identities_and_synthetic_recovery():
    device = _require_cuda()
    torch.manual_seed(2)

    obs_dim, hidden_dim, act_dim = 17, 64, 6
    m = 2 * hidden_dim + act_dim  # 134
    critic = PerceptronAdvantageCriticV2(obs_dim=obs_dim, num_perceptrons=m, curv_rank=16).to(device)

    # Boost head_L temporarily to nontrivial rank-16 cross-perceptron covariance for identity checks
    with torch.no_grad():
        critic.head_L.weight.mul_(20.0)
        critic.head_L.bias.normal_(0.0, 0.3)

    # 1) Exact Odd-Even Zero-Mean Identities + PSD Check + State Cache Parity
    n_probe = 64
    x_probe = torch.randn((n_probe, obs_dim), device=device)
    scale_probe = torch.rand((n_probe, m), device=device) * 0.4 + 0.1
    zeros_du = torch.zeros((n_probe, m), device=device)
    du_rand = torch.randn((n_probe, m), device=device) * scale_probe

    with torch.no_grad():
        q0, v0, _, q_odd0, q_quad0, h_diag0, z_s0, _ = critic.forward_full(x_probe, zeros_du, scale_probe)
        v_direct = critic.state_value(x_probe)
        c_diag0, l_mat0, h_diag_chk, tr_h0 = critic.curvature_params(z_s0)

        # q_odd(x, 0) === 0
        q_odd_zero_err = float(q_odd0.abs().max().item())
        assert q_odd_zero_err < 1e-6, f"q_odd(x, 0) != 0: {q_odd_zero_err}"

        # Q(x, 0) === V(z_s) + 0.5 * tr(H_norm) >= V(z_s)
        q0_peak_err = float((q0 - (v_direct + 0.5 * tr_h0)).abs().max().item())
        assert q0_peak_err < 1e-5, f"Q(x, 0) != V + 0.5*tr(H): {q0_peak_err}"
        assert bool((q0 > v_direct).all().item()), "Expected Q(x, 0) > V(z_s) since H_norm > 0"
        assert bool((h_diag0 > 0.0).all().item()) and bool((c_diag0 > 0.0).all().item())

        # q_odd(x, +du) === -q_odd(x, -du) (< 1e-6) and q_quad(x, +du) === q_quad(x, -du) (< 1e-6)
        q_pos, _, _, q_odd_pos, q_quad_pos, _, _, _ = critic.forward_full(x_probe, +du_rand, scale_probe)
        q_neg, _, _, q_odd_neg, q_quad_neg, _, _, _ = critic.forward_full(x_probe, -du_rand, scale_probe)
        odd_sym_err = float((q_odd_pos + q_odd_neg).abs().max().item())
        quad_sym_err = float((q_quad_pos - q_quad_neg).abs().max().item())
        assert odd_sym_err < 1e-6, f"q_odd not odd: max|q_odd(+du)+q_odd(-du)|={odd_sym_err}"
        assert quad_sym_err < 1e-5, f"q_quad not even: max|q_quad(+du)-q_quad(-du)|={quad_sym_err}"

        # Strictly PSD H_norm: quad >= 0 across random perturbations
        quad_vals = critic._eval_quad(du_rand / scale_probe, c_diag0, l_mat0)
        assert bool((quad_vals >= 0.0).all().item()), f"Non-PSD quad detected: min={quad_vals.min().item()}"
        assert float(quad_vals.min().item()) > 0.0

        # Pre-projected state cache parity
        cache = critic.encode_state_cache(x_probe)
        q_cache_pos = critic.q_from_state_cache(du_rand, scale_probe, cache)
        q_odd_cache = critic.q_odd_from_state_cache(du_rand, scale_probe, cache)
        q_quad_cache = critic.q_quad_from_state_cache(du_rand, scale_probe, cache)
        cache_err = float((q_pos - q_cache_pos).abs().max().item())
        assert cache_err < 1e-5, f"q_from_state_cache mismatch: {cache_err}"
        assert float((q_odd_pos - q_odd_cache).abs().max().item()) < 1e-5
        assert float((q_quad_pos - q_quad_cache).abs().max().item()) < 1e-5

        # EXACT |E_xi[Q(x, du)] - V(z_s)| < 1e-5 using exact antithetic orthonormal frame
        # (E[xi]=0, E[xi xi^T]=I_M identically -> tests full off-diagonal L^T L + q_odd cancellation!)
        q_orth_64, _ = torch.linalg.qr(torch.randn((m, m), device=device, dtype=torch.float64))
        xi_half_orth = (q_orth_64.T * math.sqrt(float(m))).to(torch.float32)  # (M, M)
        xi_exact = torch.cat([xi_half_orth, -xi_half_orth], dim=0)  # (2M, M)
        q_mean_acc = torch.zeros((n_probe,), device=device, dtype=torch.float64)
        for j in range(xi_exact.shape[0]):
            du_j = scale_probe * xi_exact[j].unsqueeze(0)
            q_mean_acc.add_(critic.q_from_state_cache(du_j, scale_probe, cache).to(torch.float64))
        q_mean_exact = (q_mean_acc / float(xi_exact.shape[0])).to(torch.float32)
        gauge_err = float((q_mean_exact - v_direct).abs().max().item())
        assert gauge_err < 1e-5, f"Gauge degeneracy! |E_xi[Q(x,du)] - V(z_s)| = {gauge_err}"

    # 2) CriticLearner all-done edge case + q_clamp + sigma_td EMA
    actor_tmp = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    learner_tmp = CriticLearner(
        PerceptronAdvantageCriticV2(obs_dim=obs_dim, num_perceptrons=m, curv_rank=16).to(device),
        actor_tmp,
        Args(compile=False, capture_update=False, use_q_clamp=True, curv_l2_coef=1e-4),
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
    )
    _, metrics_done, _ = learner_tmp.step(b_all_done)
    assert float(metrics_done[2].item()) == 0.0, "L_du must be 0 on all-done batch"
    assert float(metrics_done[3].item()) == 0.0, "du_next_r2 must be 0 on all-done batch"
    assert float(learner_tmp.max_q.item()) >= 2.5 - 1e-5

    # 3) Synthetic recovery of Q*(x, du) = V*(x) + g*^T du - 0.5 * (du_norm^T H* du_norm - tr(H*))
    #    with nontrivial rank-4 cross-perceptron covariance L*^T L* AND linear delta_u_next!
    critic_fit = PerceptronAdvantageCriticV2(obs_dim=obs_dim, num_perceptrons=m, curv_rank=16).to(device)
    n_train, n_val = 24576, 1024

    w_v = torch.randn((obs_dim,), device=device) * 1.5
    w_v2 = torch.randn((obs_dim,), device=device) * 0.4
    a_g = torch.randn((obs_dim, m), device=device) * (1.2 / math.sqrt(obs_dim))
    b_g = torch.randn((m,), device=device) * 0.8
    scale_base = torch.linspace(0.15, 0.55, m, device=device)

    # Nontrivial state-modulated PSD H*(x) = (1 + 0.35 * tanh(w_h · x)) * (diag(c_star) + L_star^T L_star)
    w_h = torch.randn((obs_dim,), device=device) / math.sqrt(obs_dim)
    c_star_base = torch.logspace(math.log10(0.05), math.log10(1.8), m, device=device)
    c_star_base = c_star_base[torch.randperm(m, device=device)]
    l_star_base = torch.randn((4, m), device=device) * 0.45  # rank-4 cross-perceptron covariance!
    h_diag_base = c_star_base + l_star_base.square().sum(dim=0)

    # Temporally coherent perturbation dynamics (low-rank coupling + strong persistence, like weight noise)
    f_x = 0.85 * torch.eye(obs_dim, device=device) + 0.05 * torch.randn((obs_dim, obs_dim), device=device)
    u_du = torch.randn((m, 8), device=device) / math.sqrt(m)
    v_du = torch.randn((8, m), device=device) / math.sqrt(8.0)
    a_du = 0.85 * torch.eye(m, device=device) + 0.15 * (u_du @ v_du)
    b_du = (0.35 / math.sqrt(obs_dim)) * torch.randn((obs_dim, m), device=device)

    def _sample_synth(n: int):
        x = torch.randn((n, obs_dim), device=device)
        du_norm = torch.randn((n, m), device=device)
        r_state = (x.square().mean(dim=-1, keepdim=True) + 0.25).sqrt()
        scale_u = (r_state * scale_base.unsqueeze(0)).clamp_min(1e-3)
        du = du_norm * scale_u

        g_star = x @ a_g + b_g
        v_star = x @ w_v + (x.square() @ w_v2) * 0.2
        h_mod = (1.0 + 0.35 * torch.tanh(x @ w_h)).unsqueeze(-1)  # (n, 1)
        h_diag_true = h_mod * h_diag_base.unsqueeze(0)  # (n, m)
        tr_h_true = h_diag_true.sum(dim=-1)
        l_proj = du_norm @ l_star_base.T  # (n, 4)
        quad_true = h_mod.squeeze(-1) * (
            (c_star_base * du_norm.square()).sum(dim=-1) + l_proj.square().sum(dim=-1)
        )
        q_quad_true = -0.5 * (quad_true - tr_h_true)
        q_star = v_star + (g_star * du).sum(dim=-1) + q_quad_true

        x_next = x @ f_x.T + 0.15 * torch.randn((n, obs_dim), device=device)
        du_next_norm = du_norm @ a_du.T + x_next @ b_du + 0.15 * torch.randn((n, m), device=device)
        return x, du, scale_u, q_star, g_star, h_diag_true, q_quad_true, x_next, du_next_norm

    x_tr, du_tr, sc_tr, q_tr, _, _, _, xn_tr, dun_tr = _sample_synth(n_train)
    x_va, du_va, sc_va, q_va, g_star_va, h_diag_va, q_quad_va, xn_va, dun_va = _sample_synth(n_val)

    opt = torch.optim.Adam(critic_fit.parameters(), lr=1.5e-3, eps=1e-5)
    batch_size = 512
    for _ in range(900):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        xb, dub, scb, qb, xnb, dunb = (
            x_tr[idx], du_tr[idx], sc_tr[idx], q_tr[idx], xn_tr[idx], dun_tr[idx]
        )
        with torch.no_grad():
            zs_next_sg = critic_fit.encode_state(xnb)
        q_pred, _, _, _, _, _, _, z_su_pos = critic_fit.forward_full(xb, dub, scb)
        hat_zs_next, hat_du_next = critic_fit.predict_aux(z_su_pos, zs_next_sg)

        loss = (
            F.huber_loss(q_pred, qb, delta=1.0)
            + F.mse_loss(hat_zs_next, zs_next_sg)
            + F.mse_loss(hat_du_next, dunb)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic_fit.parameters(), 10.0, foreach=True)
        opt.step()

    cache_va = critic_fit.encode_state_cache(x_va)
    g_hat_acc = torch.zeros((n_val, m), device=device)
    for _ in range(4):
        xi = torch.randn((n_val, m), device=device)
        for sign in (1.0, -1.0):
            du_q = (sign * sc_va * xi).detach().requires_grad_(True)
            q_eval = critic_fit.q_from_state_cache(du_q, sc_va, cache_va)
            g_hat_acc.add_(torch.autograd.grad(q_eval.sum(), du_q)[0].detach())
    g_hat = g_hat_acc / 8.0

    cos_all = float(F.cosine_similarity(g_hat.reshape(-1), g_star_va.reshape(-1), dim=0).item())
    with torch.no_grad():
        q_va_pred, v_va_pred, _, _, q_quad_hat, h_diag_hat, _, z_su_va = critic_fit.forward_full(
            x_va, du_va, sc_va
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
        # Pearson correlation between predicted h_diag_hat and ground-truth diag(H*)
        hd_p = h_diag_hat.reshape(-1)
        hd_t = h_diag_va.reshape(-1)
        hd_p_c = hd_p - hd_p.mean()
        hd_t_c = hd_t - hd_t.mean()
        h_diag_corr = float(
            ((hd_p_c * hd_t_c).sum() / (hd_p_c.norm() * hd_t_c.norm()).clamp_min(1e-12)).item()
        )
        # Post-training exact gauge-free identity check
        q_orth_post_64, _ = torch.linalg.qr(torch.randn((m, m), device=device, dtype=torch.float64))
        xi_half_post = (q_orth_post_64.T * math.sqrt(float(m))).to(torch.float32)
        xi_ex = torch.cat([xi_half_post, -xi_half_post], dim=0)
        cache_sub = critic_fit.encode_state_cache(x_va[:32])
        q_ex_acc = torch.zeros((32,), device=device, dtype=torch.float64)
        for j in range(xi_ex.shape[0]):
            q_ex_acc.add_(
                critic_fit.q_from_state_cache(sc_va[:32] * xi_ex[j], sc_va[:32], cache_sub).to(torch.float64)
            )
        post_gauge_err = float(
            ((q_ex_acc / float(xi_ex.shape[0])).to(torch.float32) - v_va_pred[:32]).abs().max().item()
        )

    assert cos_all > 0.85, f"Synthetic gradient recovery too low: cos={cos_all:.4f}"
    assert h_diag_corr > 0.75, f"Synthetic h_diag correlation too low: corr={h_diag_corr:.4f}"
    assert du_r2 > 0.85, f"Synthetic du_next R^2 too low: {du_r2:.4f}"
    assert post_gauge_err < 1e-5, f"Post-training gauge error too large: {post_gauge_err}"

    print(
        f"[PASS Test 2] q_odd0={q_odd_zero_err:.2e} odd_sym={odd_sym_err:.2e} "
        f"gauge_err={gauge_err:.2e} post_gauge={post_gauge_err:.2e} cache_err={cache_err:.2e} "
        f"synth_cos={cos_all:.4f} h_diag_corr={h_diag_corr:.4f} "
        f"q_quad_r2={q_quad_r2:.4f} du_next_r2={du_r2:.4f} q_r2={q_r2:.4f}"
    )


def test_3_detached_isolation_exact_kl_and_bayesian_sigma_equilibrium():
    device = _require_cuda()
    torch.manual_seed(3)

    obs_dim, hidden_dim, act_dim = 17, 64, 6
    actor = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    critic = PerceptronAdvantageCriticV2(
        obs_dim=obs_dim, num_perceptrons=actor.num_perceptrons, curv_rank=16
    ).to(device)
    m = actor.num_perceptrons

    # Boost head_L so q_quad has strong cross-perceptron curvature during gradient-cancellation parity check
    with torch.no_grad():
        critic.head_L.weight.mul_(15.0)
        critic.head_L.bias.normal_(0.0, 0.25)

    # 1) Detached graph isolation: mu_1, mu_2, mu_3 MUST have ZERO autograd connection
    for mu in actor.mus:
        assert mu.requires_grad, "mu_l should have requires_grad=True to rigorously test isolation"
        mu.grad = None
    actor.log_sigma.grad = None

    x = torch.randn((512, obs_dim), device=device)
    xi_half = torch.randn((4, 512, m), device=device)

    g_u, h_diag, mean_cache, state_cache = compute_detached_actor_gradients(
        actor, critic, x, actor_eval_pairs=4, xi_half=xi_half
    )
    for mu in actor.mus:
        assert mu.grad is None, "compute_detached_actor_gradients populated mu.grad!"

    # Verify fast odd-even gradient path matches brute-force 2K antithetic dQ/d(du) (< 1e-5)
    # (verifies exact cancellation of dq_quad/d(du)!)
    r_prev = mean_cache["r_prev"]
    scale_u = mean_cache["scale_u"]
    sigma_det = mean_cache["sigma"]
    xi_all = torch.cat([xi_half, -xi_half], dim=0)
    g_u_brute = torch.zeros_like(g_u)
    q_sum = torch.zeros((), device=device)
    for k in range(xi_all.shape[0]):
        du_k = (r_prev * sigma_det * xi_all[k]).detach().requires_grad_(True)
        q_k = critic.q_from_state_cache(du_k, scale_u, state_cache)
        g_u_brute.add_(torch.autograd.grad(q_k.sum(), du_k, retain_graph=True)[0].detach())
        q_sum = q_sum + q_k.mean()
    g_u_brute.div_(float(xi_all.shape[0]))
    grad_parity = float((g_u - g_u_brute).abs().max().item())
    assert grad_parity < 1e-5, f"Fast odd-even g_u diverged from 2K antithetic dQ/d(du): {grad_parity}"

    mu_grads = torch.autograd.grad(q_sum, list(actor.mus), allow_unused=True)
    assert all(g is None for g in mu_grads), f"mu_1..3 leaked into Q autograd graph: {mu_grads}"
    for mu in actor.mus:
        assert mu.grad is None

    # 2) Exact per-layer KL match (< 1e-6) + Fisher optimality under HETEROGENEOUS sigma_{l,i}
    with torch.no_grad():
        het_sigma = torch.full((m,), 0.40, device=device)
        het_sigma[0] = 0.02
        het_sigma[hidden_dim] = 0.02
        het_sigma[2 * hidden_dim] = 0.02
        actor.log_sigma.copy_(het_sigma.log())

    mean_het = actor.forward_mean_detached(x)
    h_augs = mean_het["h_augs"]
    r_layers = mean_het["r_layers"]
    var_u = mean_het["var_u"]
    sigma_het = mean_het["sigma"]

    target_kl = 0.30
    kl_per_layer = target_kl / 3.0
    d_nat, eta_nat, _, _ = solve_layer_natural_steps(
        h_augs,
        g_u,
        var_u,
        actor.layer_slices,
        r_layers=r_layers,
        sigma=sigma_het,
        actor_kl_target=target_kl,
        layer_damp_rel=1e-3,
        natural_sigma_metric=True,
    )
    d_unw, eta_unw, _, _ = solve_layer_natural_steps(
        h_augs,
        g_u,
        var_u,
        actor.layer_slices,
        actor_kl_target=target_kl,
        layer_damp_rel=1e-3,
        natural_sigma_metric=False,
    )

    max_kl_err = 0.0
    gain_ratios = []
    for l in range(3):
        sl = actor.layer_slices[l]
        delta_nat = (eta_nat[l] * d_nat[l]).to(torch.float32)
        delta_unw = (eta_unw[l] * d_unw[l]).to(torch.float32)
        du_nat = h_augs[l] @ delta_nat.T
        du_unw = h_augs[l] @ delta_unw.T
        kl_nat = float((0.5 * (du_nat.square() / var_u[:, sl]).sum(dim=-1).mean()).item())
        err = abs(kl_nat - kl_per_layer)
        max_kl_err = max(max_kl_err, err)
        assert err < 1e-6, f"Layer {l + 1} KL mismatch: got {kl_nat:.9f}, want {kl_per_layer:.9f}"

        lin_gain_nat = float((g_u[:, sl] * du_nat).sum(dim=-1).mean().item())
        lin_gain_unw = float((g_u[:, sl] * du_unw).sum(dim=-1).mean().item())
        assert lin_gain_nat > lin_gain_unw * 1.5
        gain_ratios.append(lin_gain_nat / max(1e-12, lin_gain_unw))

    # 3) Verify CRN line search uses q_quad to backtrack on high curvature (preventing overshoot!)
    with torch.no_grad():
        actor.log_sigma.copy_(
            torch.cat(
                [
                    torch.full((2 * hidden_dim,), math.log(0.25), device=device),
                    torch.full((act_dim,), math.log(0.50), device=device),
                ]
            )
        )

    class _CurvedLinearCritic(PerceptronAdvantageCriticV2):
        """Q(x, du) = <g_c, du> - 0.5 * (c_quad * ||du/scale_u||^2 - tr) to test CRN backtracking."""

        def __init__(self, obs_d: int, n_p: int, g_val: float, h_val: float):
            super().__init__(obs_d, n_p, curv_rank=0)
            self._g_val = float(g_val)
            self._h_val = float(h_val)

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            n_b = x_in.shape[0]
            g_c = torch.full((n_b, self.num_perceptrons), self._g_val, device=x_in.device)
            h_d = torch.full((n_b, self.num_perceptrons), self._h_val, device=x_in.device)
            return (g_c, h_d)

        def h_diag_from_state_cache(self, state_cache):
            return state_cache[1]

        def q_from_state_cache(self, delta_u, scale_u, state_cache):
            g_c, h_d = state_cache
            du_n = delta_u / scale_u
            q_quad = -0.5 * ((h_d * du_n.square()).sum(dim=-1) - h_d.sum(dim=-1))
            return (g_c * delta_u).sum(dim=-1) + q_quad

    # Moderate curvature forces alpha=1.0 to overshoot (q_quad penalty > linear gain) and backtrack cleanly!
    curved_critic = _CurvedLinearCritic(obs_dim, m, g_val=0.2, h_val=3.0).to(device)
    p_curved, _ = detached_actor_update(
        actor,
        curved_critic,
        x,
        torch.zeros(obs_dim, device=device),
        torch.ones(obs_dim, device=device),
        torch.tensor(10.0, device=device),
        Args(actor_kl_target=0.30, actor_eval_pairs=2, ls_pairs=1),
    )
    alpha_bt = float(p_curved["policy/alpha_ls"].item())
    assert 0.0 < alpha_bt < 1.0, f"Expected q_quad CRN backtracking in (0, 1), got alpha={alpha_bt}"
    assert float(p_curved["policy/val_gain_q"].item()) >= 0.0

    # Extreme curvature where even alpha=0.0625 overshoots must reject cleanly (alpha=0.0)
    extreme_critic = _CurvedLinearCritic(obs_dim, m, g_val=0.2, h_val=40.0).to(device)
    p_ext, _ = detached_actor_update(
        actor,
        extreme_critic,
        x,
        torch.zeros(obs_dim, device=device),
        torch.ones(obs_dim, device=device),
        torch.tensor(10.0, device=device),
        Args(actor_kl_target=0.30, actor_eval_pairs=2, ls_pairs=1),
    )
    assert float(p_ext["policy/alpha_ls"].item()) == 0.0, (
        f"Expected full rejection on extreme curvature, got {p_ext['policy/alpha_ls'].item()}"
    )

    # 4) Exact Bayesian sigma precision equilibrium tests!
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

    # 4a) Flat Q (h_diag == 0): sigma converges smoothly to sigma_prior_l from BOTH above AND below (NEVER explodes!)
    zeros_h = torch.zeros((m,), device=device)
    with torch.no_grad():
        actor.log_sigma.copy_((sigma_prior_vec * 2.5).clamp(0.01, 1.45).log())
    for _ in range(300):
        update_actor_log_sigma(
            actor,
            zeros_h,
            sigma_td,
            init_sigma_hidden=sigma_prior_h,
            init_sigma_out=sigma_prior_o,
            surp_coef=surp_coef,
            sigma_ema=0.05,
            max_d_log_sigma=0.05,
        )
    flat_err_above = float(((actor.sigma - sigma_prior_vec).abs() / sigma_prior_vec).max().item())
    assert flat_err_above < 1e-4, f"Flat Q failed to relax down to sigma_prior: {flat_err_above}"

    with torch.no_grad():
        actor.log_sigma.copy_((sigma_prior_vec * 0.2).clamp(0.015, 1.45).log())
    for _ in range(300):
        update_actor_log_sigma(
            actor,
            zeros_h,
            sigma_td,
            init_sigma_hidden=sigma_prior_h,
            init_sigma_out=sigma_prior_o,
            surp_coef=surp_coef,
            sigma_ema=0.05,
            max_d_log_sigma=0.05,
        )
    flat_err_below = float(((actor.sigma - sigma_prior_vec).abs() / sigma_prior_vec).max().item())
    assert flat_err_below < 1e-4, f"Flat Q failed to relax up to sigma_prior: {flat_err_below}"

    # 4b) Real curvature c_true > 0: exact closed-form sigma*_i = 1 / sqrt(1/sigma_{0,l}^2 + c_true_i * E[r_i^2] / tau_l)
    r_prev_x = actor.forward_mean_detached(x)["r_prev"]
    r_sq_mean = r_prev_x.square().mean(dim=0)

    c_true = torch.cat(
        [
            torch.logspace(math.log10(0.05), math.log10(3.0), hidden_dim, device=device),
            torch.logspace(math.log10(0.05), math.log10(3.0), hidden_dim, device=device),
            torch.logspace(math.log10(1.0), math.log10(25.0), act_dim, device=device),
        ]
    )
    tau_vec = torch.cat(
        [
            torch.full((hidden_dim,), (surp_coef / (3.0 * hidden_dim)) * float(sigma_td.item()), device=device),
            torch.full((hidden_dim,), (surp_coef / (3.0 * hidden_dim)) * float(sigma_td.item()), device=device),
            torch.full((act_dim,), (surp_coef / (3.0 * act_dim)) * float(sigma_td.item()), device=device),
        ]
    )
    prior_prec = 1.0 / sigma_prior_vec.square()
    sigma_star_exact = (prior_prec + c_true * r_sq_mean / tau_vec).rsqrt()
    assert bool((sigma_star_exact > 0.02).all().item())
    assert bool((sigma_star_exact < sigma_prior_vec).all().item())

    # Converge from ABOVE (2.2 * sigma_star_exact) with live h_diag(sigma) = c_true * E[r^2] * sigma^2
    with torch.no_grad():
        actor.log_sigma.copy_((sigma_star_exact * 2.2).clamp(0.01, 1.45).log())
    for _ in range(300):
        sig_cur = actor.log_sigma.detach().exp()
        h_diag_cur = c_true * r_sq_mean * sig_cur.square()
        update_actor_log_sigma(
            actor,
            h_diag_cur,
            sigma_td,
            init_sigma_hidden=sigma_prior_h,
            init_sigma_out=sigma_prior_o,
            surp_coef=surp_coef,
            sigma_ema=0.05,
            max_d_log_sigma=0.05,
        )
    rel_err_above = float(((actor.sigma - sigma_star_exact).abs() / sigma_star_exact).max().item())
    assert rel_err_above < 1e-4, f"Bayesian sigma equilibrium from above failed: {rel_err_above}"

    # Converge from BELOW (0.4 * sigma_star_exact) with live h_diag(sigma) = c_true * E[r^2] * sigma^2
    with torch.no_grad():
        actor.log_sigma.copy_((sigma_star_exact * 0.4).clamp(0.015, 1.45).log())
    for _ in range(300):
        sig_cur = actor.log_sigma.detach().exp()
        h_diag_cur = c_true * r_sq_mean * sig_cur.square()
        update_actor_log_sigma(
            actor,
            h_diag_cur,
            sigma_td,
            init_sigma_hidden=sigma_prior_h,
            init_sigma_out=sigma_prior_o,
            surp_coef=surp_coef,
            sigma_ema=0.05,
            max_d_log_sigma=0.05,
        )
    rel_err_below = float(((actor.sigma - sigma_star_exact).abs() / sigma_star_exact).max().item())
    assert rel_err_below < 1e-4, f"Bayesian sigma equilibrium from below failed: {rel_err_below}"

    print(
        f"[PASS Test 3] grad_parity={grad_parity:.2e} max_kl_err={max_kl_err:.2e} "
        f"fisher_gain=({gain_ratios[0]:.1f}x,{gain_ratios[1]:.1f}x,{gain_ratios[2]:.1f}x) "
        f"bt_alpha={alpha_bt:.4f} flat_err=({flat_err_above:.2e},{flat_err_below:.2e}) "
        f"bayes_eq_err=({rel_err_above:.2e},{rel_err_below:.2e})"
    )


def _test_eager_vs_compiled_step_parity(device: torch.device) -> float:
    """Verify eager vs compiled+CUDA-graphed critic steps match across round weight updates."""
    torch.manual_seed(99)
    obs_dim, hidden_dim, act_dim = 17, 64, 6
    m = 2 * hidden_dim + act_dim
    actor = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    critic_e = PerceptronAdvantageCriticV2(obs_dim=obs_dim, num_perceptrons=m, curv_rank=16).to(device)
    critic_c = PerceptronAdvantageCriticV2(obs_dim=obs_dim, num_perceptrons=m, curv_rank=16).to(device)
    critic_c.load_state_dict(critic_e.state_dict())

    learner_e = CriticLearner(critic_e, actor, Args(compile=False, capture_update=False), device)
    learner_c = CriticLearner(critic_c, actor, Args(compile=True, capture_update=True), device)

    obs_mean = torch.zeros(obs_dim, device=device)
    obs_std = torch.ones(obs_dim, device=device)

    batch = (
        torch.randn((256, obs_dim), device=device),
        torch.randn((256, obs_dim), device=device),
        torch.randn((256, m), device=device) * 0.3,
        torch.randn((256, m), device=device) * 0.3,
        torch.randn((256,), device=device),
        torch.zeros((256,), device=device),
        torch.zeros((256,), device=device),
    )

    # Round 1 (clone graphed output buffers before Round 2 replay overwrites them!)
    learner_e._stage_iteration_state(actor, obs_mean, obs_std)
    learner_c._stage_iteration_state(actor, obs_mean, obs_std)
    _, m_e1, g_e1 = learner_e.step(batch)
    _, m_c1, g_c1 = learner_c.step(batch)
    m_c1, g_c1 = m_c1.clone(), g_c1.clone()

    # Simulate round 1 -> round 2 actor update & verify CUDA graph reads updated static buffers!
    with torch.no_grad():
        actor.mu_1.add_(0.03)
        actor.log_sigma.add_(-0.04)
    learner_e._stage_iteration_state(actor, obs_mean, obs_std)
    learner_c._stage_iteration_state(actor, obs_mean, obs_std)
    _, m_e2, g_e2 = learner_e.step(batch)
    _, m_c2, g_c2 = learner_c.step(batch)

    assert float((m_c2 - m_c1).abs().max().item()) > 1e-2, (
        "CUDA graph ignored updated Round-2 actor weights!"
    )

    max_metric_diff = max(
        float((m_e1 - m_c1).abs().max().item()),
        float((m_e2 - m_c2).abs().max().item()),
    )
    max_param_diff = max(
        float((pe - pc).abs().max().item())
        for pe, pc in zip(critic_e.parameters(), critic_c.parameters())
    )
    assert max_metric_diff < 1e-4, f"Eager vs compiled metrics diverged: {max_metric_diff}"
    assert max_param_diff < 1e-5, f"Eager vs compiled weights diverged: {max_param_diff}"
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
        actor_kl_target=0.30,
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
        critic = PerceptronAdvantageCriticV2(
            obs_dim=obs_dim, num_perceptrons=actor.num_perceptrons, curv_rank=args.curv_rank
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
            with timer.span("rollout", use_cuda=True):
                replay.add_rollout(
                    batch.fields["raw_obs"],
                    batch.fields["raw_next"],
                    batch.fields["u_exec"],
                    batch.fields["u_next"],
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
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
            for k, v in logged.items():
                assert np.isfinite(v), f"Non-finite metric {k}={v} (compile={compile_flag})"
            if logged["policy/alpha_ls"] > 0.0:
                accepted_any = True

        torch.cuda.synchronize(device)
        steady_ms = (time.perf_counter() - t_iter_start) * 1000.0 / 4.0
        summary = timer.summary()
        phase_ms = {k: v["total_s"] * 1000.0 / 4.0 for k, v in summary.items()}

        assert learner.total_critic_steps == 5 * args.critic_updates
        assert (critic.zs1.weight.detach() - critic_w_init).abs().max().item() > 1e-5
        assert accepted_any and (actor.mu_1.detach() - mu1_init).abs().max().item() > 1e-6
        # Verify sigma stayed well below prior ceiling (never exploded!)
        assert logged["policy/sigma_mean_l1"] <= args.init_sigma_hidden + 1e-3
        assert logged["policy/sigma_mean_l2"] <= args.init_sigma_hidden + 1e-3
        assert logged["policy/sigma_mean_l3"] <= args.init_sigma_out + 1e-3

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
            critic_re = PerceptronAdvantageCriticV2(
                obs_dim=obs_dim, num_perceptrons=actor_re.num_perceptrons, curv_rank=args.curv_rank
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
                PerceptronAdvantageCriticV2(
                    obs_dim=obs_dim, num_perceptrons=actor_re.num_perceptrons, curv_rank=args.curv_rank
                ).to(device),
                actor_re,
                Args(compile=False, capture_update=False, critic_batch_size=args.critic_batch_size),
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
    orig_collect = pc_v2.collect_rollout
    calls = {"n": 0}

    def _sigterm_on_iter_2(*args, **kwargs):
        calls["n"] += 1
        res = orig_collect(*args, **kwargs)
        if calls["n"] == 2:
            signal.raise_signal(signal.SIGTERM)
        return res

    with tempfile.TemporaryDirectory() as tmpdir:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        pc_v2.collect_rollout = _sigterm_on_iter_2  # type: ignore[assignment]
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
                actor_eval_pairs=2,
                ls_pairs=1,
                compile=False,
                capture_update=False,
                staggered_starts=False,
                save_model=True,
                checkpoint_interval=10_000_000,
                env_threads=2,
                seed=1,
            )
            pc_v2.main(args, run_dir=tmpdir)
        finally:
            pc_v2.collect_rollout = orig_collect  # type: ignore[assignment]

        # Verify previous SIGTERM handler was cleanly restored
        assert signal.getsignal(signal.SIGTERM) == prev_sigterm
        # Should have stopped right on iter 2 (256 steps), well before 20_000 steps!
        assert calls["n"] == 2, f"Expected SIGTERM stop on iter 2, ran {calls['n']} iters"

        ckpt_path = os.path.join(tmpdir, "checkpoint.pt")
        assert os.path.isfile(ckpt_path), "SIGTERM handler failed to write checkpoint.pt!"
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        assert payload["checkpoint_reason"] == "signal"
        saved_step = int(payload["global_step"])
        assert saved_step == 2 * 4 * 32, f"Unexpected SIGTERM saved step: {saved_step}"

        # Load checkpoint for deterministic mu evaluation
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

    parity_diff = _test_eager_vs_compiled_step_parity(device)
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
    qv_gap = compiled_metrics["critic/q_mean"] - compiled_metrics["critic/v_mean"]
    print(
        f"[PASS Test 4] step_parity={parity_diff:.2e} "
        f"eager={eager_ms:.1f}ms/iter compiled+graphed={compiled_ms:.1f}ms/iter "
        f"(speedup={eager_ms / max(1e-3, compiled_ms):.2f}x) [{phase_str}] "
        f"td={compiled_metrics['critic/td_loss']:.2f} ev={compiled_metrics['critic/prefit_ev']:.2f} "
        f"duR2={compiled_metrics['critic/du_next_r2']:.2f} q-v={qv_gap:+.3f} "
        f"sig=({compiled_metrics['policy/sigma_mean_l1']:.3f},{compiled_metrics['policy/sigma_mean_l2']:.3f},{compiled_metrics['policy/sigma_mean_l3']:.3f}) "
        f"sigterm_ckpt=({sig_reason}@{sig_step})"
    )


def main():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    test_1_rollout_persistence_antithetic_and_truncation_parity()
    test_2_odd_even_identities_and_synthetic_recovery()
    test_3_detached_isolation_exact_kl_and_bayesian_sigma_equilibrium()
    test_4_end_to_end_multi_round_compiled_and_sigterm_checkpoint()
    print("ALL 4 GPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
