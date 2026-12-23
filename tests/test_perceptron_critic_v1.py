"""Rigorous GPU unit tests for Per-Trajectory Weight-Sampled Detached Per-Perceptron Critic v1.

Covers:
1. Rollout trajectory persistence, async cross-step antithetic episode pairing,
   exact ``delta_u_loc == delta_W @ h_aug`` parity (< 1e-5), exact truncation
   ``u_next`` parity (OLD ``W_e`` on ``final_observation`` before reset),
   ``collect_rollout`` + ``make_rollout_step`` + ``sync_from_actor`` parity.
2. Critic ``Q(x, 0) === V(x)`` identity (< 1e-6), pre-projected state cache
   parity, nonzero ``dQ/d delta_u`` across all 3 layers, ``CriticLearner`` loss
   masking/bounds/EMA, and synthetic recovery of quadratic ``Q*`` + linear
   ``delta_u_next`` (``cos(g_hat, g*) > 0.85``, ``du_next_r2 > 0.5``).
3. Detached graph isolation (``mu_1..3`` have zero autograd connection in
   ``Q(x, delta_u)`` backward), exact per-layer KL match (< 1e-5) + Fisher
   optimality under heterogeneous ``sigma_{l,i}``, pre-update chain-rule cosine
   consistency, and per-perceptron ``sigma`` dynamics (expands on convex ``Q``,
   converges to exact equilibrium ``sqrt((surp_coef/M) * sigma_td / (c * r^2))``
   on concave ``Q``).
4. Replay wrap-around outlier eviction, eager vs compiled+graphed parity &
   speed (with per-phase ``PhaseTimer`` breakdown), full multi-iteration loop,
   and checkpoint save/load (fresh, already-graphed re-capture, and cross-mode).
"""

from __future__ import annotations

import math
import os
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v1 import (
    Args,
    CriticLearner,
    PerceptronActor,
    PerceptronAdvantageCritic,
    TrackingPooledObsNorm,
    TrajectoryReplayBuffer,
    TrajectoryWeightRolloutEngine,
    collect_rollout,
    compute_detached_actor_gradients,
    compute_prefit_ev,
    detached_actor_update,
    load_checkpoint,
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

        # Run real staggered phase warmup so the 4 envs truncate on DISTINCT steps (offsets 0, 4, 8, 12)!
        phase_offsets = compute_phase_offsets(num_envs, horizon, seed=1)
        warm = run_phase_warmup(
            envs,
            obs_norm=obs_norm,
            act_fn=engine.act_normalized,
            horizon=horizon,
            phase_offsets=phase_offsets,
            seed=1,
        )
        # Verify TrackingPooledObsNorm.last_raw_obs matches exact post-warmup observations
        raw_obs_f32 = obs_norm.last_raw_obs.copy()
        frame_mean, frame_std = obs_norm.snapshot()
        re_norm = obs_norm.normalize_raw_numpy(raw_obs_f32, frame_mean, frame_std)
        # Note warm.next_obs used stats right after each env's step/reset; final offset-0 env was normalized last.
        assert np.all(np.isfinite(raw_obs_f32)) and np.max(np.abs(re_norm - warm.next_obs)) < 0.2

        engine.reset_all_weights()
        engine.set_obs_frame(frame_mean, frame_std)
        obs_mean_t, obs_std_t = obs_norm.device_frame(device, (frame_mean, frame_std))

        # Check initial action std (~0.25-0.45) and low hidden saturation on N(0, 1) normalized obs
        rng = np.random.default_rng(7)
        probe_raw = rng.normal(0.0, 1.0, size=(2048, obs_dim)).astype(np.float32) * frame_std + frame_mean
        probe_engine = TrajectoryWeightRolloutEngine(actor, num_envs=2048, seed=42)
        probe_engine.set_obs_frame(frame_mean, frame_std)
        probe_act, probe_u = probe_engine.forward_step(probe_raw)
        init_act_std = float(probe_act.std(axis=0).mean())
        h1_sat = float((np.abs(np.tanh(probe_u[:, :64])) > 0.95).mean())
        h2_sat = float((np.abs(np.tanh(probe_u[:, 64:128])) > 0.95).mean())
        assert 0.25 <= init_act_std <= 0.50, f"Unexpected initial action std: {init_act_std:.4f}"
        assert h1_sat < 0.15 and h2_sat < 0.15, f"Hidden saturation too high: h1={h1_sat:.3f}, h2={h2_sat:.3f}"

        # Intercept _draw_one_eps and env_step to audit collect_rollout + make_rollout_step directly!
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

        batch, next_raw_obs, final_step, reset_obs_list = collect_rollout(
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

        # Verify async staggering actually caused single-env resets on distinct steps
        done_arr = np.stack(done_hist, axis=0)
        trunc_arr = np.stack(trunc_hist, axis=0)
        steps_with_resets = np.flatnonzero(done_arr.any(axis=1))
        assert len(steps_with_resets) >= 8, f"Resets were not staggered across steps: {steps_with_resets}"

        # Verify trajectory weight persistence: W_e bit-identical mid-episode, changed right after done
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

        # Verify cross-step antithetic pairing across ALL draws triggered by async resets
        assert len(drawn_eps) >= 8
        for pair_idx in range(0, (len(drawn_eps) // 2) * 2, 2):
            for l in range(3):
                err = np.max(np.abs(drawn_eps[pair_idx][l] + drawn_eps[pair_idx + 1][l]))
                assert err < 1e-7, f"Async reset antithetic pair {pair_idx} mismatch on layer {l}: {err}"

        # Verify exact delta_u_loc == delta_W @ h_aug parity (< 1e-5) on GPU for every (t, env, layer)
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

        # Verify raw_obs_collector matches raw_next uploaded to GPU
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

        # Verify mid-episode sync_from_actor updates W_e using new (mu, sigma) while preserving eps_e!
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

        assert trunc_count >= num_envs * 2, f"Too few truncations observed: {trunc_count}"
        assert max_du_err < 1e-5, f"delta_u_loc parity failed: max_err={max_du_err}"
        assert max_u_next_trunc_err < 1e-5, f"truncation u_next parity failed: {max_u_next_trunc_err}"
        assert max_du_next_trunc_err < 1e-5, f"truncation delta_u_next parity failed: {max_du_next_trunc_err}"
        assert min_wrong_w_diff > 1e-2, f"u_next unexpectedly close to post-reset W: {min_wrong_w_diff}"

        print(
            f"[PASS Test 1] init_act_std={init_act_std:.3f} sat=({h1_sat:.3f},{h2_sat:.3f}) "
            f"async_reset_steps={len(steps_with_resets)} truncs={trunc_count} "
            f"max_du_err={max_du_err:.2e} max_trunc_unext_err={max_u_next_trunc_err:.2e} "
            f"wrong_W_diff={min_wrong_w_diff:.3f}"
        )
    finally:
        envs.close()


def test_2_critic_identity_gradients_and_synthetic_recovery():
    device = _require_cuda()
    torch.manual_seed(2)

    obs_dim, hidden_dim, act_dim = 17, 64, 6
    m = 2 * hidden_dim + act_dim  # 134
    critic = PerceptronAdvantageCritic(obs_dim=obs_dim, num_perceptrons=m).to(device)

    # 1) Exact Q(x, 0) === V(x) identity (< 1e-6) + pre-projected cache parity
    x_probe = torch.randn((256, obs_dim), device=device)
    scale_probe = torch.rand((256, m), device=device) * 0.4 + 0.1
    zeros_du = torch.zeros((256, m), device=device)

    with torch.no_grad():
        q_zero, _, _, q_nl_zero_c, _, _ = critic.forward_full(x_probe, zeros_du, scale_probe)
        v_direct = critic.state_value(x_probe)
        cache = critic.encode_state_cache(x_probe)
        q_cache_zero = critic.q_from_state_cache(zeros_du, scale_probe, cache)

        id_err_full = float((q_zero - v_direct).abs().max().item())
        id_err_cache = float((q_cache_zero - v_direct).abs().max().item())
        q_nl_err = float(q_nl_zero_c.abs().max().item())
        assert id_err_full < 1e-6, f"Q(x, 0) != V(x) in forward_full: {id_err_full}"
        assert id_err_cache < 1e-6, f"Q(x, 0) != V(x) in q_from_state_cache: {id_err_cache}"
        assert q_nl_err < 1e-6, f"q_nl_centered(x, 0) != 0: {q_nl_err}"

        du_rand = torch.randn((256, m), device=device) * scale_probe
        q_full_rand = critic.q_value(x_probe, du_rand, scale_probe)
        q_cache_rand = critic.q_from_state_cache(du_rand, scale_probe, cache)
        cache_parity = float((q_full_rand - q_cache_rand).abs().max().item())
        assert cache_parity < 1e-5, f"Pre-projected q_from_state_cache mismatch: {cache_parity}"

    # 2) Nonzero dQ / d delta_u across all 3 layers at init
    du_req = (torch.randn((128, m), device=device) * 0.3).requires_grad_(True)
    q_out = critic.q_value(x_probe[:128], du_req, scale_probe[:128])
    grad_du = torch.autograd.grad(q_out.sum(), du_req)[0]
    g_l1 = float(grad_du[:, :hidden_dim].norm(dim=-1).mean().item())
    g_l2 = float(grad_du[:, hidden_dim : 2 * hidden_dim].norm(dim=-1).mean().item())
    g_l3 = float(grad_du[:, 2 * hidden_dim :].norm(dim=-1).mean().item())
    assert g_l1 > 1e-4 and g_l2 > 1e-4 and g_l3 > 1e-4, f"Zero init grads: {(g_l1, g_l2, g_l3)}"

    # 3) Test CriticLearner loss masking (all-done edge case!), q_clamp, and sigma_td EMA directly
    actor_tmp = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    learner_tmp = CriticLearner(
        PerceptronAdvantageCritic(obs_dim=obs_dim, num_perceptrons=m).to(device),
        actor_tmp,
        Args(compile=False, capture_update=False, use_q_clamp=True),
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
        torch.ones((64,), device=device),  # all terminated
        torch.zeros((64,), device=device),
    )
    _, metrics_done, _ = learner_tmp.step(b_all_done)
    assert float(metrics_done[2].item()) == 0.0, "L_du must be 0 on all-done batch"
    assert float(metrics_done[3].item()) == 0.0, "du_next_r2 must be 0 (not 1.0) on all-done batch"
    assert float(learner_tmp.max_q.item()) >= 2.5 - 1e-5, "max_q did not expand from targets"
    assert float(learner_tmp.sigma_td.item()) > 0.0

    # 4) Synthetic recovery test with heterogeneous scale_u: fit quadratic Q* + linear delta_u_next
    n_train, n_val = 8192, 1024
    w_v = torch.randn((obs_dim,), device=device) * 1.5
    w_v2 = torch.randn((obs_dim,), device=device) * 0.5
    a_g = torch.randn((obs_dim, m), device=device) * (1.2 / math.sqrt(obs_dim))
    b_g = torch.randn((m,), device=device) * 0.8
    curv_true = torch.linspace(0.5, 2.0, m, device=device)
    scale_base = torch.linspace(0.15, 0.55, m, device=device)

    f_x = 0.85 * torch.eye(obs_dim, device=device) + 0.05 * torch.randn((obs_dim, obs_dim), device=device)
    a_du = 0.80 * torch.eye(m, device=device) + (0.15 / math.sqrt(m)) * torch.randn((m, m), device=device)
    b_du = (0.35 / math.sqrt(obs_dim)) * torch.randn((obs_dim, m), device=device)

    def _sample_synth(n: int):
        x = torch.randn((n, obs_dim), device=device)
        du_norm = torch.randn((n, m), device=device)
        r_state = (x.square().mean(dim=-1, keepdim=True) + 0.25).sqrt()
        scale_u = (r_state * scale_base.unsqueeze(0)).clamp_min(1e-3)
        du = du_norm * scale_u
        g_star = x @ a_g + b_g
        v_star = x @ w_v + (x.square() @ w_v2) * 0.2
        q_star = v_star + (g_star * du).sum(dim=-1) - 0.5 * (curv_true * du.square()).sum(dim=-1)

        x_next = x @ f_x.T + 0.15 * torch.randn((n, obs_dim), device=device)
        du_next_norm = du_norm @ a_du.T + x_next @ b_du + 0.20 * torch.randn((n, m), device=device)
        return x, du, scale_u, du_norm, q_star, g_star, x_next, du_next_norm

    x_tr, du_tr, sc_tr, _, q_tr, _, xn_tr, dun_tr = _sample_synth(n_train)
    x_va, du_va, sc_va, _, q_va, g_star_va, xn_va, dun_va = _sample_synth(n_val)

    opt = torch.optim.Adam(critic.parameters(), lr=1e-3, eps=1e-5)
    batch_size = 256
    for _ in range(500):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        xb, dub, scb, qb, xnb, dunb = (
            x_tr[idx], du_tr[idx], sc_tr[idx], q_tr[idx], xn_tr[idx], dun_tr[idx]
        )
        with torch.no_grad():
            zs_next_sg = critic.encode_state(xnb)
        q_pred, _, _, _, _, z_su = critic.forward_full(xb, dub, scb)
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

    cache_va = critic.encode_state_cache(x_va)
    g_hat_acc = torch.zeros((n_val, m), device=device)
    for _ in range(4):
        xi = torch.randn((n_val, m), device=device)
        for sign in (1.0, -1.0):
            du_q = (sign * sc_va * xi).detach().requires_grad_(True)
            q_eval = critic.q_from_state_cache(du_q, sc_va, cache_va)
            g_hat_acc.add_(torch.autograd.grad(q_eval.sum(), du_q)[0].detach())
    g_hat = g_hat_acc / 8.0

    cos_all = float(F.cosine_similarity(g_hat.reshape(-1), g_star_va.reshape(-1), dim=0).item())
    cos_l1 = float(
        F.cosine_similarity(g_hat[:, :hidden_dim].reshape(-1), g_star_va[:, :hidden_dim].reshape(-1), dim=0).item()
    )
    cos_l2 = float(
        F.cosine_similarity(
            g_hat[:, hidden_dim : 2 * hidden_dim].reshape(-1),
            g_star_va[:, hidden_dim : 2 * hidden_dim].reshape(-1),
            dim=0,
        ).item()
    )
    cos_l3 = float(
        F.cosine_similarity(g_hat[:, 2 * hidden_dim :].reshape(-1), g_star_va[:, 2 * hidden_dim :].reshape(-1), dim=0).item()
    )

    with torch.no_grad():
        q_va_pred, _, _, _, _, z_su_va = critic.forward_full(x_va, du_va, sc_va)
        zs_next_va = critic.encode_state(xn_va)
        _, hat_du_va = critic.predict_aux(z_su_va, zs_next_va)
        du_mse = (hat_du_va - dun_va).square().mean()
        du_var = dun_va.var(unbiased=False)
        du_r2 = float((1.0 - du_mse / du_var).item())
        q_r2 = float((1.0 - (q_va_pred - q_va).square().mean() / q_va.var(unbiased=False)).item())

        q0_post = critic.q_value(x_va, torch.zeros_like(du_va), sc_va)
        v_post = critic.state_value(x_va)
        post_id_err = float((q0_post - v_post).abs().max().item())

    assert cos_all > 0.85, f"Synthetic gradient recovery too low: cos={cos_all:.4f}"
    assert du_r2 > 0.50, f"Synthetic du_next R^2 too low: {du_r2:.4f}"
    assert post_id_err < 1e-6, f"Post-training Q(x, 0) != V(x): {post_id_err}"

    print(
        f"[PASS Test 2] id_err={id_err_full:.2e} cache_err={cache_parity:.2e} "
        f"init_gnorm=({g_l1:.3f},{g_l2:.3f},{g_l3:.3f}) "
        f"synth_cos={cos_all:.4f} (L1={cos_l1:.3f},L2={cos_l2:.3f},L3={cos_l3:.3f}) "
        f"du_next_r2={du_r2:.4f} q_r2={q_r2:.4f}"
    )


def test_3_detached_isolation_exact_kl_and_sigma_dynamics():
    device = _require_cuda()
    torch.manual_seed(3)

    obs_dim, hidden_dim, act_dim = 17, 64, 6
    actor = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    critic = PerceptronAdvantageCritic(obs_dim=obs_dim, num_perceptrons=actor.num_perceptrons).to(device)
    m = actor.num_perceptrons

    # 1) Detached graph isolation: mu_1, mu_2, mu_3 MUST have ZERO autograd connection
    for mu in actor.mus:
        assert mu.requires_grad, "mu_l should have requires_grad=True to rigorously test isolation"
        mu.grad = None
    actor.log_sigma.grad = None

    x = torch.randn((512, obs_dim), device=device)
    xi_half = torch.randn((4, 512, m), device=device)

    g_u, g_ls_q, mean_cache, state_cache = compute_detached_actor_gradients(
        actor, critic, x, actor_eval_pairs=4, xi_half=xi_half
    )
    for mu in actor.mus:
        assert mu.grad is None, "compute_detached_actor_gradients populated mu.grad!"

    # Explicit autograd.grad & backward check against Q(x, delta_u)
    r_prev = mean_cache["r_prev"]
    scale_u = mean_cache["scale_u"]
    xi_all = torch.cat([xi_half, -xi_half], dim=0)
    q_sum = torch.zeros((), device=device)
    for k in range(xi_all.shape[0]):
        du_k = (r_prev * actor.log_sigma.exp()) * xi_all[k]
        q_sum = q_sum + critic.q_from_state_cache(du_k, scale_u, state_cache).mean()
    q_mean = q_sum / float(xi_all.shape[0])

    mu_grads = torch.autograd.grad(q_mean, list(actor.mus), allow_unused=True, retain_graph=True)
    assert all(g is None for g in mu_grads), f"mu_1..3 leaked into Q autograd graph: {mu_grads}"
    exact_ls_grad = torch.autograd.grad(q_mean, actor.log_sigma, retain_graph=True)[0]
    ls_parity = float((g_ls_q - exact_ls_grad).abs().max().item())
    assert ls_parity < 1e-5, f"g_ls_q vs autograd.grad(Q, log_sigma) mismatch: {ls_parity}"

    q_mean.backward()
    for mu in actor.mus:
        assert mu.grad is None, "q_mean.backward() leaked gradient into mu!"
    assert actor.log_sigma.grad is not None and torch.isfinite(actor.log_sigma.grad).all()
    actor.log_sigma.grad = None

    # 2) Exact per-layer KL match (< 1e-5) + Fisher optimality under HETEROGENEOUS sigma_{l,i}!
    with torch.no_grad():
        # Strong per-perceptron sigma specialization: unit 0 locked-in at 0.02, others exploring at 0.40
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

    target_kl = 0.03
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
        assert err < 1e-5, f"Layer {l + 1} KL mismatch: got {kl_nat:.8f}, want {kl_per_layer:.8f}"

        # Linear gain E[<g_l, Delta_l h_l>] MUST be strictly higher for exact Fisher metric!
        lin_gain_nat = float((g_u[:, sl] * du_nat).sum(dim=-1).mean().item())
        lin_gain_unw = float((g_u[:, sl] * du_unw).sum(dim=-1).mean().item())
        assert lin_gain_nat > lin_gain_unw * 1.5, (
            f"Layer {l + 1}: exact Fisher natural gradient should strongly beat unweighted C_l "
            f"under heterogeneous sigma ({lin_gain_nat:.4f} vs {lin_gain_unw:.4f})"
        )
        gain_ratios.append(lin_gain_nat / max(1e-12, lin_gain_unw))

    # 3) Verify detached_actor_update chain-rule diagnostic uses PRE-update mu_2, mu_3!
    # Construct a critic whose Q(x, delta_u) is linear in u_3 via exact chain rule through PRE-update mu_2, mu_3.
    with torch.no_grad():
        actor.log_sigma.fill_(math.log(0.25))
    h_pre = actor.forward_mean_detached(x)
    h1_pre, h2_pre = h_pre["h_acts"]
    w3_pre = actor.mu_3[:, :-1].detach().clone()
    w2_pre = actor.mu_2[:, :-1].detach().clone()

    class _ExactChainCritic(PerceptronAdvantageCritic):
        """Returns Q = <g_chain_pre, delta_u> so true pre-update cos_l1 & cos_l2 === 1.0."""

        def __init__(self, obs_d: int, n_p: int, g3_const: torch.Tensor):
            super().__init__(obs_d, n_p)
            self.register_buffer("_g3_c", g3_const)

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            g3 = self._g3_c.expand(x_in.shape[0], -1)
            g2 = (g3 @ w3_pre) * (1.0 - h2_pre.square())
            g1 = (g2 @ w2_pre) * (1.0 - h1_pre.square())
            return (torch.cat([g1, g2, g3], dim=-1),)

        def q_from_state_cache(self, delta_u, scale_u, state_cache):
            return (state_cache[0] * delta_u).sum(dim=-1)

    chain_critic = _ExactChainCritic(obs_dim, m, torch.ones((1, act_dim), device=device)).to(device)
    p_m, cr_m = detached_actor_update(
        actor,
        chain_critic,
        x,
        torch.zeros(obs_dim, device=device),
        torch.ones(obs_dim, device=device),
        torch.tensor(10.0, device=device),
        Args(actor_kl_target=0.15, actor_eval_pairs=2, ls_pairs=1),
    )
    assert float(p_m["policy/alpha_ls"].item()) == 1.0, "Line search should accept alpha=1.0 on linear Q"
    assert float(cr_m["credit/cos_l1_vs_chain"].item()) > 0.9999, "cos_l1 used post-update mu!"
    assert float(cr_m["credit/cos_l2_vs_chain"].item()) > 0.9999, "cos_l2 used post-update mu!"

    # 4) Per-perceptron sigma dynamics via compute_detached_actor_gradients on quadratic critics
    surp_coef = 0.5
    sigma_td = torch.tensor(10.0, device=device)
    r_prev = actor.forward_mean_detached(x)["r_prev"]
    r_sq_mean = r_prev.square().mean(dim=0)

    class _QuadraticCritic(PerceptronAdvantageCritic):
        def __init__(self, obs_d: int, n_p: int, coeffs: torch.Tensor):
            super().__init__(obs_d, n_p)
            self.register_buffer("_coeffs", coeffs)

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            return ()

        def q_from_state_cache(self, delta_u, scale_u, state_cache):
            return 0.5 * (self._coeffs * delta_u.square()).sum(dim=-1)

    # Fixed per-state unit-variance antithetic probes so E_k[xi^2] == 1 at every (n, i)
    xi_unit = torch.randn((4, x.shape[0], m), device=device)
    xi_unit = xi_unit / xi_unit.square().mean(dim=0, keepdim=True).sqrt()

    # 4a) Convex Q -> sigma strictly expands everywhere via compute_detached_actor_gradients
    c_convex = torch.linspace(0.5, 2.0, m, device=device)
    conv_critic = _QuadraticCritic(obs_dim, m, +c_convex).to(device)
    sigma_before = actor.log_sigma.detach().exp().clone()
    for _ in range(10):
        _, g_ls_q_conv, _, _ = compute_detached_actor_gradients(
            actor, conv_critic, x, actor_eval_pairs=4, xi_half=xi_unit
        )
        update_actor_log_sigma(
            actor, g_ls_q_conv, sigma_td, surp_coef=surp_coef, sigma_lr=5.0, max_d_log_sigma=0.05
        )
    sigma_after_conv = actor.log_sigma.detach().exp()
    assert bool((sigma_after_conv > sigma_before).all().item()), "sigma failed to expand on convex Q"

    # 4b) Concave Q -> exact equilibrium sigma*_i = sqrt((surp_coef / M) * sigma_td / (c_i * E[r_i^2]))
    c_concave = torch.logspace(math.log10(0.05), math.log10(5.0), m, device=device)
    conc_critic = _QuadraticCritic(obs_dim, m, -c_concave).to(device)
    sigma_star = torch.sqrt(((surp_coef / float(m)) * sigma_td) / (c_concave * r_sq_mean))
    assert bool((sigma_star > 0.02).all().item()) and bool((sigma_star < 1.2).all().item())

    # Shrink from 2.2 * sigma_star down to sigma_star via compute_detached_actor_gradients
    with torch.no_grad():
        actor.log_sigma.copy_((sigma_star * 2.2).clamp(0.01, 1.45).log())
    for _ in range(400):
        _, g_ls_q_conc, _, _ = compute_detached_actor_gradients(
            actor, conc_critic, x, actor_eval_pairs=4, xi_half=xi_unit
        )
        update_actor_log_sigma(
            actor, g_ls_q_conc, sigma_td, surp_coef=surp_coef, sigma_lr=10.0, max_d_log_sigma=0.05
        )
    rel_err_shrink = float(((actor.log_sigma.detach().exp() - sigma_star).abs() / sigma_star).max().item())
    assert rel_err_shrink < 0.02, f"Concave shrink equilibrium error too large: {rel_err_shrink:.4f}"

    # Expand from 0.4 * sigma_star up to sigma_star via compute_detached_actor_gradients
    with torch.no_grad():
        actor.log_sigma.copy_((sigma_star * 0.4).clamp(0.015, 1.45).log())
    for _ in range(400):
        _, g_ls_q_conc, _, _ = compute_detached_actor_gradients(
            actor, conc_critic, x, actor_eval_pairs=4, xi_half=xi_unit
        )
        update_actor_log_sigma(
            actor, g_ls_q_conc, sigma_td, surp_coef=surp_coef, sigma_lr=10.0, max_d_log_sigma=0.05
        )
    rel_err_expand = float(((actor.log_sigma.detach().exp() - sigma_star).abs() / sigma_star).max().item())
    assert rel_err_expand < 0.02, f"Concave expand equilibrium error too large: {rel_err_expand:.4f}"

    print(
        f"[PASS Test 3] ls_grad_parity={ls_parity:.2e} max_kl_err={max_kl_err:.2e} "
        f"fisher_gain_ratio=({gain_ratios[0]:.1f}x,{gain_ratios[1]:.1f}x,{gain_ratios[2]:.1f}x) "
        f"eq_rel_err=({rel_err_shrink:.4f},{rel_err_expand:.4f})"
    )


def _test_replay_eviction(device: torch.device) -> None:
    """Verify ring-buffer wrap-around evicts stale outlier priorities instead of propagating them."""
    buf = TrajectoryReplayBuffer(
        history_span=2, rollout_size=64, obs_dim=4, num_perceptrons=8, device=device, use_lap=True
    )
    zeros = lambda *shape: torch.zeros(shape, device=device)
    # Slot 0: add rollout and inject a massive outlier priority into slot 0
    buf.add_rollout(zeros(64, 4), zeros(64, 4), zeros(64, 8), zeros(64, 8), zeros(64), zeros(64), zeros(64))
    buf.update_priorities(torch.tensor([3], device=device), torch.tensor([10_000.0], device=device))
    assert float(buf.max_priority.item()) > 30.0

    # Slot 1: add rollout (gets high initial priority), then relax all slot 1 priorities to ~1.0
    buf.add_rollout(zeros(64, 4), zeros(64, 4), zeros(64, 8), zeros(64, 8), zeros(64), zeros(64), zeros(64))
    buf.update_priorities(torch.arange(64, 128, device=device), torch.ones(64, device=device))

    # Wrap around and overwrite slot 0: the 10_000 outlier MUST be evicted so new max_priority == 1.0!
    buf.add_rollout(zeros(64, 4), zeros(64, 4), zeros(64, 8), zeros(64, 8), zeros(64), zeros(64), zeros(64))
    assert float(buf.max_priority.item()) <= 1.0 + 1e-5, (
        f"Evicted outlier priority survived wrap-around: max_priority={buf.max_priority.item()}"
    )
    assert float(buf.priorities[:64].max().item()) <= 1.0 + 1e-5


def _run_e2e_mode(
    *, compile_flag: bool, capture_flag: bool, device: torch.device
) -> tuple[float, dict[str, float], dict[str, float]]:
    torch.manual_seed(1)
    np.random.seed(1)
    args = Args(
        env_id="HalfCheetah-v4",
        num_envs=16,
        num_steps=128,
        history_span=3,  # 5 iterations will fill and wrap around the ring buffer!
        critic_batch_size=256,
        critic_updates=32,
        actor_eval_pairs=4,
        ls_pairs=2,
        use_lap=True,
        recency_decay=0.9,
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
        critic = PerceptronAdvantageCritic(
            obs_dim=obs_dim, num_perceptrons=actor.num_perceptrons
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
        phase_ms: dict[str, float] = {}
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
            with timer.span("critic", use_cuda=True):
                c_metrics = learner.train_iteration(replay, actor, obs_mean_t, obs_std_t)
            with timer.span("update", use_cuda=True):
                p_metrics, cr_metrics = detached_actor_update(
                    actor,
                    learner.critic,
                    batch.fields["raw_obs"].reshape(args.batch_size, obs_dim),
                    obs_mean_t,
                    obs_std_t,
                    learner.sigma_td,
                    args,
                )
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

        assert (critic.zs1.weight.detach() - critic_w_init).abs().max().item() > 1e-5
        assert (actor.log_sigma.detach() - math.log(args.init_sigma_hidden)).abs().max().item() > 1e-6
        assert accepted_any and (actor.mu_1.detach() - mu1_init).abs().max().item() > 1e-6, (
            "Actor mu_1 did not update across 5 iterations!"
        )

        # Checkpoint save/load round-trip:
        # (a) fresh learner (same mode), (b) ALREADY-GRAPHED learner re-capture, (c) cross-mode eager load
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "pc_v1.cleanrl_model")
            save_checkpoint(ckpt_path, actor, learner, obs_norm, global_step, args)

            # (a) Fresh learner
            actor_re = PerceptronActor(
                obs_dim=obs_dim,
                act_dim=act_dim,
                hidden_dim=args.hidden_dim,
                action_low=envs.single_action_space.low,
                action_high=envs.single_action_space.high,
                obs_clip=args.obs_clip,
            ).to(device)
            critic_re = PerceptronAdvantageCritic(
                obs_dim=obs_dim, num_perceptrons=actor_re.num_perceptrons
            ).to(device)
            learner_re = CriticLearner(critic_re, actor_re, args, device)
            obs_norm_re = TrackingPooledObsNorm(args.num_envs, obs_shape, clip=args.obs_clip)

            step_re = load_checkpoint(ckpt_path, actor_re, learner_re, obs_norm_re, device)
            assert step_re == global_step
            for k, v in actor.state_dict().items():
                torch.testing.assert_close(actor_re.state_dict()[k], v, rtol=0, atol=0)
            for k, v in learner.critic.state_dict().items():
                torch.testing.assert_close(learner_re.critic.state_dict()[k], v, rtol=0, atol=0)
            for k, v in learner.critic_target.state_dict().items():
                torch.testing.assert_close(learner_re.critic_target.state_dict()[k], v, rtol=0, atol=0)
            np.testing.assert_array_equal(obs_norm_re.means, obs_norm.means)
            np.testing.assert_array_equal(obs_norm_re.variances, obs_norm.variances)
            np.testing.assert_array_equal(obs_norm_re.counts, obs_norm.counts)
            torch.testing.assert_close(learner_re.td_mse_ema, learner.td_mse_ema, rtol=0, atol=0)
            torch.testing.assert_close(learner_re.min_q, learner.min_q, rtol=0, atol=0)
            torch.testing.assert_close(learner_re.max_q, learner.max_q, rtol=0, atol=0)

            obs_mean_re, obs_std_re = obs_norm_re.device_frame(device)
            post_metrics = learner_re.train_iteration(replay, actor_re, obs_mean_re, obs_std_re, num_updates=4)
            assert all(np.isfinite(v) for v in gather_metrics(post_metrics).values())

            # (b) Reload into ALREADY-GRAPHED learner (verifies _captured invalidation & re-capture!)
            step_re2 = load_checkpoint(ckpt_path, actor_re, learner_re, obs_norm_re, device)
            assert step_re2 == global_step and learner_re._captured is None
            post_metrics2 = learner_re.train_iteration(replay, actor_re, obs_mean_re, obs_std_re, num_updates=4)
            assert all(np.isfinite(v) for v in gather_metrics(post_metrics2).values())

            # (c) Cross-mode reload (graphed checkpoint -> eager learner)
            eager_args = Args(compile=False, capture_update=False, critic_batch_size=args.critic_batch_size)
            learner_eager = CriticLearner(
                PerceptronAdvantageCritic(obs_dim=obs_dim, num_perceptrons=actor_re.num_perceptrons).to(device),
                actor_re,
                eager_args,
                device,
            )
            load_checkpoint(ckpt_path, actor_re, learner_eager, obs_norm_re, device)
            post_eager = learner_eager.train_iteration(replay, actor_re, obs_mean_re, obs_std_re, num_updates=2)
            assert all(np.isfinite(v) for v in gather_metrics(post_eager).values())

        transfer.close()
        return steady_ms, logged, phase_ms
    finally:
        envs.close()


def _test_eager_vs_compiled_step_parity(device: torch.device) -> float:
    """Verify eager and compiled+CUDA-graphed critic steps produce matching weights & metrics."""
    torch.manual_seed(99)
    obs_dim, hidden_dim, act_dim = 17, 64, 6
    m = 2 * hidden_dim + act_dim
    actor = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    critic_e = PerceptronAdvantageCritic(obs_dim=obs_dim, num_perceptrons=m).to(device)
    critic_c = PerceptronAdvantageCritic(obs_dim=obs_dim, num_perceptrons=m).to(device)
    critic_c.load_state_dict(critic_e.state_dict())

    learner_e = CriticLearner(critic_e, actor, Args(compile=False, capture_update=False), device)
    learner_c = CriticLearner(critic_c, actor, Args(compile=True, capture_update=True), device)

    obs_mean = torch.zeros(obs_dim, device=device)
    obs_std = torch.ones(obs_dim, device=device)
    learner_e._stage_iteration_state(actor, obs_mean, obs_std)
    learner_c._stage_iteration_state(actor, obs_mean, obs_std)

    batch = (
        torch.randn((256, obs_dim), device=device),
        torch.randn((256, obs_dim), device=device),
        torch.randn((256, m), device=device) * 0.3,
        torch.randn((256, m), device=device) * 0.3,
        torch.randn((256,), device=device),
        torch.zeros((256,), device=device),
        torch.zeros((256,), device=device),
    )
    _, m_e, g_e = learner_e.step(batch)
    _, m_c, g_c = learner_c.step(batch)
    max_metric_diff = float((m_e - m_c).abs().max().item())
    max_param_diff = max(
        float((pe - pc).abs().max().item())
        for pe, pc in zip(critic_e.parameters(), critic_c.parameters())
    )
    assert max_metric_diff < 1e-4, f"Eager vs compiled metrics diverged: {max_metric_diff}"
    assert max_param_diff < 1e-5, f"Eager vs compiled updated weights diverged: {max_param_diff}"
    assert abs(float((g_e - g_c).item())) < 1e-3
    return max_param_diff


def test_4_end_to_end_eager_compiled_and_checkpoint():
    device = _require_cuda()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)

    _test_replay_eviction(device)
    parity_diff = _test_eager_vs_compiled_step_parity(device)
    eager_ms, _, eager_phases = _run_e2e_mode(compile_flag=False, capture_flag=False, device=device)
    compiled_ms, compiled_metrics, comp_phases = _run_e2e_mode(
        compile_flag=True, capture_flag=True, device=device
    )

    assert eager_ms < 2000.0 and compiled_ms < 2000.0, (
        f"Unexpectedly slow iteration: eager={eager_ms:.1f}ms, compiled={compiled_ms:.1f}ms"
    )
    phase_str = " ".join(f"{k}={comp_phases.get(k, 0.0):.1f}ms" for k in ("env", "rollout", "critic", "update", "diagnostics"))
    print(
        f"[PASS Test 4] step_parity={parity_diff:.2e} "
        f"eager={eager_ms:.1f}ms/iter compiled+graphed={compiled_ms:.1f}ms/iter "
        f"(speedup={eager_ms / max(1e-3, compiled_ms):.2f}x) [{phase_str}] "
        f"td={compiled_metrics['critic/td_loss']:.2f} ev={compiled_metrics['critic/prefit_ev']:.2f} "
        f"duR2={compiled_metrics['critic/du_next_r2']:.2f} act_std={compiled_metrics['policy/action_std']:.3f}"
    )


def main():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    test_1_rollout_persistence_antithetic_and_truncation_parity()
    test_2_critic_identity_gradients_and_synthetic_recovery()
    test_3_detached_isolation_exact_kl_and_sigma_dynamics()
    test_4_end_to_end_eager_compiled_and_checkpoint()
    print("ALL 4 GPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
