"""Rigorous GPU unit tests for Per-Trajectory Weight-Sampled Detached Per-Perceptron Critic v4.

Covers:
1. Rollout persistence, async cross-step antithetic episode pairing, exact
   ``delta_u_loc`` parity (< 1e-5), exact truncation ``u_next`` parity (< 1e-5,
   OLD ``W_e`` on ``final_observation`` before reset), ``sync_from_actor``, and
   exact ``slot_sigma`` storage/retrieval across wrap-around (0.0 error).
2. Plain critic ``encode_state_cache`` parity (< 1e-6), zero ``V(s)`` / zero
   ``du=0`` extrapolation / fixed ``const_scale`` invariance, nonzero init
   gradients across all 3 layers, ``CriticLearner`` masking/clamp/EMA, and
   synthetic nonlinear quadratic+cubic ``Q*(x, du)`` + ``du_next`` recovery
   (``synth_cos > 0.90``, ``q_r2 > 0.95``, ``du_next_r2 > 0.90``).
3. Detached graph isolation (``mu_1..3`` untouched by autograd), exact global
   Gaussian KL bisection accuracy (``|KL_exact - actor_kl_target| < 1e-6``
   including large positive & negative ``d_ls``), automatic signal-proportional
   KL allocation (``g_3 >> g_1`` -> ``kl_share_l3 > 0.85``), pre-update
   chain-rule cosine consistency, self-braking concave ``sigma`` shrinking
   (smooth, never collapses in 1 step), and joint ``(mu, sigma)`` CRN line
   search acceptance + backtracking + rejection.
4. Replay wrap-around outlier eviction, eager vs compiled+CUDA-graphed
   multi-round critic step parity (< 1e-5), multi-round compiled+graphed
   HalfCheetah end-to-end speed & metric check, checkpoint save/load roundtrip
   (fresh, already-graphed re-capture, cross-mode), deterministic ``act_mean``
   parity, and real ``SIGTERM`` graceful checkpoint save/load.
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

import cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v4 as pc_v4
from cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v4 import (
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
    exact_gaussian_kl_np,
    exact_gaussian_sigma_kl_np,
    load_checkpoint,
    run_interleaved_rounds,
    save_checkpoint,
    solve_exact_gaussian_kl_eta,
    solve_joint_natural_step,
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


def test_1_rollout_persistence_antithetic_truncation_and_slot_sigma():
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
        assert len(reset_obs_list) >= 4

        done_arr = np.stack(done_hist, axis=0)
        trunc_arr = np.stack(trunc_hist, axis=0)
        steps_with_resets = np.flatnonzero(done_arr.any(axis=1))
        assert len(steps_with_resets) >= 8

        # Trajectory weight persistence: bit-identical mid-episode, redrawn on done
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

        # Async cross-step antithetic pairing across all draws
        assert len(drawn_eps) >= 8
        for pair_idx in range(0, (len(drawn_eps) // 2) * 2, 2):
            for l in range(3):
                err = np.max(np.abs(drawn_eps[pair_idx][l] + drawn_eps[pair_idx + 1][l]))
                assert err < 1e-7

        # Exact delta_u_loc == delta_W @ h_aug parity (< 1e-5) & truncation u_next parity (< 1e-5)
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

        # Exact slot_sigma retrieval (0.0 error) across multiple slots and ring-buffer wrap-around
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
        # After 5 insertions into span=3: slot 0=s3, slot 1=s4, slot 2=s2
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
        assert slot_sigma_err == 0.0, f"slot_sigma retrieval mismatch: {slot_sigma_err}"

        # sync_from_actor updates W_e while preserving eps_e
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

        print(
            f"[PASS Test 1] async_reset_steps={len(steps_with_resets)} truncs={trunc_count} "
            f"max_du_err={max_du_err:.2e} max_trunc_unext_err={max_u_next_trunc_err:.2e} "
            f"wrong_W_diff={min_wrong_w_diff:.3f} slot_sigma_err={slot_sigma_err:.1f}"
        )
    finally:
        envs.close()


def test_2_plain_critic_cache_parity_and_synthetic_nonlinear_recovery():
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

    # 1) Zero V(s) / zero g_lin / zero du=0 extrapolation / fixed const_scale buffer
    for forbidden in ("v1", "v2", "g1", "g2", "state_value", "head_c_raw", "head_L_raw"):
        assert not hasattr(critic, forbidden), f"PlainPerceptronCritic must not have {forbidden}"
    assert critic.const_scale.shape == (m,)
    assert torch.allclose(critic.const_scale[: 2 * hidden_dim], torch.full((2 * hidden_dim,), 0.25, device=device))
    assert torch.allclose(critic.const_scale[2 * hidden_dim :], torch.full((act_dim,), 0.50, device=device))

    # 2) Pre-projected encode_state_cache parity (< 1e-6) on random on-shell (x, du)
    x_probe = torch.randn((256, obs_dim), device=device)
    du_probe = torch.randn((256, m), device=device) * critic.const_scale
    with torch.no_grad():
        q_direct = critic.q_value(x_probe, du_probe)
        cache = critic.encode_state_cache(x_probe)
        assert len(cache) == 3
        q_cached = critic.q_from_state_cache(du_probe, cache)
        cache_err = float((q_direct - q_cached).abs().max().item())
        assert cache_err < 1e-6, f"encode_state_cache parity failed: {cache_err:.2e}"

    # 3) Nonzero init gradients dQ/d du across all 3 layers (purely on-shell)
    du_req = du_probe[:128].detach().clone().requires_grad_(True)
    q_init = critic.q_value(x_probe[:128], du_req)
    grad_init = torch.autograd.grad(q_init.sum(), du_req)[0]
    g_l1 = float(grad_init[:, :hidden_dim].norm(dim=-1).mean().item())
    g_l2 = float(grad_init[:, hidden_dim : 2 * hidden_dim].norm(dim=-1).mean().item())
    g_l3 = float(grad_init[:, 2 * hidden_dim :].norm(dim=-1).mean().item())
    assert g_l1 > 1e-4 and g_l2 > 1e-4 and g_l3 > 1e-4, f"Zero init grads: {(g_l1, g_l2, g_l3)}"

    # 4) CriticLearner masking (all-done batch), q_clamp, and sigma_td EMA check
    actor_tmp = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    learner_tmp = CriticLearner(
        PlainPerceptronCritic(obs_dim=obs_dim, num_perceptrons=m, actor_hidden_dim=hidden_dim).to(device),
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
        torch.ones((64,), device=device),
        torch.zeros((64,), device=device),
        torch.full((64, m), 0.25, device=device),
    )
    _, metrics_done, _ = learner_tmp.step(b_all_done)
    assert float(metrics_done[2].item()) == 0.0, "L_du must be 0 on all-done batch"
    assert float(metrics_done[3].item()) == 0.0, "du_next_r2 must be 0 on all-done batch"
    assert float(learner_tmp.max_q.item()) >= 2.5 - 1e-5
    assert float(learner_tmp.sigma_td.item()) > 0.0

    # 5) Synthetic nonlinear quadratic + cubic Q*(x, du) & du_next recovery
    #    Low-rank + state-dependent nonlinear landscape across all 3 layers (no V/g_lin shortcut!).
    n_train, n_val = 65_536, 2048
    rank_nl = 12
    w_v = torch.randn((obs_dim,), device=device) * 0.8
    w_v2 = torch.randn((obs_dim,), device=device) * 0.15
    a_g = torch.randn((obs_dim, m), device=device) * (0.45 / math.sqrt(obs_dim))
    b_g = torch.randn((m,), device=device) * 0.6
    # Concave quadratic + nonlinear cubic terms in du_scaled coordinates
    p_quad = torch.randn((m, rank_nl), device=device) / math.sqrt(m)
    w_quad = torch.linspace(0.5, 1.2, rank_nl, device=device)
    p_cubic = torch.randn((m, rank_nl), device=device) / math.sqrt(m)
    w_cubic = torch.linspace(-0.5, 0.5, rank_nl, device=device)
    cs = critic.const_scale
    scale_beh = cs * torch.linspace(0.8, 1.2, m, device=device)

    f_x = 0.85 * torch.eye(obs_dim, device=device) + 0.05 * torch.randn((obs_dim, obs_dim), device=device)
    a_du = 0.85 * torch.eye(m, device=device) + (0.10 / math.sqrt(m)) * torch.randn((m, m), device=device)
    b_du = (0.30 / math.sqrt(obs_dim)) * torch.randn((obs_dim, m), device=device)

    def _eval_q_star_and_grad(x: torch.Tensor, du: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        du_s = du / cs
        g_lin = x @ a_g + b_g
        v_part = x @ w_v + (x.square() @ w_v2)
        proj_q = du_s @ p_quad
        proj_c = du_s @ p_cubic
        q_quad = -0.5 * (w_quad * proj_q.square()).sum(dim=-1)
        q_cubic = (1.0 / 3.0) * (w_cubic * proj_c.pow(3)).sum(dim=-1)
        q_star = v_part + (g_lin * du_s).sum(dim=-1) + q_quad + q_cubic

        dq_d_dus = g_lin - (proj_q * w_quad) @ p_quad.T + (proj_c.square() * w_cubic) @ p_cubic.T
        grad_du = dq_d_dus / cs
        return q_star, grad_du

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
    x_va, du_va, sc_va, q_va, grad_va, xn_va, dun_va = _sample_synth(n_val)

    # Confirm quadratic and cubic terms are genuinely non-trivial
    with torch.no_grad():
        du_s_va = du_va / cs
        cubic_std = float(((1.0 / 3.0) * (w_cubic * (du_s_va @ p_cubic).pow(3)).sum(dim=-1)).std().item())
        quad_std = float((-0.5 * (w_quad * (du_s_va @ p_quad).square()).sum(dim=-1)).std().item())
        assert cubic_std > 0.3 and quad_std > 0.5, f"Nonlinear terms too weak: quad={quad_std}, cubic={cubic_std}"

    opt = torch.optim.Adam(critic.parameters(), lr=1.5e-3, eps=1e-5)
    n_steps = 2000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    batch_size = 512
    for _ in range(n_steps):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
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

    # On-shell gradient cosine (both pointwise at du_va and antithetic E_xi[dQ/d du])
    cache_va = critic.encode_state_cache(x_va)
    du_va_req = du_va.detach().clone().requires_grad_(True)
    q_va_cached = critic.q_from_state_cache(du_va_req, cache_va)
    g_hat_pt = torch.autograd.grad(q_va_cached.sum(), du_va_req)[0].detach()
    cos_pt = float(F.cosine_similarity(g_hat_pt.reshape(-1), grad_va.reshape(-1), dim=0).item())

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
    g_hat_mc.mul_(1.0 / 8.0)
    g_star_mc.mul_(1.0 / 8.0)
    synth_cos = float(F.cosine_similarity(g_hat_mc.reshape(-1), g_star_mc.reshape(-1), dim=0).item())
    cos_l1 = float(
        F.cosine_similarity(g_hat_mc[:, :hidden_dim].reshape(-1), g_star_mc[:, :hidden_dim].reshape(-1), dim=0).item()
    )
    cos_l2 = float(
        F.cosine_similarity(
            g_hat_mc[:, hidden_dim : 2 * hidden_dim].reshape(-1),
            g_star_mc[:, hidden_dim : 2 * hidden_dim].reshape(-1),
            dim=0,
        ).item()
    )
    cos_l3 = float(
        F.cosine_similarity(
            g_hat_mc[:, 2 * hidden_dim :].reshape(-1),
            g_star_mc[:, 2 * hidden_dim :].reshape(-1),
            dim=0,
        ).item()
    )

    with torch.no_grad():
        q_va_pred, _, z_su_va = critic.forward_full(x_va, du_va)
        zs_next_va = critic.encode_state(xn_va)
        _, hat_du_va = critic.predict_aux(z_su_va, zs_next_va)
        q_r2 = float((1.0 - (q_va_pred - q_va).square().mean() / q_va.var(unbiased=False)).item())
        du_r2 = float((1.0 - (hat_du_va - dun_va).square().mean() / dun_va.var(unbiased=False)).item())
        post_cache_err = float((q_va_pred - critic.q_from_state_cache(du_va, cache_va)).abs().max().item())
        post_cache_rel = post_cache_err / max(1.0, float(q_va_pred.abs().max().item()))

    assert post_cache_rel < 1e-6, (
        f"Post-training cache relative parity failed: rel={post_cache_rel:.2e} abs={post_cache_err:.2e}"
    )
    assert synth_cos > 0.90, f"Synthetic antithetic gradient cosine too low: {synth_cos:.4f}"
    assert cos_pt > 0.90, f"Synthetic pointwise gradient cosine too low: {cos_pt:.4f}"
    assert q_r2 > 0.95, f"Synthetic Q R^2 too low: {q_r2:.4f}"
    assert du_r2 > 0.90, f"Synthetic du_next R^2 too low: {du_r2:.4f}"

    print(
        f"[PASS Test 2] cache_err={cache_err:.2e} init_gnorm=({g_l1:.3f},{g_l2:.3f},{g_l3:.3f}) "
        f"synth_cos={synth_cos:.4f} (pt={cos_pt:.4f}; L1={cos_l1:.3f},L2={cos_l2:.3f},L3={cos_l3:.3f}) "
        f"q_r2={q_r2:.4f} du_next_r2={du_r2:.4f}"
    )


def test_3_detached_isolation_global_kl_bisection_allocation_and_sigma():
    device = _require_cuda()
    torch.manual_seed(3)

    obs_dim, hidden_dim, act_dim = 17, 64, 6
    actor = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    critic = PlainPerceptronCritic(
        obs_dim=obs_dim, num_perceptrons=actor.num_perceptrons, actor_hidden_dim=hidden_dim
    ).to(device)
    m = actor.num_perceptrons

    # 1) Detached graph isolation: mu_1..3 MUST have zero autograd connection
    for mu in actor.mus:
        assert mu.requires_grad
        mu.grad = None
    actor.log_sigma.grad = None

    x = torch.randn((512, obs_dim), device=device)
    xi_half = torch.randn((4, 512, m), device=device)

    g_u, g_ls, g_ls_q, mean_cache, state_cache = compute_detached_actor_gradients(
        actor, critic, x, actor_eval_pairs=4, ent_coef=0.05, xi_half=xi_half
    )
    for mu in actor.mus:
        assert mu.grad is None, "compute_detached_actor_gradients populated mu.grad!"
    assert float((g_ls - (g_ls_q + 0.05)).abs().max().item()) < 1e-6

    r_prev = mean_cache["r_prev"]
    xi_all = torch.cat([xi_half, -xi_half], dim=0)
    q_sum = torch.zeros((), device=device)
    for k in range(xi_all.shape[0]):
        du_k = (r_prev * actor.log_sigma.exp()) * xi_all[k]
        q_sum = q_sum + critic.q_from_state_cache(du_k, state_cache).mean()
    q_mean = q_sum / float(xi_all.shape[0])

    mu_grads = torch.autograd.grad(q_mean, list(actor.mus), allow_unused=True, retain_graph=True)
    assert all(g is None for g in mu_grads), f"mu_1..3 leaked into Q autograd graph: {mu_grads}"
    exact_ls_grad = torch.autograd.grad(q_mean, actor.log_sigma, retain_graph=True)[0]
    ls_parity = float((g_ls_q - exact_ls_grad).abs().max().item())
    assert ls_parity < 1e-5, f"g_ls_q vs autograd.grad(Q, log_sigma) mismatch: {ls_parity}"

    q_mean.backward()
    for mu in actor.mus:
        assert mu.grad is None
    assert actor.log_sigma.grad is not None and torch.isfinite(actor.log_sigma.grad).all()
    actor.log_sigma.grad = None

    # 2) Exact global Gaussian KL bisection accuracy (< 1e-6) across all regimes, including large positive d_ls!
    rng = np.random.default_rng(123)
    kl_cases = [
        ("mixed", 2.5, rng.normal(0.0, 1.5, size=m), 0.09),
        ("large_pos_dls", 0.01, np.concatenate([[1000.0, 250.0], np.full(m - 2, 0.5)]), 0.09),
        ("all_pos_huge", 0.0, np.linspace(10.0, 500.0, m), 0.25),
        ("all_neg_huge", 0.0, -np.linspace(10.0, 500.0, m), 0.25),
        ("single_pos_spike", 0.0, np.concatenate([[5000.0], np.zeros(m - 1)]), 0.09),
        ("single_neg_spike", 0.0, np.concatenate([[-5000.0], np.zeros(m - 1)]), 0.09),
        ("pure_mean", 12.3, np.zeros(m), 0.09),
        ("tiny_target", 4.0, rng.normal(0.5, 2.0, size=m), 1e-4),
    ]
    max_bisect_err = 0.0
    t_b0 = time.perf_counter()
    for name, k_mu, d_vec, target in kl_cases:
        eta = solve_exact_gaussian_kl_eta(k_mu, d_vec, target)
        kl_got = exact_gaussian_kl_np(eta, k_mu, d_vec)
        err = abs(kl_got - target)
        max_bisect_err = max(max_bisect_err, err)
        assert err < 1e-6, f"KL bisection failed on case '{name}': got={kl_got:.10f} want={target:.10f}"
        if name == "single_pos_spike":
            # Confirm quadratic guess WOULD have overshot exact KL while bisection nailed it!
            eta_quad = math.sqrt(target / float(np.sum(d_vec * d_vec)))
            kl_quad = exact_gaussian_kl_np(eta_quad, k_mu, d_vec)
            assert kl_quad > target * 1.15, f"Expected asymmetric overshoot on positive spike: {kl_quad}"
            assert eta < eta_quad
    bisect_us = (time.perf_counter() - t_b0) * 1e6 / len(kl_cases)

    # Also verify exact Global KL & Per-Layer KL modes inside solve_joint_natural_step
    for per_layer in (False, True):
        si = solve_joint_natural_step(
            mean_cache["h_augs"],
            g_u,
            torch.full((m,), 50.0, device=device),  # large positive g_ls!
            mean_cache["var_u"],
            actor.layer_slices,
            mean_cache["r_layers"],
            mean_cache["sigma"],
            actor_kl_target=0.09,
            layer_damp_rel=1e-3,
            per_layer_kl=per_layer,
        )
        assert abs(float(si["proposed_kl_total"]) - 0.09) < 1e-6
        if per_layer:
            for l in range(3):
                layer_kl = float(si["proposed_kl_mu"][l]) + float(si["proposed_kl_sig"][l])
                assert abs(layer_kl - 0.03) < 1e-6

    # 3) Automatic signal-proportional KL allocation: when g_3 >> g_1, assert kl_share_l3 > 0.85!
    obs_z = torch.zeros(obs_dim, device=device)
    obs_o = torch.ones(obs_dim, device=device)
    mu_snap = [p.detach().clone() for p in actor.mus]
    ls_snap = actor.log_sigma.detach().clone()

    def _restore_actor():
        with torch.no_grad():
            for p, s in zip(actor.mus, mu_snap):
                p.copy_(s)
            actor.log_sigma.copy_(ls_snap)

    class _LinearCritic(PlainPerceptronCritic):
        def __init__(self, obs_d: int, n_p: int, g_vec: torch.Tensor):
            super().__init__(obs_d, n_p, actor_hidden_dim=hidden_dim)
            self.register_buffer("_g_vec", g_vec.clone())

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            return (self._g_vec.unsqueeze(0).expand(x_in.shape[0], -1),)

        def q_from_state_cache(self, delta_u, state_cache):
            return (state_cache[0] * delta_u).sum(dim=-1)

    g_dom3 = torch.empty((m,), device=device)
    g_dom3[:hidden_dim].fill_(0.05)
    g_dom3[hidden_dim : 2 * hidden_dim].fill_(0.05)
    g_dom3[2 * hidden_dim :].fill_(12.0)
    dom3_critic = _LinearCritic(obs_dim, m, g_dom3).to(device)

    _restore_actor()
    pm_glob, _ = detached_actor_update(
        actor, dom3_critic, x, obs_z, obs_o, Args(actor_kl_target=0.09, per_layer_kl=False, actor_eval_pairs=2, ls_pairs=1)
    )
    kl_share_l1 = float(pm_glob["policy/kl_share_l1"].item())
    kl_share_l2 = float(pm_glob["policy/kl_share_l2"].item())
    kl_share_l3 = float(pm_glob["policy/kl_share_l3"].item())
    kl_tot_glob = float(pm_glob["policy/kl_total"].item())
    assert float(pm_glob["policy/alpha_ls"].item()) == 1.0
    assert abs(kl_tot_glob - 0.09) < 1e-5, f"Global KL total mismatch: {kl_tot_glob}"
    assert abs((kl_share_l1 + kl_share_l2 + kl_share_l3) - 1.0) < 1e-5
    assert kl_share_l3 > 0.85, f"Expected signal-proportional kl_share_l3 > 0.85, got {kl_share_l3:.4f}"
    assert kl_share_l1 < 0.05

    # Contrast: per_layer_kl=True forces ~1/3 share per layer even when g_3 >> g_1
    _restore_actor()
    pm_pl, _ = detached_actor_update(
        actor, dom3_critic, x, obs_z, obs_o, Args(actor_kl_target=0.09, per_layer_kl=True, actor_eval_pairs=2, ls_pairs=1)
    )
    assert abs(float(pm_pl["policy/kl_share_l3"].item()) - 1.0 / 3.0) < 1e-3

    # Verify pre-update chain-rule cosine diagnostic uses PRE-update mu_2, mu_3!
    _restore_actor()
    h_pre = actor.forward_mean_detached(x)
    h1_pre, h2_pre = h_pre["h_acts"]
    w3_pre = actor.mu_3[:, :-1].detach().clone()
    w2_pre = actor.mu_2[:, :-1].detach().clone()

    class _ExactChainCritic(PlainPerceptronCritic):
        def __init__(self, obs_d: int, n_p: int, g3_const: torch.Tensor):
            super().__init__(obs_d, n_p, actor_hidden_dim=hidden_dim)
            self.register_buffer("_g3_c", g3_const)

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            g3 = self._g3_c.expand(x_in.shape[0], -1)
            g2 = (g3 @ w3_pre) * (1.0 - h2_pre.square())
            g1 = (g2 @ w2_pre) * (1.0 - h1_pre.square())
            return (torch.cat([g1, g2, g3], dim=-1),)

        def q_from_state_cache(self, delta_u, state_cache):
            return (state_cache[0] * delta_u).sum(dim=-1)

    chain_critic = _ExactChainCritic(obs_dim, m, torch.ones((1, act_dim), device=device)).to(device)
    _, cr_chain = detached_actor_update(
        actor, chain_critic, x, obs_z, obs_o, Args(actor_kl_target=0.09, actor_eval_pairs=2, ls_pairs=1)
    )
    assert float(cr_chain["credit/cos_l1_vs_chain"].item()) > 0.9999
    assert float(cr_chain["credit/cos_l2_vs_chain"].item()) > 0.9999

    # 4) Self-braking concave sigma shrinking (smooth, never collapses in 1 step, decelerates as sigma drops!)
    class _ConcaveQuadCritic(PlainPerceptronCritic):
        def __init__(self, obs_d: int, n_p: int, g_vec: torch.Tensor, c_vec: torch.Tensor):
            super().__init__(obs_d, n_p, actor_hidden_dim=hidden_dim)
            self.register_buffer("_g_vec", g_vec.clone())
            self.register_buffer("_c_vec", c_vec.clone())

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            return (self._g_vec, self._c_vec)

        def q_from_state_cache(self, delta_u, state_cache):
            g_v, c_v = state_cache
            return (g_v * delta_u).sum(dim=-1) - 0.5 * (c_v * delta_u.square()).sum(dim=-1)

    _restore_actor()
    # Joint mean + concave quadratic landscape: sigma shrinks smoothly while mu advances!
    g_joint = torch.full((m,), 0.4, device=device)
    c_joint = torch.linspace(2.0, 10.0, m, device=device)
    conc_critic = _ConcaveQuadCritic(obs_dim, m, g_joint, c_joint).to(device)

    sigma_hist = [actor.log_sigma.detach().exp().mean().item()]
    for step_i in range(12):
        pm_c, cr_c = detached_actor_update(
            actor,
            conc_critic,
            x,
            obs_z,
            obs_o,
            Args(actor_kl_target=0.09, ent_coef=0.0, actor_eval_pairs=4, ls_pairs=2),
        )
        assert float(pm_c["policy/alpha_ls"].item()) > 0.0
        assert float(pm_c["policy/kl_total"].item()) <= 0.09 + 1e-5
        assert float(pm_c["policy/kl_share_sigma"].item()) > 0.0
        if step_i == 0:
            # Verify raw curvature diagnostic -g_ls_q / E[var_u] matches true c_joint!
            assert abs(float(cr_c["credit/curv_l1"].item()) - float(c_joint[:hidden_dim].mean().item())) < 1.5
            assert abs(float(cr_c["credit/curv_l3"].item()) - float(c_joint[2 * hidden_dim :].mean().item())) < 2.5
        sigma_hist.append(actor.log_sigma.detach().exp().mean().item())

    # Smooth monotonic shrinking, NEVER collapses in 1 step, and self-brakes (later shrink < early shrink)!
    assert sigma_hist[1] < sigma_hist[0], "sigma failed to shrink on concave Q"
    assert sigma_hist[1] > 0.70 * sigma_hist[0], f"sigma collapsed too abruptly in 1 step: {sigma_hist[0]:.4f} -> {sigma_hist[1]:.4f}"
    assert sigma_hist[-1] < 0.90 * sigma_hist[0], f"sigma barely shrank over 12 steps: {sigma_hist[0]:.4f} -> {sigma_hist[-1]:.4f}"
    assert all(sigma_hist[k + 1] <= sigma_hist[k] + 1e-5 for k in range(len(sigma_hist) - 1))

    # Also verify pure-concave zero-mean (g_u == 0) shrinks sigma smoothly (has_step doesn't skip!)
    _restore_actor()
    pure_conc = _ConcaveQuadCritic(obs_dim, m, torch.zeros((m,), device=device), c_joint).to(device)
    s0_pure = actor.log_sigma.detach().exp().mean().item()
    pm_p1, _ = detached_actor_update(
        actor, pure_conc, x, obs_z, obs_o, Args(actor_kl_target=0.09, actor_eval_pairs=4, ls_pairs=2)
    )
    s1_pure = actor.log_sigma.detach().exp().mean().item()
    assert float(pm_p1["policy/alpha_ls"].item()) == 1.0
    assert float(pm_p1["policy/kl_share_sigma"].item()) > 0.9999
    assert 0.85 * s0_pure < s1_pure < s0_pure

    # 5) Joint (mu, sigma) CRN line search backtracking & rejection on directional quartic cliff!
    class _DirectionalCliffCritic(PlainPerceptronCritic):
        """Q = a * (u_dir . du) - b * (u_dir . du)^4 - 0.5 * c2 * ||du||^2."""

        def __init__(self, obs_d: int, n_p: int, u_dir: torch.Tensor, a: float, b: float, c2: float):
            super().__init__(obs_d, n_p, actor_hidden_dim=hidden_dim)
            self.register_buffer("_u_dir", u_dir / u_dir.norm())
            self._a = float(a)
            self._b = float(b)
            self._c2 = float(c2)

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            return (self._u_dir,)

        def q_from_state_cache(self, delta_u, state_cache):
            u_dir = state_cache[0]
            z = (delta_u * u_dir).sum(dim=-1)
            r2 = delta_u.square().sum(dim=-1)
            return self._a * z - self._b * z.pow(4) - 0.5 * self._c2 * r2

    _restore_actor()
    u_dir = torch.ones((m,), device=device)
    mu1_before = actor.mu_1.detach().clone()
    ls_before = actor.log_sigma.detach().clone()
    # Peak along u_dir at z* ~ 0.25, zero-crossing ~ 0.39; alpha=1.0 overshoots, smaller alpha succeeds!
    cliff_critic = _DirectionalCliffCritic(obs_dim, m, u_dir, a=4.0, b=65.0, c2=0.5).to(device)
    pm_bt, _ = detached_actor_update(
        actor,
        cliff_critic,
        x,
        obs_z,
        obs_o,
        Args(actor_kl_target=2.5, actor_eval_pairs=4, ls_pairs=2),
    )
    alpha_bt = float(pm_bt["policy/alpha_ls"].item())
    assert 0.0 < alpha_bt < 1.0, f"Expected CRN line search backtracking in (0, 1), got alpha={alpha_bt}"
    assert float(pm_bt["policy/val_gain_q"].item()) >= 0.0
    assert float((actor.mu_1.detach() - mu1_before).abs().max().item()) > 1e-6
    assert float((actor.log_sigma.detach() - ls_before).abs().max().item()) > 1e-6
    for mu in actor.mus:
        assert mu.grad is None

    # Clean rejection when every alpha >= 0.0625 overshoots a distant wall beyond the noise shell
    _restore_actor()
    mu1_rej = actor.mu_1.detach().clone()
    ls_rej = actor.log_sigma.detach().clone()

    class _DistantWallCritic(PlainPerceptronCritic):
        """Linear on the noise shell (|z| < 1.5 -> g_u=+u_dir, g_ls=0), steep wall at z > 1.5."""

        def __init__(self, obs_d: int, n_p: int, u_d: torch.Tensor):
            super().__init__(obs_d, n_p, actor_hidden_dim=hidden_dim)
            self.register_buffer("_u_dir", u_d / u_d.norm())

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            return (self._u_dir,)

        def q_from_state_cache(self, delta_u, state_cache):
            z = (delta_u * state_cache[0]).sum(dim=-1)
            return 1.0 * z - 1e4 * F.relu(z - 1.5).square()

    rej_critic = _DistantWallCritic(obs_dim, m, u_dir).to(device)
    pm_rej, _ = detached_actor_update(
        actor,
        rej_critic,
        x,
        obs_z,
        obs_o,
        Args(actor_kl_target=20_000.0, actor_eval_pairs=2, ls_pairs=1),
    )
    assert float(pm_rej["policy/alpha_ls"].item()) == 0.0
    assert float(pm_rej["policy/kl_total"].item()) == 0.0
    torch.testing.assert_close(actor.mu_1.detach(), mu1_rej, rtol=0, atol=0)
    torch.testing.assert_close(actor.log_sigma.detach(), ls_rej, rtol=0, atol=0)
    assert all(np.isfinite(float(v.item())) for v in pm_rej.values())

    print(
        f"[PASS Test 3] ls_grad_parity={ls_parity:.2e} max_bisect_err={max_bisect_err:.2e} "
        f"({bisect_us:.1f}us/call) kl_share_l3={kl_share_l3:.3f} "
        f"sigma_shrink={sigma_hist[0]:.3f}->{sigma_hist[1]:.3f}->{sigma_hist[-1]:.3f} "
        f"bt_alpha={alpha_bt:.4f}"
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


def _test_eager_vs_compiled_step_parity(device: torch.device) -> float:
    """Verify eager vs compiled+CUDA-graphed critic steps match across round actor & sigma_beh updates."""
    torch.manual_seed(99)
    obs_dim, hidden_dim, act_dim = 17, 64, 6
    m = 2 * hidden_dim + act_dim
    actor = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    critic_e = PlainPerceptronCritic(obs_dim=obs_dim, num_perceptrons=m, actor_hidden_dim=hidden_dim).to(device)
    critic_c = PlainPerceptronCritic(obs_dim=obs_dim, num_perceptrons=m, actor_hidden_dim=hidden_dim).to(device)
    critic_c.load_state_dict(critic_e.state_dict())

    learner_e = CriticLearner(critic_e, actor, Args(compile=False, capture_update=False), device)
    learner_c = CriticLearner(critic_c, actor, Args(compile=True, capture_update=True), device)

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

    learner_e._stage_iteration_state(actor, obs_mean, obs_std)
    learner_c._stage_iteration_state(actor, obs_mean, obs_std)
    _, m_e1, g_e1 = learner_e.step(batch1)
    _, m_c1, g_c1 = learner_c.step(batch1)
    m_c1, g_c1 = m_c1.clone(), g_c1.clone()

    # Round 2: mutate actor.mu_1 AND change per-sample sigma_beh
    with torch.no_grad():
        actor.mu_1.add_(0.04)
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
        actor_kl_target=0.09,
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
            assert logged["policy/kl_total"] <= args.actor_kl_target + 1e-4
            if logged["policy/alpha_ls"] > 0.0:
                accepted_any = True

        torch.cuda.synchronize(device)
        steady_ms = (time.perf_counter() - t_iter_start) * 1000.0 / 4.0
        summary = timer.summary()
        phase_ms = {k: v["total_s"] * 1000.0 / 4.0 for k, v in summary.items()}

        assert learner.total_critic_steps == 5 * args.critic_updates
        assert (critic.zs1.weight.detach() - critic_w_init).abs().max().item() > 1e-5
        assert accepted_any and (actor.mu_1.detach() - mu1_init).abs().max().item() > 1e-6

        # Checkpoint save/load roundtrip (fresh, already-graphed re-capture, cross-mode, deterministic act_mean)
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
            for k, v in actor.state_dict().items():
                torch.testing.assert_close(actor_re.state_dict()[k], v, rtol=0, atol=0)
            for k, v in learner.critic.state_dict().items():
                torch.testing.assert_close(learner_re.critic.state_dict()[k], v, rtol=0, atol=0)

            # Deterministic act_mean parity (exact bit-for-bit)
            probe_obs = batch.fields["raw_obs"][0]
            m_t, s_t = obs_norm.device_frame(device)
            m_re, s_re = obs_norm_re.device_frame(device)
            act_orig = actor.act_mean(probe_obs, m_t, s_t)
            act_re = actor_re.act_mean(probe_obs, m_re, s_re)
            torch.testing.assert_close(act_orig, act_re, rtol=0, atol=0)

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
        return steady_ms, logged, phase_ms
    finally:
        envs.close()


def _test_sigterm_graceful_checkpoint(device: torch.device) -> tuple[int, str]:
    """Verify real SIGTERM delivery during main() exits cleanly and saves valid checkpoint.pt."""
    orig_collect = pc_v4.collect_rollout
    calls = {"n": 0}

    def _sigterm_on_iter_2(*args, **kwargs):
        calls["n"] += 1
        res = orig_collect(*args, **kwargs)
        if calls["n"] == 2:
            signal.raise_signal(signal.SIGTERM)
        return res

    with tempfile.TemporaryDirectory() as tmpdir:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        pc_v4.collect_rollout = _sigterm_on_iter_2  # type: ignore[assignment]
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
            pc_v4.main(args, run_dir=tmpdir)
        finally:
            pc_v4.collect_rollout = orig_collect  # type: ignore[assignment]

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


def test_4_multi_round_compiled_graphed_and_sigterm_checkpoint():
    device = _require_cuda()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)

    _test_replay_eviction(device)
    parity_diff = _test_eager_vs_compiled_step_parity(device)
    eager_ms, _, _ = _run_e2e_multi_round(compile_flag=False, capture_flag=False, device=device)
    compiled_ms, compiled_metrics, comp_phases = _run_e2e_multi_round(
        compile_flag=True, capture_flag=True, device=device
    )
    sig_step, sig_reason = _test_sigterm_graceful_checkpoint(device)

    assert eager_ms < 2000.0 and compiled_ms < 2000.0, (
        f"Unexpectedly slow iteration: eager={eager_ms:.1f}ms, compiled={compiled_ms:.1f}ms"
    )
    phase_str = " ".join(
        f"{k}={comp_phases.get(k, 0.0):.1f}ms"
        for k in ("env", "rollout", "critic", "update", "diagnostics")
    )
    print(
        f"[PASS Test 4] step_parity={parity_diff:.2e} "
        f"eager={eager_ms:.1f}ms/iter compiled+graphed={compiled_ms:.1f}ms/iter "
        f"(speedup={eager_ms / max(1e-3, compiled_ms):.2f}x) [{phase_str}] "
        f"td={compiled_metrics['critic/td_loss']:.2f} ev={compiled_metrics['critic/prefit_ev']:.2f} "
        f"duR2={compiled_metrics['critic/du_next_r2']:.2f} "
        f"kl={compiled_metrics['policy/kl_total']:.3f} "
        f"sigterm=({sig_reason}@{sig_step})"
    )


def main():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    test_1_rollout_persistence_antithetic_truncation_and_slot_sigma()
    test_2_plain_critic_cache_parity_and_synthetic_nonlinear_recovery()
    test_3_detached_isolation_global_kl_bisection_allocation_and_sigma()
    test_4_multi_round_compiled_graphed_and_sigterm_checkpoint()
    print("ALL 4 GPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
