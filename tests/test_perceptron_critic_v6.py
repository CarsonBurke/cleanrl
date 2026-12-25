"""Rigorous GPU unit tests for Per-Trajectory Weight-Sampled Detached Per-Perceptron Critic v6.

Covers:
1. Exact ``v4`` rollout persistence, async cross-step antithetic pairing,
   ``delta_u_loc`` (< 1e-5), truncation ``u_next`` (< 1e-5), ``slot_sigma``
   (0.0 error), AND exact bit-for-bit (0.00e+00) parameter & metric parity
   between ``v4`` and ``v6(target_mode="sarsa")``.
2. Mechanism A (``target_mode="resample"``):
   - Hidden-layer non-screening-off under pure 1-step ``Q(x, du) = Q_act(x, a(x, du))``
     (recovers L1, L2, and L3 credit with ``cos > 0.90`` on every layer).
   - Exact off-policy algebraic identity on a completely different stale ``W_old``
     (reconstructing ``a_exec`` from ``(x, du_live)`` and ``mu_live`` to ``< 1e-6``).
   - Exact ``compute_resampled_q_next`` parity (< 1e-6) and ``u_next`` invariance.
   - Eager vs compiled+CUDA-graphed ``CriticLearner.step()`` parity (< 1e-5) across
     ``mu_1`` + ``log_sigma`` updates AND distinct ``xi_next`` RNG draws across
     consecutive ``train_iteration`` steps.
   - ``aux_du_coef = 0.0`` zero-gradient isolation on ``z_su`` and ``head_du_next``
     (both eager and compiled+graphed) while still logging finite ``du_next_r2``.
3. Detached graph isolation (``mu_1..3`` untouched by autograd), exact global
   Gaussian KL bisection (< 1e-6), signal-proportional KL allocation
   (``kl_share_l3 > 0.85``), pre-update chain-rule cosine consistency,
   self-braking concave ``sigma`` shrinking, and joint CRN line search
   acceptance + backtracking + rejection.
4. Replay wrap-around outlier eviction, end-to-end compiled+graphed HalfCheetah
   (``target_mode="resample"``, ``history_span=32``, ``num_envs=16``), all
   overestimation diagnostics (``critic/q_next_mean``, ``critic/td_bias``,
   ``critic/q_max``), checkpoint save/load roundtrip (fresh, re-capture,
   cross-mode, ``act_mean`` parity), and real ``SIGTERM`` graceful checkpointing.
"""

from __future__ import annotations

import math
import os
import signal
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v4 as pc_v4
import cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v6 as pc_v6
from cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v6 import (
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
    compute_resampled_q_next,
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


def _run_short_sarsa_training(
    mod,
    *,
    compile_flag: bool,
    capture_flag: bool,
    device: torch.device,
    extra_args: dict | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, np.ndarray], dict[str, float]]:
    """Run an identical 3-iteration, 2-round training trace on either v4 or v6."""
    torch.manual_seed(1)
    np.random.seed(1)
    kwargs = dict(
        env_id="HalfCheetah-v4",
        num_envs=4,
        num_steps=32,
        history_span=3,
        num_rounds=2,
        critic_batch_size=32,
        critic_updates=16,
        actor_kl_target=0.09,
        actor_eval_pairs=2,
        ls_pairs=1,
        use_lap=True,
        recency_decay=0.7071,
        compile=compile_flag,
        capture_update=capture_flag,
        env_threads=2,
        seed=1,
    )
    if extra_args:
        kwargs.update(extra_args)
    args = mod.Args(**kwargs)
    args.batch_size = args.num_envs * args.num_steps

    envs = make_mujoco_vector_env(
        args.env_id,
        args.num_envs,
        backend="native",
        num_threads=args.env_threads,
        max_episode_steps=24,
    )
    try:
        obs_shape = tuple(envs.single_observation_space.shape)
        obs_dim = int(np.prod(obs_shape))
        act_dim = int(np.prod(envs.single_action_space.shape))

        obs_norm = mod.TrackingPooledObsNorm(args.num_envs, obs_shape, clip=args.obs_clip)
        actor = mod.PerceptronActor(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=args.hidden_dim,
            action_low=envs.single_action_space.low,
            action_high=envs.single_action_space.high,
            obs_clip=args.obs_clip,
        ).to(device)
        critic = mod.PlainPerceptronCritic(
            obs_dim=obs_dim,
            num_perceptrons=actor.num_perceptrons,
            actor_hidden_dim=args.hidden_dim,
            init_sigma_hidden=args.init_sigma_hidden,
            init_sigma_out=args.init_sigma_out,
        ).to(device)
        learner = mod.CriticLearner(critic, actor, args, device)
        engine = mod.TrajectoryWeightRolloutEngine(actor, args.num_envs, seed=args.seed)
        replay = mod.TrajectoryReplayBuffer(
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

        phase_offsets = compute_phase_offsets(args.num_envs, 24, args.seed)
        run_phase_warmup(
            envs,
            obs_norm=obs_norm,
            act_fn=engine.act_normalized,
            horizon=24,
            phase_offsets=phase_offsets,
            seed=args.seed,
        )
        raw_obs_f32 = obs_norm.last_raw_obs.copy()
        engine.reset_all_weights()

        logged: dict[str, float] = {}
        for _ in range(3):
            frame = obs_norm.snapshot()
            engine.set_obs_frame(*frame)
            obs_mean_t, obs_std_t = obs_norm.device_frame(device, frame)

            batch, raw_obs_f32, _, reset_obs_list = mod.collect_rollout(
                env_step,
                engine,
                transfer,
                raw_obs_f32,
                args.num_steps,
                args.num_envs,
                raw_obs_collector=raw_obs_collector,
            )
            if mod is pc_v6:
                prefit_ev, action_std = mod.compute_prefit_ev(
                    learner.critic,
                    actor,
                    batch,
                    obs_mean_t,
                    obs_std_t,
                    args.gamma,
                    target_mode=args.target_mode,
                    target_resample_pairs=args.target_resample_pairs,
                    gae_fn=gae_fn,
                )
            else:
                prefit_ev, action_std = mod.compute_prefit_ev(
                    learner.critic, actor, batch, obs_mean_t, obs_std_t, args.gamma, gae_fn=gae_fn
                )
            sigma_beh = actor.log_sigma.detach().exp()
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
            c_m, p_m, cr_m, rounds_done = mod.run_interleaved_rounds(
                learner,
                replay,
                actor,
                batch.fields["raw_obs"].reshape(args.batch_size, obs_dim),
                obs_mean_t,
                obs_std_t,
                args,
            )
            assert rounds_done == 2
            engine.sync_from_actor(actor, recompute_weights=True)
            obs_norm.update_raw(raw_obs_collector)
            if reset_obs_list:
                obs_norm.update_raw(np.concatenate(reset_obs_list, axis=0))
            logged = gather_metrics(
                {**c_m, **p_m, **cr_m, "critic/prefit_ev": prefit_ev, "policy/action_std": action_std}
            )

        transfer.close()
        return (
            {k: v.detach().clone() for k, v in actor.state_dict().items()},
            {k: v.detach().clone() for k, v in critic.state_dict().items()},
            {k: v.detach().clone() for k, v in learner.critic_target.state_dict().items()},
            obs_norm.state_dict_np(),
            logged,
        )
    finally:
        envs.close()


def test_1_v4_rollout_and_sarsa_exact_bit_for_bit_parity():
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
                assert err < 1e-7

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
        for step in range(1, num_steps):
            for i in range(num_envs):
                if not done_arr[step - 1, i]:
                    for l in range(3):
                        np.testing.assert_array_equal(w_used_hist[step][l][i], w_used_hist[step - 1][l][i])
                else:
                    assert np.max(np.abs(w_used_hist[step][0][i] - w_used_hist[step - 1][0][i])) > 1e-6

        assert len(drawn_eps) >= 8
        for pair_idx in range(0, (len(drawn_eps) // 2) * 2, 2):
            for l in range(3):
                assert np.max(np.abs(drawn_eps[pair_idx][l] + drawn_eps[pair_idx + 1][l])) < 1e-7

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

        mu_np = [p.detach().cpu().numpy() for p in actor.mus]
        max_du_err = 0.0
        max_u_next_trunc_err = 0.0
        max_du_next_trunc_err = 0.0
        trunc_count = 0
        for t in range(num_steps):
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
                    du_next_ref = np.concatenate([dw0 @ hn0, dw1 @ hn1, dw2 @ hn2])
                    max_du_next_trunc_err = max(
                        max_du_next_trunc_err, float(np.max(np.abs(du_next_gpu_np[t, i] - du_next_ref)))
                    )

        assert trunc_count >= num_envs * 2
        assert max_du_err < 1e-5
        assert max_u_next_trunc_err < 1e-5
        assert max_du_next_trunc_err < 1e-5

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
        probe_idx = torch.tensor(
            [0, total - 1, total, 2 * total - 1, 2 * total, 3 * total - 1],
            device=device,
            dtype=torch.long,
        )
        gathered_sigma = replay.gather(probe_idx)[-1]
        expected_sigma = torch.stack(
            [sigmas[3], sigmas[3], sigmas[4], sigmas[4], sigmas[2], sigmas[2]], dim=0
        )
        slot_sigma_err = float((gathered_sigma - expected_sigma).abs().max().item())
        assert slot_sigma_err == 0.0
    finally:
        envs.close()

    # Exact bit-for-bit (0.00e+00) parameter & metric parity between v4 and v6(target_mode="sarsa")
    # Verified BOTH eager AND compiled+graphed!
    max_diffs: dict[str, float] = {}
    for label, comp, cap in (("eager", False, False), ("graphed", True, True)):
        a4, c4, ct4, on4, m4 = _run_short_sarsa_training(
            pc_v4, compile_flag=comp, capture_flag=cap, device=device
        )
        a6, c6, ct6, on6, m6 = _run_short_sarsa_training(
            pc_v6,
            compile_flag=comp,
            capture_flag=cap,
            device=device,
            extra_args={"target_mode": "sarsa"},
        )
        actor_diff = max(float((a4[k] - a6[k]).abs().max().item()) for k in a4)
        critic_diff = max(float((c4[k] - c6[k]).abs().max().item()) for k in c4)
        target_diff = max(float((ct4[k] - ct6[k]).abs().max().item()) for k in ct4)
        obs_diff = max(float(np.max(np.abs(on4[k] - on6[k]))) for k in on4)
        metric_diff = max(abs(m4[k] - m6[k]) for k in m4)
        for new_key in ("critic/q_next_mean", "critic/td_bias", "critic/q_max"):
            assert new_key in m6 and np.isfinite(m6[new_key])
        worst = max(actor_diff, critic_diff, target_diff, obs_diff, metric_diff)
        max_diffs[label] = worst
        assert worst == 0.0, (
            f"v4 vs v6(sarsa) {label} parity not bit-exact: "
            f"actor={actor_diff:.2e} critic={critic_diff:.2e} target={target_diff:.2e} "
            f"obs={obs_diff:.2e} metrics={metric_diff:.2e}"
        )

    print(
        f"[PASS Test 1] max_du_err={max_du_err:.2e} max_trunc_unext_err={max_u_next_trunc_err:.2e} "
        f"slot_sigma_err={slot_sigma_err:.1f} "
        f"v4_vs_v6_sarsa_eager={max_diffs['eager']:.2e} "
        f"v4_vs_v6_sarsa_graphed={max_diffs['graphed']:.2e}"
    )


def test_2_resample_non_screening_offpolicy_identity_graphed_rng_and_aux_du_zero():
    device = _require_cuda()
    torch.manual_seed(2)

    obs_dim, hidden_dim, act_dim = 17, 64, 6
    m = 2 * hidden_dim + act_dim  # 134

    # ------------------------------------------------------------------
    # 2a) Hidden-layer non-screening-off under pure 1-step Q(x, du) = Q_act(x, a(x, du))
    # ------------------------------------------------------------------
    actor_ns = PerceptronActor(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=hidden_dim,
        init_sigma_hidden=0.25,
        init_sigma_out=0.50,
    ).to(device)
    # Give output layer nontrivial order-1 weights (like a trained policy) so L1/L2 strongly affect a_exec.
    with torch.no_grad():
        nn.init.orthogonal_(actor_ns.mu_1[:, :-1], gain=1.0)
        nn.init.orthogonal_(actor_ns.mu_2[:, :-1], gain=1.0)
        nn.init.orthogonal_(actor_ns.mu_3[:, :-1], gain=1.5)
        actor_ns.mu_1[:, -1].zero_()
        actor_ns.mu_2[:, -1].zero_()
        actor_ns.mu_3[:, -1].zero_()

    w_v = torch.randn((obs_dim,), device=device) * 0.4
    w_xa = torch.randn((obs_dim, act_dim), device=device) * (0.8 / math.sqrt(obs_dim))
    b_a = torch.randn((act_dim,), device=device) * 0.6
    w_a_quad = torch.linspace(0.6, 1.4, act_dim, device=device)
    w_xa_target = torch.randn((obs_dim, act_dim), device=device) * (0.4 / math.sqrt(obs_dim))

    def _action_from_du(x_in: torch.Tensor, du_in: torch.Tensor) -> torch.Tensor:
        b = x_in.shape[0]
        ones = torch.ones((b, 1), device=x_in.device, dtype=x_in.dtype)
        du1 = du_in[:, :hidden_dim]
        du2 = du_in[:, hidden_dim : 2 * hidden_dim]
        du3 = du_in[:, 2 * hidden_dim :]
        u1 = F.linear(torch.cat([x_in, ones], dim=-1), actor_ns.mu_1.detach()) + du1
        h1 = torch.tanh(u1)
        u2 = F.linear(torch.cat([h1, ones], dim=-1), actor_ns.mu_2.detach()) + du2
        h2 = torch.tanh(u2)
        u3 = F.linear(torch.cat([h2, ones], dim=-1), actor_ns.mu_3.detach()) + du3
        return torch.tanh(u3)

    def _q_act_star(x_in: torch.Tensor, du_in: torch.Tensor) -> torch.Tensor:
        a = _action_from_du(x_in, du_in)
        a_target = torch.tanh(x_in @ w_xa_target)
        return (
            x_in @ w_v
            + ((x_in @ w_xa + b_a) * a).sum(dim=-1)
            - 0.5 * (w_a_quad * (a - a_target).square()).sum(dim=-1)
        )

    def _q_act_and_grad_du(x_in: torch.Tensor, du_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        du_req = du_in.detach().requires_grad_(True)
        q_val = _q_act_star(x_in, du_req)
        g_du = torch.autograd.grad(q_val.sum(), du_req)[0].detach()
        return q_val.detach(), g_du

    def _sample_on_shell(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.randn((n, obs_dim), device=device)
        with torch.no_grad():
            mc = actor_ns.forward_mean_detached(x)
            base_sc = mc["base_scale"]
            du = base_sc * torch.randn((n, m), device=device)
            q_s = _q_act_star(x, du)
        return x, du, base_sc, q_s

    n_val = 2048
    x_va, du_va, sc_va, q_va = _sample_on_shell(n_val)

    # Confirm ground-truth hidden-layer gradients are genuinely strong (NOT screened off!)
    _, g_va_true = _q_act_and_grad_du(x_va, du_va)
    true_n1 = float(g_va_true[:, :hidden_dim].norm(dim=-1).mean().item())
    true_n2 = float(g_va_true[:, hidden_dim : 2 * hidden_dim].norm(dim=-1).mean().item())
    true_n3 = float(g_va_true[:, 2 * hidden_dim :].norm(dim=-1).mean().item())
    assert true_n1 > 0.1 and true_n2 > 0.1 and true_n3 > 0.1, (
        f"Ground-truth 1-step Q_act gradients too weak: {(true_n1, true_n2, true_n3)}"
    )

    # Train PlainPerceptronCritic strictly on 1-step Q_act(x, a(x, du)) (ZERO L_du, ZERO SARSA!)
    critic_ns = PlainPerceptronCritic(
        obs_dim=obs_dim,
        num_perceptrons=m,
        actor_hidden_dim=hidden_dim,
        init_sigma_hidden=0.25,
        init_sigma_out=0.50,
    ).to(device)
    opt = torch.optim.Adam(critic_ns.parameters(), lr=1.5e-3, eps=1e-5)
    n_steps = 3000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    for _ in range(n_steps):
        xb, dub, _, qb = _sample_on_shell(512)
        q_pred = critic_ns.q_value(xb, dub)
        loss = F.huber_loss(q_pred, qb, delta=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic_ns.parameters(), 10.0, foreach=True)
        opt.step()
        sched.step()

    cache_va = critic_ns.encode_state_cache(x_va)
    g_hat_mc = torch.zeros((n_val, m), device=device)
    g_star_mc = torch.zeros((n_val, m), device=device)
    for _ in range(4):
        xi = torch.randn((n_val, m), device=device)
        for sign in (1.0, -1.0):
            du_q = (sign * sc_va * xi).detach().requires_grad_(True)
            q_eval = critic_ns.q_from_state_cache(du_q, cache_va)
            g_hat_mc.add_(torch.autograd.grad(q_eval.sum(), du_q)[0].detach())
            _, g_s_q = _q_act_and_grad_du(x_va, du_q.detach())
            g_star_mc.add_(g_s_q)
    g_hat_mc.mul_(1.0 / 8.0)
    g_star_mc.mul_(1.0 / 8.0)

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
        q_va_pred = critic_ns.q_value(x_va, du_va)
        q_r2 = float((1.0 - (q_va_pred - q_va).square().mean() / q_va.var(unbiased=False)).item())

    assert q_r2 > 0.95, f"1-step Q_act R^2 too low: {q_r2:.4f}"
    assert cos_l1 > 0.90, f"Hidden layer L1 screened off / low cos: {cos_l1:.4f}"
    assert cos_l2 > 0.90, f"Hidden layer L2 screened off / low cos: {cos_l2:.4f}"
    assert cos_l3 > 0.90, f"Output layer L3 low cos: {cos_l3:.4f}"

    # ------------------------------------------------------------------
    # 2b) Exact off-policy algebraic identity on completely different stale W_old
    # ------------------------------------------------------------------
    with torch.no_grad():
        actor_live = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
        # Construct wildly stale W_old far from mu_live (||W_old - mu_live|| large!)
        w_old_1 = actor_live.mu_1.detach() + 1.5 * torch.randn_like(actor_live.mu_1)
        w_old_2 = actor_live.mu_2.detach() + 1.5 * torch.randn_like(actor_live.mu_2)
        w_old_3 = actor_live.mu_3.detach() + 1.5 * torch.randn_like(actor_live.mu_3)
        stale_dist = float((w_old_1 - actor_live.mu_1).norm().item())
        assert stale_dist > 20.0

        obs_mean = torch.randn((obs_dim,), device=device) * 0.3
        obs_std = torch.rand((obs_dim,), device=device) + 0.5
        raw_obs = torch.randn((512, obs_dim), device=device) * 2.0
        x_true = ((raw_obs - obs_mean) / obs_std).clamp(-actor_live.obs_clip, actor_live.obs_clip)
        ones = torch.ones((512, 1), device=device)

        u1_old = F.linear(torch.cat([x_true, ones], dim=-1), w_old_1)
        h1_old = torch.tanh(u1_old)
        u2_old = F.linear(torch.cat([h1_old, ones], dim=-1), w_old_2)
        h2_old = torch.tanh(u2_old)
        u3_old = F.linear(torch.cat([h2_old, ones], dim=-1), w_old_3)
        u_exec_old = torch.cat([u1_old, u2_old, u3_old], dim=-1)
        a_exec = torch.tanh(u3_old) * actor_live.action_scale + actor_live.action_bias

        # Recompute du strictly under LIVE actor mu_live, then reconstruct a_exec from (x, du_live)
        x_live, du_live, _, _ = actor_live.compute_local_perturbations(raw_obs, u_exec_old, obs_mean, obs_std)
        u1_rec = F.linear(torch.cat([x_live, ones], dim=-1), actor_live.mu_1) + du_live[:, :hidden_dim]
        h1_rec = torch.tanh(u1_rec)
        u2_rec = F.linear(torch.cat([h1_rec, ones], dim=-1), actor_live.mu_2) + du_live[:, hidden_dim : 2 * hidden_dim]
        h2_rec = torch.tanh(u2_rec)
        u3_rec = F.linear(torch.cat([h2_rec, ones], dim=-1), actor_live.mu_3) + du_live[:, 2 * hidden_dim :]
        a_recon = torch.tanh(u3_rec) * actor_live.action_scale + actor_live.action_bias
        offpolicy_act_err = float((a_recon - a_exec).abs().max().item())
        assert offpolicy_act_err < 1e-6, f"Off-policy algebraic reconstruction failed: {offpolicy_act_err:.2e}"

    # ------------------------------------------------------------------
    # 2c) Direct compute_resampled_q_next parity + u_next invariance
    # ------------------------------------------------------------------
    with torch.no_grad():
        x_probe = torch.randn((128, obs_dim), device=device)
        xi_probe = torch.randn((2, 128, m), device=device)
        q_res = compute_resampled_q_next(
            critic_ns,
            x_probe,
            actor_live.mu_1.detach(),
            actor_live.mu_2.detach(),
            actor_live.log_sigma.detach().exp(),
            xi_probe,
            hidden_dim,
            act_dim,
        )
        mc_p = actor_live.forward_mean_detached(x_probe)
        base_sc_p = mc_p["base_scale"]
        q_ref_acc = torch.zeros((128,), device=device)
        for k in range(2):
            pos_k = base_sc_p * xi_probe[k]
            q_ref_acc += critic_ns.q_value(x_probe, pos_k) + critic_ns.q_value(x_probe, -pos_k)
        q_ref = q_ref_acc / 4.0
        res_parity_err = float((q_res - q_ref).abs().max().item())
        assert res_parity_err < 1e-5, f"compute_resampled_q_next parity failed: {res_parity_err:.2e}"

    # ------------------------------------------------------------------
    # 2d) target_mode="resample" eager vs compiled+graphed step() parity + _iter_sigma + RNG advancement
    # ------------------------------------------------------------------
    torch.manual_seed(77)
    actor_g = PerceptronActor(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim).to(device)
    critic_e = PlainPerceptronCritic(obs_dim=obs_dim, num_perceptrons=m, actor_hidden_dim=hidden_dim).to(device)
    critic_c = PlainPerceptronCritic(obs_dim=obs_dim, num_perceptrons=m, actor_hidden_dim=hidden_dim).to(device)
    critic_c.load_state_dict(critic_e.state_dict())

    args_e = Args(
        target_mode="resample", target_resample_pairs=2, critic_batch_size=256, compile=False, capture_update=False
    )
    args_c = Args(
        target_mode="resample", target_resample_pairs=2, critic_batch_size=256, compile=True, capture_update=True
    )
    learner_e = CriticLearner(critic_e, actor_g, args_e, device)
    learner_c = CriticLearner(critic_c, actor_g, args_c, device)

    obs_z = torch.zeros(obs_dim, device=device)
    obs_o = torch.ones(obs_dim, device=device)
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
    xi_1 = torch.randn((2, 256, m), device=device)
    xi_2 = torch.randn((2, 256, m), device=device)

    learner_e._stage_iteration_state(actor_g, obs_z, obs_o)
    learner_c._stage_iteration_state(actor_g, obs_z, obs_o)
    _, m_e1, g_e1 = learner_e.step(batch1, xi_1)
    _, m_c1, g_c1 = learner_c.step(batch1, xi_1)
    m_c1, g_c1 = m_c1.clone(), g_c1.clone()

    # Round 2: mutate BOTH actor.mu_1 AND actor.log_sigma, and pass new xi_2!
    with torch.no_grad():
        actor_g.mu_1.add_(0.04)
        actor_g.log_sigma.add_(0.35)
    learner_e._stage_iteration_state(actor_g, obs_z, obs_o)
    learner_c._stage_iteration_state(actor_g, obs_z, obs_o)
    _, m_e2, g_e2 = learner_e.step(batch1, xi_2)
    _, m_c2, g_c2 = learner_c.step(batch1, xi_2)
    m_c2, g_c2 = m_c2.clone(), g_c2.clone()

    # Verify _iter_sigma / xi_2 live update actually changed CUDA graph outputs
    assert float((m_c2 - m_c1).abs().max().item()) > 1e-3, (
        "CUDA graph ignored updated Round-2 sigma / xi_next!"
    )
    max_metric_diff = max(
        float((m_e1 - m_c1).abs().max().item()),
        float((m_e2 - m_c2).abs().max().item()),
    )
    max_param_diff = max(
        float((pe - pc).abs().max().item())
        for pe, pc in zip(critic_e.parameters(), critic_c.parameters())
    )
    assert max_metric_diff < 1e-4, f"Resample eager vs graphed metrics diverged: {max_metric_diff:.2e}"
    assert max_param_diff < 1e-5, f"Resample eager vs graphed weights diverged: {max_param_diff:.2e}"
    assert abs(float((g_e1 - g_c1).item())) < 1e-3 and abs(float((g_e2 - g_c2).item())) < 1e-3

    # Verify consecutive train_iteration steps draw fresh distinct xi_next tensors while using CUDA graph
    replay_rng = TrajectoryReplayBuffer(
        history_span=2, rollout_size=512, obs_dim=obs_dim, num_perceptrons=m, device=device
    )
    replay_rng.add_rollout(
        torch.randn((512, obs_dim), device=device),
        torch.randn((512, obs_dim), device=device),
        torch.randn((512, m), device=device) * 0.3,
        torch.randn((512, m), device=device) * 0.3,
        torch.randn((512,), device=device),
        torch.zeros((512,), device=device),
        torch.zeros((512,), device=device),
        actor_g.log_sigma.detach().exp(),
    )
    seen_xi: list[torch.Tensor] = []
    orig_step = learner_c.step

    def _spy_step(b, xi_next=None):
        assert xi_next is not None
        seen_xi.append(xi_next.detach().clone())
        return orig_step(b, xi_next)

    learner_c.step = _spy_step  # type: ignore[method-assign]
    try:
        out_rng = learner_c.train_iteration(replay_rng, actor_g, obs_z, obs_o, num_updates=4)
    finally:
        learner_c.step = orig_step  # type: ignore[method-assign]

    assert learner_c._captured is not None
    assert len(seen_xi) == 4
    min_xi_pair_diff = min(
        float((seen_xi[i] - seen_xi[j]).abs().max().item())
        for i in range(4)
        for j in range(i + 1, 4)
    )
    assert min_xi_pair_diff > 1.0, f"Consecutive train_iteration steps reused xi_next: diff={min_xi_pair_diff:.2e}"
    assert all(np.isfinite(v) for v in gather_metrics(out_rng).values())

    # ------------------------------------------------------------------
    # 2e) aux_du_coef = 0.0 cleanly zeroes L_du's gradient contribution to z_su (eager + graphed)
    # ------------------------------------------------------------------
    critic_z0 = PlainPerceptronCritic(obs_dim=obs_dim, num_perceptrons=m, actor_hidden_dim=hidden_dim).to(device)
    critic_z1 = PlainPerceptronCritic(obs_dim=obs_dim, num_perceptrons=m, actor_hidden_dim=hidden_dim).to(device)
    critic_z1.load_state_dict(critic_z0.state_dict())

    args_z = Args(
        target_mode="resample",
        target_resample_pairs=1,
        aux_du_coef=0.0,
        critic_batch_size=256,
        compile=False,
        capture_update=False,
    )
    l_z0 = CriticLearner(critic_z0, actor_g, args_z, device)
    l_z1 = CriticLearner(critic_z1, actor_g, args_z, device)
    l_z0._stage_iteration_state(actor_g, obs_z, obs_o)
    l_z1._stage_iteration_state(actor_g, obs_z, obs_o)

    du_head_w1_init = critic_z0.head_du_next_1.weight.detach().clone()
    du_head_w2_init = critic_z0.head_du_next_2.weight.detach().clone()

    # Identical batches EXCEPT u_next is wildly perturbed in batch_b -> MUST yield 0.0 param diff
    # (proving ZERO L_du gradient into z_su AND ZERO u_next usage in resample y_t!), while du_next_r2 differs!
    batch_a = batch1
    batch_b = batch1[:3] + (batch1[3] + 10.0,) + batch1[4:]
    xi_z = torch.randn((1, 256, m), device=device)

    _, mz_a, _ = l_z0.step(batch_a, xi_z)
    _, mz_b, _ = l_z1.step(batch_b, xi_z)

    assert critic_z0.head_du_next_1.weight.grad is None
    assert critic_z0.head_du_next_2.weight.grad is None
    assert float((critic_z0.head_du_next_1.weight - du_head_w1_init).abs().max().item()) == 0.0
    assert float((critic_z0.head_du_next_2.weight - du_head_w2_init).abs().max().item()) == 0.0
    aux0_param_diff = max(
        float((pa - pb).abs().max().item())
        for pa, pb in zip(critic_z0.parameters(), critic_z1.parameters())
    )
    assert aux0_param_diff == 0.0, f"aux_du_coef=0.0 leaked u_next/L_du gradient: {aux0_param_diff:.2e}"
    assert float((mz_a[0] - mz_b[0]).abs().item()) == 0.0, "loss_td depended on u_next in resample mode!"
    assert float((mz_a[5] - mz_b[5]).abs().item()) == 0.0, "q_next_mean depended on u_next in resample mode!"
    assert abs(float((mz_a[3] - mz_b[3]).item())) > 1e-2, "du_next_r2 was not computed under aux_du_coef=0.0!"

    # Also verify compiled+graphed with aux_du_coef=0.0 works cleanly without mutating head_du_next
    critic_zg = PlainPerceptronCritic(obs_dim=obs_dim, num_perceptrons=m, actor_hidden_dim=hidden_dim).to(device)
    w1_zg_init = critic_zg.head_du_next_1.weight.detach().clone()
    w2_zg_init = critic_zg.head_du_next_2.weight.detach().clone()
    l_zg = CriticLearner(
        critic_zg,
        actor_g,
        Args(
            target_mode="resample",
            target_resample_pairs=1,
            aux_du_coef=0.0,
            critic_batch_size=256,
            compile=True,
            capture_update=True,
        ),
        device,
    )
    out_zg = l_zg.train_iteration(replay_rng, actor_g, obs_z, obs_o, num_updates=3)
    assert l_zg._captured is not None
    assert float((critic_zg.head_du_next_1.weight - w1_zg_init).abs().max().item()) == 0.0
    assert float((critic_zg.head_du_next_2.weight - w2_zg_init).abs().max().item()) == 0.0
    assert all(np.isfinite(v) for v in gather_metrics(out_zg).values())

    print(
        f"[PASS Test 2] 1step_Qact_cos=(L1={cos_l1:.3f},L2={cos_l2:.3f},L3={cos_l3:.3f}) q_r2={q_r2:.4f} "
        f"offpolicy_a_err={offpolicy_act_err:.2e} res_q_err={res_parity_err:.2e} "
        f"graphed_parity={max_param_diff:.2e} min_xi_diff={min_xi_pair_diff:.2f} "
        f"aux_du0_leak={aux0_param_diff:.2e}"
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
        assert mu.grad is None
    assert float((g_ls - (g_ls_q + 0.05)).abs().max().item()) < 1e-6

    r_prev = mean_cache["r_prev"]
    xi_all = torch.cat([xi_half, -xi_half], dim=0)
    q_sum = torch.zeros((), device=device)
    for k in range(xi_all.shape[0]):
        du_k = (r_prev * actor.log_sigma.exp()) * xi_all[k]
        q_sum = q_sum + critic.q_from_state_cache(du_k, state_cache).mean()
    q_mean = q_sum / float(xi_all.shape[0])

    mu_grads = torch.autograd.grad(q_mean, list(actor.mus), allow_unused=True, retain_graph=True)
    assert all(g is None for g in mu_grads)
    exact_ls_grad = torch.autograd.grad(q_mean, actor.log_sigma, retain_graph=True)[0]
    ls_parity = float((g_ls_q - exact_ls_grad).abs().max().item())
    assert ls_parity < 1e-5

    q_mean.backward()
    for mu in actor.mus:
        assert mu.grad is None
    assert actor.log_sigma.grad is not None and torch.isfinite(actor.log_sigma.grad).all()
    actor.log_sigma.grad = None

    # 2) Exact global Gaussian KL bisection accuracy (< 1e-6) across all regimes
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
    for name, k_mu, d_vec, target in kl_cases:
        eta = solve_exact_gaussian_kl_eta(k_mu, d_vec, target)
        kl_got = exact_gaussian_kl_np(eta, k_mu, d_vec)
        err = abs(kl_got - target)
        max_bisect_err = max(max_bisect_err, err)
        assert err < 1e-6, f"KL bisection failed on '{name}': got={kl_got:.10f} want={target:.10f}"

    for per_layer in (False, True):
        si = solve_joint_natural_step(
            mean_cache["h_augs"],
            g_u,
            torch.full((m,), 50.0, device=device),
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

    # 3) Signal-proportional KL allocation (g_3 >> g_1 -> kl_share_l3 > 0.85) + chain-rule cosine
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
    g_dom3[: 2 * hidden_dim].fill_(0.05)
    g_dom3[2 * hidden_dim :].fill_(12.0)
    dom3_critic = _LinearCritic(obs_dim, m, g_dom3).to(device)

    _restore_actor()
    pm_glob, _ = detached_actor_update(
        actor, dom3_critic, x, obs_z, obs_o, Args(actor_kl_target=0.09, per_layer_kl=False, actor_eval_pairs=2, ls_pairs=1)
    )
    kl_share_l3 = float(pm_glob["policy/kl_share_l3"].item())
    assert float(pm_glob["policy/alpha_ls"].item()) == 1.0
    assert abs(float(pm_glob["policy/kl_total"].item()) - 0.09) < 1e-5
    assert kl_share_l3 > 0.85

    _restore_actor()
    pm_pl, _ = detached_actor_update(
        actor, dom3_critic, x, obs_z, obs_o, Args(actor_kl_target=0.09, per_layer_kl=True, actor_eval_pairs=2, ls_pairs=1)
    )
    assert abs(float(pm_pl["policy/kl_share_l3"].item()) - 1.0 / 3.0) < 1e-3

    # Pre-update chain-rule cosine consistency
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

    # 4) Self-braking concave sigma shrinking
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
    conc_critic = _ConcaveQuadCritic(
        obs_dim, m, torch.full((m,), 0.4, device=device), torch.linspace(2.0, 10.0, m, device=device)
    ).to(device)
    sigma_hist = [actor.log_sigma.detach().exp().mean().item()]
    for _ in range(10):
        pm_c, _ = detached_actor_update(
            actor, conc_critic, x, obs_z, obs_o, Args(actor_kl_target=0.09, ent_coef=0.0, actor_eval_pairs=4, ls_pairs=2)
        )
        assert float(pm_c["policy/alpha_ls"].item()) > 0.0
        assert float(pm_c["policy/kl_total"].item()) <= 0.09 + 1e-5
        sigma_hist.append(actor.log_sigma.detach().exp().mean().item())
    assert 0.70 * sigma_hist[0] < sigma_hist[1] < sigma_hist[0]
    assert sigma_hist[-1] < 0.92 * sigma_hist[0]

    # 5) Joint CRN line search backtracking & clean rejection
    class _DirectionalCliffCritic(PlainPerceptronCritic):
        def __init__(self, obs_d: int, n_p: int, u_dir: torch.Tensor, a: float, b: float, c2: float):
            super().__init__(obs_d, n_p, actor_hidden_dim=hidden_dim)
            self.register_buffer("_u_dir", u_dir / u_dir.norm())
            self._a, self._b, self._c2 = float(a), float(b), float(c2)

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            return (self._u_dir,)

        def q_from_state_cache(self, delta_u, state_cache):
            z = (delta_u * state_cache[0]).sum(dim=-1)
            return self._a * z - self._b * z.pow(4) - 0.5 * self._c2 * delta_u.square().sum(dim=-1)

    _restore_actor()
    u_dir = torch.ones((m,), device=device)
    cliff_critic = _DirectionalCliffCritic(obs_dim, m, u_dir, a=4.0, b=65.0, c2=0.5).to(device)
    pm_bt, _ = detached_actor_update(
        actor, cliff_critic, x, obs_z, obs_o, Args(actor_kl_target=2.5, actor_eval_pairs=4, ls_pairs=2)
    )
    alpha_bt = float(pm_bt["policy/alpha_ls"].item())
    assert 0.0 < alpha_bt < 1.0 and float(pm_bt["policy/val_gain_q"].item()) >= 0.0

    class _DistantWallCritic(PlainPerceptronCritic):
        def __init__(self, obs_d: int, n_p: int, u_d: torch.Tensor):
            super().__init__(obs_d, n_p, actor_hidden_dim=hidden_dim)
            self.register_buffer("_u_dir", u_d / u_d.norm())

        @torch.no_grad()
        def encode_state_cache(self, x_in: torch.Tensor):
            return (self._u_dir,)

        def q_from_state_cache(self, delta_u, state_cache):
            z = (delta_u * state_cache[0]).sum(dim=-1)
            return 1.0 * z - 1e4 * F.relu(z - 1.5).square()

    _restore_actor()
    mu1_rej = actor.mu_1.detach().clone()
    ls_rej = actor.log_sigma.detach().clone()
    pm_rej, _ = detached_actor_update(
        actor, _DistantWallCritic(obs_dim, m, u_dir).to(device), x, obs_z, obs_o,
        Args(actor_kl_target=20_000.0, actor_eval_pairs=2, ls_pairs=1),
    )
    assert float(pm_rej["policy/alpha_ls"].item()) == 0.0
    assert float(pm_rej["policy/kl_total"].item()) == 0.0
    torch.testing.assert_close(actor.mu_1.detach(), mu1_rej, rtol=0, atol=0)
    torch.testing.assert_close(actor.log_sigma.detach(), ls_rej, rtol=0, atol=0)

    print(
        f"[PASS Test 3] ls_grad_parity={ls_parity:.2e} max_bisect_err={max_bisect_err:.2e} "
        f"kl_share_l3={kl_share_l3:.3f} sigma_shrink={sigma_hist[0]:.3f}->{sigma_hist[-1]:.3f} "
        f"bt_alpha={alpha_bt:.4f}"
    )


def _test_replay_eviction(device: torch.device) -> None:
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


def _run_e2e_resample_multi_round(
    *, compile_flag: bool, capture_flag: bool, device: torch.device
) -> tuple[float, dict[str, float], dict[str, float]]:
    torch.manual_seed(1)
    np.random.seed(1)
    args = Args(
        env_id="HalfCheetah-v4",
        num_envs=16,
        num_steps=128,
        history_span=32,
        target_mode="resample",
        target_resample_pairs=1,
        num_rounds=2,
        critic_batch_size=256,
        critic_updates=64,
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
            "critic/q_next_mean",
            "critic/td_bias",
            "critic/q_max",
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
                    learner.critic,
                    actor,
                    batch,
                    obs_mean_t,
                    obs_std_t,
                    args.gamma,
                    target_mode=args.target_mode,
                    target_resample_pairs=args.target_resample_pairs,
                    gae_fn=gae_fn,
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
            assert logged["critic/q_max"] >= logged["critic/q_mean"] - 1e-5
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

            probe_obs = batch.fields["raw_obs"][0]
            m_t, s_t = obs_norm.device_frame(device)
            m_re, s_re = obs_norm_re.device_frame(device)
            torch.testing.assert_close(
                actor.act_mean(probe_obs, m_t, s_t),
                actor_re.act_mean(probe_obs, m_re, s_re),
                rtol=0,
                atol=0,
            )

            post1 = learner_re.train_iteration(replay, actor_re, m_re, s_re, num_updates=4)
            assert all(np.isfinite(v) for v in gather_metrics(post1).values())
            load_checkpoint(ckpt_path, actor_re, learner_re, obs_norm_re, device)
            assert learner_re._captured is None
            post2 = learner_re.train_iteration(replay, actor_re, m_re, s_re, num_updates=4)
            assert all(np.isfinite(v) for v in gather_metrics(post2).values())

            learner_eager = CriticLearner(
                PlainPerceptronCritic(
                    obs_dim=obs_dim,
                    num_perceptrons=actor_re.num_perceptrons,
                    actor_hidden_dim=args.hidden_dim,
                ).to(device),
                actor_re,
                Args(
                    target_mode="resample",
                    compile=False,
                    capture_update=False,
                    critic_batch_size=args.critic_batch_size,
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
    orig_collect = pc_v6.collect_rollout
    calls = {"n": 0}

    def _sigterm_on_iter_2(*args, **kwargs):
        calls["n"] += 1
        res = orig_collect(*args, **kwargs)
        if calls["n"] == 2:
            signal.raise_signal(signal.SIGTERM)
        return res

    with tempfile.TemporaryDirectory() as tmpdir:
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        pc_v6.collect_rollout = _sigterm_on_iter_2  # type: ignore[assignment]
        try:
            args = Args(
                env_id="HalfCheetah-v4",
                total_timesteps=20_000,
                num_envs=4,
                num_steps=32,
                history_span=4,
                target_mode="resample",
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
            pc_v6.main(args, run_dir=tmpdir)
        finally:
            pc_v6.collect_rollout = orig_collect  # type: ignore[assignment]

        assert signal.getsignal(signal.SIGTERM) == prev_sigterm
        assert calls["n"] == 2

        ckpt_path = os.path.join(tmpdir, "checkpoint.pt")
        assert os.path.isfile(ckpt_path)
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        assert payload["checkpoint_reason"] == "signal"
        saved_step = int(payload["global_step"])
        assert saved_step == 2 * 4 * 32

        actor_eval = PerceptronActor(obs_dim=17, act_dim=6, hidden_dim=args.hidden_dim).to(device)
        actor_eval.load_state_dict(payload["actor"])
        obs_norm_eval = TrackingPooledObsNorm(1, (17,))
        obs_norm_eval.load_state_dict_np(payload["obs_norm"])
        m_t, s_t = obs_norm_eval.device_frame(device)
        det_act = actor_eval.act_mean(torch.randn((8, 17), device=device), m_t, s_t)
        assert det_act.shape == (8, 6) and torch.isfinite(det_act).all()
        return saved_step, payload["checkpoint_reason"]


def test_4_e2e_resample_compiled_graphed_and_sigterm():
    device = _require_cuda()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)

    _test_replay_eviction(device)
    eager_ms, _, _ = _run_e2e_resample_multi_round(compile_flag=False, capture_flag=False, device=device)
    compiled_ms, compiled_metrics, comp_phases = _run_e2e_resample_multi_round(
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
        f"[PASS Test 4] eager={eager_ms:.1f}ms/iter compiled+graphed={compiled_ms:.1f}ms/iter "
        f"(speedup={eager_ms / max(1e-3, compiled_ms):.2f}x) [{phase_str}] "
        f"td={compiled_metrics['critic/td_loss']:.2f} ev={compiled_metrics['critic/prefit_ev']:.2f} "
        f"qM={compiled_metrics['critic/q_mean']:.2f} qNext={compiled_metrics['critic/q_next_mean']:.2f} "
        f"qMax={compiled_metrics['critic/q_max']:.2f} tdB={compiled_metrics['critic/td_bias']:+.2f} "
        f"duR2={compiled_metrics['critic/du_next_r2']:.2f} kl={compiled_metrics['policy/kl_total']:.3f} "
        f"sigterm=({sig_reason}@{sig_step})"
    )


def main():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    test_1_v4_rollout_and_sarsa_exact_bit_for_bit_parity()
    test_2_resample_non_screening_offpolicy_identity_graphed_rng_and_aux_du_zero()
    test_3_detached_isolation_global_kl_bisection_allocation_and_sigma()
    test_4_e2e_resample_compiled_graphed_and_sigterm()
    print("ALL 4 GPU UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
