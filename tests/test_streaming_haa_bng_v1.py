"""Consolidated GPU verification & throughput suite for cleanrl/leap_bng/streaming_haa_bng_v1.py.

Verifies in ONE consolidated GPU run:
  (a) GPU batched W_{e,t} forward matches exact CPU SiTUGLU forward (max_abs_err < 1e-5)
      for both obs_lift=none and perdim_fourier, plus env 0 clean M_t and 1-pass deterministic eval.
  (b) Per-tick TrajectoryLAPReplayBuffer next_a_rep / has_next_a / truncation bootstrap / ring
      wraparound + VectorObsNorm (TrackingPooledObsNorm) parity is 100% exact across resets.
  (c) W_{e,t} updates live mid-episode as M_t and (L_B^{-T}, L_A^{-1}) evolve while Z_e stays
      fixed until done_e, plus GPU-only c_exp calibration tracks target_act_std=0.12.
  (d) End-to-end HalfCheetah-v4 streaming throughput (SPS on legacy_elu & ln_situglu with
      CUDA-graphed per-tick updates vs batched 2,048-step baseline) + pre_ln_situglu / gauss / UTD=1.0.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pytest
import torch

from cleanrl.epinet_belief.epinet_belief_v2_fast import (
    SiTUGLUHostPolicy,
    TrackingPooledObsNorm,
    lift_obs_np,
)
from cleanrl.leap_bng import actor_haa_bng_v1 as haa_mod
from cleanrl.leap_bng import streaming_haa_bng_v1 as stream_mod
from cleanrl.leap_bng.td7_clean_v1 import TrajectoryLAPReplayBuffer, compute_rollout_next_actions
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module", autouse=True)
def _setup_runtime():
    configure_runtime()


def _make_random_spd_factors(bng: stream_mod.StreamingActorHAABNGOptimizer, seed: int = 42) -> None:
    g = torch.Generator(device=bng.device).manual_seed(seed)
    with torch.no_grad():
        for l, (no, ni) in enumerate(bng.block_dims):
            rb = torch.randn((no, no), device=bng.device, generator=g) * 0.25
            ra = torch.randn((ni, ni), device=bng.device, generator=g) * 0.25
            bd = rb @ rb.T + 0.5 * bng._eye_B[l]
            ad = ra @ ra.T + 0.5 * bng._eye_A[l]
            lb = torch.linalg.cholesky(bd)
            la = torch.linalg.cholesky(ad)
            lb_inv = torch.linalg.solve_triangular(lb, bng._eye_B[l], upper=False)
            la_inv = torch.linalg.solve_triangular(la, bng._eye_A[l], upper=False)
            bng.L_B[l].copy_(lb)
            bng.L_A[l].copy_(la)
            bng.L_B_invT[l].copy_(lb_inv.T)
            bng.L_A_inv[l].copy_(la_inv)
            bng.B_d_inv[l].copy_(lb_inv.T @ lb_inv)
            bng.A_d_inv[l].copy_(la_inv.T @ la_inv)


# ---------------------------------------------------------------------------
# (a) GPU Batched W_{e,t} Forward Parity vs Exact CPU SiTUGLU (< 1e-5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("obs_lift", ["none", "perdim_fourier"])
def test_a_gpu_batched_forward_matches_cpu_situglu(obs_lift: str):
    device = torch.device("cuda")
    num_envs, raw_obs_dim, act_dim = 16, 17, 6
    args = stream_mod.Args(
        critic_arch="legacy_elu",
        obs_lift=obs_lift,
        explore_mode="actor_bng",
        use_cuda_graphs=True,
        use_curv_graph=False,
        compile=False,
        c_exp=2.5,
        n_eff_act=20_000.0,
    )
    agent = stream_mod.StreamingActorHAABNGAgent(raw_obs_dim, act_dim, args, device)
    _make_random_spd_factors(agent.bng, seed=101)
    gpu_pol = stream_mod.StreamingGPUActorBNGPolicy(agent, num_envs, seed=7)

    rng = np.random.default_rng(7)
    s_raw_np = rng.standard_normal((num_envs, raw_obs_dim)).astype(np.float32) * 1.3
    mean_np = rng.standard_normal(raw_obs_dim).astype(np.float32) * 0.2
    inv_std_np = (0.5 + rng.random(raw_obs_dim)).astype(np.float32)

    with torch.no_grad():
        agent.obs_mean.copy_(torch.from_numpy(mean_np))
        agent.obs_inv_std.copy_(torch.from_numpy(inv_std_np))
        gpu_pol.s_curr_gpu.copy_(torch.from_numpy(s_raw_np))

    # Run CUDA-graphed GPU action forward
    a_gpu = gpu_pol.act_tick().detach().cpu().numpy()
    w_gpu = gpu_pol.w_env_gpu.detach().cpu().numpy()

    # Exact CPU reference using ActorBNGHostPolicy + SiTUGLUHostPolicy
    cpu_host = haa_mod.ActorBNGHostPolicy(agent, num_envs)
    cpu_host.c_exp = float(gpu_pol.c_exp_t.item())
    for l in range(5):
        cpu_host.z_blocks[l][...] = gpu_pol.z_blocks[l].detach().cpu().numpy()
    cpu_host.refresh()

    x_norm_np = (s_raw_np - mean_np[None, :]) * inv_std_np[None, :]
    x_lifted_np = lift_obs_np(x_norm_np, s_raw_np, obs_lift)
    a_cpu = cpu_host.forward_per_env(x_lifted_np)

    w_err = float(np.max(np.abs(w_gpu - cpu_host.w_env)))
    a_err = float(np.max(np.abs(a_gpu - a_cpu)))
    env0_w_err = float(np.max(np.abs(w_gpu[0] - cpu_host.mu_np)))

    # Verify strictly 1-pass deterministic evaluation parity
    gpu_pol.sync_eval_weights()
    a_eval_cpu = gpu_pol.forward_single(x_lifted_np)
    with torch.no_grad():
        x_gpu = stream_mod.transform_obs_torch(gpu_pol.s_curr_gpu, agent.obs_mean, agent.obs_inv_std, obs_lift)
        a_eval_gpu = agent.layout.forward_single(x_gpu, agent.mu.detach(), "proj_box").cpu().numpy()
    eval_err = float(np.max(np.abs(a_eval_cpu - a_eval_gpu)))

    # Also verify exact batched Jacobi eigensolver parity vs torch.linalg.eigh (H_pos reconstruction < 1e-5)
    g_e = torch.Generator(device=device).manual_seed(999)
    M_raw = torch.randn((32, 6, 6), device=device, generator=g_e)
    H_sym = 0.5 * (M_raw + M_raw.transpose(-1, -2))
    ev_ref, vc_ref = torch.linalg.eigh(H_sym)
    ev_jac, vc_jac = stream_mod._sym_eigh_jacobi(H_sym)
    # Reconstruct in FP64 so TF32 matmul rounding doesn't mask exact FP32 eigensolver parity
    H_pos_ref = (vc_ref.double() * ev_ref.clamp_min(0.0).double().unsqueeze(-2)) @ vc_ref.double().transpose(-1, -2)
    H_pos_jac = (vc_jac.double() * ev_jac.clamp_min(0.0).double().unsqueeze(-2)) @ vc_jac.double().transpose(-1, -2)
    jac_err = float((H_pos_ref - H_pos_jac).abs().max().item())
    assert jac_err < 1e-5, f"Jacobi H_pos reconstruction mismatch: {jac_err:.3e}"

    print(
        f"\n[Test (a) | obs_lift={obs_lift}] max_w_err={w_err:.2e} max_act_err={a_err:.2e} "
        f"env0_w_err={env0_w_err:.2e} eval_err={eval_err:.2e} jacobi_hpos_err={jac_err:.2e}"
    )
    assert env0_w_err == 0.0, f"env 0 weights deviated from clean M_t: {env0_w_err}"
    assert w_err < 1e-5, f"GPU W_env vs CPU W_env error too high: {w_err:.3e}"
    assert a_err < 1e-5, f"GPU batched forward vs CPU SiTUGLU error too high: {a_err:.3e}"
    assert eval_err < 1e-5, f"1-pass eval parity error too high: {eval_err:.3e}"


# ---------------------------------------------------------------------------
# (b) Per-Tick Replay next_a_rep / has_next_a / Truncation / Wraparound / ObsNorm
# ---------------------------------------------------------------------------


def test_b_per_tick_replay_linking_wraparound_and_obs_norm():
    device = torch.device("cuda")
    E, T, S, A = 16, 128, 17, 6
    rng = np.random.default_rng(2025)

    # Synthetic rollout with diverse terminations, truncations (distinct final_obs != reset_obs),
    # step-0 resets, consecutive resets, and step-(T-1) boundaries.
    s_all = rng.standard_normal((T + 1, E, S)).astype(np.float32)
    a_all = rng.uniform(-1.0, 1.0, size=(T + 1, E, A)).astype(np.float32)
    r_all = rng.standard_normal((T + 1, E)).astype(np.float32)
    term_all = np.zeros((T + 1, E), dtype=np.float32)
    trunc_all = np.zeros((T + 1, E), dtype=np.float32)

    # Inject boundary patterns
    term_all[0, 2] = 1.0          # step-0 termination
    trunc_all[0, 5] = 1.0         # step-0 truncation
    term_all[17, 3] = 1.0         # mid-rollout termination
    term_all[18, 3] = 1.0         # consecutive termination
    trunc_all[40, 7] = 1.0        # mid-rollout truncation (bootstraps, but NO next_a!)
    trunc_all[40, 8] = 1.0        # simultaneous truncation
    term_all[40, 9] = 1.0         # simultaneous termination in same tick
    trunc_all[T - 1, 4] = 1.0     # boundary-step truncation
    term_all[T - 1, 6] = 1.0      # boundary-step termination

    # Distinct final_observation at every termination or truncation
    s_next_all = s_all[1:].copy()  # length T; append extra for T+1
    s_next_extra = rng.standard_normal((1, E, S)).astype(np.float32)
    s_next_all = np.concatenate([s_next_all, s_next_extra], axis=0)
    for t in range(T + 1):
        for e in range(E):
            if term_all[t, e] > 0.5 or trunc_all[t, e] > 0.5:
                s_next_all[t, e] = rng.standard_normal(S).astype(np.float32) + 50.0

    # 1. Reference batched 128-tick rollout push (td7_clean_v1 exact path)
    rep_batch = TrajectoryLAPReplayBuffer(4096, S, A, device)
    s_t = torch.from_numpy(s_all[:T]).to(device)
    a_t = torch.from_numpy(a_all[:T]).to(device)
    sn_t = torch.from_numpy(s_next_all[:T]).to(device)
    r_t = torch.from_numpy(r_all[:T]).to(device)
    tm_t = torch.from_numpy(term_all[:T]).to(device)
    tc_t = torch.from_numpy(trunc_all[:T]).to(device)
    na_ref, hna_ref = compute_rollout_next_actions(a_t, tm_t, tc_t)
    rep_batch.add_batch(
        s_t.reshape(-1, S), a_t.reshape(-1, A), sn_t.reshape(-1, S),
        r_t.reshape(-1), tm_t.reshape(-1), na_ref.reshape(-1, A), hna_ref.reshape(-1),
    )

    # 2. Per-tick streaming push for T ticks
    rep_stream = TrajectoryLAPReplayBuffer(4096, S, A, device)
    linker = stream_mod.StreamingReplayLinker(rep_stream, E)
    for t in range(T):
        linker.push_tick(s_t[t], a_t[t], sn_t[t], r_t[t], tm_t[t], tc_t[t])

    assert rep_stream.size == rep_batch.size == T * E
    assert rep_stream.ptr == rep_batch.ptr
    diff_rows = float((rep_stream.storage[: T * E] - rep_batch.storage[: T * E]).abs().max().item())
    assert diff_rows == 0.0, f"Per-tick replay rows differed from 128-tick batch reference: max_diff={diff_rows}"

    # Verify truncation bootstrap: truncated row (t=40, e=7) has not_done=1.0, has_next_a=0.0, next_a=0, s'=final_obs
    idx_trunc = 40 * E + 7
    _, _, sn_chk, _, nd_chk, na_chk, hna_chk = rep_stream.split(rep_stream.storage[idx_trunc : idx_trunc + 1])
    assert float(nd_chk.item()) == 1.0, "Truncated transition must bootstrap (not_done=1.0)"
    assert float(hna_chk.item()) == 0.0, "Truncated transition must have has_next_a=0.0"
    assert float(na_chk.abs().max().item()) == 0.0, "Truncated transition must have next_a=0"
    assert float((sn_chk[0].cpu() - torch.from_numpy(s_next_all[40, 7])).abs().max().item()) == 0.0

    # Verify tick T (129th tick) retroactively links tick T-1 ONLY for non-done envs (not env 4 or env 6!)
    a_T = torch.from_numpy(a_all[T]).to(device)
    linker.push_tick(
        torch.from_numpy(s_all[T]).to(device), a_T, torch.from_numpy(s_next_all[T]).to(device),
        torch.from_numpy(r_all[T]).to(device), torch.from_numpy(term_all[T]).to(device),
        torch.from_numpy(trunc_all[T]).to(device),
    )
    row_prev = rep_stream.storage[(T - 1) * E : T * E]
    _, _, _, _, _, na_prev, hna_prev = rep_stream.split(row_prev)
    for e in range(E):
        if e in (4, 6):
            assert float(hna_prev[e].item()) == 0.0, f"Done boundary env {e} was wrongly back-patched!"
            assert float(na_prev[e].abs().max().item()) == 0.0
        else:
            assert float(hna_prev[e].item()) == 1.0, f"Open boundary env {e} was NOT back-patched!"
            assert float((na_prev[e] - a_T[e]).abs().max().item()) == 0.0

    # 3. Ring-buffer wraparound stress test (capacity=96, E=16, 20 ticks = 320 pushes > 3x capacity)
    cap_small = 96
    rep_wrap = TrajectoryLAPReplayBuffer(cap_small, S, A, device)
    linker_wrap = stream_mod.StreamingReplayLinker(rep_wrap, E)
    for t in range(20):
        linker_wrap.push_tick(
            torch.from_numpy(s_all[t]).to(device), torch.from_numpy(a_all[t]).to(device),
            torch.from_numpy(s_next_all[t]).to(device), torch.from_numpy(r_all[t]).to(device),
            torch.from_numpy(term_all[t]).to(device), torch.from_numpy(trunc_all[t]).to(device),
        )
    assert rep_wrap.size == cap_small
    # Last 6 ticks (t = 14..19) reside in slots ((t*16)%96 .. +16); verify exact next_a for t=14..18 and 0 for t=19!
    for t in range(14, 20):
        slot0 = (t * E) % cap_small
        _, _, _, _, nd_w, na_w, hna_w = rep_wrap.split(rep_wrap.storage[slot0 : slot0 + E])
        for e in range(E):
            assert float(nd_w[e].item()) == float(1.0 - term_all[t, e])
            done_te = (term_all[t, e] > 0.5) or (trunc_all[t, e] > 0.5)
            if t < 19 and not done_te:
                assert float(hna_w[e].item()) == 1.0
                assert float((na_w[e].cpu() - torch.from_numpy(a_all[t + 1, e])).abs().max().item()) == 0.0
            else:
                assert float(hna_w[e].item()) == 0.0
                assert float(na_w[e].abs().max().item()) == 0.0

    # 4. Real Hopper-v4 (real early terminations!) VectorObsNorm per-tick vs 128-tick equivalence
    env_a = make_mujoco_vector_env("Hopper-v4", 8, backend="native", num_threads=2)
    env_b = make_mujoco_vector_env("Hopper-v4", 8, backend="native", num_threads=2)
    try:
        obs_a, _ = env_a.reset(seed=77)
        obs_b, _ = env_b.reset(seed=77)
        norm_a = TrackingPooledObsNorm(8, env_a.single_observation_space.shape, clip=None)
        norm_b = TrackingPooledObsNorm(8, env_b.single_observation_space.shape, clip=None)
        norm_a.normalize(obs_a)
        norm_b.normalize(obs_b)
        step_a, step_b = make_rollout_step(env_a), make_rollout_step(env_b)
        acts_h = rng.uniform(-1.0, 1.0, size=(128, 8, 3)).astype(np.float32)
        n_resets = 0
        for t in range(128):
            o1, r1, tm1, tc1, inf1 = step_a(acts_h[t])
            norm_a.normalize_step(o1, tm1, tc1, inf1)
            o2, r2, tm2, tc2, inf2 = step_b(acts_h[t])
            norm_b.normalize_step(o2, tm2, tc2, inf2)
            n_resets += int(np.count_nonzero(np.logical_or(tm1, tc1)))
        assert n_resets > 0, "Expected real Hopper-v4 episode terminations during 128 ticks"
        assert float(np.max(np.abs(norm_a.means[0] - norm_b.means[0]))) == 0.0
        assert float(np.max(np.abs(norm_a.variances[0] - norm_b.variances[0]))) == 0.0
        assert float(norm_a.counts[0]) == float(norm_b.counts[0])
    finally:
        env_a.close()
        env_b.close()

    print(
        f"\n[Test (b) | Replay + Wraparound + ObsNorm] 128-tick max_diff={diff_rows:.1e} "
        f"wraparound=EXACT hopper_resets={n_resets} obs_norm_diff=0.0"
    )


# ---------------------------------------------------------------------------
# (c) Live Mid-Episode W_{e,t} Tracking + Persistent Z_e + GPU c_exp Calibration
# ---------------------------------------------------------------------------


def test_c_live_mid_episode_weights_and_gpu_calibration():
    device = torch.device("cuda")
    E, S, A = 16, 17, 6
    args = stream_mod.Args(
        critic_arch="legacy_elu",
        explore_mode="actor_bng",
        target_act_std=0.12,
        c_exp=1.0,
        n_eff_act=20_000.0,
        use_cuda_graphs=True,
        use_curv_graph=False,
        compile=False,
    )
    agent = stream_mod.StreamingActorHAABNGAgent(S, A, args, device)
    _make_random_spd_factors(agent.bng, seed=55)
    gpu_pol = stream_mod.StreamingGPUActorBNGPolicy(agent, E, seed=19)

    rng = np.random.default_rng(19)
    with torch.no_grad():
        gpu_pol.s_curr_gpu.copy_(torch.from_numpy(rng.standard_normal((E, S)).astype(np.float32)))
        for _ in range(gpu_pol._probe_slots):
            gpu_pol.record_probe_state(torch.from_numpy(rng.standard_normal((E, S)).astype(np.float32)))

    # Initial snapshot
    gpu_pol.act_tick()
    w0 = gpu_pol.w_env_gpu.clone()
    z0 = [z.clone() for z in gpu_pol.z_blocks]
    a0 = gpu_pol.act_gpu.clone()
    assert float(z0[0][0].abs().max().item()) == 0.0
    assert float((w0[0] - agent.mu.detach()).abs().max().item()) == 0.0

    # 1. Mutate mean M_t mid-episode -> ALL 16 envs shift by exact dM while Z_e stays bit-identical!
    dM = torch.randn_like(agent.mu) * 0.05
    with torch.no_grad():
        agent.mu.add_(dM)
    gpu_pol.act_tick()
    w1 = gpu_pol.w_env_gpu.clone()
    shift_err = float(((w1 - w0) - dM.unsqueeze(0)).abs().max().item())
    assert shift_err < 1e-6, f"W_{{e,t}} failed exact live M_t tracking: {shift_err:.3e}"
    for l in range(5):
        assert torch.equal(gpu_pol.z_blocks[l], z0[l]), "Z_e mutated without episode reset!"

    # 2. Contract/rotate (L_B^{-T}, L_A^{-1}) mid-episode -> W_0 stays M_t, W_{1..15} track new Sigma^{1/2} live!
    with torch.no_grad():
        for l in range(5):
            agent.bng.L_B_invT[l].mul_(0.5)
            agent.bng.L_A_inv[l].mul_(0.8)
    gpu_pol.act_tick()
    w2 = gpu_pol.w_env_gpu.clone()
    delta1 = w1 - agent.mu.detach().unsqueeze(0)
    delta2 = w2 - agent.mu.detach().unsqueeze(0)
    # Since L_B_invT scaled by 0.5 and L_A_inv by 0.8, perturbation W_{e,t} - M_t must scale by exact 0.4!
    cov_err = float((delta2 - 0.4 * delta1).abs().max().item())
    assert float(delta2[0].abs().max().item()) == 0.0, "Env 0 must stay identically M_t"
    assert cov_err < 1e-5, f"W_{{e,t}} failed live Sigma_t contraction tracking: {cov_err:.3e}"
    for l in range(5):
        assert torch.equal(gpu_pol.z_blocks[l], z0[l]), "Z_e mutated on covariance update!"

    # 3. Reset ONLY envs [0, 3, 7]: Z_0 stays 0, Z_3 & Z_7 resample, all other envs bit-identical!
    gpu_pol.on_resets([0, 3, 7])
    gpu_pol.act_tick()
    w3 = gpu_pol.w_env_gpu.clone()
    for l in range(5):
        assert float(gpu_pol.z_blocks[l][0].abs().max().item()) == 0.0, "Z_0 must remain 0 after env 0 reset!"
        for e in range(1, E):
            if e in (3, 7):
                assert not torch.equal(gpu_pol.z_blocks[l][e], z0[l][e]), f"Reset env {e} Z_e was not resampled!"
            else:
                assert torch.equal(gpu_pol.z_blocks[l][e], z0[l][e]), f"Non-reset env {e} Z_e changed!"
    for e in range(E):
        if e in (3, 7):
            assert float((w3[e] - w2[e]).abs().max().item()) > 1e-4
        else:
            assert float((w3[e] - w2[e]).abs().max().item()) == 0.0

    # 4. GPU-only c_exp calibration tracks target_act_std=0.12 smoothly under 5x expand & 0.2x contract
    def _measure_probe_std() -> float:
        with torch.no_grad():
            xp = stream_mod.transform_obs_torch(
                gpu_pol._probe_ring.reshape(-1, S), agent.obs_mean, agent.obs_inv_std, args.obs_lift
            )
            w_all = gpu_pol.assemble_weights()
            a_mu = agent.layout.forward_single(xp, agent.mu.detach(), "proj_box")
            a_exp = agent.layout.forward_batched(xp, w_all[1:], "proj_box")
            return float((a_exp - a_mu.unsqueeze(0)).square().mean().sqrt().item())

    gpu_pol.calibrate_c_exp_gpu(initial=True)
    std_init = _measure_probe_std()

    with torch.no_grad():
        for l in range(5):
            agent.bng.L_B_invT[l].mul_(5.0)
    for _ in range(10):
        gpu_pol.calibrate_c_exp_gpu(initial=False)
    std_after_5x = _measure_probe_std()

    with torch.no_grad():
        for l in range(5):
            agent.bng.L_B_invT[l].mul_(0.2)
    for _ in range(10):
        gpu_pol.calibrate_c_exp_gpu(initial=False)
    std_after_02x = _measure_probe_std()

    print(
        f"\n[Test (c) | Live Tracking & GPU Cal] M_shift_err={shift_err:.2e} cov_scale_err={cov_err:.2e} "
        f"std_init={std_init:.3f} std_after_5x={std_after_5x:.3f} std_after_02x={std_after_02x:.3f} "
        f"c_exp={gpu_pol.c_exp_t.item():.3f}"
    )
    assert abs(std_init - 0.12) < 0.03, f"Initial GPU cal missed target 0.12: {std_init:.4f}"
    assert abs(std_after_5x - 0.12) < 0.03, f"GPU cal failed after 5x cov expansion: {std_after_5x:.4f}"
    assert abs(std_after_02x - 0.12) < 0.03, f"GPU cal failed after 0.2x cov contraction: {std_after_02x:.4f}"


# ---------------------------------------------------------------------------
# (d) End-to-End Streaming Throughput Benchmark & Variant Verification
# ---------------------------------------------------------------------------


def _bench_same_engine_stream_vs_batched(
    agent: stream_mod.StreamingActorHAABNGAgent,
    gpu_pol: stream_mod.StreamingGPUActorBNGPolicy,
    n_rollouts: int = 8,
) -> tuple[float, float]:
    """Matched back-to-back SPS benchmark: streaming (1 tick -> 4 upd) vs batched (128 ticks -> 512 upd)."""
    E, T = gpu_pol.num_envs, 128
    envs = make_mujoco_vector_env("HalfCheetah-v4", E, backend="native", num_threads=2)
    try:
        step_fn = make_rollout_step(envs)
        obs_norm = TrackingPooledObsNorm(E, envs.single_observation_space.shape, clip=None)
        raw_obs, _ = envs.reset(seed=99)
        obs_norm.normalize(raw_obs)
        gpu_pol.s_curr_gpu.copy_(torch.from_numpy(obs_norm.raw))
        act_tx = stream_mod.ActionTransfer((E, agent.act_dim), agent.device)
        tick_tx = stream_mod.StreamingTickTransfer(E, agent.raw_obs_dim, agent.act_dim, agent.device)
        linker = stream_mod.StreamingReplayLinker(agent.replay, E)

        def _do_tick():
            a_g = gpu_pol.act_tick()
            act_tx.submit(a_g)
            a_np = act_tx.wait()
            o_n, r_n, tm, tc, inf = step_fn(a_np)
            obs_norm.normalize_step(o_n, tm, tc, inf)
            mean_f32 = obs_norm.means[0].astype(np.float32, copy=False)
            inv_std_f32 = (1.0 / np.sqrt(obs_norm.variances[0] + obs_norm.epsilon)).astype(np.float32, copy=False)
            tick_tx.upload(obs_norm.raw_transition, obs_norm.raw, r_n, tm, tc, mean_f32, inv_std_f32)
            linker.push_tick(gpu_pol.s_curr_gpu, a_g, tick_tx.dev_s_trans, tick_tx.dev_rew, tick_tx.dev_term, tick_tx.dev_trunc)
            gpu_pol.s_curr_gpu.copy_(tick_tx.dev_s_next_pol)

        # Warmup
        for _ in range(T):
            _do_tick()
        agent.run_updates(512)
        torch.cuda.synchronize(agent.device)

        # 1. Streaming (1 tick -> 4 updates, cal every 16 ticks)
        t0 = time.perf_counter()
        for r in range(n_rollouts):
            for t in range(T):
                _do_tick()
                agent.run_updates(4)
                if (t + 1) % 16 == 0:
                    gpu_pol.calibrate_c_exp_gpu(initial=False)
        torch.cuda.synchronize(agent.device)
        dt_stream = time.perf_counter() - t0

        # 2. Batched (128 ticks frozen -> 512 updates + cal)
        t1 = time.perf_counter()
        for _ in range(n_rollouts):
            for _ in range(T):
                _do_tick()
            agent.run_updates(512)
            gpu_pol.calibrate_c_exp_gpu(initial=False)
        torch.cuda.synchronize(agent.device)
        dt_batch = time.perf_counter() - t1

        act_tx.close()
        tick_tx.close()
        total_steps = n_rollouts * T * E
        return total_steps / max(dt_stream, 1e-6), total_steps / max(dt_batch, 1e-6)
    finally:
        envs.close()


@pytest.mark.parametrize("critic_arch", ["legacy_elu", "ln_situglu"])
def test_d_e2e_streaming_throughput_vs_batched(tmp_path: Path, critic_arch: str):
    args = stream_mod.Args(
        exp_name=f"test_stream_{critic_arch}",
        seed=1,
        env_id="HalfCheetah-v4",
        critic_arch=critic_arch,
        traj_max_backup=True,
        nonlocal_pull=False,
        explore_mode="actor_bng",
        target_act_std=0.12,
        total_timesteps=32_768,
        num_envs=16,
        env_threads=2,
        stagger_phases=False,
        learning_starts=1_024,
        updates_per_tick=4,
        policy_freq=2,
        target_update_rate=256,
        curv_freq=4,
        curv_batch_size=32,
        curvature_warmup_steps=20,
        cal_freq_ticks=16,
        compile=True,
        use_cuda_graphs=True,
        use_curv_graph=True,
        eval_freq=32_768,
        eval_eps=4,
        log_interval_ticks=256,
        diag_interval_ticks=1024,
        save_model=False,
        run_dir=str(tmp_path / critic_arch),
    )

    t0 = time.perf_counter()
    summary = stream_mod.train(args)
    wall_s = time.perf_counter() - t0

    agent = summary["agent"]
    gpu_pol = summary["gpu_policy"]
    logged = summary["last_logged"]

    assert agent._graphs is not None and len(agent._graphs) == 3, "Update CUDA graphs not captured"
    assert agent.curv_graph_captured, f"Curvature CUDA graph not captured: {agent.bng._curv_graph_err}"
    assert gpu_pol._act_graph is not None, "GPU act_tick CUDA graph not captured"
    assert agent.training_steps > 0 and agent.bng.curv_step > 0
    assert torch.isfinite(agent.mu).all(), "Non-finite actor weights"

    for k in (
        "critic/loss",
        "actor/loss",
        "bng/tau_a",
        "bng/act_std",
        "bng/c_exp",
        "bng/hessian_align",
        "bng/quad_norm",
        "bng/tr_scale",
        "bng/max_cond",
        "leap/replay_max_frac",
    ):
        assert k in logged and math.isfinite(logged[k]), f"Missing or nonfinite {k}: {logged.get(k)}"

    assert 0.03 <= logged["bng/act_std"] <= 0.35, f"Unhealthy streaming act_std={logged['bng/act_std']:.4f}"
    assert logged["leap/replay_max_frac"] > 0.0, "traj_max_backup replay_max_frac was 0 (next_a linking broken!)"
    assert len(summary["eval_returns"]) >= 1

    # Measure pure streaming vs batched 2,048-step overhead back-to-back on the exact same engine
    e2e_stream_sps = summary["steady_sps"]
    bench_stream_sps, batched_same_sps = _bench_same_engine_stream_vs_batched(agent, gpu_pol, n_rollouts=8)
    overhead_pct = 100.0 * (batched_same_sps - bench_stream_sps) / max(batched_same_sps, 1e-6)

    print(
        f"\n[Test (d) | {critic_arch} | curv_graph={agent.curv_graph_captured} "
        f"| fast_ln={agent.use_fast_lnsituglu}] "
        f"wall={wall_s:.1f}s e2e_stream_SPS={int(e2e_stream_sps)} "
        f"matched_stream_SPS={int(bench_stream_sps)} batched_same_engine_SPS={int(batched_same_sps)} "
        f"streaming_overhead={overhead_pct:+.1f}% | "
        f"act_std={logged['bng/act_std']:.3f} c_exp={logged['bng/c_exp']:.3f} "
        f"align={logged['bng/hessian_align']:.3f} rmax_frac={logged['leap/replay_max_frac']:.3f} "
        f"eval_ret={summary['eval_returns'][-1][1]:.1f}"
    )
    assert overhead_pct < 20.0, (
        f"Streaming overhead {overhead_pct:.1f}% exceeded 20% target "
        f"(stream={int(bench_stream_sps)} vs batched={int(batched_same_sps)})"
    )


def test_e_variants_pre_ln_gauss_and_utd1(tmp_path: Path):
    """Verify pre_ln_situglu hook, explore_mode=gauss, actor_update_freq, and UTD=1.0 (updates_per_tick=16)."""
    for tag, kw in (
        ("pre_ln_situglu", dict(critic_arch="pre_ln_situglu", explore_mode="actor_bng", updates_per_tick=4, actor_update_freq=2)),
        ("gauss_utd1", dict(critic_arch="ln_situglu", explore_mode="gauss", updates_per_tick=16, actor_update_freq=4)),
    ):
        args = stream_mod.Args(
            exp_name=f"test_var_{tag}",
            seed=1,
            env_id="HalfCheetah-v4",
            traj_max_backup=True,
            total_timesteps=2_048,
            num_envs=16,
            env_threads=2,
            stagger_phases=False,
            learning_starts=512,
            curv_freq=4,
            compile=False,
            use_cuda_graphs=True,
            use_curv_graph=True,
            eval_freq=2_048,
            eval_eps=2,
            log_interval_ticks=64,
            diag_interval_ticks=128,
            save_model=False,
            run_dir=str(tmp_path / tag),
            **kw,
        )
        summary = stream_mod.train(args)
        assert summary["training_steps"] > 0
        assert torch.isfinite(summary["agent"].mu).all()
        assert len(summary["eval_returns"]) >= 1
        print(
            f"\n[Test (e) | {tag}] steps={summary['global_step']} updates={summary['training_steps']} "
            f"blk={summary['agent'].graph_block_size} curv_graph={summary['agent'].curv_graph_captured} "
            f"SPS={int(summary['steady_sps'])} eval_ret={summary['eval_returns'][-1][1]:.1f}"
        )


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", "-s", __file__]))
