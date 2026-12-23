"""Unit & GPU integration tests for `cleanrl/td7/selves/td7_selves_v7b_adaptive.py`."""
from __future__ import annotations

import math
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from benchmarks.td7_selves.audit_suite import OrthogonalObsWrapper, audit_physics
from cleanrl.shared.runtime import configure_runtime
from cleanrl.td7.selves.selves_core import (
    HostWhitener,
    OnlineSPDWhitener,
    RadialTargetBounds,
    make_orthogonal_matrix,
)
from cleanrl.td7.selves.td7_selves_v7b_adaptive import (
    AdaptiveSelvesV7bAgent,
    Args,
    BayesianRisingBandit,
    SignedConeTabuPool,
    compute_activity_gate_np,
    compute_controllable_persistence_basis,
    compute_reward_direction,
    evaluate_slots,
)


def _populate_warmup(agent: AdaptiveSelvesV7bAgent, env_id: str, n_steps: int = 360, seed: int = 1) -> None:
    env = gym.make(env_id)
    rng = np.random.default_rng(seed)
    rot_t = None if agent.obs_rotation is None else agent.obs_rotation.astype(np.float32).T
    obs_raw, _ = env.reset(seed=seed)
    obs = obs_raw.astype(np.float32) @ rot_t if rot_t is not None else obs_raw.astype(np.float32)
    max_a = float(env.action_space.high[0])
    steps = 0
    ep_steps = 0
    while steps < n_steps:
        act = rng.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
        nxt_raw, r, term, trunc, _ = env.step(act * max_a)
        nxt = nxt_raw.astype(np.float32) @ rot_t if rot_t is not None else nxt_raw.astype(np.float32)
        agent.stage(obs, act, nxt, float(r), float(term and not trunc))
        obs = nxt
        steps += 1
        ep_steps += 1
        if term or trunc or ep_steps >= 90:
            agent.flush(record_warmup_episode=True)
            obs_raw, _ = env.reset(seed=seed + steps)
            obs = obs_raw.astype(np.float32) @ rot_t if rot_t is not None else obs_raw.astype(np.float32)
            ep_steps = 0
    if agent.buffer.staged > 0:
        agent.flush(record_warmup_episode=True)
    env.close()
    agent.initialize_after_warmup(global_step=steps)


# ---------------------------------------------------------------------------
# 1. Zero Intrinsic Reward & Zero Margin for Static Frozen-Joint Yoga Poses
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_static_frozen_pose_gets_zero_intrinsic_reward_and_margin():
    configure_runtime()
    device = torch.device("cuda")
    torch.manual_seed(3)
    obs_dim, act_dim = 17, 6
    args = Args(
        compile=False,
        obs_mode="drift_fourier",
        num_explorers=4,
        batch_size=32,
        buffer_size=4096,
        learning_starts=200,
        graph_block_steps=4,
    )
    agent = AdaptiveSelvesV7bAgent(obs_dim, act_dim, max_episode_steps=100, args=args, device=device)
    _populate_warmup(agent, "HalfCheetah-v4", n_steps=360, seed=3)

    # A frozen yoga pose parked at extreme joint limits (s' == s, huge offset from z_bar_pay!).
    frozen_state = (agent.feat_whitener.mu.cpu().numpy() + 4.0 * np.ones(obs_dim, dtype=np.float32))
    obs_static = np.repeat(frozen_state[None], 100, axis=0)
    nxt_static = obs_static.copy()

    # 1a. CPU activity gate & empirical margin MUST be identically 0.0!
    e_static, a_static = compute_activity_gate_np(obs_static, nxt_static, agent.host_delta_whitener, args.gate_e0)
    assert np.allclose(e_static, 0.0, atol=1e-12)
    assert np.allclose(a_static, 0.0, atol=1e-12)
    _, disp_static, act_mean_static = agent.compute_empirical_displacement(obs_static, nxt_static)
    assert np.allclose(disp_static, 0.0, atol=1e-12)
    assert act_mean_static == 0.0
    for m in range(1, agent.num_selves):
        margin = agent.observe_explorer_trajectory(m, obs_static, nxt_static, update_dual=False)
        assert abs(margin) < 1e-12, f"Static pose got non-zero margin={margin} on slot {m}"

    # 1b. GPU Bellman target increment [H_act, z_act] MUST be identically 0.0 when s' == s and not_done == 0!
    s_t = torch.tensor(obs_static[:32], dtype=torch.float32, device=device)
    r_t = torch.full((32, 1), -0.6, dtype=torch.float32, device=device)
    nd_zero = torch.zeros((32, 1), dtype=torch.float32, device=device)
    noise = torch.zeros((32, act_dim), dtype=torch.float32, device=device)
    with torch.no_grad():
        enc_s = agent.obs_snap1(s_t)
        zs = agent.fixed_encoder_target.zs(enc_s)
        y_pay, y_h, y_z, act_gpu = agent._crit_target_fn(s_t, s_t, enc_s, enc_s, zs, r_t, nd_zero, noise)
    assert float(act_gpu.item()) == 0.0
    assert y_h.abs().max().item() == 0.0
    assert y_z.abs().max().item() == 0.0

    # 1c. Dynamic moving trajectory gets high activity (~0.9+) and strong non-zero displacement!
    rng = np.random.default_rng(11)
    obs_dyn = rng.standard_normal((100, obs_dim)).astype(np.float32)
    nxt_dyn = obs_dyn + 0.5 * rng.standard_normal((100, obs_dim)).astype(np.float32)
    _, a_dyn = compute_activity_gate_np(obs_dyn, nxt_dyn, agent.host_delta_whitener, args.gate_e0)
    _, disp_dyn, act_mean_dyn = agent.compute_empirical_displacement(obs_dyn, nxt_dyn)
    assert act_mean_dyn > 0.70, f"Dynamic trajectory activity too low: {act_mean_dyn}"
    assert float(np.linalg.norm(disp_dyn)) > 0.1


# ---------------------------------------------------------------------------
# 2. Exact Dual-Space PopArt Invariance with Activity Gating Across 500x Shock
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_activity_gated_dual_space_popart_500x_shock():
    configure_runtime()
    device = torch.device("cuda")
    torch.manual_seed(7)
    obs_dim, act_dim = 12, 4
    args = Args(
        compile=False,
        obs_mode="drift_fourier",
        num_explorers=4,
        feat_delta_max=0.08,
        feat_tau_log=0.50,
        batch_size=32,
        buffer_size=4096,
        learning_starts=200,
        graph_block_steps=4,
    )
    agent = AdaptiveSelvesV7bAgent(obs_dim, act_dim, max_episode_steps=100, args=args, device=device)

    rng = np.random.default_rng(123)
    s_data = rng.standard_normal((400, obs_dim)).astype(np.float32)
    s2_data = s_data + 0.3 * rng.standard_normal((400, obs_dim)).astype(np.float32)
    r_data = (2.0 * s2_data[:, 0] + 0.1 * rng.standard_normal(400)).astype(np.float32)
    for i in range(400):
        a_i = rng.uniform(-1.0, 1.0, size=(act_dim,)).astype(np.float32)
        agent.stage(s_data[i], a_i, s2_data[i], float(r_data[i]), 0.0)
        if (i + 1) % 100 == 0:
            agent.flush(record_warmup_episode=True)
    agent.initialize_after_warmup(global_step=400)

    agent.z_bar_pay_np = rng.standard_normal(obs_dim)
    agent.z_bar_pay.copy_(torch.tensor(agent.z_bar_pay_np, dtype=torch.float32, device=device))
    agent.tabu_pool.add_archive(rng.standard_normal(obs_dim))

    batch_s = torch.randn(16, obs_dim, device=device)
    batch_a = torch.randn(16, act_dim, device=device).clamp(-1, 1)
    with torch.no_grad():
        enc_s = agent.obs_encoder(batch_s)
        zs = agent.fixed_encoder.zs(enc_s)
        zsa = agent.fixed_encoder.zsa(zs, batch_a)
        psi_before = agent.critic(enc_s, batch_a, zsa, zs).clone()
        psi_tgt_before = agent.critic_target(enc_s, batch_a, zsa, zs).clone()

    def _eval_q_int(psi_tensor: torch.Tensor, w_mat: np.ndarray, z_bar: np.ndarray) -> torch.Tensor:
        w_t = torch.tensor(w_mat[1:], dtype=torch.float32, device=device)
        zb_t = torch.tensor(z_bar, dtype=torch.float32, device=device)
        w_dot_z = (w_t * zb_t.unsqueeze(0)).sum(dim=-1)
        return (psi_tensor[1:, :, :, 2:] * w_t[:, None, None, :]).sum(dim=-1) - w_dot_z[:, None, None] * psi_tensor[1:, :, :, 1]

    q_int_before = _eval_q_int(psi_before, agent.slot_wants_np, agent.z_bar_pay_np)
    q_int_tgt_before = _eval_q_int(psi_tgt_before, agent.slot_wants_np, agent.z_bar_pay_np)

    # 500x variance shock strictly in u_r^perp (all FP64 on CPU!).
    v_z = agent.slot_wants_np[1].copy()
    v_raw = agent.feat_whitener._w_inv64_m.detach().cpu().numpy() @ v_z
    sigma_cur = agent.feat_whitener._sigma64_m.detach().cpu().clone()
    v_raw_t = torch.tensor(v_raw, dtype=torch.float64)
    sigma_shock = sigma_cur + 500.0 * torch.outer(v_raw_t, v_raw_t)

    cum_scale = {m: 1.0 for m in range(1, agent.num_selves)}
    for _ in range(10):
        t64, tit64 = agent.update_feature_whitener(sigma_shock)
        assert t64.device.type == "cpu" and tit64.device.type == "cpu"
        for m in range(1, agent.num_selves):
            cum_scale[m] *= agent.last_popart_scales[m]
            assert abs(float(np.dot(agent.tabu_pool.u_r, agent.slot_wants_np[m]))) < 1e-10

    with torch.no_grad():
        psi_after = agent.critic(enc_s, batch_a, zsa, zs)
        psi_tgt_after = agent.critic_target(enc_s, batch_a, zsa, zs)

    scales_t = torch.tensor(
        [cum_scale[m] for m in range(1, agent.num_selves)], dtype=torch.float32, device=device
    ).view(-1, 1, 1)
    assert (psi_after[..., :2] - psi_before[..., :2]).abs().max().item() < 1e-6
    assert (_eval_q_int(psi_after, agent.slot_wants_np, agent.z_bar_pay_np) * scales_t - q_int_before).abs().max().item() < 1e-5
    assert (_eval_q_int(psi_tgt_after, agent.slot_wants_np, agent.z_bar_pay_np) * scales_t - q_int_tgt_before).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 3. Exact O(d) Equivariance (Activity Gate, Activity-Weighted Sigma_ctrl_H, Tabu, RadialBounds)
# ---------------------------------------------------------------------------
def test_exact_od_equivariance_v7b_pipeline():
    env_raw = gym.make("HalfCheetah-v4")
    d = env_raw.observation_space.shape[0]
    q_mat = make_orthogonal_matrix(d, seed=42, dtype=np.float64)
    env_rot = OrthogonalObsWrapper(gym.make("HalfCheetah-v4"), Q=q_mat)

    rng = np.random.default_rng(99)
    raw_eps, rot_eps = [], []
    raw_s_all, raw_s2_all, rot_s_all, rot_s2_all, r_all = [], [], [], [], []
    for ep in range(4):
        s_r, _ = env_raw.reset(seed=10 + ep)
        s_q, _ = env_rot.reset(seed=10 + ep)
        ep_sr, ep_s2r, ep_sq, ep_s2q = [], [], [], []
        for _ in range(40):
            act = rng.uniform(-1.0, 1.0, size=env_raw.action_space.shape)
            n_r, rew_r, _, _, _ = env_raw.step(act)
            n_q, _, _, _, _ = env_rot.step(act)
            ep_sr.append(s_r.astype(np.float64))
            ep_s2r.append(n_r.astype(np.float64))
            ep_sq.append(s_q.astype(np.float64))
            ep_s2q.append(n_q.astype(np.float64))
            raw_s_all.append(s_r.astype(np.float64))
            raw_s2_all.append(n_r.astype(np.float64))
            rot_s_all.append(s_q.astype(np.float64))
            rot_s2_all.append(n_q.astype(np.float64))
            r_all.append(float(rew_r))
            s_r, s_q = n_r, n_q
        raw_eps.append((np.stack(ep_sr), np.stack(ep_s2r)))
        rot_eps.append((np.stack(ep_sq), np.stack(ep_s2q)))
    env_raw.close()
    env_rot.close()

    w_raw = OnlineSPDWhitener(d, device="cpu", delta_max=0.08, center=True, mu_tau=0.0)
    w_rot = OnlineSPDWhitener(d, device="cpu", delta_max=0.08, center=True, mu_tau=0.0)
    w_raw.init_from_samples(torch.tensor(np.stack(raw_s2_all), dtype=torch.float64))
    w_rot.init_from_samples(torch.tensor(np.stack(rot_s2_all), dtype=torch.float64))

    wd_raw = OnlineSPDWhitener(d, device="cpu", delta_max=0.05, center=False)
    wd_rot = OnlineSPDWhitener(d, device="cpu", delta_max=0.05, center=False)
    wd_raw.init_from_samples(torch.tensor(np.stack(raw_s2_all) - np.stack(raw_s_all), dtype=torch.float64))
    wd_rot.init_from_samples(torch.tensor(np.stack(rot_s2_all) - np.stack(rot_s_all), dtype=torch.float64))
    hd_raw, hd_rot = HostWhitener(wd_raw), HostWhitener(wd_rot)

    # Exact O(d) invariance of dynamical activity gate a_t!
    acts_raw, acts_rot = [], []
    for (sr, s2r), (sq, s2q) in zip(raw_eps, rot_eps):
        er, ar = compute_activity_gate_np(sr, s2r, hd_raw, gate_e0=0.5)
        eq, aq = compute_activity_gate_np(sq, s2q, hd_rot, gate_e0=0.5)
        assert np.allclose(eq, er, atol=1e-5)
        assert np.allclose(aq, ar, atol=1e-5)
        acts_raw.append(ar)
        acts_rot.append(aq)

    z_raw_all = (np.stack(raw_s2_all) - w_raw._mu64_m.numpy()) @ w_raw._w64_m.numpy().T
    z_rot_all = (np.stack(rot_s2_all) - w_rot._mu64_m.numpy()) @ w_rot._w64_m.numpy().T
    ur_raw = compute_reward_direction(z_raw_all, np.array(r_all))
    ur_rot = compute_reward_direction(z_rot_all, np.array(r_all))
    assert np.allclose(ur_rot, q_mat @ ur_raw, atol=1e-6)

    z_eps_raw = [
        ((s - w_raw._mu64_m.numpy()) @ w_raw._w64_m.numpy().T, (s2 - w_raw._mu64_m.numpy()) @ w_raw._w64_m.numpy().T)
        for s, s2 in raw_eps
    ]
    z_eps_rot = [
        ((s - w_rot._mu64_m.numpy()) @ w_rot._w64_m.numpy().T, (s2 - w_rot._mu64_m.numpy()) @ w_rot._w64_m.numpy().T)
        for s, s2 in rot_eps
    ]

    ev_raw, lam_raw, sig_raw = compute_controllable_persistence_basis(
        z_eps_raw, ur_raw, episodes_activity=acts_raw, horizon=15, gamma_f=0.90
    )
    ev_rot, lam_rot, sig_rot = compute_controllable_persistence_basis(
        z_eps_rot, ur_rot, episodes_activity=acts_rot, horizon=15, gamma_f=0.90
    )
    assert np.allclose(lam_rot, lam_raw, atol=1e-5, rtol=1e-4)
    assert np.allclose(sig_rot, q_mat @ sig_raw @ q_mat.T, atol=1e-5)

    # SignedConeTabuPool + RadialTargetBounds O(d) invariance.
    pool_raw, pool_rot = SignedConeTabuPool(d, seed=1), SignedConeTabuPool(d, seed=1)
    pool_raw.init_from_basis(ur_raw, ev_raw, lam_raw)
    pool_rot.init_from_basis(ur_rot, ev_rot, lam_rot)
    sel_raw, sel_rot = [], []
    for _ in range(4):
        sel_raw.append(pool_raw.select_next(sel_raw))
        sel_rot.append(pool_rot.select_next(sel_rot))
    for w_r in sel_raw:
        assert max(float(np.dot(q_mat @ w_r, w_q)) for w_q in sel_rot) > 1.0 - 1e-5

    q_t = torch.tensor(q_mat, dtype=torch.float32)
    rb_raw = RadialTargetBounds(num_selves=5, device="cpu", init_bound=5.0)
    rb_rot = RadialTargetBounds(num_selves=5, device="cpu", init_bound=5.0)
    psi_raw = torch.randn(5, 32, d) * 3.0
    rb_raw.update(psi_raw)
    rb_rot.update(psi_raw @ q_t.T)
    rb_raw.sync()
    rb_rot.sync()
    assert torch.allclose(rb_raw.max_norm, rb_rot.max_norm, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Starvation-Free Dual-Clock Bandit & Anti-Premature Clone Rejection
# ---------------------------------------------------------------------------
def test_starvation_free_bandit_and_responsive_clone_rejection():
    j_pay, scale_s = 12000.0, 12000.0
    bandit = BayesianRisingBandit(
        num_explorers=3, horizon=30000, p_retire=0.02, min_retire_evals=3, target_margin=0.05, eps_floor=0.0
    )
    for m in (1, 2, 3):
        bandit.reset_slot(m, first_eval_at=3000, global_step=25000)

    # Verify global-step starvation cap triggers eval even if rollout_steps < 3000!
    bandit.rollout_steps[1] = 1000
    assert not bandit.due_for_eval(1, global_step=40000, max_eval_global_gap=25000)
    assert bandit.due_for_eval(1, global_step=50000, max_eval_global_gap=25000)

    # Dead -600 pose retires fast at k=3 (9k steps)!
    for k in range(1, 4):
        bandit.record_eval(1, k * 3000, -600.0 + 10.0 * (k % 2), global_step=25000 + k * 10000)
    ret_dead, rsn_dead, p_dead = bandit.should_retire(
        1, j_pay, scale_s, margin_m=0.02, alpha_m_rad=math.radians(82.0), delta=1.0
    )
    assert ret_dead and rsn_dead == "bayesian_reject" and p_dead < 0.02

    # Slot 2: clone at alpha=40 deg must NOT be prematurely clone-rejected, but once alpha>=75d it IS!
    for k in range(1, 5):
        bandit.record_eval(2, k * 3000, j_pay, global_step=25000 + k * 10000)
    ret_early, _, _ = bandit.should_retire(2, j_pay, scale_s, margin_m=0.35, alpha_m_rad=math.radians(40.0), delta=1.0)
    ret_pushed, rsn_pushed, _ = bandit.should_retire(
        2, j_pay, scale_s, margin_m=0.35, alpha_m_rad=math.radians(78.0), delta=1.0
    )
    assert not ret_early
    assert ret_pushed and rsn_pushed == "clone_reject"

    # Slot 3: rising rolling niche wins Thompson Sampling with P_beat > 0.95!
    for k, val in enumerate([1000.0, 5000.0, 8500.0, 12000.0], start=1):
        bandit.record_eval(3, k * 3000, val, global_step=25000 + k * 10000)
    ret_roll, _, p_roll = bandit.should_retire(3, j_pay, scale_s, margin_m=3.0, alpha_m_rad=math.radians(25.0), delta=1.0)
    assert (not ret_roll) and p_roll > 0.95
    rng = np.random.default_rng(7)
    wins = sum(1 for _ in range(500) if bandit.sample_explorer(rng, j_pay, scale_s) == 3)
    assert wins / 500.0 > 0.95


# ---------------------------------------------------------------------------
# 5. Zero CUDA float64 Verification + Compiled CUDA-Graph Burst & Audit Suite
# ---------------------------------------------------------------------------
def test_zero_cuda_float64_in_source():
    src = Path("cleanrl/td7/selves/td7_selves_v7b_adaptive.py").read_text()
    for lineno, line in enumerate(src.splitlines(), start=1):
        if "float64" in line or ".double()" in line:
            assert "device=self.device" not in line and "device=device" not in line, (
                f"CUDA float64 detected at line {lineno}: {line}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("env_id", "obs_mode", "rot_seed"),
    [
        ("HalfCheetah-v4", "drift_fourier", -1),
        ("HalfCheetah-v4", "drift_fourier", 42),
        ("HalfCheetah-v4", "sincos_pitch", -1),
    ],
)
def test_compiled_cuda_graph_burst_drift_fourier_and_audit(tmp_path: Path, env_id: str, obs_mode: str, rot_seed: int):
    configure_runtime()
    device = torch.device("cuda")
    torch.manual_seed(1)
    np.random.seed(1)

    probe = gym.make(env_id)
    obs_dim = int(np.prod(probe.observation_space.shape))
    act_dim = int(np.prod(probe.action_space.shape))
    max_a = float(probe.action_space.high[0])
    max_steps = probe.spec.max_episode_steps
    probe.close()

    obs_rot = make_orthogonal_matrix(obs_dim, rot_seed, dtype=np.float64) if rot_seed >= 0 else None
    args = Args(
        env_id=env_id,
        obs_mode=obs_mode,
        obs_rotation_seed=rot_seed,
        isotropic_init=True,
        compile=True,
        num_explorers=4,
        batch_size=256,
        buffer_size=16384,
        learning_starts=256,
        target_update_rate=50,
        graph_block_steps=10,
    )
    agent = AdaptiveSelvesV7bAgent(obs_dim, act_dim, max_steps, args, device, obs_rotation=obs_rot)
    _populate_warmup(agent, env_id, n_steps=360, seed=1)

    # Exercise compiled CUDA-graph burst + throughput measurement.
    agent.train_burst(20)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_bench = 200
    agent.train_burst(n_bench)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    burst_sps = n_bench / max(dt, 1e-9)
    print(f"\n[BENCH v7b {env_id} mode={obs_mode} rot={rot_seed}] {n_bench} K=5 steps in {dt*1000:.1f} ms ({burst_sps:.0f} grad-steps/s)")

    assert agent.training_steps == 220
    assert torch.isfinite(agent.metrics).all()
    assert 0.0 < float(agent.metrics[9].item()) <= 1.0  # activity_mean in (0, 1]

    # Exercise empirical eval + slot reset + Tier 2 promotion + 3 consecutive flush->burst cycles.
    eval_envs = [gym.make(env_id) for _ in range(agent.num_selves)]
    pays, _, _, pairs = evaluate_slots(
        agent.policy, eval_envs, list(range(agent.num_selves)), max_a, obs_rot, return_trajectories=True, seed_base=77
    )
    for e in eval_envs:
        e.close()
    agent.observe_pay_trajectory(*pairs[0])
    for m in range(1, agent.num_selves):
        agent.observe_explorer_trajectory(m, *pairs[m], update_dual=True)

    agent.reset_explorer_slot(1, archive_current=True, global_step=1000)
    w2_pre = agent.actor.l3.weight.data[2].clone()
    agent.promote_explorer_to_pay(2, confirmed_pay=float(pays[2]), confirmed_z_mean=agent.z_bar_pay_np, global_step=1000)
    assert torch.allclose(agent.actor.l3.weight.data[0], w2_pre)
    assert agent.promoted_count == 1

    env_cyc = gym.make(env_id)
    rot_t = None if obs_rot is None else obs_rot.astype(np.float32).T
    for cyc in range(3):
        obs_raw, _ = env_cyc.reset(seed=900 + cyc)
        obs = obs_raw.astype(np.float32) @ rot_t if rot_t is not None else obs_raw.astype(np.float32)
        for st in range(30):
            act = agent.select_action(obs, slot_idx=cyc % agent.num_selves, rng=np.random.default_rng(100 * cyc + st))
            nxt_raw, rew, term, trunc, _ = env_cyc.step(act * max_a)
            nxt = nxt_raw.astype(np.float32) @ rot_t if rot_t is not None else nxt_raw.astype(np.float32)
            agent.stage(obs, act, nxt, float(rew), float(term and not trunc))
            obs = nxt
            if term or trunc:
                break
        agent.flush()  # exercises drift_detector + obs_whitener + delta_whitener + feat_whitener PopArt + live_r_scale
        agent.train_burst(50)
    env_cyc.close()
    assert agent.training_steps == 370
    assert torch.isfinite(agent.metrics).all()

    # Save checkpoint & verify `audit_suite.audit_physics` loads & runs cleanly!
    ckpt_path = tmp_path / f"v7b_{env_id}_{obs_mode}_rot{rot_seed}.cleanrl_model"
    torch.save(agent.checkpoint_dict(global_step=1000), ckpt_path)
    report = audit_physics(
        ckpt_path,
        env_id=env_id,
        episodes=1,
        divides=(1, 2),
        max_steps=50,
        include_gpi=True,
        include_best_niche=True,
    )
    assert "pay" in report.selves and "gpi" in report.selves and "best_niche" in report.selves
    assert report.rotated == (rot_seed >= 0)
    assert report.obs_mode == obs_mode
    assert report.checkpoint_info["loader"] == "selves_core_ensemble"
    assert not report.checkpoint_info.get("warnings"), f"Audit warnings: {report.checkpoint_info.get('warnings')}"
