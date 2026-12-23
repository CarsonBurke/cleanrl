"""Unit & GPU integration tests for `cleanrl/td7/selves/td7_selves_v7_adaptive.py`."""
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
    OnlineSPDWhitener,
    RadialTargetBounds,
    make_orthogonal_matrix,
)
from cleanrl.td7.selves.td7_selves_v7_adaptive import (
    AdaptiveSelvesAgent,
    Args,
    BayesianRisingBandit,
    SignedConeTabuPool,
    compute_controllable_persistence_basis,
    compute_reward_direction,
    evaluate_slots,
)


def _populate_agent_warmup(agent: AdaptiveSelvesAgent, env_id: str, n_steps: int = 320, seed: int = 1) -> None:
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
        if term or trunc or ep_steps >= 80:
            agent.flush(record_warmup_episode=True)
            obs_raw, _ = env.reset(seed=seed + steps)
            obs = obs_raw.astype(np.float32) @ rot_t if rot_t is not None else obs_raw.astype(np.float32)
            ep_steps = 0
    if agent.buffer.staged > 0:
        agent.flush(record_warmup_episode=True)
    env.close()
    agent.initialize_after_warmup()


# ---------------------------------------------------------------------------
# 1. Exact Dual-Space PopArt Invariance Across a 500x Variance Shock (Fix #1)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dual_space_popart_500x_variance_shock():
    device = torch.device("cuda")
    torch.manual_seed(7)
    np.random.seed(7)
    obs_dim, act_dim = 12, 4
    args = Args(
        compile=False,
        obs_mode="zca_fourier",
        num_explorers=4,
        feat_delta_max=0.08,
        feat_tau_log=0.50,
        batch_size=32,
        buffer_size=4096,
        learning_starts=200,
        graph_block_steps=4,
    )
    agent = AdaptiveSelvesAgent(obs_dim, act_dim, max_episode_steps=100, args=args, device=device)

    # Seed realistic warmup data and initialize whitener, u_r, z_bar_pay, slot_wants, archive.
    rng = np.random.default_rng(123)
    s_data = rng.standard_normal((500, obs_dim)).astype(np.float32)
    s2_data = s_data + 0.2 * rng.standard_normal((500, obs_dim)).astype(np.float32)
    r_data = (2.0 * s2_data[:, 0] + 0.1 * rng.standard_normal(500)).astype(np.float32)
    for i in range(500):
        a_i = rng.uniform(-1.0, 1.0, size=(act_dim,)).astype(np.float32)
        agent.stage(s_data[i], a_i, s2_data[i], float(r_data[i]), 0.0)
        if (i + 1) % 100 == 0:
            agent.flush(record_warmup_episode=True)
    agent.initialize_after_warmup()

    # Set non-zero z_bar_pay and non-empty Tabu archive B so every contravariant/covariant path is exercised.
    z_bar_init = rng.standard_normal(obs_dim)
    agent.z_bar_pay_np = z_bar_init.copy()
    agent.z_bar_pay.copy_(torch.tensor(z_bar_init, dtype=torch.float32, device=device))
    b_arch_init = rng.standard_normal(obs_dim)
    b_arch_init /= np.linalg.norm(b_arch_init)
    agent.tabu_pool.add_archive(b_arch_init)

    # Probe batch on online critic and critic_target BEFORE 500x shock.
    batch_s = torch.randn(16, obs_dim, device=device)
    batch_a = torch.randn(16, act_dim, device=device).clamp(-1, 1)
    with torch.no_grad():
        enc_s = agent.obs_encoder(batch_s)
        zs = agent.fixed_encoder.zs(enc_s)
        zsa = agent.fixed_encoder.zsa(zs, batch_a)
        psi_before = agent.critic(enc_s, batch_a, zsa, zs).clone()
        psi_tgt_before = agent.critic_target(enc_s, batch_a, zsa, zs).clone()

    w_before = agent.slot_wants_np.copy()
    z_bar_before = agent.z_bar_pay_np.copy()
    b_before = agent.tabu_pool.archive_b[0].copy()

    def _eval_q_int(psi_tensor: torch.Tensor, w_mat: np.ndarray, z_bar: np.ndarray) -> torch.Tensor:
        w_t = torch.tensor(w_mat[1:], dtype=torch.float32, device=device)
        zb_t = torch.tensor(z_bar, dtype=torch.float32, device=device)
        w_dot_z = (w_t * zb_t.unsqueeze(0)).sum(dim=-1)
        return (psi_tensor[1:, :, :, 2:] * w_t[:, None, None, :]).sum(dim=-1) - w_dot_z[:, None, None] * psi_tensor[1:, :, :, 1]

    q_int_before = _eval_q_int(psi_before, w_before, z_bar_before)
    q_int_tgt_before = _eval_q_int(psi_tgt_before, w_before, z_bar_before)
    cone_dot_before = [float(np.dot(w_before[m], b_before)) for m in range(1, agent.num_selves)]

    # Part A: 500x variance shock strictly inside u_r^perp (all FP64 on CPU!).
    u_r_cur = agent.tabu_pool.u_r.copy()
    v_z = agent.slot_wants_np[1].copy()  # unit vector orthogonal to u_r in z-space
    v_raw = (agent.feat_whitener._w_inv64_m.detach().cpu().numpy() @ v_z)
    sigma_cur = agent.feat_whitener._sigma64_m.detach().cpu().clone()
    v_raw_t = torch.tensor(v_raw, dtype=torch.float64)
    sigma_shock_perp = sigma_cur + 500.0 * torch.outer(v_raw_t, v_raw_t)

    # Run 12 trust-region SPD updates under this 500x shock, checking invariants at every step!
    cumulative_scale = {m: 1.0 for m in range(1, agent.num_selves)}
    for _ in range(12):
        t64, _ = agent.update_feature_whitener(sigma_shock_perp)
        assert t64.device.type == "cpu"
        # Trust-region singular values strictly inside [exp(-0.5*delta_max), exp(+0.5*delta_max)].
        svals = torch.linalg.svdvals(t64).numpy()
        lo_sv = math.exp(-0.5 * args.feat_delta_max) - 1e-6
        hi_sv = math.exp(+0.5 * args.feat_delta_max) + 1e-6
        assert svals.min() >= lo_sv and svals.max() <= hi_sv, f"Singular values {svals} outside trust region"
        for m in range(1, agent.num_selves):
            cumulative_scale[m] *= agent.last_popart_scales[m]
            # Exact reward orthogonality u_r^T w_m == 0 at every step!
            dot_ur = abs(float(np.dot(agent.tabu_pool.u_r, agent.slot_wants_np[m])))
            assert dot_ur < 1e-10, f"u_r^T w_{m} = {dot_ur}"
            dot_ur_gpu = abs(float((agent.slot_wants[m].cpu().numpy().astype(np.float64) @ agent.tabu_pool.u_r)))
            assert dot_ur_gpu < 1e-6

    with torch.no_grad():
        psi_after = agent.critic(enc_s, batch_a, zsa, zs)
        psi_tgt_after = agent.critic_target(enc_s, batch_a, zsa, zs)

    # Check Q_pay and H_k untouched to < 1e-6.
    assert (psi_after[..., :2] - psi_before[..., :2]).abs().max().item() < 1e-6
    assert (psi_tgt_after[..., :2] - psi_tgt_before[..., :2]).abs().max().item() < 1e-6

    # Exact dual-space invariance of w_m^T psi_z - (w_m^T z_bar_pay) * H_m (up to tracked unit norm scale)!
    q_int_after = _eval_q_int(psi_after, agent.slot_wants_np, agent.z_bar_pay_np)
    q_int_tgt_after = _eval_q_int(psi_tgt_after, agent.slot_wants_np, agent.z_bar_pay_np)
    scales_t = torch.tensor(
        [cumulative_scale[m] for m in range(1, agent.num_selves)], dtype=torch.float32, device=device
    ).view(-1, 1, 1)
    max_err_online = (q_int_after * scales_t - q_int_before).abs().max().item()
    max_err_target = (q_int_tgt_after * scales_t - q_int_tgt_before).abs().max().item()
    assert max_err_online < 1e-5, f"Online PopArt Q_int drift = {max_err_online:.3e}"
    assert max_err_target < 1e-5, f"Target PopArt Q_int drift = {max_err_target:.3e}"

    # Part B: Oblique 500x shock (not aligned with u_r): verify exact unprojected T^{-T} dual invariance & u_r^T w_m == 0!
    with torch.no_grad():
        psi_pre = agent.critic(enc_s, batch_a, zsa, zs).clone()
    w_pre = agent.slot_wants_np.copy()
    zb_pre = agent.z_bar_pay_np.copy()
    b_pre = agent.tabu_pool.archive_b[0].copy()
    q_int_pre = _eval_q_int(psi_pre, w_pre, zb_pre)

    v_oblique = torch.randn(obs_dim, dtype=torch.float64)
    sigma_oblique = agent.feat_whitener._sigma64_m.detach().cpu() + 500.0 * torch.outer(v_oblique, v_oblique)
    t64_ob, tit64_ob = agent.update_feature_whitener(sigma_oblique)
    assert t64_ob.device.type == "cpu" and tit64_ob.device.type == "cpu"

    with torch.no_grad():
        psi_post = agent.critic(enc_s, batch_a, zsa, zs)
    w_cov_unproj = np.zeros_like(w_pre)
    tit_np = tit64_ob.numpy()
    t_np = t64_ob.numpy()
    for m in range(1, agent.num_selves):
        w_cov_unproj[m] = tit_np @ w_pre[m]
        # Reward orthogonality strictly enforced even under oblique 500x shock.
        assert abs(float(np.dot(agent.tabu_pool.u_r, agent.slot_wants_np[m]))) < 1e-10
        # Dual sign/inner-product identity (T^{-T} w)^T (T b) == w^T b.
        assert abs(float(np.dot(w_cov_unproj[m], t_np @ b_pre) - np.dot(w_pre[m], b_pre))) < 1e-10

    q_int_post_cov = _eval_q_int(psi_post, w_cov_unproj, agent.z_bar_pay_np)
    ob_err = (q_int_post_cov - q_int_pre).abs().max().item()
    assert ob_err < 1e-5, f"Oblique PopArt dual Q_int drift = {ob_err:.3e}"


# ---------------------------------------------------------------------------
# 2. Exact O(d) Rotational Invariance (Sigma_ctrl_H, SignedConeTabu, RadialTargetBounds)
# ---------------------------------------------------------------------------
def test_exact_od_invariance_under_orthogonal_obs_wrapper():
    env_raw = gym.make("HalfCheetah-v4")
    q_mat = make_orthogonal_matrix(env_raw.observation_space.shape[0], seed=42, dtype=np.float64)
    env_rot = OrthogonalObsWrapper(gym.make("HalfCheetah-v4"), Q=q_mat)

    rng = np.random.default_rng(99)
    raw_eps, rot_eps = [], []
    raw_s2_all, rot_s2_all, r_all = [], [], []
    for ep in range(4):
        s_r, _ = env_raw.reset(seed=10 + ep)
        s_q, _ = env_rot.reset(seed=10 + ep)
        assert np.allclose(s_q, s_r @ q_mat.T, atol=1e-5)
        ep_sr, ep_s2r, ep_sq, ep_s2q = [], [], [], []
        for _ in range(40):
            act = rng.uniform(-1.0, 1.0, size=env_raw.action_space.shape)
            n_r, rew_r, _, _, _ = env_raw.step(act)
            n_q, rew_q, _, _, _ = env_rot.step(act)
            assert abs(rew_r - rew_q) < 1e-9
            ep_sr.append(s_r.astype(np.float64))
            ep_s2r.append(n_r.astype(np.float64))
            ep_sq.append(s_q.astype(np.float64))
            ep_s2q.append(n_q.astype(np.float64))
            raw_s2_all.append(n_r.astype(np.float64))
            rot_s2_all.append(n_q.astype(np.float64))
            r_all.append(float(rew_r))
            s_r, s_q = n_r, n_q
        raw_eps.append((np.stack(ep_sr), np.stack(ep_s2r)))
        rot_eps.append((np.stack(ep_sq), np.stack(ep_s2q)))
    env_raw.close()
    env_rot.close()

    d = q_mat.shape[0]
    w_raw = OnlineSPDWhitener(d, device="cpu", delta_max=0.08, center=True, mu_tau=0.0)
    w_rot = OnlineSPDWhitener(d, device="cpu", delta_max=0.08, center=True, mu_tau=0.0)
    w_raw.init_from_samples(torch.tensor(np.stack(raw_s2_all), dtype=torch.float64))
    w_rot.init_from_samples(torch.tensor(np.stack(rot_s2_all), dtype=torch.float64))

    z_raw_all = (np.stack(raw_s2_all) - w_raw._mu64.numpy()) @ w_raw._w64.numpy().T
    z_rot_all = (np.stack(rot_s2_all) - w_rot._mu64.numpy()) @ w_rot._w64.numpy().T
    assert np.allclose(z_rot_all, z_raw_all @ q_mat.T, atol=1e-6)

    ur_raw = compute_reward_direction(z_raw_all, np.array(r_all))
    ur_rot = compute_reward_direction(z_rot_all, np.array(r_all))
    assert np.allclose(ur_rot, q_mat @ ur_raw, atol=1e-6)

    z_eps_raw = [
        ((s - w_raw._mu64.numpy()) @ w_raw._w64.numpy().T, (s2 - w_raw._mu64.numpy()) @ w_raw._w64.numpy().T)
        for s, s2 in raw_eps
    ]
    z_eps_rot = [
        ((s - w_rot._mu64.numpy()) @ w_rot._w64.numpy().T, (s2 - w_rot._mu64.numpy()) @ w_rot._w64.numpy().T)
        for s, s2 in rot_eps
    ]

    ev_raw, lam_raw, sig_raw = compute_controllable_persistence_basis(z_eps_raw, ur_raw, horizon=15, gamma_f=0.90)
    ev_rot, lam_rot, sig_rot = compute_controllable_persistence_basis(z_eps_rot, ur_rot, horizon=15, gamma_f=0.90)

    # Exact spectrum and equivariant covariance matrix invariance!
    assert np.allclose(lam_rot, lam_raw, atol=1e-6, rtol=1e-5)
    assert np.allclose(sig_rot, q_mat @ sig_raw @ q_mat.T, atol=1e-6)

    # SignedConeTabuPool exact O(d) invariance (both initial M=4 selection and post-archive refill!).
    pool_raw = SignedConeTabuPool(d, seed=1)
    pool_rot = SignedConeTabuPool(d, seed=1)
    pool_raw.init_from_basis(ur_raw, ev_raw, lam_raw)
    pool_rot.init_from_basis(ur_rot, ev_rot, lam_rot)

    sel_raw, sel_rot = [], []
    for _ in range(4):
        sel_raw.append(pool_raw.select_next(sel_raw))
        sel_rot.append(pool_rot.select_next(sel_rot))
    # Unordered sets of signed directions {Q w : w in sel_raw} and sel_rot must coincide identically!
    for w_r in sel_raw:
        qw = q_mat @ w_r
        best_match = max(float(np.dot(qw, w_q)) for w_q in sel_rot)
        assert best_match > 1.0 - 1e-6, f"Missing rotated direction match: best_cos={best_match}"

    # Verify signed cone archive: archiving +b suppresses +b but leaves -b completely unpenalized, equivariantly!
    b_raw = sel_raw[0].copy()
    pool_raw.add_archive(b_raw)
    pool_rot.add_archive(q_mat @ b_raw)
    assert abs(pool_raw._cone_factor(b_raw, pool_raw.archive_b)) < 1e-12
    assert abs(pool_raw._cone_factor(-b_raw, pool_raw.archive_b) - 1.0) < 1e-12
    assert abs(pool_rot._cone_factor(q_mat @ b_raw, pool_rot.archive_b)) < 1e-12
    assert abs(pool_rot._cone_factor(-(q_mat @ b_raw), pool_rot.archive_b) - 1.0) < 1e-12

    # RadialTargetBounds exact O(d) invariance!
    q_t = torch.tensor(q_mat, dtype=torch.float32)
    rb_raw = RadialTargetBounds(num_selves=5, device="cpu", init_bound=5.0)
    rb_rot = RadialTargetBounds(num_selves=5, device="cpu", init_bound=5.0)
    psi_raw = torch.randn(5, 32, d) * 3.0
    psi_rot = psi_raw @ q_t.T
    rb_raw.update(psi_raw)
    rb_rot.update(psi_rot)
    rb_raw.sync()
    rb_rot.sync()
    assert torch.allclose(rb_raw.max_norm, rb_rot.max_norm, atol=1e-5)
    test_v = torch.randn(5, 16, d) * 15.0
    c_raw = rb_raw.clamp(test_v)
    c_rot = rb_rot.clamp(test_v @ q_t.T)
    assert torch.allclose(c_rot, c_raw @ q_t.T, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Bayesian Rising Bandit Calibration (Fix #3: pay-clone retirement, dead end, rising winner)
# ---------------------------------------------------------------------------
def test_bayesian_rising_bandit_calibration():
    j_pay = 12000.0
    scale_s = 12000.0
    bandit = BayesianRisingBandit(num_explorers=3, horizon=40000, p_retire=0.02, target_margin=0.05, eps_floor=0.0)

    # Slot 1: Flat pay clone (12k flat, margin = 0.1 < 0.5*delta) -> retires both by clone_reject AND by P_beat!
    for k in range(1, 13):
        bandit.record_eval(1, k * 5000, j_pay + (20.0 if k % 2 == 0 else -20.0))
    ret_clone, reason_clone, p_clone = bandit.should_retire(
        1, j_pay, scale_s, margin_m=0.1, alpha_m_rad=math.radians(82.0), delta=1.0
    )
    assert ret_clone and p_clone < 0.02, f"Flat pay clone failed to retire via P_beat: p={p_clone}, reason={reason_clone}"

    # Verify early clone rejection at k=4 even when margin < 0.5*delta (or margin < 0.75*delta at alpha >= 80 deg).
    bandit_clone = BayesianRisingBandit(num_explorers=1, horizon=40000)
    for k in range(1, 5):
        bandit_clone.record_eval(1, k * 5000, j_pay)
    ret_c1, rsn_c1, _ = bandit_clone.should_retire(1, j_pay, scale_s, margin_m=0.4, alpha_m_rad=math.radians(60.0), delta=1.0)
    ret_c2, rsn_c2, _ = bandit_clone.should_retire(1, j_pay, scale_s, margin_m=0.65, alpha_m_rad=math.radians(82.0), delta=1.0)
    assert ret_c1 and rsn_c1 == "clone_reject"
    assert ret_c2 and rsn_c2 == "clone_reject"

    # Slot 2: -2.5k dead end retires fast at k=4 (20k steps)!
    for k in range(1, 5):
        bandit.record_eval(2, k * 5000, -2500.0 + 30.0 * (k % 2))
    ret_dead, reason_dead, p_dead = bandit.should_retire(
        2, j_pay, scale_s, margin_m=1.5, alpha_m_rad=math.radians(40.0), delta=1.0
    )
    assert ret_dead and reason_dead == "bayesian_reject" and p_dead < 0.005

    # Slot 3: Rising rolling curve (1k -> 5k -> 8k -> 12k) stays alive with P_beat > 0.9 and wins Thompson Sampling!
    for k, val in enumerate([1000.0, 5000.0, 8000.0, 12000.0], start=1):
        bandit.record_eval(3, k * 5000, val)
    ret_roll, _, p_roll = bandit.should_retire(
        3, j_pay, scale_s, margin_m=3.0, alpha_m_rad=math.radians(20.0), delta=1.0
    )
    assert (not ret_roll) and p_roll > 0.90, f"Rising rolling slot had p_beat={p_roll}"

    # Verify rising slot 3 dominates Thompson Sampling against flat clone (slot 1) & dead end (slot 2).
    rng = np.random.default_rng(42)
    wins = sum(1 for _ in range(500) if bandit.sample_explorer(rng, j_pay, scale_s) == 3)
    assert wins / 500.0 > 0.95, f"Rolling slot only won {wins}/500 Thompson draws"


# ---------------------------------------------------------------------------
# 4. Sigma_ctrl_H Episode-Truncation Normalization Check on Short Episodes (Fix #5)
# ---------------------------------------------------------------------------
def test_sigma_ctrl_h_truncation_normalization_short_episodes():
    """Constant posture over varying short Hopper/Walker2d episode lengths must produce ZERO fake variance."""
    d = 11
    u_r = np.zeros(d, dtype=np.float64)
    u_r[0] = 1.0
    rng = np.random.default_rng(7)
    const_vec = np.zeros(d, dtype=np.float64)
    const_vec[1] = 2.5  # constant posture orthogonal to u_r

    # Short terminating episodes of lengths 6..18 where phi_perp is constant along dim 1, noisy along dim 2.
    episodes_z = []
    for t_len in (6, 8, 10, 12, 15, 18, 7, 11, 14):
        z_s = rng.standard_normal((t_len, d)) * 0.5
        z_next = np.zeros((t_len, d), dtype=np.float64)
        z_next[:, 1] = const_vec[1]  # exact constant: ZERO true variance!
        z_next[:, 2] = rng.standard_normal(t_len)  # true controllable variation
        episodes_z.append((z_s, z_next))

    _, _, sigma_perp = compute_controllable_persistence_basis(episodes_z, u_r, horizon=20, gamma_f=0.90)
    # Without Z(L_rem) normalization, dim 1 would have large fake variance from varying L_rem!
    assert sigma_perp[1, 1] < 1e-12, f"Truncation bias leaked variance {sigma_perp[1, 1]} into constant posture!"
    assert sigma_perp[2, 2] > 1e-2, "True variation along dim 2 must remain non-trivial"


# ---------------------------------------------------------------------------
# 5. Full compile=True CUDA-Graph Burst + Retirement + Promotion + Audit Suite
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("env_id", "obs_mode", "rot_seed"),
    [
        ("HalfCheetah-v4", "zca_fourier", -1),
        ("HalfCheetah-v4", "zca_fourier", 42),
        ("HalfCheetah-v4", "zca", -1),
        ("Hopper-v4", "zca_fourier", -1),
    ],
)
def test_compiled_cuda_graph_burst_lifecycle_and_audit(tmp_path: Path, env_id: str, obs_mode: str, rot_seed: int):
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
    agent = AdaptiveSelvesAgent(obs_dim, act_dim, max_steps, args, device, obs_rotation=obs_rot)
    _populate_agent_warmup(agent, env_id, n_steps=320, seed=1)

    # Exercise exact live sequence: init_from_samples -> flush (obs_whitener.update_from_samples +
    # feat_whitener.update + PopArt + live_r_scale) -> compiled CUDA-graph run_burst -> flush -> run_burst!
    r_scale_warmup = agent.live_r_scale_float
    env_step = gym.make(env_id)
    rot_t = None if obs_rot is None else obs_rot.astype(np.float32).T
    obs_raw, _ = env_step.reset(seed=777)
    obs = obs_raw.astype(np.float32) @ rot_t if rot_t is not None else obs_raw.astype(np.float32)
    for step_i in range(40):
        act = agent.select_action(obs, slot_idx=0, rng=np.random.default_rng(step_i))
        nxt_raw, rew, term, trunc, _ = env_step.step(act * max_a)
        nxt = nxt_raw.astype(np.float32) @ rot_t if rot_t is not None else nxt_raw.astype(np.float32)
        # Inject scaled reward growth to verify live_r_scale updates dynamically (never frozen at 25k!).
        agent.stage(obs, act, nxt, float(rew) + 12.0, float(term and not trunc))
        obs = nxt
        if term or trunc:
            obs_raw, _ = env_step.reset(seed=777 + step_i + 1)
            obs = obs_raw.astype(np.float32) @ rot_t if rot_t is not None else obs_raw.astype(np.float32)
    env_step.close()
    agent.flush()  # triggers obs_whitener.update_from_samples + feat_whitener PopArt + live_r_scale update
    assert agent.live_r_scale_float > r_scale_warmup, (
        f"live_r_scale failed to adapt to growing replay rewards: {r_scale_warmup} -> {agent.live_r_scale_float}"
    )

    # Measure compiled CUDA-graph burst throughput (200 steps across all K=5 heads!).
    agent.train_burst(20)  # warm up graphs
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_bench = 200
    agent.train_burst(n_bench)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    burst_sps = n_bench / max(dt, 1e-9)
    print(f"\n[BENCH {env_id} rot={rot_seed}] {n_bench} compiled K=5 steps in {dt*1000:.1f} ms ({burst_sps:.0f} grad-steps/s)")

    assert agent.training_steps == 220
    assert torch.isfinite(agent.metrics).all(), f"Non-finite metrics: {agent.metrics}"

    # Verify empirical trajectory observation + Lagrangian dual update + PopArt update inside live graph loop.
    eval_envs = [gym.make(env_id) for _ in range(agent.num_selves)]
    pays, turns, speeds, trajs = evaluate_slots(
        agent.policy, eval_envs, list(range(agent.num_selves)), max_a, obs_rot, return_trajectories=True, seed_base=77
    )
    for e in eval_envs:
        e.close()
    assert pays.shape == (agent.num_selves,)
    assert np.all(np.isfinite(pays))
    agent.observe_pay_trajectory(trajs[0])
    for m in range(1, agent.num_selves):
        agent.observe_explorer_trajectory(m, trajs[m], update_dual=True)

    # Verify in-place slot retirement/refill + Tier 2 promotion do NOT break captured CUDA graphs!
    old_w1 = agent.slot_wants_np[1].copy()
    agent.reset_explorer_slot(1, archive_current=True)
    assert not np.allclose(agent.slot_wants_np[1], old_w1)
    assert abs(float(np.dot(agent.tabu_pool.u_r, agent.slot_wants_np[1]))) < 1e-10

    w2_actor_pre = agent.actor.l3.weight.data[2].clone()
    agent.promote_explorer_to_pay(2, confirmed_pay=float(pays[2]), confirmed_z_mean=agent.z_bar_pay_np)
    assert torch.allclose(agent.actor.l3.weight.data[0], w2_actor_pre)
    assert agent.promoted_count == 1

    # Replay multiple consecutive stage -> flush (both whiteners + PopArt) -> compiled CUDA-graph bursts
    # after reset + promotion to prove zero CUDA-graph / eigh hang across multi-episode cycles!
    env_cyc = gym.make(env_id)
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
        agent.flush()  # exercises obs_whitener.update_from_samples + feat_whitener.update + PopArt
        agent.train_burst(50)  # triggers hard_update + 3-snapshot shift register
    env_cyc.close()
    assert agent.training_steps == 370
    assert torch.isfinite(agent.metrics).all()

    # Save checkpoint and verify `benchmarks/td7_selves/audit_suite.py` loads & audits it cleanly!
    ckpt_path = tmp_path / f"v7_{env_id}_rot{rot_seed}.cleanrl_model"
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
    assert "pay" in report.selves
    assert "gpi" in report.selves
    assert "best_niche" in report.selves
    assert report.rotated == (rot_seed >= 0)
    assert report.obs_mode == obs_mode
    assert report.checkpoint_info["loader"] == "selves_core_ensemble"
    assert not report.checkpoint_info.get("warnings"), f"Audit warnings: {report.checkpoint_info.get('warnings')}"
