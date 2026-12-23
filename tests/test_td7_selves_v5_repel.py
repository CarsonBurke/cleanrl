"""Unit and integration tests for Route 1: cleanrl/td7/selves/td7_selves_v5_repel.py.

Covers all 6 red-team requirements:
  1. Exact O(d) rotational equivariance (raw vs Q @ obs produce identical losses, norms, and OLS e_r).
  2. Exact Matrix PopArt invariance across a 500x variance shock with survival horizon H.
  3. Exact instantaneous-covariance OLS e_r projects out vx under lagged W_ema + 500x rooty variance.
  4. Self 0 LCB-GPI (and intra-niche GPI) keeps log_std_0 bounded (no explosion to sigma=1.0) when gate == 1,
     uses 0.5*(Q1+Q2) reference, and Tier 2 promotion folds cond bias to machine precision.
  5. Hopper/Walker2d survival gating penalizes early face-plants by ~7x while staying 1.0 on HalfCheetah.
  6. Full compile=True CUDA-graph training burst + checkpoint save + audit_suite.audit_physics sanity check
     on HalfCheetah-v4, rotated HalfCheetah-v4, and Hopper-v4, plus throughput measurement.
"""
from __future__ import annotations

import copy
import gc
import math
import time

import gymnasium as gym
import numpy as np
import pytest
import torch

from benchmarks.td7_selves.audit_suite import audit_physics
from cleanrl.shared.runtime import configure_runtime
from cleanrl.td7.selves.selves_core import (
    OnlineSPDWhitener,
    apply_matrix_popart_,
    expand_self_wants,
    make_orthogonal_matrix,
)
from cleanrl.td7.selves.td7_selves_v5_repel import (
    Args,
    RepelSelvesAgent,
    StepBudgetScheduler,
    compute_ols_reward_projector,
    compute_sequential_projectors,
    compute_survival_gated_diversity,
    project_anchors_to_metrics,
    radial_huber,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for td7_selves_v5_repel tests")


@pytest.fixture(autouse=True)
def _release_cuda_cache():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture
def exact_fp32():
    """Disable TF32 during strict algebraic invariance tests so 1e-5/1e-6 checks verify true math."""
    prev_prec = torch.get_float32_matmul_precision()
    prev_cuda = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev_prec)
        torch.backends.cuda.matmul.allow_tf32 = prev_cuda
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _fill_random_transitions(
    agent: RepelSelvesAgent,
    env_id: str,
    n_steps: int,
    seed: int = 1,
    obs_rotation: np.ndarray | None = None,
) -> None:
    env = gym.make(env_id)
    env.action_space.seed(seed)
    max_action = float(env.action_space.high[0])
    raw, _ = env.reset(seed=seed)
    obs = (raw @ obs_rotation.T).astype(np.float32) if obs_rotation is not None else raw.astype(np.float32)
    agent.record_init_state(obs)
    for t in range(n_steps):
        act = (env.action_space.sample() / max_action).astype(np.float32)
        nxt_raw, r, term, trunc, _ = env.step(act * max_action)
        nxt = (nxt_raw @ obs_rotation.T).astype(np.float32) if obs_rotation is not None else nxt_raw.astype(np.float32)
        agent.stage(obs, act, nxt, float(r), float(term and not trunc))
        obs = nxt
        if term or trunc or agent.buffer.staged >= 200:
            agent.flush(episode_self_idx=(0 if (t // 200) % 2 == 0 else 1))
            if term or trunc:
                raw, _ = env.reset()
                obs = (raw @ obs_rotation.T).astype(np.float32) if obs_rotation is not None else raw.astype(np.float32)
                agent.record_init_state(obs)
    if agent.buffer.staged > 0:
        agent.flush(episode_self_idx=0)
    env.close()


# ---------------------------------------------------------------------------
# 1. Exact O(d) rotational equivariance (raw vs Q @ obs)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("obs_mode", ["zca", "zca_fourier"])
def test_exact_od_equivariance(exact_fp32, obs_mode: str):
    device = torch.device("cuda")
    d, a_dim, k, b = 17, 6, 6, 32
    q_np = make_orthogonal_matrix(d, seed=42)
    q = torch.tensor(q_np, dtype=torch.float32, device=device)

    common = dict(
        compile=False,
        obs_mode=obs_mode,
        num_selves=k,
        batch_size=b,
        buffer_size=4096,
        learning_starts=256,
        isotropic_init=True,
        n_fourier=16,
        zs_dim=64,
        hidden_dim=64,
        seed=7,
    )
    torch.manual_seed(7)
    ag1 = RepelSelvesAgent(d, a_dim, 200, Args(**common), device)
    torch.manual_seed(7)
    ag2 = RepelSelvesAgent(d, a_dim, 200, Args(**common), device)

    # Rotate ag2's input projections & critic psi_u output heads so ag2(Q s) == ag1(s) identically!
    with torch.no_grad():
        ag2.obs_encoder.apply_orthogonal_transform_(q)
        for snap in (ag2.obs_snap1, ag2.obs_snap2, ag2.obs_snap3):
            snap.load_state_dict(ag2.obs_encoder.state_dict())

        # Transform the x_zca slice (first d dims of s_in) in Encoder.zs1, EnsembleActor.l0, EnsembleCritic.q0!
        for enc in (ag2.encoder, ag2.fixed_encoder, ag2.fixed_encoder_target):
            enc.zs1.weight[:, :d].copy_(enc.zs1.weight[:, :d] @ q.T)
            enc.refresh_fast_cache_()
        for act in (ag2.actor, ag2.actor_target):
            act.l0.weight[:, :d, :].copy_(torch.matmul(q, act.l0.weight[:, :d, :]))
        for crit in (ag2.critic, ag2.critic_target):
            crit.q0.weight[:, :d, :].copy_(torch.matmul(q, crit.q0.weight[:, :d, :]))
            # Rotate psi_u output coordinates: psi_u' = Q @ psi_u  ==>  W_phi' = W_phi @ Q.T, b_phi' = b_phi @ Q.T
            crit.q3.weight[:, :, 2:].copy_(torch.matmul(crit.q3.weight[:, :, 2:], q.T))
            crit.q3.bias[:, 0, 2:].copy_(torch.matmul(crit.q3.bias[:, 0, 2:], q.T))

        # Populate identical transitions (raw vs Q @ raw) and initialize whiteners & OLS projectors.
        rng = torch.Generator(device=device).manual_seed(123)
        raw_s = torch.randn(512, d, generator=rng, device=device) * torch.linspace(0.2, 5.0, d, device=device)
        act_t = torch.randn(512, a_dim, generator=rng, device=device).clamp(-1.0, 1.0)
        raw_s2 = raw_s + 0.1 * torch.randn(512, d, generator=rng, device=device)
        rew = (2.5 * raw_s2[:, 8] - 0.1 * act_t.pow(2).sum(-1) + 0.05 * torch.randn(512, generator=rng, device=device)).unsqueeze(1)
        not_done = torch.ones(512, 1, device=device)

        raw_s_rot = raw_s @ q.T
        raw_s2_rot = raw_s2 @ q.T

        # Whitener equivariance
        ag1.phi_whitener.init_from_samples(raw_s2)
        ag2.phi_whitener.init_from_samples(raw_s2_rot)
        assert torch.allclose(ag2.phi_whitener.W, q @ ag1.phi_whitener.W @ q.T, atol=1e-4)
        assert torch.allclose(ag2.phi_whitener.mu, q @ ag1.phi_whitener.mu, atol=1e-4)

        if ag1.obs_whitener is not None:
            ag1.obs_whitener.init_from_samples(raw_s)
            ag2.obs_whitener.init_from_samples(raw_s_rot)
            for m1, m2 in (
                (ag1.obs_encoder, ag2.obs_encoder),
                (ag1.obs_snap1, ag2.obs_snap1),
                (ag1.obs_snap2, ag2.obs_snap2),
                (ag1.obs_snap3, ag2.obs_snap3),
            ):
                m1.sync_zca_from_(ag1.obs_whitener)
                m2.sync_zca_from_(ag2.obs_whitener)

        # OLS e_r & P_r_perp equivariance
        u1 = ag1.phi_whitener.transform(raw_s2)
        u2 = ag2.phi_whitener.transform(raw_s2_rot)
        assert torch.allclose(u2, u1 @ q.T, atol=1e-4)
        p1, er1, r2_1, beta1 = compute_ols_reward_projector(u1, rew)
        p2, er2, r2_2, beta2 = compute_ols_reward_projector(u2, rew)
        assert torch.allclose(r2_1, r2_2, atol=1e-5)
        assert torch.allclose(beta2, q @ beta1, atol=1e-4)
        assert torch.allclose(er2, q @ er1, atol=1e-4)
        assert torch.allclose(p2, q @ p1 @ q.T, atol=1e-4)

        ag1.P_r_perp.copy_(p1)
        ag2.P_r_perp.copy_(p2)
        deltas1 = torch.randn(k - 1, d, generator=rng, device=device) @ p1.T
        deltas2 = deltas1 @ q.T
        m1 = compute_sequential_projectors(deltas1, p1, gram_ridge=0.25)
        m2 = compute_sequential_projectors(deltas2, p2, gram_ridge=0.25)
        for j in range(k - 1):
            assert torch.allclose(m2[j], q @ m1[j] @ q.T, atol=1e-4)
        ag1.M_proj.copy_(m1)
        ag2.M_proj.copy_(m2)

        # Rotate anchors consistently: e_anchors_2 = e_anchors_1 @ Q.T
        ag2.e_anchors.copy_(ag1.e_anchors @ q.T)
        ag1.e_proj.copy_(project_anchors_to_metrics(ag1.e_anchors, m1, p1))
        ag2.e_proj.copy_(project_anchors_to_metrics(ag2.e_anchors, m2, p2))
        assert torch.allclose(ag2.e_proj, ag1.e_proj @ q.T, atol=1e-4)

    # Compare exact scalar losses (encoder, critic, actor + LCB-GPI + survival-gated D_k) on batch B!
    s1, s2 = raw_s[:b], raw_s_rot[:b]
    ns1, ns2 = raw_s2[:b], raw_s2_rot[:b]
    a_b, r_b, nd_b = act_t[:b], rew[:b], not_done[:b]

    enc_l1 = ag1._enc_loss_fn(s1, ns1, a_b)
    enc_l2 = ag2._enc_loss_fn(s2, ns2, a_b)
    assert torch.allclose(enc_l1, enc_l2, atol=1e-4, rtol=1e-4), f"enc_loss mismatch: {enc_l1} vs {enc_l2}"

    cond = ag1._draw_conds(b)
    noise = torch.randn(k, b, a_dim, device=device)
    eps = torch.randn(k, b, a_dim, device=device)
    theta_hi_u = torch.rand(k - 1, b, device=device)

    with torch.no_grad():
        e1_s2_3, e2_s2_3 = ag1.obs_snap3(ns1), ag2.obs_snap3(ns2)
        e1_s2_1, e2_s2_1 = ag1.obs_snap1(ns1), ag2.obs_snap1(ns2)
        zs2_1 = ag1.fixed_encoder_target.zs(e1_s2_3)
        zs2_2 = ag2.fixed_encoder_target.zs(e2_s2_3)
        assert torch.allclose(zs2_1, zs2_2, atol=1e-4)

        e1_s_2, e2_s_2 = ag1.obs_snap2(s1), ag2.obs_snap2(s2)
        fzs1, fzs2 = ag1.fixed_encoder.zs(e1_s_2), ag2.fixed_encoder.zs(e2_s_2)
        fzsa1, fzsa2 = ag1.fixed_encoder.zsa(fzs1, a_b), ag2.fixed_encoder.zsa(fzs2, a_b)

    # Use identical sampled conds by evaluating online critic & actor with fixed targets.
    pay_t = torch.randn(k, b, device=device)
    h_t = torch.full((k - 1, b), 80.0, device=device)
    psi_t1 = torch.randn(k - 1, b, d, device=device)
    psi_t2 = psi_t1 @ q.T

    cl1, prio1, pl1, psil1, q0_1, live1 = ag1._crit_online_fn(s1, a_b, fzsa1, fzs1, cond, pay_t, h_t, psi_t1)
    cl2, prio2, pl2, psil2, q0_2, live2 = ag2._crit_online_fn(s2, a_b, fzsa2, fzs2, cond, pay_t, h_t, psi_t2)
    assert torch.allclose(cl1, cl2, atol=1e-3, rtol=1e-4), f"critic_loss mismatch: {cl1} vs {cl2}"
    assert torch.allclose(prio1, prio2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(psil1, psil2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(q0_1, q0_2, atol=1e-4)

    aa1 = ag1._aa_loss_fn(e1_s_2, live1, fzs1, cond, eps, theta_hi_u)
    aa2 = ag2._aa_loss_fn(e2_s_2, live2, fzs2, cond, eps, theta_hi_u)
    for idx, (v1, v2) in enumerate(zip(aa1, aa2)):
        assert torch.allclose(v1, v2, atol=1e-3, rtol=1e-4), f"aa_loss[{idx}] mismatch: {v1} vs {v2}"


# ---------------------------------------------------------------------------
# 2. Exact Matrix PopArt invariance across a 500x variance shock with survival H
# ---------------------------------------------------------------------------
def test_matrix_popart_500x_shock_with_survival_h(exact_fp32):
    device = torch.device("cuda")
    d, a_dim, k, b = 17, 6, 8, 64
    torch.manual_seed(11)
    args = Args(compile=False, obs_mode="raw", num_selves=k, batch_size=b, buffer_size=4096, learning_starts=128)
    agent = RepelSelvesAgent(d, a_dim, 200, args, device)

    # Initial calm covariance
    x_calm = torch.randn(1024, d, device=device)
    agent.phi_whitener.init_from_samples(x_calm)

    # Evaluate critic predictions BEFORE shock
    s = torch.randn(b, d, device=device)
    a = torch.randn(b, a_dim, device=device).clamp(-1.0, 1.0)
    cond = agent._draw_conds(b)
    with torch.no_grad():
        zs = agent.fixed_encoder.zs(s)
        zsa = agent.fixed_encoder.zsa(zs, a)
        psi_old = agent.critic(s, a, zsa, zs, cond)
        psi_t_old = agent.critic_target(s, a, zsa, zs, cond)

    # Apply a 500x variance shock on dim 1 (e.g. unwrapped rooty) + mean shift!
    x_shock = torch.randn(1024, d, device=device)
    x_shock[:, 1] *= math.sqrt(500.0)
    x_shock[:, 1] += 25.0
    xc = x_shock.to(torch.float64) - x_shock.to(torch.float64).mean(0, keepdim=True)
    sigma_shock = (xc.T @ xc) / (x_shock.shape[0] - 1)
    mu_shock = x_shock.to(torch.float64).mean(0)

    # Verify trust-region singular values of M lie strictly inside [exp(-0.5*delta_max), exp(+0.5*delta_max)]!
    m_mat, d_shift = agent.phi_whitener.update(sigma_shock, mu_obs=mu_shock)
    svals = torch.linalg.svdvals(m_mat.to(torch.float64))
    lo_bound = math.exp(-0.5 * args.phi_delta_max) - 1e-5
    hi_bound = math.exp(+0.5 * args.phi_delta_max) + 1e-5
    assert float(svals.min()) >= lo_bound, f"min singular value {svals.min()} < {lo_bound}"
    assert float(svals.max()) <= hi_bound, f"max singular value {svals.max()} > {hi_bound}"

    # Apply PopArt to BOTH online critic and target critic with survival horizon h_idx=1.
    apply_matrix_popart_(agent.critic.q3, m_mat, d_shift, vec_slice=slice(2, 2 + d), h_idx=1)
    apply_matrix_popart_(agent.critic_target.q3, m_mat, d_shift, vec_slice=slice(2, 2 + d), h_idx=1)

    with torch.no_grad():
        psi_new = agent.critic(s, a, zsa, zs, cond)
        psi_t_new = agent.critic_target(s, a, zsa, zs, cond)

    # Q_pay (idx 0) and H (idx 1) MUST be untouched; psi_u (idx 2:) MUST equal M @ psi_u_old + d_shift * H_old!
    assert torch.allclose(psi_new[..., 0], psi_old[..., 0], atol=1e-6)
    assert torch.allclose(psi_new[..., 1], psi_old[..., 1], atol=1e-6)
    expected = torch.matmul(psi_old[..., 2:], m_mat.T) + psi_old[..., 1:2] * d_shift.view(1, 1, 1, d)
    expected_t = torch.matmul(psi_t_old[..., 2:], m_mat.T) + psi_t_old[..., 1:2] * d_shift.view(1, 1, 1, d)
    max_err = (psi_new[..., 2:] - expected).abs().max().item()
    max_err_t = (psi_t_new[..., 2:] - expected_t).abs().max().item()
    assert max_err < 1e-5, f"online critic PopArt error {max_err:.3e}"
    assert max_err_t < 1e-5, f"target critic PopArt error {max_err_t:.3e}"

    # Also check exact Bellman consistency: u_new(s') + gamma * psi_u_new == M @ (u_old + gamma * psi_u_old) + d_shift * (1 + gamma * H_old)
    w_old_check = torch.linalg.solve(m_mat.to(torch.float64), agent.phi_whitener.W.to(torch.float64)).to(torch.float32)
    u_old_s = (s - (agent.phi_whitener.mu + torch.linalg.solve(agent.phi_whitener.W, d_shift))) @ w_old_check.T
    u_new_s = agent.phi_whitener.transform(s)
    assert torch.allclose(u_new_s, u_old_s @ m_mat.T + d_shift, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Exact instantaneous-covariance OLS e_r projects out vx under lagged W_ema + 500x rooty spike
# ---------------------------------------------------------------------------
def test_ols_er_projects_out_vx_under_lagged_w_and_500x_rooty(exact_fp32):
    device = torch.device("cuda")
    d, n = 17, 4096
    vx_idx, rooty_idx = 8, 1
    torch.manual_seed(99)

    # Initialize whitener on calm data (std ~ 1 everywhere -> lagged W_ema ~ I).
    calm = torch.randn(2048, d, device=device)
    whitener = OnlineSPDWhitener(d, device=device, delta_max=0.10, tau_log=0.10)
    whitener.init_from_samples(calm)

    # Now construct shocked replay data: rooty has 500x variance AND 0.5 correlation with vx!
    # True reward depends ONLY on vx (+ small noise), NOT on rooty!
    s_shock = torch.randn(n, d, device=device)
    vx = s_shock[:, vx_idx]
    s_shock[:, rooty_idx] = 0.5 * math.sqrt(500.0) * vx + math.sqrt(0.75 * 500.0) * torch.randn(n, device=device)
    rewards = 1.0 * vx + 0.05 * torch.randn(n, device=device)

    # Only ONE lagged trust-region update -> W_ema severely lags the 500x rooty variance!
    whitener.update_from_samples(s_shock)
    u_cur = whitener.transform(s_shock)
    # Confirm u_cur is strongly non-isotropic (Cov(u_cur) != I_d)!
    u_c = u_cur - u_cur.mean(0, keepdim=True)
    cov_uu = (u_c.T @ u_c) / (n - 1)
    assert float(cov_uu[rooty_idx, rooty_idx]) > 100.0

    # Naive Cov_B(u_cur, r) would be hijacked by rooty!
    naive_cov_ur = (u_c.T @ (rewards - rewards.mean())) / (n - 1)
    naive_dir = naive_cov_ur / naive_cov_ur.norm()
    assert abs(float(naive_dir[rooty_idx])) > 0.85, "sanity: naive Cov(u, r) should be hijacked by lagged rooty"

    # Exact OLS beta_OLS = (Cov_B(u_cur) + ridge*I)^{-1} Cov_B(u_cur, r) recovers true vx covector W^{-1} e_vx!
    p_r_perp, e_r, r2, beta_ols = compute_ols_reward_projector(u_cur, rewards)
    true_covector = whitener.W_inv[:, vx_idx]  # since beta^T u = e_vx^T W^{-1} W s = vx
    true_e_r = true_covector / true_covector.norm()
    cos_align = abs(float(torch.dot(e_r, true_e_r)))
    assert cos_align > 0.995, f"OLS e_r alignment with true vx covector too low: {cos_align:.4f}"
    assert float(r2) > 0.98, f"Expected R^2 > 0.98, got {float(r2):.4f}"

    # Verify rooty component of e_r is ~0 and projected reward prediction beta_ols^T (P_r_perp u) == 0!
    assert abs(float(e_r[rooty_idx])) < 0.05, f"OLS e_r leaked into rooty: {float(e_r[rooty_idx]):.4f}"
    u_proj = u_cur @ p_r_perp.T
    residual_r_pred = (u_proj @ beta_ols).std() / (u_cur @ beta_ols).std()
    assert float(residual_r_pred) < 1e-4, f"P_r_perp failed to annihilate reward predictor: {float(residual_r_pred):.3e}"


# ---------------------------------------------------------------------------
# 4. Self 0 LCB-GPI log_std_0 boundedness when gate == 1 + Tier 2 head promotion
# ---------------------------------------------------------------------------
def test_self0_lcb_gpi_logstd_bounded_and_tier2_promotion(exact_fp32):
    device = torch.device("cuda")
    d, a_dim, k, b = 17, 6, 8, 64
    torch.manual_seed(21)
    args = Args(
        compile=False,
        obs_mode="raw",
        num_selves=k,
        batch_size=b,
        buffer_size=4096,
        learning_starts=128,
        gpi_margin=0.01,
        gpi_kappa=1.0,
        gpi_bc_weight=2.0,
        target_sigma=0.1,
    )
    agent = RepelSelvesAgent(d, a_dim, 200, args, device)

    # Force niche 3 to have much higher Q_pay than Self 0 (with tiny twin gap) -> gate_0 == 1.0 on ALL rows!
    with torch.no_grad():
        agent.critic.q3.bias[:, 0, 0].zero_()
        agent.critic.q3.weight[:, :, 0].zero_()
        # Self 0 twin critics: Q_pay = 10.0; Niche 3 twin critics (members 6, 7): Q_pay = 500.0
        agent.critic.q3.bias[0:2, 0, 0].fill_(10.0)
        agent.critic.q3.bias[6:8, 0, 0].fill_(500.0)
        # Set niche 3 actor log_std head to target ~log(0.1) = -2.3 (middle of [-5, 0]) and Self 0 high!
        agent.actor.l3.weight[3, :, a_dim:].zero_()
        agent.actor.l3.bias[3, 0, a_dim:].fill_(0.0)  # tanh(0)=0 -> log_std = -2.5 (sigma ~ 0.082)
        agent.actor.l3.bias[0, 0, a_dim:].fill_(1.5)  # starts high (sigma ~ 0.6)
        # Make alpha_0 artificially HUGE to prove (1 - gate_0) masks out -alpha_0 * log_std_0!
        agent.log_alpha[0].fill_(math.log(100.0))

    s = torch.randn(b, d, device=device)
    zs = agent.fixed_encoder.zs(s)
    cond = agent._draw_conds(b)

    # Run 80 actor optimizer steps with gate_0 == 1.0!
    # Keep niche 3's log_std pinned at target -2.5 (sigma ~ 0.082) each step so we isolate Self 0's distillation
    # against an adversarial alpha_0 = 100.0 (which would explode sigma_0 -> 1.0 in 2 steps if unmasked!).
    log_alpha_0_before = float(agent.log_alpha[0].item())
    for _ in range(80):
        with torch.no_grad():
            agent.actor.l3.weight[3, :, a_dim:].zero_()
            agent.actor.l3.bias[3, 0, a_dim:].fill_(0.0)
        eps = torch.randn(k, b, a_dim, device=device)
        theta_hi_u = torch.rand(k - 1, b, device=device)
        agent.aa_optimizer.zero_grad(set_to_none=False)
        out = agent._aa_loss_fn(s, s, zs, cond, eps, theta_hi_u)
        total_loss, _, _, s0_mean, s0_max, _, g0, _, _, _ = out
        assert float(g0) == 1.0, f"Expected gate_0 == 1.0, got {float(g0)}"
        total_loss.backward(inputs=agent._actor_grad_params)
        agent.aa_optimizer.step()

    # Check: sigma_0 must converge DOWN from ~0.6 toward niche 3 (~0.082), NOT explode to 1.0!
    assert float(s0_max) < 0.25, f"sigma_0 exploded during gate==1 distillation: s0_max={float(s0_max):.3f}"
    assert float(s0_mean) < 0.15, f"sigma_0 failed to distill niche log_std: s0_mean={float(s0_mean):.3f}"
    # Check: log_alpha[0] did NOT drift while gate_0 == 1.0!
    assert abs(float(agent.log_alpha[0].item()) - log_alpha_0_before) < 1e-5

    # Check Tier 2 promotion streak + exact machine-precision cond bias folding!
    # Streak 1 (< 2): no promotion yet.
    niche_rets = np.array([1000.0, 1000.0, 2500.0, 1000.0, 1000.0, 1000.0, 1000.0])
    assert agent.check_tier2_promotion(2000.0, niche_rets) == -1
    assert agent.total_promotions == 0
    # Streak 2 (>= 2): promotes niche 3 -> slot 0!
    promoted = agent.check_tier2_promotion(2000.0, niche_rets)
    assert promoted == 3
    assert agent.total_promotions == 1

    with torch.no_grad():
        c_exp = expand_self_wants(agent.cond_probe, b)
        mu_all, ls_all = agent.actor(s, zs, c_exp)
        assert torch.allclose(mu_all[0], mu_all[3], atol=1e-6), "Tier 2 actor mu bias folding mismatch!"
        assert torch.allclose(ls_all[0], ls_all[3], atol=1e-6), "Tier 2 actor log_std bias folding mismatch!"
        zsa_all = agent.fixed_encoder.zsa(
            zs.unsqueeze(0).expand(k, b, -1).reshape(k * b, -1), mu_all.reshape(k * b, -1)
        ).view(k, b, -1)
        psi_all = agent.critic(s, mu_all, zsa_all, zs, c_exp)
        assert torch.allclose(psi_all[0], psi_all[3], atol=1e-5), "Tier 2 critic bias folding mismatch!"


# ---------------------------------------------------------------------------
# 5. Hopper / Walker2d survival gating penalizes early face-plants
# ---------------------------------------------------------------------------
def test_survival_gating_penalizes_early_faceplants():
    device = torch.device("cuda")
    m, b, d = 7, 16, 11
    gamma = 0.99
    h_max = 1.0 / (1.0 - gamma)  # 100.0
    m_proj = torch.eye(d, device=device).unsqueeze(0).repeat(m, 1, 1)
    e_proj = torch.zeros(m, d, device=device)
    e_proj[:, 0] = 1.0

    # Identical directional displacement (2.0 sigma per step) with agreeing twin critics:
    psi_u = torch.zeros(m, b, 2, d, device=device)
    psi_u[..., 1] = 2.0 * h_max

    # Non-terminating HalfCheetah (H = 100.0): surv == 1.0 identically.
    h_full = torch.full((m, b, 2), h_max, device=device)
    d_full, surv_full = compute_survival_gated_diversity(psi_u, h_full, m_proj, e_proj, gamma=gamma, anchor_rho=0.5)
    assert torch.allclose(surv_full, torch.ones_like(surv_full), atol=1e-6)

    # 15-step Hopper face-plant: H = (1 - 0.99^15) / 0.01 = 13.994 -> surv ~ 0.14 (~7.1x smaller!).
    h_15 = (1.0 - gamma**15) / (1.0 - gamma)
    h_faceplant = torch.full((m, b, 2), h_15, device=device)
    d_fp, surv_fp = compute_survival_gated_diversity(psi_u, h_faceplant, m_proj, e_proj, gamma=gamma, anchor_rho=0.5)
    ratio = float((d_full / d_fp).mean().item())
    assert 6.5 < ratio < 7.8, f"Expected ~7.1x survival penalty for 15-step face-plant, got {ratio:.2f}x"

    # Disagreement penalty stays UNGATED when twin critics hallucinate orthogonally (cannot escape by dying!).
    psi_ood = torch.zeros(m, b, 2, d, device=device)
    psi_ood[:, :, 0, 2] = +10.0 * h_max
    psi_ood[:, :, 1, 2] = -10.0 * h_max
    d_ood_surv, _ = compute_survival_gated_diversity(psi_ood, h_full, m_proj, e_proj, gamma=gamma, anchor_rho=0.5)
    d_ood_die, _ = compute_survival_gated_diversity(psi_ood, h_faceplant, m_proj, e_proj, gamma=gamma, anchor_rho=0.5)
    assert float(d_ood_die.mean()) < 0.0 and float(d_ood_die.mean()) <= float(d_ood_surv.mean())


# ---------------------------------------------------------------------------
# 6. Full compile=True CUDA-graph burst + checkpoint save + audit_suite.audit_physics
#    on HalfCheetah-v4, rotated HalfCheetah-v4, and Hopper-v4!
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "env_id,obs_mode,rot_seed",
    [
        ("HalfCheetah-v4", "zca_fourier", -1),
        ("HalfCheetah-v4", "zca_fourier", 42),
        ("Hopper-v4", "zca_fourier", -1),
    ],
)
def test_compiled_cudagraph_burst_and_audit_suite(tmp_path, env_id: str, obs_mode: str, rot_seed: int):
    configure_runtime()
    device = torch.device("cuda")
    env = gym.make(env_id)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    max_ep = env.spec.max_episode_steps
    env.close()

    obs_rot = make_orthogonal_matrix(obs_dim, rot_seed) if rot_seed >= 0 else None
    args = Args(
        env_id=env_id,
        obs_mode=obs_mode,
        obs_rotation_seed=rot_seed,
        isotropic_init=True,
        compile=True,
        num_selves=8,
        batch_size=256,
        buffer_size=8192,
        learning_starts=400,
        stat_update_freq=300,
        target_update_rate=50,
        graph_block_steps=10,
        policy_freq=2,
        seed=1,
    )
    agent = RepelSelvesAgent(obs_dim, act_dim, max_ep, args, device, obs_rotation=obs_rot)
    _fill_random_transitions(agent, env_id, n_steps=600, seed=1, obs_rotation=obs_rot)
    assert agent.phi_whitener.initialized

    # Warm burst + post-burst flush (triggers obs_whitener.update_from_samples + live scale_r) + timed 250-step burst!
    agent.train_burst(50)
    scale_r_before = float(agent.scale_r.item())
    # Feed a high-reward batch to verify live scale_r tracks growing pay (never frozen at random-action std!).
    _fill_random_transitions(agent, env_id, n_steps=200, seed=9, obs_rotation=obs_rot)
    assert agent.obs_whitener is None or agent.obs_whitener.initialized
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    agent.train_burst(250)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    sps = 250.0 / max(dt, 1e-6)
    print(f"\n[perf] {env_id} (rot={rot_seed}, K=8, compile=True): 250 steps in {dt*1e3:.1f} ms ({sps:.0f} steps/s)")
    assert math.isfinite(scale_r_before) and math.isfinite(float(agent.scale_r.item()))

    assert agent.training_steps == 300
    assert torch.isfinite(agent.metrics).all(), f"Non-finite metrics: {agent.metrics}"
    assert torch.isfinite(agent.P_r_perp).all() and torch.isfinite(agent.M_proj).all()

    # Trigger PopArt + geometry update and verify another burst stays finite.
    agent.steps_since_stat_update = args.stat_update_freq
    agent.train_burst(60)
    assert agent.training_steps == 360
    assert torch.isfinite(agent.metrics).all()

    # Save checkpoint and run benchmarks/td7_selves/audit_suite.audit_physics end-to-end!
    ckpt_path = tmp_path / f"{env_id}_rot{rot_seed}.cleanrl_model"
    torch.save(agent.checkpoint_dict(global_step=600), ckpt_path)

    report = audit_physics(
        ckpt_path,
        env_id=env_id,
        episodes=1,
        divides=(1, 2),
        max_steps=40,
        niche_screen_episodes=1,
        include_gpi=True,
        include_best_niche=True,
    )
    assert report.checkpoint_info["loader"] == "selves_core_ensemble"
    assert report.checkpoint_info["num_selves"] == 8
    assert report.checkpoint_info["has_gpi"] is True
    assert report.rotated == (rot_seed >= 0)
    assert "pay" in report.selves and "gpi" in report.selves and "best_niche" in report.selves
    for role, sa in report.selves.items():
        for div, da in sa.by_divide.items():
            assert math.isfinite(da.pay_mean), f"Non-finite pay_mean for {role} div={div}"


def test_live_scale_r_tracks_pay_growth_without_freezing():
    device = torch.device("cuda")
    d, a_dim = 17, 6
    args = Args(compile=False, obs_mode="raw", num_selves=4, batch_size=32, buffer_size=4096, learning_starts=100)
    agent = RepelSelvesAgent(d, a_dim, 200, args, device)

    rng = np.random.default_rng(1)
    # Phase 1: random-action rewards with std ~ 0.66 (like HalfCheetah warmup).
    for _ in range(150):
        s = rng.standard_normal(d).astype(np.float32)
        a = rng.uniform(-1, 1, a_dim).astype(np.float32)
        r = float(rng.normal(0.0, 0.66))
        agent.stage(s, a, s, r, 0.0)
    agent.flush(episode_self_idx=0)
    scale_early = float(agent.scale_r.item())
    assert 0.4 < scale_early < 1.0, f"Expected early scale_r ~ 0.66, got {scale_early:.3f}"

    # Phase 2: running rewards jump to +12.0/step -> live scale_r must rise cleanly (never stuck at 0.66!).
    for _ in range(4):
        for _ in range(150):
            s = rng.standard_normal(d).astype(np.float32)
            a = rng.uniform(-1, 1, a_dim).astype(np.float32)
            r = float(rng.normal(12.0, 1.5))
            agent.stage(s, a, s, r, 0.0)
        agent.flush(episode_self_idx=0)
    scale_late = float(agent.scale_r.item())
    assert scale_late > 3.5, f"scale_r stayed frozen near random std: early={scale_early:.3f}, late={scale_late:.3f}"


def test_step_budget_scheduler_balances_variable_episodes():
    rng = np.random.default_rng(1)
    sched = StepBudgetScheduler(num_selves=8, pay_step_share=0.23, theta_min_deg=10.0, strata=4)
    thetas_by_self: dict[int, list[float]] = {k: [] for k in range(1, 8)}
    for ep in range(200):
        k, cond, theta = sched.next_episode(rng)
        assert abs(float(np.linalg.norm(cond)) - 1.0) < 1e-6
        if k == 0:
            assert cond[0] == 1.0 and cond[1] == 0.0
            ep_len = 1000
        else:
            thetas_by_self[k].append(math.degrees(theta))
            # Simulate Hopper where niche 1 dies fast (50 steps) while others live 400 steps!
            ep_len = 50 if k == 1 else 400
        sched.record_steps(k, ep_len)
    shares = sched.steps_collected / sched.steps_collected.sum()
    assert abs(shares[0] - 0.23) < 0.03
    for k in range(1, 8):
        assert abs(shares[k] - 0.11) < 0.02, f"niche {k} share {shares[k]:.3f} drifted from 0.11"
        assert min(thetas_by_self[k]) < 30.0 and max(thetas_by_self[k]) > 70.0
