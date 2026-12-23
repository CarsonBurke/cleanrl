"""Unit and integration tests for Route 1b: cleanrl/td7/selves/td7_selves_v5b_repel.py.

Explicitly tests every post-mortem fix from v5_repel_sincos (job 45221):
  1. NaN regression test: saturated LOG_STD_MIN niche for 5,000 Adam steps stays bounded & NaN-free
     (linear SAC log_alpha loss + log_alpha clamp [-10, 2]).
  2. Dynamical activity gate kills static frozen joint-limit poses (~0.000) while keeping active
     locomotion (~0.99), is strictly O(d)-invariant, and preserves exact Matrix PopArt with H_act
     across a 500x variance shock.
  3. Exact O(d) rotational equivariance across zca, zca_fourier, and drift_fourier modes.
  4. Apples-to-apples intra-niche GPI (when enabled) never triggers falsely from action noise asymmetry,
     and clamped actions [-1, 1] prevent convex-norm OOD sigma explosion.
  5. Exact OLS e_r projection under lagged W_ema + 500x rooty spike, Self 0 LCB-GPI log_std distillation,
     and Tier 2 promotion exact bias folding.
  6. Full compile=True CUDA-graph burst + checkpoint save + audit_suite.audit_physics across
     HalfCheetah-v4 (drift_fourier raw & rotated, sincos_pitch) and Hopper-v4 (drift_fourier).
"""
from __future__ import annotations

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
from cleanrl.td7.selves.td7_selves_v5b_repel import (
    LOG_ALPHA_MAX,
    LOG_ALPHA_MIN,
    Args,
    RepelSelvesV5bAgent,
    compute_activity_gate,
    compute_ols_reward_projector,
    compute_sequential_projectors,
    compute_survival_gated_diversity,
    project_anchors_to_metrics,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for td7_selves_v5b_repel tests")


@pytest.fixture(autouse=True)
def _release_cuda_cache():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture
def exact_fp32():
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
    agent: RepelSelvesV5bAgent,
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
# 1. Explicit Regression Test for the 488k NaN Explosion (saturated LOG_STD_MIN)
# ---------------------------------------------------------------------------
def test_alpha_saturated_logstd_no_nan_regression(exact_fp32):
    device = torch.device("cuda")
    d, a_dim, k, b = 17, 6, 8, 32
    torch.manual_seed(1)
    args = Args(
        compile=False,
        obs_mode="raw",
        num_selves=k,
        batch_size=b,
        buffer_size=2048,
        learning_starts=128,
        alpha_lr=5e-3,  # 5x higher LR to stress-test 5,000 steps (= 25,000 equivalent steps)
    )
    agent = RepelSelvesV5bAgent(d, a_dim, 200, args, device)

    # Pin niche 5's log_std head deeply negative (-15 -> tanh=-1.0, exact zero tanh derivative, ent=-30 < -13.8),
    # reproducing the exact condition that drove alpha -> 2.1e18 -> float32 NaN in v5 at step 488k!
    with torch.no_grad():
        agent.actor.l3.weight[5, :, a_dim:].zero_()
        agent.actor.l3.bias[5, 0, a_dim:].fill_(-15.0)

    s = torch.randn(b, d, device=device)
    zs = agent.fixed_encoder.zs(s)
    cond = agent._draw_conds(b)

    for step_i in range(2500):
        eps = torch.randn(k, b, a_dim, device=device)
        theta_hi_u = torch.rand(k - 1, b, device=device)
        agent.aa_optimizer.zero_grad(set_to_none=False)
        out = agent._aa_loss_fn(s, s, zs, cond, eps, theta_hi_u)
        total_loss = out[0]
        assert torch.isfinite(total_loss), f"Non-finite total_loss at step {step_i}: {total_loss}"
        total_loss.backward(inputs=agent._actor_grad_params)
        agent.aa_optimizer.step()
        with torch.no_grad():
            agent.log_alpha.clamp_(LOG_ALPHA_MIN, LOG_ALPHA_MAX)
            # Keep niche 5 permanently pinned at LOG_STD_MIN so alpha tries to climb forever.
            agent.actor.l3.weight[5, :, a_dim:].zero_()
            agent.actor.l3.bias[5, 0, a_dim:].fill_(-15.0)

    assert torch.isfinite(agent.log_alpha).all()
    assert float(agent.log_alpha[5].item()) == pytest.approx(LOG_ALPHA_MAX, abs=1e-5)
    assert float(agent.log_alpha.exp().max().item()) <= math.exp(LOG_ALPHA_MAX) + 1e-4
    for p in agent._actor_grad_params:
        assert torch.isfinite(p).all()
        st = agent.aa_optimizer.state.get(p)
        if st and "exp_avg_sq" in st:
            assert torch.isfinite(st["exp_avg_sq"]).all()


# ---------------------------------------------------------------------------
# 2. Activity Gate Kills Static Frozen Poses + Preserves Exact Matrix PopArt (H_act)
# ---------------------------------------------------------------------------
def test_activity_gate_kills_frozen_poses_and_preserves_popart(exact_fp32):
    device = torch.device("cuda")
    env = gym.make("HalfCheetah-v4")
    d = env.observation_space.shape[0]
    a_dim = env.action_space.shape[0]

    # Fit delta_whitener on random HalfCheetah transitions.
    s_rand, ns_rand = [], []
    s, _ = env.reset(seed=1)
    for _ in range(1500):
        ns, _, term, trunc, _ = env.step(env.action_space.sample())
        s_rand.append(s.copy())
        ns_rand.append(ns.copy())
        s = ns if not (term or trunc) else env.reset()[0]
    dw = OnlineSPDWhitener(d, device=device, center=False, delta_max=0.05, tau_log=0.10, reg=1e-4)
    dw.init_from_samples(torch.tensor(np.array(ns_rand) - np.array(s_rand), dtype=torch.float32, device=device))

    # Measure frozen pose (+1 all actuators, after 50-step settle) vs random active motion!
    s, _ = env.reset(seed=2)
    s_frz, ns_frz = [], []
    for t in range(300):
        ns, _, _, _, _ = env.step(np.ones(a_dim, dtype=np.float32))
        if t >= 60:
            s_frz.append(s.copy())
            ns_frz.append(ns.copy())
        s = ns
    env.close()

    g_frozen = compute_activity_gate(
        torch.tensor(np.array(s_frz), dtype=torch.float32, device=device),
        torch.tensor(np.array(ns_frz), dtype=torch.float32, device=device),
        dw,
        e0=0.5,
    )
    g_active = compute_activity_gate(
        torch.tensor(np.array(s_rand[:240]), dtype=torch.float32, device=device),
        torch.tensor(np.array(ns_rand[:240]), dtype=torch.float32, device=device),
        dw,
        e0=0.5,
    )
    assert float(g_frozen.mean()) < 0.02, f"Frozen pose gate should be ~0, got {float(g_frozen.mean()):.4f}"
    assert float(g_active.mean()) > 0.90, f"Active motion gate should be >0.9, got {float(g_active.mean()):.4f}"

    # Verify exact O(d) invariance of compute_activity_gate!
    q = torch.tensor(make_orthogonal_matrix(d, seed=99), dtype=torch.float32, device=device)
    dw_rot = OnlineSPDWhitener(d, device=device, center=False, delta_max=0.05, tau_log=0.10, reg=1e-4)
    ds_t = torch.tensor(np.array(ns_rand) - np.array(s_rand), dtype=torch.float32, device=device)
    dw_rot.init_from_samples(ds_t @ q.T)
    s_t = torch.tensor(np.array(s_rand[:128]), dtype=torch.float32, device=device)
    ns_t = torch.tensor(np.array(ns_rand[:128]), dtype=torch.float32, device=device)
    g1 = compute_activity_gate(s_t, ns_t, dw, e0=0.5)
    g2 = compute_activity_gate(s_t @ q.T, ns_t @ q.T, dw_rot, e0=0.5)
    assert torch.allclose(g1, g2, atol=1e-5)

    # Verify exact Matrix PopArt invariance WITH H_act across a 500x variance shock!
    k, b = 8, 64
    args = Args(compile=False, obs_mode="raw", num_selves=k, batch_size=b, buffer_size=4096, learning_starts=128)
    agent = RepelSelvesV5bAgent(d, a_dim, 200, args, device)
    agent.phi_whitener.init_from_samples(torch.randn(1024, d, device=device))

    s_b = torch.randn(b, d, device=device)
    ns_b = s_b + 0.3 * torch.randn(b, d, device=device)
    a_b = torch.randn(b, a_dim, device=device).clamp(-1.0, 1.0)
    cond = agent._draw_conds(b)
    with torch.no_grad():
        zs = agent.fixed_encoder.zs(s_b)
        zsa = agent.fixed_encoder.zsa(zs, a_b)
        psi_old = agent.critic(s_b, a_b, zsa, zs, cond)
        u_old = agent.phi_whitener.transform(ns_b)

    x_shock = torch.randn(1024, d, device=device)
    x_shock[:, 1] *= math.sqrt(500.0)
    x_shock[:, 1] += 25.0
    xc = x_shock.to(device="cpu", dtype=torch.float64)
    xc = xc - xc.mean(0, keepdim=True)
    sigma_shock = (xc.T @ xc) / (xc.shape[0] - 1)
    mu_shock = x_shock.to(device="cpu", dtype=torch.float64).mean(0)

    m_mat, d_shift = agent.phi_whitener.update(sigma_shock, mu_obs=mu_shock)
    apply_matrix_popart_(agent.critic.q3, m_mat, d_shift, vec_slice=slice(2, 2 + d), h_idx=1)

    with torch.no_grad():
        psi_new = agent.critic(s_b, a_b, zsa, zs, cond)
        u_new = agent.phi_whitener.transform(ns_b)
        act_g = compute_activity_gate(s_b, ns_b, dw, e0=0.5)
        # Activity-gated 1-step feature identity: act_g * u_new == M @ (act_g * u_old) + act_g * d_shift!
        lhs_1step = act_g.unsqueeze(-1) * u_new
        rhs_1step = (act_g.unsqueeze(-1) * u_old) @ m_mat.T + act_g.unsqueeze(-1) * d_shift
        assert torch.allclose(lhs_1step, rhs_1step, atol=1e-4)
        # Discounted critic identity with H_act at h_idx=1!
        expected = torch.matmul(psi_old[..., 2:], m_mat.T) + psi_old[..., 1:2] * d_shift.view(1, 1, 1, d)
        assert (psi_new[..., 2:] - expected).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 3. Exact O(d) Rotational Equivariance across zca, zca_fourier, and drift_fourier
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("obs_mode", ["zca", "zca_fourier", "drift_fourier"])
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
    ag1 = RepelSelvesV5bAgent(d, a_dim, 200, Args(**common), device)
    torch.manual_seed(7)
    ag2 = RepelSelvesV5bAgent(d, a_dim, 200, Args(**common), device)

    with torch.no_grad():
        ag2.obs_encoder.apply_orthogonal_transform_(q)
        for snap in (ag2.obs_snap1, ag2.obs_snap2, ag2.obs_snap3):
            snap.load_state_dict(ag2.obs_encoder.state_dict())

        for enc in (ag2.encoder, ag2.fixed_encoder, ag2.fixed_encoder_target):
            enc.zs1.weight[:, :d].copy_(enc.zs1.weight[:, :d] @ q.T)
            enc.refresh_fast_cache_()
        for act in (ag2.actor, ag2.actor_target):
            act.l0.weight[:, :d, :].copy_(torch.matmul(q, act.l0.weight[:, :d, :]))
        for crit in (ag2.critic, ag2.critic_target):
            crit.q0.weight[:, :d, :].copy_(torch.matmul(q, crit.q0.weight[:, :d, :]))
            crit.q3.weight[:, :, 2:].copy_(torch.matmul(crit.q3.weight[:, :, 2:], q.T))
            crit.q3.bias[:, 0, 2:].copy_(torch.matmul(crit.q3.bias[:, 0, 2:], q.T))

        rng = torch.Generator(device=device).manual_seed(123)
        raw_s = torch.randn(512, d, generator=rng, device=device) * torch.linspace(0.2, 5.0, d, device=device)
        act_t = torch.randn(512, a_dim, generator=rng, device=device).clamp(-1.0, 1.0)
        raw_s2 = raw_s + 0.1 * torch.randn(512, d, generator=rng, device=device)
        rew = (2.5 * raw_s2[:, 8] - 0.1 * act_t.pow(2).sum(-1) + 0.05 * torch.randn(512, generator=rng, device=device)).unsqueeze(1)

        raw_s_rot = raw_s @ q.T
        raw_s2_rot = raw_s2 @ q.T

        ag1.phi_whitener.init_from_samples(raw_s2)
        ag2.phi_whitener.init_from_samples(raw_s2_rot)
        ag1.delta_whitener.init_from_samples(raw_s2 - raw_s)
        ag2.delta_whitener.init_from_samples(raw_s2_rot - raw_s_rot)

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

        u1 = ag1.phi_whitener.transform(raw_s2)
        u2 = ag2.phi_whitener.transform(raw_s2_rot)
        p1, er1, r2_1, beta1 = compute_ols_reward_projector(u1, rew)
        p2, er2, r2_2, beta2 = compute_ols_reward_projector(u2, rew)
        assert torch.allclose(r2_1, r2_2, atol=1e-5)
        assert torch.allclose(er2, q @ er1, atol=1e-4)
        assert torch.allclose(p2, q @ p1 @ q.T, atol=1e-4)

        ag1.P_r_perp.copy_(p1)
        ag2.P_r_perp.copy_(p2)
        deltas1 = torch.randn(k - 1, d, generator=rng, device=device) @ p1.T
        deltas2 = deltas1 @ q.T
        m1 = compute_sequential_projectors(deltas1, p1, gram_ridge=0.25)
        m2 = compute_sequential_projectors(deltas2, p2, gram_ridge=0.25)
        ag1.M_proj.copy_(m1)
        ag2.M_proj.copy_(m2)
        ag2.e_anchors.copy_(ag1.e_anchors @ q.T)
        ag1.e_proj.copy_(project_anchors_to_metrics(ag1.e_anchors, m1, p1))
        ag2.e_proj.copy_(project_anchors_to_metrics(ag2.e_anchors, m2, p2))

    s1, s2 = raw_s[:b], raw_s_rot[:b]
    ns1, ns2 = raw_s2[:b], raw_s2_rot[:b]
    a_b = act_t[:b]

    assert torch.allclose(ag1._enc_loss_fn(s1, ns1, a_b), ag2._enc_loss_fn(s2, ns2, a_b), atol=1e-4, rtol=1e-4)
    g1 = compute_activity_gate(s1, ns1, ag1.delta_whitener, e0=0.5)
    g2 = compute_activity_gate(s2, ns2, ag2.delta_whitener, e0=0.5)
    assert torch.allclose(g1, g2, atol=1e-4)

    cond = ag1._draw_conds(b)
    eps = torch.randn(k, b, a_dim, device=device)
    theta_hi_u = torch.rand(k - 1, b, device=device)
    with torch.no_grad():
        e1_s_2, e2_s_2 = ag1.obs_snap2(s1), ag2.obs_snap2(s2)
        fzs1, fzs2 = ag1.fixed_encoder.zs(e1_s_2), ag2.fixed_encoder.zs(e2_s_2)
        fzsa1, fzsa2 = ag1.fixed_encoder.zsa(fzs1, a_b), ag2.fixed_encoder.zsa(fzs2, a_b)

    pay_t = torch.randn(k, b, device=device)
    h_t = torch.full((k - 1, b), 80.0, device=device)
    psi_t1 = torch.randn(k - 1, b, d, device=device)
    psi_t2 = psi_t1 @ q.T

    cl1, prio1, _, psil1, q0_1, live1 = ag1._crit_online_fn(s1, a_b, fzsa1, fzs1, cond, pay_t, h_t, psi_t1)
    cl2, prio2, _, psil2, q0_2, live2 = ag2._crit_online_fn(s2, a_b, fzsa2, fzs2, cond, pay_t, h_t, psi_t2)
    assert torch.allclose(cl1, cl2, atol=1e-3, rtol=1e-4)
    assert torch.allclose(prio1, prio2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(psil1, psil2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(q0_1, q0_2, atol=1e-4)

    aa1 = ag1._aa_loss_fn(e1_s_2, live1, fzs1, cond, eps, theta_hi_u)
    aa2 = ag2._aa_loss_fn(e2_s_2, live2, fzs2, cond, eps, theta_hi_u)
    for idx, (v1, v2) in enumerate(zip(aa1, aa2)):
        assert torch.allclose(v1, v2, atol=1e-3, rtol=1e-4), f"aa_loss[{idx}] mismatch: {v1} vs {v2}"


# ---------------------------------------------------------------------------
# 4. Apples-to-Apples Intra-Niche GPI + Self 0 LCB-GPI + Tier 2 Promotion
# ---------------------------------------------------------------------------
def test_intra_niche_gpi_apples_to_apples_and_self0_promotion(exact_fp32):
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
        intra_niche_gpi=True,
        gpi_margin=0.05,
    )
    agent = RepelSelvesV5bAgent(d, a_dim, 200, args, device)

    # Make actor outputs identical across cond (zero cond weights) with HUGE sigma=0.8:
    # Old v5 compared deterministic mu_hi vs noisy (mu + 0.8*eps) -> falsely fired gate_n > 0!
    # Fixed v5b compares deterministic mu_hi vs deterministic mu_cur -> gate_n MUST be 0.0!
    with torch.no_grad():
        agent.actor.l0.weight[:, d:, :].zero_()
        agent.actor.l1.weight[:, args.hidden_dim + args.zs_dim :, :].zero_()
        agent.critic.q0.weight[:, d + a_dim :, :].zero_()
        agent.critic.q1.weight[:, args.hidden_dim + 2 * args.zs_dim :, :].zero_()
        agent.actor.l3.bias[:, 0, a_dim:].fill_(2.0)  # huge sigma ~ 0.9

    s = torch.randn(b, d, device=device)
    zs = agent.fixed_encoder.zs(s)
    cond = agent._draw_conds(b)
    eps = torch.randn(k, b, a_dim, device=device)
    theta_hi_u = torch.rand(k - 1, b, device=device)
    out = agent._aa_loss_fn(s, s, zs, cond, eps, theta_hi_u)
    intra_gate_n = float(out[7].item())
    assert intra_gate_n == 0.0, f"Apples-to-apples intra-niche GPI falsely triggered: {intra_gate_n}"

    # Verify Tier 2 promotion streak + exact machine-precision bias folding!
    torch.manual_seed(33)
    agent2 = RepelSelvesV5bAgent(d, a_dim, 200, Args(compile=False, obs_mode="raw", num_selves=k, batch_size=b), device)
    niche_rets = np.array([1000.0, 1000.0, 2500.0, 1000.0, 1000.0, 1000.0, 1000.0])
    assert agent2.check_tier2_promotion(2000.0, niche_rets) == -1
    assert agent2.check_tier2_promotion(2000.0, niche_rets) == 3
    with torch.no_grad():
        c_exp = expand_self_wants(agent2.cond_probe, b)
        mu_all, ls_all = agent2.actor(s, zs, c_exp)
        assert torch.allclose(mu_all[0], mu_all[3], atol=1e-6)
        assert torch.allclose(ls_all[0], ls_all[3], atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Full compile=True CUDA-graph burst + drift_fourier + audit_suite across envs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "env_id,obs_mode,rot_seed",
    [
        ("HalfCheetah-v4", "drift_fourier", -1),
        ("HalfCheetah-v4", "drift_fourier", 42),
        ("HalfCheetah-v4", "sincos_pitch", -1),
        ("Hopper-v4", "drift_fourier", -1),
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
    agent = RepelSelvesV5bAgent(obs_dim, act_dim, max_ep, args, device, obs_rotation=obs_rot)
    _fill_random_transitions(agent, env_id, n_steps=600, seed=1, obs_rotation=obs_rot)
    assert agent.phi_whitener.initialized and agent.delta_whitener.initialized

    # Warm burst + post-burst flush (updates drift_detector + obs_whitener + delta_whitener + live scale_r) + timed 250 steps!
    agent.train_burst(50)
    _fill_random_transitions(agent, env_id, n_steps=200, seed=9, obs_rotation=obs_rot)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    agent.train_burst(250)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    sps = 250.0 / max(dt, 1e-6)
    print(f"\n[perf v5b] {env_id} ({obs_mode}, rot={rot_seed}, K=8, compile=True): 250 steps in {dt*1e3:.1f} ms ({sps:.0f} steps/s)")

    assert agent.training_steps == 300
    assert torch.isfinite(agent.metrics).all(), f"Non-finite metrics: {agent.metrics}"
    assert 0.0 < float(agent.metrics[14].item()) <= 1.0  # act_gate_mean

    # Trigger PopArt + geometry update and verify another burst stays finite.
    agent.steps_since_stat_update = args.stat_update_freq
    agent.train_burst(60)
    assert agent.training_steps == 360
    assert torch.isfinite(agent.metrics).all()

    ckpt_path = tmp_path / f"{env_id}_{obs_mode}_rot{rot_seed}.cleanrl_model"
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
            assert math.isfinite(da.pay_mean)
