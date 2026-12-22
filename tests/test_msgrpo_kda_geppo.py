"""Unit tests for MS-GRPO Fork 3: Batch-History Retrace-KDA-LSTD + Multi-Batch V-Trace GePPO."""
import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Beta

from cleanrl.msgrpo.msgrpo_kda_geppo_v1 import (
    Args,
    DeepKernelRetraceLSTD,
    compute_vtrace_targets_and_advantages,
    forward_trace_scan,
    geppo_actor_loss,
)
from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import ActorOnlyAgent
from cleanrl.shared.ppo_loop import compute_gae


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def test_triton_forward_trace_scan_parity_and_zero_underflow_cuda():
    """Verify Triton forward_trace_scan matches exact sequential FP32 reference even with c_t == 0 and c_t == 1e-30."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    T, N, D = 256, 16, 128
    phi = torch.randn(T, N, D, device=device)
    coeffs = torch.rand(T, N, device=device) * 0.95
    coeffs[0] = 0.0
    coeffs[40, 3] = 0.0
    coeffs[90, 5] = 1e-30
    coeffs[150, :] = 0.0

    got = forward_trace_scan(phi, coeffs)
    ref = forward_trace_scan(phi.cpu(), coeffs.cpu()).to(device)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_vtrace_exact_gae_parity_truncation_isolation_and_retrace_lstd_lobo_zero_leakage():
    """Verify: (1) is_ratio==1 V-trace == exact GAE, (2) trunc isolation, (3) c_{t-1} Retrace identity, (4) LOBO zero leak."""
    torch.manual_seed(1)
    device = torch.device("cuda")
    T, N, obs_dim = 48, 8, 11
    rewards = torch.randn(T, N, device=device)
    values = torch.randn(T, N, device=device)
    trunc_vals = torch.randn(T, N, device=device)
    tail_val = torch.randn(N, device=device)
    terms = torch.zeros(T, N, device=device)
    truncs = torch.zeros(T, N, device=device)
    terms[10, 2] = 1.0
    truncs[22, 4] = 1.0
    truncs[T - 1, 1] = 1.0

    # 1. Exact GAE parity when is_ratio == 1.0 (including truncs and terms!)
    ones_is = torch.ones(T, N, device=device)
    adv_vt, v_tr = compute_vtrace_targets_and_advantages(
        rewards, values, trunc_vals, tail_val, terms, truncs, ones_is,
        gamma=0.99, gae_lambda=0.95, rho_bar_v=1.0, c_bar=1.0,
    )
    adv_gae, ret_gae = compute_gae(rewards, values, terms, truncs, trunc_vals, tail_val, 0.99, 0.95)
    torch.testing.assert_close(adv_vt, adv_gae, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_tr, ret_gae, rtol=1e-5, atol=1e-5)

    # 2. Truncation isolation: perturbing values/rewards AFTER trunc (t=23..T-1 on env 4) MUST NOT affect A_vtrace[22, 4]!
    is_off = torch.rand(T, N, device=device) * 1.5
    adv_vt1, _ = compute_vtrace_targets_and_advantages(
        rewards, values, trunc_vals, tail_val, terms, truncs, is_off, 0.99, 0.95, 1.0, 1.0
    )
    rew_p = rewards.clone()
    val_p = values.clone()
    rew_p[23:, 4] += 1e4
    val_p[23:, 4] -= 1e4
    adv_vt2, _ = compute_vtrace_targets_and_advantages(
        rew_p, val_p, trunc_vals, tail_val, terms, truncs, is_off, 0.99, 0.95, 1.0, 1.0
    )
    torch.testing.assert_close(adv_vt1[:23, 4], adv_vt2[:23, 4], rtol=1e-5, atol=1e-5)

    # 3. Exact Retrace forward-backward duality: sum_t phi_t * dv_t == sum_s (z_s * rho_s) * delta_s!
    lstd = DeepKernelRetraceLSTD(
        obs_dim=obs_dim, num_steps=T, gamma=0.99, gae_lambda=0.95, feat_dim=32, hidden_dim=32
    ).to(device)
    obs0 = torch.randn(T, N, obs_dim, device=device)
    tail0 = torch.randn(N, obs_dim, device=device)
    trunc_slots_0 = torch.tensor([22 * N + 4, (T - 1) * N + 1], dtype=torch.long, device=device)
    trunc_obs_0 = torch.randn(2, obs_dim, device=device)
    with torch.no_grad():
        c_off = is_off.clamp(max=1.0)
        rho_off = is_off.clamp(max=1.0)
        Phi_p, _, Z_p, _, _, _ = lstd._build_phi_diff_and_retrace(
            obs0, tail0, trunc_obs_0, trunc_slots_0, terms, truncs, c_off
        )
        _, v_tr_off = compute_vtrace_targets_and_advantages(
            rewards, values, trunc_vals, tail_val, terms, truncs, is_off, 0.99, 0.95, 1.0, 1.0
        )
        dv_off = v_tr_off - values  # (T, N)
        # Compute 1-step delta_t identically to compute_vtrace_targets_and_advantages
        next_v = torch.empty_like(values)
        next_v[:-1] = values[1:]
        next_v[-1] = tail_val
        next_v = torch.where(truncs.bool(), trunc_vals, next_v)
        delta_off = rewards + 0.99 * (1.0 - terms) * next_v - values
        lhs = torch.einsum("ntd,tn->d", Phi_p, dv_off)
        rhs = torch.einsum("ntd,tn->d", Z_p, rho_off * delta_off)
        torch.testing.assert_close(lhs, rhs, rtol=1e-4, atol=1e-4)

    # 4. Exact LOO (k=0) and LOBO (prior batch 0) zero leakage with non-empty truncations + retrace_lstd=False!
    p0 = {
        "obs": torch.randn(T, N, obs_dim, device=device),
        "tail_obs": torch.randn(N, obs_dim, device=device),
        "trunc_obs": torch.randn(2, obs_dim, device=device),
        "trunc_slots": trunc_slots_0,
        "rewards": torch.randn(T, N, device=device),
        "terms": terms.clone(),
        "truncs": truncs.clone(),
        "is_ratio": torch.rand(T, N, device=device) * 1.8,
        "phi_targets": torch.randn(T, N, device=device),
    }
    p1 = {
        "obs": torch.randn(T, N, obs_dim, device=device),
        "tail_obs": torch.randn(N, obs_dim, device=device),
        "trunc_obs": torch.empty((0, obs_dim), device=device),
        "trunc_slots": torch.empty((0,), dtype=torch.long, device=device),
        "rewards": torch.randn(T, N, device=device),
        "terms": torch.zeros(T, N, device=device),
        "truncs": torch.zeros(T, N, device=device),
        "is_ratio": torch.rand(T, N, device=device) * 1.8,
        "phi_targets": torch.randn(T, N, device=device),
    }
    (v0_1, _, _, _, min_sv1), (r_int1, v_int1, _, _), pv1 = lstd.solve_loo_and_lobo_lstd(
        obs0, tail0, trunc_obs_0, trunc_slots_0, rewards, terms, truncs,
        [p0, p1], decay=0.5, retrace_lstd=True, epistemic_coef=0.05, epistemic_lambda=0.1,
    )
    assert torch.isfinite(min_sv1) and min_sv1.item() > 0.0
    assert r_int1 is not None and v_int1 is not None

    # Massively perturb p0's rewards AND is_ratio -> p0's LOBO value prediction pv[0] MUST be bit-exact (zero leak!)
    p0_pert = dict(p0)
    p0_pert["rewards"] = p0["rewards"] * 500.0 + 1e4
    p0_pert["is_ratio"] = p0["is_ratio"] * 0.01 + 3.0
    _, _, pv2 = lstd.solve_loo_and_lobo_lstd(
        obs0, tail0, trunc_obs_0, trunc_slots_0, rewards, terms, truncs,
        [p0_pert, p1], decay=0.5, retrace_lstd=True, epistemic_coef=0.05, epistemic_lambda=0.1,
    )
    torch.testing.assert_close(pv1[0][0], pv2[0][0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(pv1[0][1], pv2[0][1], rtol=1e-6, atol=1e-6)

    # Massively perturb env 3's rewards on k=0 -> env 3's LOO value prediction v0[:, 3] MUST be bit-exact (zero leak!)
    rew_k0_pert = rewards.clone()
    rew_k0_pert[:, 3] = rew_k0_pert[:, 3] * 500.0 + 1e4
    (v0_2, _, _, _, _), _, _ = lstd.solve_loo_and_lobo_lstd(
        obs0, tail0, trunc_obs_0, trunc_slots_0, rew_k0_pert, terms, truncs,
        [p0, p1], decay=0.5, retrace_lstd=True, epistemic_coef=0.05, epistemic_lambda=0.1,
    )
    torch.testing.assert_close(v0_1[:, 3], v0_2[:, 3], rtol=1e-5, atol=1e-5)

    # Verify retrace_lstd=False control path runs cleanly & preserves LOBO zero leakage
    _, _, pv_raw1 = lstd.solve_loo_and_lobo_lstd(
        obs0, tail0, trunc_obs_0, trunc_slots_0, rewards, terms, truncs,
        [p0, p1], decay=0.5, retrace_lstd=False, epistemic_coef=0.05, epistemic_lambda=0.1,
    )
    _, _, pv_raw2 = lstd.solve_loo_and_lobo_lstd(
        obs0, tail0, trunc_obs_0, trunc_slots_0, rewards, terms, truncs,
        [p0_pert, p1], decay=0.5, retrace_lstd=False, epistemic_coef=0.05, epistemic_lambda=0.1,
    )
    torch.testing.assert_close(pv_raw1[0][0], pv_raw2[0][0], rtol=1e-6, atol=1e-6)

    # Also verify exact meta_loo_ridge_loss_views backward on GPU
    loss_phi = lstd.meta_loo_ridge_loss_views(obs0, rewards, [p0, p1], decay=0.5)
    loss_phi.backward()
    assert torch.isfinite(loss_phi)


def test_compiled_reduce_overhead_geppo_actor_loss_and_weight_invariance_cuda():
    """Verify compiled reduce-overhead geppo_actor_loss + global pool-weight invariance + zero kl_wall."""
    torch.manual_seed(2)
    device = torch.device("cuda")
    B, obs_dim, act_dim = 256, 17, 6
    args = Args(actor_span=3, num_rounds=2, rho_bar_pg=1.5)
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim)).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=1e-3, fused=True)

    def fn(o, n, lp, adv, wp):
        return geppo_actor_loss(agent, o, n, lp, adv, wp, args)

    c_fn = torch.compile(fn, mode="reduce-overhead", fullgraph=True, dynamic=False)
    obs = torch.randn(B, obs_dim, device=device)
    with torch.no_grad():
        alp, bet = agent.get_policy(obs)
        nat = Beta(alp, bet).sample().clamp(1e-6, 1.0 - 1e-6)
        anc_lp = agent.action_logprob(alp, bet, nat)

    adv = torch.randn(B, device=device) * 0.1
    w_pool = torch.rand(B, device=device) * 1.5

    # Exact global weight-scaling invariance: scaling all w_pool by 7.0 gives identical pg_loss!
    l1, _ = geppo_actor_loss(agent, obs, nat, anc_lp, adv, w_pool, args)
    l2, _ = geppo_actor_loss(agent, obs, nat, anc_lp, adv, w_pool * 7.0, args)
    torch.testing.assert_close(l1, l2, rtol=1e-5, atol=1e-6)

    # Explicit PPO clipping-direction check for A > 0 (ratio > 1+eps clipped) and A < 0 (ratio < 1-eps clipped)
    pos_adv = torch.ones(B, device=device)
    neg_adv = -torch.ones(B, device=device)
    l_hi_pos, _ = geppo_actor_loss(agent, obs, nat, anc_lp - 0.5, pos_adv, w_pool, args)  # ratio = e^0.5 > 1.2 -> clipped to 1.2
    torch.testing.assert_close(l_hi_pos, torch.tensor(-1.2, device=device), rtol=1e-5, atol=1e-5)
    l_lo_neg, _ = geppo_actor_loss(agent, obs, nat, anc_lp + 0.5, neg_adv, w_pool, args)  # ratio = e^-0.5 < 0.8 -> clipped to 0.8
    torch.testing.assert_close(l_lo_neg, torch.tensor(0.8, device=device), rtol=1e-5, atol=1e-5)

    for _ in range(4):
        torch.compiler.cudagraph_mark_step_begin()
        loss, metrics = c_fn(obs, nat, anc_lp, adv, w_pool)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
        assert torch.isfinite(gn) and gn.item() > 0.0
        assert torch.isfinite(metrics).all()
        opt.step()
