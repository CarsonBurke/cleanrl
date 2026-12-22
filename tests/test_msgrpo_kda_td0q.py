"""Unit tests for MS-GRPO Fork 2B-TD0: Strictly On-Policy Nonlinear Dueling TD(0) Q + Pathwise dQ/da."""
from collections import deque

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Beta

from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import ActorOnlyAgent
from cleanrl.msgrpo.msgrpo_kda_q_v1 import beta_moments
from cleanrl.msgrpo.msgrpo_kda_td0q_v1 import (
    Args,
    DeepKernelDuelingTD0Q,
    DeepKernelKDALSTDWithTD0,
    beta_kl_closed,
    ppo_td0q_actor_loss,
)


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def _synthetic_td0_pack(delta_tn: torch.Tensor):
    """Wrap synthetic delta_tn as a td0_pack with zero V_LSTD subtraction (r = delta, Phi_diff = 0)."""
    T, N = delta_tn.shape
    device = delta_tn.device
    return (
        delta_tn,
        delta_tn.transpose(0, 1).contiguous(),
        torch.zeros((N, T, 1), device=device),
        torch.zeros((N, 1), device=device),
        torch.zeros((1,), device=device),
        [],
        [],
        [],
    )


def test_td0q_zero_leakage_action_scale_invariance_and_nonlinear_recovery():
    """Verify: (1) strict env-0 LOO independence, (2) O(1) G_aa at tiny sigma=0.015, (3) nonlinear recovery, (4) Schur GP-LCB."""
    torch.manual_seed(0)
    T, N, obs_dim, act_dim = 48, 8, 17, 6
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim))
    kda_q = DeepKernelDuelingTD0Q(
        obs_dim=obs_dim, act_dim=act_dim, state_dim=24, act_feat_dim=48, hidden_dim=64, mc_center=6
    )
    obs = torch.randn(T, N, obs_dim)
    # Realistic late-training narrow Beta policy: alpha = beta = 555 -> mu = 0.5, sigma = 0.015!
    alpha_cur = torch.full((T, N, act_dim), 555.0)
    beta_cur = torch.full((T, N, act_dim), 555.0)
    mu_cur, _, sig_cur = beta_moments(alpha_cur, beta_cur)
    native = Beta(alpha_cur, beta_cur).sample().clamp(1e-4, 1.0 - 1e-4)

    # Nonlinear synthetic TD(0) residual: state bias f_s(s) + quadratic torque penalty + cross-joint coupling
    z = (native - mu_cur) / sig_cur
    f_state = 0.3 * torch.sin(obs[..., 0]) + 0.2 * obs[..., 1]
    f_action = -0.05 * z.pow(2).sum(dim=-1) + 0.08 * z[..., 0] * z[..., 1] + 0.1 * obs[..., 2] * z[..., 3]
    delta = f_state + f_action

    # 1. Action-scale invariance & strict env-0 LOO independence
    cache1 = kda_q.prepare_td0_cache(
        agent, obs, native, alpha_cur, beta_cur, mu_cur, sig_cur,
        _synthetic_td0_pack(delta), deque(), decay=0.5,
    )
    w1, _, _, _, _, rms_a, full_pack = kda_q._encode_and_solve(cache1, need_full=True)
    _, _, L_aa, _, psi_a_c = full_pack
    assert abs(psi_a_c.pow(2).mean().item() - 1.0) < 1e-2
    assert rms_a.item() > 0.05

    delta_pert = delta.clone()
    delta_pert[:, 0] = delta_pert[:, 0] * 1000.0 + 1e4
    cache2 = dict(cache1)
    cache2["delta_cur"] = delta_pert
    cache2["r_cur_n"] = delta_pert.transpose(0, 1).contiguous()
    w2, _, _, _, _, _, _ = kda_q._encode_and_solve(cache2, need_full=False)
    torch.testing.assert_close(w1[0], w2[0], rtol=1e-4, atol=1e-4)

    # 2. Exact Schur-complement numerical identity: ||L_aa^{-1} psi||_2^2 == psi^T [A_full^{-1}]_{aa} psi
    with torch.no_grad():
        phi_s_c = kda_q.encode_state(obs)
        phi_c = torch.cat((phi_s_c, psi_a_c), dim=-1).reshape(-1, kda_q.total_dim)
        A_full_ref = kda_q.reg_mat + (phi_c.T @ phi_c) / float(T * N)
        A_inv_aa = torch.linalg.inv(A_full_ref)[kda_q.state_dim :, kda_q.state_dim :]
        eye_a = torch.eye(kda_q.act_feat_dim)
        L_aa_inv = torch.linalg.solve_triangular(L_aa, eye_a, upper=False)
        psi_sample = psi_a_c.reshape(-1, kda_q.act_feat_dim)[:32]
        quad_chol = (psi_sample @ L_aa_inv.T).pow(2).sum(dim=-1)
        quad_ref = torch.einsum("bi,ij,bj->b", psi_sample, A_inv_aa, psi_sample)
        torch.testing.assert_close(quad_chol, quad_ref, rtol=1e-4, atol=1e-5)

    # 3. Nonlinear dueling recovery after short causal optimization
    opt = torch.optim.Adam(kda_q.parameters(), lr=3e-3)
    for _ in range(30):
        loss = kda_q.meta_loo_td0_loss(cache1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    diag = kda_q.eval_causal_loo(cache1, delta)
    assert diag["r2_state"].item() > 0.35
    assert diag["r2_action"].item() > 0.45, f"expected nonlinear recovery, got r2_action={diag['r2_action'].item()}"

    # 4. Schur-complement GP-LCB OOD wall: OOD actions have strictly larger sigma_Q, ID actions have ~0 OOD hinge
    w_a, L_aa_inv, rms_f, lcb_sc, tau_id, phi_mu_anc, sig_id_mean = kda_q.solve_full_for_actor(
        cache1, diag["mse_resid"]
    )
    assert np.isfinite(sig_id_mean.item()) and sig_id_mean.item() < 0.05  # properly 1/sqrt(N_eff) scaled!
    obs_f = obs.flatten(0, 1)
    mu_f = mu_cur.flatten(0, 1)
    sig_f = sig_cur.flatten(0, 1)
    a_id = mu_f.unsqueeze(0)
    a_ood = (mu_f + 10.0 * sig_f).clamp(1e-4, 1.0 - 1e-4).unsqueeze(0)
    _, ood_id = kda_q.eval_pathwise_q_lcb(
        obs_f, a_id, mu_f, sig_f, phi_mu_anc, w_a, L_aa_inv, rms_f, lcb_sc, tau_id, c_lcb=1.0
    )
    _, ood_far = kda_q.eval_pathwise_q_lcb(
        obs_f, a_ood, mu_f, sig_f, phi_mu_anc, w_a, L_aa_inv, rms_f, lcb_sc, tau_id, c_lcb=1.0
    )
    assert ood_id.mean().item() < 0.1 * ood_far.mean().item()
    assert ood_far.mean().item() > 0.0


def test_td0q_partial_r2_no_false_positive_on_pure_state_target():
    """Pure state-only target delta = f(s) must produce exact causal partial LOO r2_action <= 0 on unseen batch."""
    torch.manual_seed(7)
    T, N, obs_dim, act_dim = 48, 8, 17, 6
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim))
    kda_q = DeepKernelDuelingTD0Q(
        obs_dim=obs_dim, act_dim=act_dim, state_dim=24, act_feat_dim=48, hidden_dim=64, mc_center=6
    )

    def make_batch():
        obs = torch.randn(T, N, obs_dim)
        alpha_cur = torch.full((T, N, act_dim), 50.0)
        beta_cur = torch.full((T, N, act_dim), 50.0)
        mu_cur, _, sig_cur = beta_moments(alpha_cur, beta_cur)
        native = Beta(alpha_cur, beta_cur).sample().clamp(1e-4, 1.0 - 1e-4)
        delta_state_only = 0.5 * torch.sin(obs[..., 0]) - 0.3 * obs[..., 1] + 0.1 * obs[..., 2].pow(2)
        cache = kda_q.prepare_td0_cache(
            agent, obs, native, alpha_cur, beta_cur, mu_cur, sig_cur,
            _synthetic_td0_pack(delta_state_only), deque(), decay=0.5,
        )
        return cache, delta_state_only

    cache_train, _ = make_batch()
    cache_eval, delta_eval = make_batch()

    # Before training (unseen batch): partial r2_action <= 0
    diag0 = kda_q.eval_causal_loo(cache_eval, delta_eval)
    assert diag0["r2_action"].item() <= 0.02

    # After training on cache_train, strictly causal evaluation on UNSEEN cache_eval must STILL have r2_action <= 0!
    opt = torch.optim.Adam(kda_q.parameters(), lr=3e-3)
    for _ in range(15):
        loss = kda_q.meta_loo_td0_loss(cache_train)
        opt.zero_grad()
        loss.backward()
        opt.step()
    diag = kda_q.eval_causal_loo(cache_eval, delta_eval)
    assert diag["r2_state"].item() > 0.50
    assert diag["r2_action"].item() <= 0.02, f"false-positive partial r2_action={diag['r2_action'].item()}"


def test_lstd_td0_residual_exact_identity_and_ring_buf_zero_leakage():
    """Verify exact TD(0) residual identity AND strict env-0 zero leakage even with non-empty ring_buf."""
    torch.manual_seed(1)
    T, N, obs_dim, act_dim = 24, 6, 11, 4
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim))
    lstd = DeepKernelKDALSTDWithTD0(
        obs_dim=obs_dim, num_steps=T, gamma=0.99, gae_lambda=0.95, feat_dim=32, hidden_dim=32
    )
    kda_q = DeepKernelDuelingTD0Q(
        obs_dim=obs_dim, act_dim=act_dim, state_dim=16, act_feat_dim=24, hidden_dim=32, mc_center=4
    )
    obs = torch.randn(T, N, obs_dim)
    tail_obs = torch.randn(N, obs_dim)
    terms = torch.zeros(T, N)
    truncs = torch.zeros(T, N)
    terms[8, 1] = 1.0
    truncs[14, 2] = 1.0
    trunc_slots = torch.tensor([14 * N + 2], dtype=torch.long)
    trunc_obs = torch.randn(1, obs_dim)
    rewards = torch.randn(T, N)

    # 1. Exact TD(0) residual identity on current batch
    (vals, trunc_vals, tail_val, _, _), _, td0_pack = lstd.solve_loo_lstd_and_td0(
        obs, tail_obs, trunc_obs, trunc_slots, rewards, terms, truncs, deque(), decay=0.5, cur_rew_inv_std=1.0
    )
    delta_cur = td0_pack[0]
    next_vals = torch.empty_like(vals)
    next_vals[:-1] = vals[1:]
    next_vals[-1] = tail_val
    next_vals = torch.where(truncs.bool(), trunc_vals, next_vals)
    expected_delta = rewards + 0.99 * (1.0 - terms) * next_vals - vals
    torch.testing.assert_close(delta_cur, expected_delta, rtol=1e-5, atol=1e-5)

    # 2. Non-empty ring_buf zero env-0 leakage across BOTH V_LSTD prior+current targets AND KDA-TD0Q LOO solve!
    ring_buf = deque([
        {
            "obs": torch.randn(T, N, obs_dim),
            "tail_obs": torch.randn(N, obs_dim),
            "trunc_obs": torch.empty((0, obs_dim)),
            "trunc_slots": torch.empty((0,), dtype=torch.long),
            "rewards": torch.randn(T, N),
            "terms": torch.zeros(T, N),
            "truncs": torch.zeros(T, N),
            "native_actions": torch.rand(T, N, act_dim).clamp(0.1, 0.9),
            "rew_inv_std": 0.75,
        }
    ])
    alpha_cur = torch.full((T, N, act_dim), 12.0)
    beta_cur = torch.full((T, N, act_dim), 12.0)
    mu_cur, _, sig_cur = beta_moments(alpha_cur, beta_cur)
    native = Beta(alpha_cur, beta_cur).sample().clamp(1e-4, 1.0 - 1e-4)

    _, _, td0_1 = lstd.solve_loo_lstd_and_td0(
        obs, tail_obs, trunc_obs, trunc_slots, rewards, terms, truncs, ring_buf, decay=0.5, cur_rew_inv_std=1.25
    )
    torch.manual_seed(99)
    cache1 = kda_q.prepare_td0_cache(
        agent, obs, native, alpha_cur, beta_cur, mu_cur, sig_cur, td0_1, ring_buf, decay=0.5
    )
    w1, _, _, _, _, _, _ = kda_q._encode_and_solve(cache1, need_full=False)

    # Massively perturb env 0 rewards in the CURRENT batch -> env 0's LOO Q weights must be BIT-IDENTICAL!
    rewards_pert = rewards.clone()
    rewards_pert[:, 0] = rewards_pert[:, 0] * 500.0 + 1e4
    _, _, td0_2 = lstd.solve_loo_lstd_and_td0(
        obs, tail_obs, trunc_obs, trunc_slots, rewards_pert, terms, truncs, ring_buf, decay=0.5, cur_rew_inv_std=1.25
    )
    torch.manual_seed(99)
    cache2 = kda_q.prepare_td0_cache(
        agent, obs, native, alpha_cur, beta_cur, mu_cur, sig_cur, td0_2, ring_buf, decay=0.5
    )
    w2, _, _, _, _, _, _ = kda_q._encode_and_solve(cache2, need_full=False)
    torch.testing.assert_close(w1[0], w2[0], rtol=1e-4, atol=1e-4)


def test_compiled_reduce_overhead_multistep_and_requires_grad_toggle_cuda():
    """Verify multi-iteration compiled reduce-overhead actor + kda_q requires_grad toggle + Arm 1 (w_path_max=0)."""
    torch.manual_seed(2)
    device = torch.device("cuda")
    T, N, obs_dim, act_dim = 16, 8, 17, 6
    B = T * N
    args = Args(w_path_max=0.35, q_c_lcb=1.0, q_k_act=2, q_state_dim=16, q_act_dim=32, q_hidden=32)
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim)).to(device)
    kda_q = DeepKernelDuelingTD0Q(
        obs_dim=obs_dim, act_dim=act_dim, state_dim=16, act_feat_dim=32, hidden_dim=32, mc_center=4
    ).to(device)
    actor_opt = torch.optim.Adam(agent.parameters(), lr=1e-3, fused=True)
    q_opt = torch.optim.Adam(kda_q.parameters(), lr=1e-3, fused=True)

    obs_tn = torch.randn(T, N, obs_dim, device=device)
    obs = obs_tn.flatten(0, 1)
    delta_tn = torch.randn(T, N, device=device) * 0.1
    adv = torch.randn(B, device=device) * 0.1
    w_path = torch.tensor(0.2, device=device)
    kl_sc = torch.tensor(50.0, device=device)

    def fn(o, n, lp, ad, ao, bo, mo, so, pma, wa, linv, ra, lsc, tid, wp, ksc, asamp):
        return ppo_td0q_actor_loss(
            agent, kda_q, o, n, lp, ad, ao, bo, mo, so, pma, wa, linv, ra, lsc, tid, wp, ksc, asamp, args
        )

    c_fn = torch.compile(fn, mode="reduce-overhead", fullgraph=True, dynamic=False)

    # Simulate 2 full outer iterations with kda_q meta-LOO update + zero_grad(set_to_none=True) + requires_grad toggle
    for _ in range(2):
        with torch.no_grad():
            a_old, b_old = agent.get_policy(obs)
            mu_old, _, sig_old = beta_moments(a_old, b_old)
            native = Beta(a_old, b_old).sample().clamp(1e-5, 1.0 - 1e-5)
            old_lp = agent.action_logprob(a_old, b_old, native)

        q_cache = kda_q.prepare_td0_cache(
            agent, obs_tn, native.view(T, N, act_dim),
            a_old.view(T, N, act_dim), b_old.view(T, N, act_dim),
            mu_old.view(T, N, act_dim), sig_old.view(T, N, act_dim),
            _synthetic_td0_pack(delta_tn), deque(), decay=0.5,
        )
        diag = kda_q.eval_causal_loo(q_cache, adv.view(T, N))
        q_loss = kda_q.meta_loo_td0_loss(q_cache)
        q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        q_opt.step()
        q_opt.zero_grad(set_to_none=True)
        w_a, L_aa_inv, rms_a, lcb_sc, tau_id, phi_mu_anc, _ = kda_q.solve_full_for_actor(
            q_cache, diag["mse_resid"]
        )

        for p in kda_q.parameters():
            p.requires_grad_(False)
        for _ in range(3):
            with torch.no_grad():
                ac, bc = agent.get_policy(obs)
                a_samp = Beta(ac, bc, validate_args=False).sample((args.q_k_act,))
            torch.compiler.cudagraph_mark_step_begin()
            loss, metrics = c_fn(
                obs, native, old_lp, adv, a_old, b_old, mu_old, sig_old,
                phi_mu_anc, w_a, L_aa_inv, rms_a, lcb_sc, tau_id, w_path, kl_sc, a_samp,
            )
            actor_opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            assert torch.isfinite(gn) and gn.item() > 0.0
            assert torch.isfinite(metrics).all()
            assert all(p.grad is None for p in kda_q.parameters())
            actor_opt.step()
        for p in kda_q.parameters():
            p.requires_grad_(True)

    # Arm 1 (w_path_max == 0.0) compiled reduce-overhead check
    args_ctrl = Args(w_path_max=0.0, q_c_lcb=1.0, q_k_act=2, q_state_dim=16, q_act_dim=32, q_hidden=32)

    def fn_ctrl(o, n, lp, ad, ao, bo, mo, so, pma, wa, linv, ra, lsc, tid, wp, ksc, asamp):
        return ppo_td0q_actor_loss(
            agent, kda_q, o, n, lp, ad, ao, bo, mo, so, pma, wa, linv, ra, lsc, tid, wp, ksc, asamp, args_ctrl
        )

    c_ctrl = torch.compile(fn_ctrl, mode="reduce-overhead", fullgraph=True, dynamic=False)
    dummy_asamp = torch.empty((args_ctrl.q_k_act, B, act_dim), device=device)
    for _ in range(2):
        torch.compiler.cudagraph_mark_step_begin()
        loss_c, metrics_c = c_ctrl(
            obs, native, old_lp, adv, a_old, b_old, mu_old, sig_old,
            phi_mu_anc, w_a, L_aa_inv, rms_a, lcb_sc, tau_id,
            torch.zeros((), device=device), torch.zeros((), device=device), dummy_asamp,
        )
        actor_opt.zero_grad(set_to_none=True)
        loss_c.backward()
        assert torch.isfinite(metrics_c).all()
        assert metrics_c[1].item() == 0.0
        actor_opt.step()

    # Exact closed-form Beta KL parity at BOTH normal AND late-training large concentration (alpha, beta ~ 2000!)
    with torch.no_grad():
        ac, bc = agent.get_policy(obs)
        ref = torch.distributions.kl_divergence(Beta(ac, bc), Beta(a_old, b_old)).sum(-1)
        got = beta_kl_closed(ac, bc, a_old, b_old)
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)

        a_hi1 = torch.full((32, act_dim), 1800.0, device=device)
        b_hi1 = torch.full((32, act_dim), 2200.0, device=device)
        a_hi2 = torch.full((32, act_dim), 1815.0, device=device)
        b_hi2 = torch.full((32, act_dim), 2190.0, device=device)
        ref_hi = torch.distributions.kl_divergence(Beta(a_hi1.double(), b_hi1.double()), Beta(a_hi2.double(), b_hi2.double())).sum(-1).float()
        got_hi = beta_kl_closed(a_hi1, b_hi1, a_hi2, b_hi2)
        torch.testing.assert_close(got_hi, ref_hi, rtol=1e-4, atol=1e-5)
