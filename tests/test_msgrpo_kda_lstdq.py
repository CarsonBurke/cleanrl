"""Unit tests for MS-GRPO Fork 2D: Batch-History Deep Expected-SARSA LSTDQ + All-Actions Beta PPO."""
from collections import deque

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Beta

from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import ActorOnlyAgent
from cleanrl.msgrpo.msgrpo_kda_lstdq_v1 import (
    Args,
    DeepKernelLSTDQ,
    ppo_all_actions_actor_loss,
)
from cleanrl.msgrpo.msgrpo_kda_q_v1 import beta_moments


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def test_lstdq_zero_leakage_dc_invariance_ucb_and_rloo_centering():
    """Verify: (1) DC recovery for trace_k0=0.95 & 0.0 (with ring_buf), (2) strict env-0 LOO, (3) UCB V_int, (4) RLOO."""
    torch.manual_seed(0)
    T, N, obs_dim, act_dim = 32, 8, 11, 4
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim))

    obs = torch.randn(T, N, obs_dim)
    tail_obs = torch.randn(N, obs_dim)
    terms = torch.zeros(T, N)
    truncs = torch.zeros(T, N)
    trunc_slots = torch.tensor([10 * N + 2], dtype=torch.long)
    truncs[10, 2] = 1.0
    trunc_obs = torch.randn(1, obs_dim)
    alpha = torch.full((T, N, act_dim), 20.0)
    beta = torch.full((T, N, act_dim), 20.0)
    mu, _, sig = beta_moments(alpha, beta)
    native = Beta(alpha, beta).sample().clamp(1e-6, 1.0 - 1e-6)
    r_const = torch.ones(T, N)

    ring_const = deque([
        {
            "obs": torch.randn(T, N, obs_dim),
            "tail_obs": torch.randn(N, obs_dim),
            "trunc_obs": torch.empty((0, obs_dim)),
            "trunc_slots": torch.empty((0,), dtype=torch.long),
            "rewards": torch.ones(T, N),
            "terms": torch.zeros(T, N),
            "truncs": torch.zeros(T, N),
            "native_actions": Beta(alpha, beta).sample().clamp(1e-6, 1.0 - 1e-6),
            "rew_inv_std": 1.0,
        }
    ])

    # 1. Exact DC constant reward r = 1.0 -> V(s) == 100.0 for BOTH trace_k0=0.95 and trace_k0=0.0 (with ring_buf + UCB!)
    for trace_k0 in (0.95, 0.0):
        lstdq = DeepKernelLSTDQ(
            obs_dim=obs_dim, act_dim=act_dim, num_steps=T, gamma=0.99, trace_k0=trace_k0,
            state_dim=32, act_feat_dim=24, state_hidden=32, act_hidden=24, mc_center=16,
        )
        (vals_c, _, _), (r_int, v_int_pack, u_mean, u_std), qp_c = lstdq.solve_loo_lstdq(
            agent, obs, native, alpha, beta, mu, sig, tail_obs, trunc_obs, trunc_slots,
            r_const, terms, truncs, ring_const, decay=0.5, cur_rew_inv_std=1.0,
            epistemic_coef=0.05, epistemic_lambda=0.1,
        )
        assert abs(vals_c.mean().item() - 100.0) < 0.5, f"trace_k0={trace_k0}: DC mean V={vals_c.mean().item()}"
        assert qp_c["min_sv_A"].item() > 0.0
        assert r_int is not None and v_int_pack is not None and torch.isfinite(v_int_pack[0]).all()
        assert u_mean.item() > 0.0 and torch.isfinite(u_std)

    # 2. Strict env-0 LOO independence WITH non-empty ring_buf!
    lstdq = DeepKernelLSTDQ(
        obs_dim=obs_dim, act_dim=act_dim, num_steps=T, gamma=0.99, trace_k0=0.95,
        state_dim=32, act_feat_dim=24, state_hidden=32, act_hidden=24, mc_center=16,
    )
    rewards = torch.randn(T, N)
    torch.manual_seed(42)
    _, _, qp1 = lstdq.solve_loo_lstdq(
        agent, obs, native, alpha, beta, mu, sig, tail_obs, trunc_obs, trunc_slots,
        rewards, terms, truncs, ring_const, decay=0.5, cur_rew_inv_std=1.2,
    )
    rewards_pert = rewards.clone()
    rewards_pert[:, 0] = rewards_pert[:, 0] * 500.0 + 1e4
    torch.manual_seed(42)
    _, _, qp2 = lstdq.solve_loo_lstdq(
        agent, obs, native, alpha, beta, mu, sig, tail_obs, trunc_obs, trunc_slots,
        rewards_pert, terms, truncs, ring_const, decay=0.5, cur_rew_inv_std=1.2,
    )
    torch.testing.assert_close(qp1["w_s_loo"][0], qp2["w_s_loo"][0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(qp1["w_a_loo"][0], qp2["w_a_loo"][0], rtol=1e-4, atol=1e-4)

    # 3. Exact All-Actions RLOO centering: sum_k A_k == 0 per state!
    a_k, adv_k = lstdq.sample_all_actions_advantages(
        alpha, beta, mu, sig, qp1["w_a_loo"], qp1["hs_cur_tn"], qp1["rms_a"], k_actions=8
    )
    assert a_k.shape == (8, T * N, act_dim)
    assert adv_k.shape == (8, T * N)
    assert adv_k.mean(dim=0).abs().max().item() < 1e-5


def test_lstdq_rep_learning_recovers_action_and_state_with_grad_clip_and_zero_false_positive():
    """Verify standardized rep_loss_step with global clip_grad_norm_(0.5) recovers BOTH V and nonlinear A, and <=0 on state-only."""
    torch.manual_seed(3)
    T, N, obs_dim, act_dim = 128, 8, 17, 6
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim))
    lstdq = DeepKernelLSTDQ(
        obs_dim=obs_dim, act_dim=act_dim, num_steps=T, gamma=0.99, trace_k0=0.0,
        state_dim=32, act_feat_dim=48, state_hidden=64, act_hidden=48, mc_center=16,
    )
    opt = torch.optim.AdamW(lstdq.parameters(), lr=3e-3, weight_decay=1e-4)

    def make_batch(include_action: bool):
        obs = torch.randn(T, N, obs_dim)
        # Narrow late-training Beta (sigma ~ 0.025)
        alpha = torch.full((T, N, act_dim), 200.0)
        beta = torch.full((T, N, act_dim), 200.0)
        mu, _, sig = beta_moments(alpha, beta)
        nat = Beta(alpha, beta).sample().clamp(1e-6, 1.0 - 1e-6)
        z = (nat - mu) / sig
        y_state = 20.0 + 5.0 * torch.sin(obs[..., 0]) - 3.0 * obs[..., 1]  # 100x larger DC + state scale!
        delta_a = (-0.05 * z.pow(2).sum(dim=-1) + 0.1 * obs[..., 2] * z[..., 0]) if include_action else torch.zeros(T, N)
        return obs, nat, alpha, beta, mu, sig, y_state + delta_a, delta_a

    # 1. With 100:1 V/A scale + large DC mean=20 + global clip_grad_norm_(0.5), recovers BOTH V and nonlinear A!
    obs, nat, alp, bet, mu, sig, y_tot, delta_a = make_batch(include_action=True)
    y_f, d_f = y_tot.reshape(-1), delta_a.reshape(-1)
    y_norm = (y_f - y_f.mean()) * torch.rsqrt(y_f.var(unbiased=False) + 1e-6)
    d_norm = d_f * torch.rsqrt(d_f.var(unbiased=False) + 1e-6)
    for _ in range(100):
        a_ref = Beta(alp.flatten(0, 1), bet.flatten(0, 1)).sample((8,)).clamp(1e-6, 1.0 - 1e-6)
        loss = lstdq.rep_loss_step(
            obs.flatten(0, 1), nat.flatten(0, 1), mu.flatten(0, 1), sig.flatten(0, 1),
            a_ref, y_norm, d_norm,
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lstdq.parameters(), 0.5)
        opt.step()

    # Evaluate LOO V recovery on UNSEEN 500:1 V/A batch AND LOO nonlinear A recovery on UNSEEN delta_e!
    obs_e, nat_e, alp_e, bet_e, mu_e, sig_e, y_e, delta_e = make_batch(include_action=True)
    (vals_e, _, _), _, _ = lstdq.solve_loo_lstdq(
        agent, obs_e, nat_e, alp_e, bet_e, mu_e, sig_e,
        torch.randn(N, obs_dim), torch.empty((0, obs_dim)), torch.empty((0,), dtype=torch.long),
        y_e, torch.ones(T, N), torch.zeros(T, N), deque(), decay=0.5, cur_rew_inv_std=1.0,
    )
    ev_v = 1.0 - (y_e - vals_e).var().item() / y_e.var().item()
    assert ev_v > 0.85, f"expected high state V recovery, got ev_v={ev_v}"

    _, _, qp_a = lstdq.solve_loo_lstdq(
        agent, obs_e, nat_e, alp_e, bet_e, mu_e, sig_e,
        torch.randn(N, obs_dim), torch.empty((0, obs_dim)), torch.empty((0,), dtype=torch.long),
        delta_e, torch.ones(T, N), torch.zeros(T, N), deque(), decay=0.5, cur_rew_inv_std=1.0,
    )
    assert qp_a["r2_td0_act"].item() > 0.40, f"expected nonlinear A recovery, got r2_td0_act={qp_a['r2_td0_act'].item()}"

    # 2. Pure state-only target on UNSEEN batch -> r2_td0_act <= 0.02 (zero false positive!)
    obs_s, nat_s, alp_s, bet_s, mu_s, sig_s, y_s, _ = make_batch(include_action=False)
    _, _, qp_s = lstdq.solve_loo_lstdq(
        agent, obs_s, nat_s, alp_s, bet_s, mu_s, sig_s,
        torch.randn(N, obs_dim), torch.empty((0, obs_dim)), torch.empty((0,), dtype=torch.long),
        y_s, torch.ones(T, N), torch.zeros(T, N), deque(), decay=0.5, cur_rew_inv_std=1.0,
    )
    assert qp_s["r2_td0_act"].item() <= 0.02, f"false-positive r2_td0_act={qp_s['r2_td0_act'].item()}"


def test_compiled_reduce_overhead_all_actions_ppo_and_rep_step_cuda():
    """Verify full compiled reduce-overhead All-Actions PPO actor + rep_loss_step on CUDA with zero graph breaks."""
    torch.manual_seed(5)
    device = torch.device("cuda")
    T, N, obs_dim, act_dim, K = 16, 8, 17, 6, 8
    B = T * N
    args = Args(actor_mode="unbiased_cv", k_actions=K, state_dim=32, act_feat_dim=24, state_hidden=32, act_hidden=24)
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim)).to(device)
    lstdq = DeepKernelLSTDQ(
        obs_dim=obs_dim, act_dim=act_dim, num_steps=T, gamma=0.99, trace_k0=0.95,
        state_dim=32, act_feat_dim=24, state_hidden=32, act_hidden=24,
    ).to(device)
    actor_opt = torch.optim.Adam(agent.parameters(), lr=1e-3, fused=True)
    phi_opt = torch.optim.AdamW(lstdq.parameters(), lr=1e-3, fused=True)

    def a_fn(o, n, lp, ar, ak, lpk, advk, ek):
        return ppo_all_actions_actor_loss(agent, o, n, lp, ar, ak, lpk, advk, ek, args)

    def r_fn(o, a, m, s, aref, yn, dn):
        return lstdq.rep_loss_step(o, a, m, s, aref, yn, dn)

    c_a = torch.compile(a_fn, mode="reduce-overhead", fullgraph=True, dynamic=False)
    c_r = torch.compile(r_fn, mode="reduce-overhead", fullgraph=True, dynamic=False)

    obs = torch.randn(B, obs_dim, device=device)
    with torch.no_grad():
        alp, bet = agent.get_policy(obs)
        mu, _, sig = beta_moments(alp, bet)
        nat = Beta(alp, bet).sample().clamp(1e-6, 1.0 - 1e-6)
        old_lp = agent.action_logprob(alp, bet, nat)
        a_k = Beta(alp, bet).sample((K,)).clamp(1e-6, 1.0 - 1e-6)
        old_lp_k = (Beta(alp.unsqueeze(0), bet.unsqueeze(0)).log_prob(a_k) - agent.log_action_scale).sum(-1)

    adv_r = torch.randn(B, device=device) * 0.1
    adv_k = torch.randn(K, B, device=device) * 0.05
    adv_k = adv_k - adv_k.mean(dim=0, keepdim=True)
    eta_k = torch.tensor(0.5, device=device)

    for _ in range(4):
        torch.compiler.cudagraph_mark_step_begin()
        loss, metrics = c_a(obs, nat, old_lp, adv_r, a_k, old_lp_k, adv_k, eta_k)
        actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
        assert torch.isfinite(gn) and gn.item() > 0.0
        assert torch.isfinite(metrics).all()
        actor_opt.step()

    y_mb = torch.randn(B, device=device)
    d_mb = torch.randn(B, device=device)
    for _ in range(4):
        a_ref = Beta(alp, bet).sample((8,)).clamp(1e-6, 1.0 - 1e-6)
        torch.compiler.cudagraph_mark_step_begin()
        rloss = c_r(obs, nat, mu, sig, a_ref, y_mb, d_mb)
        phi_opt.zero_grad(set_to_none=True)
        rloss.backward()
        gn = torch.nn.utils.clip_grad_norm_(lstdq.parameters(), 0.5)
        assert torch.isfinite(gn) and gn.item() > 0.0
        phi_opt.step()
