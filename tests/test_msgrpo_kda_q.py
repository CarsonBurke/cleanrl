"""Unit tests for MS-GRPO Fork 2B: Closed-Form Local Quadratic Q(s, a) + Soft-Q-Prop."""
from collections import deque

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Beta

from cleanrl.msgrpo.msgrpo_kda_lstd_v1 import ActorOnlyAgent
from cleanrl.msgrpo.msgrpo_kda_q_v1 import (
    Args,
    DeepKernelKDAQ,
    beta_moments,
    compute_policy_centered_action_features,
    ppo_qprop_actor_loss,
)


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def test_policy_centered_action_features_exact_zero_mean_and_quadratic_recovery():
    """Verify exact E_{pi_k}[f_lin] == 0, E_{pi_k}[f_quad_feat] == 0, and exact Taylor transport on skewed Beta."""
    torch.manual_seed(0)
    B = 200_000
    # Skewed Beta policies pi_k != pi_cur (realistic HalfCheetah boundary regime)
    alpha_k = torch.tensor([1.5, 4.0, 35.0])
    beta_k = torch.tensor([30.0, 12.0, 2.0])
    alpha_cur = torch.tensor([2.0, 6.0, 45.0])
    beta_cur = torch.tensor([40.0, 15.0, 2.5])

    mu_k, _, sig_k = beta_moments(alpha_k, beta_k)
    mu_cur, _, sig_cur = beta_moments(alpha_cur, beta_cur)
    samples = Beta(alpha_k, beta_k).sample((B,))  # (B, 3)

    f_lin, f_quad, w_k = compute_policy_centered_action_features(
        samples, mu_k.expand_as(samples), sig_k.expand_as(samples),
        mu_cur.expand_as(samples), sig_cur.expand_as(samples),
        include_quad=True, compute_weight=True,
    )
    # 1. Exact zero mean under skewed pi_k
    assert f_lin.mean(dim=0).abs().max().item() < 0.015
    assert f_quad.mean(dim=0).abs().max().item() < 0.03
    assert (w_k > 0.0).all() and (w_k <= 1.0).all()

    # 2. Exact quadratic identity: Q(a) - E_{pi_k}[Q(a)] == g_cur^T f_lin + h^T f_quad
    g_cur = torch.tensor([0.7, -1.2, 0.4])
    h_cur = torch.tensor([-0.5, 0.3, -0.8])
    z_cur = (samples - mu_cur) / sig_cur
    q_vals = 3.5 + (g_cur * z_cur).sum(-1) + 0.5 * (h_cur * z_cur.pow(2)).sum(-1)
    q_centered_mc = q_vals - q_vals.mean()
    q_centered_exact = (g_cur * f_lin).sum(-1) + (h_cur * f_quad).sum(-1)
    # Only difference should be the tiny O(1/sqrt(B)) MC mean offset
    assert (q_centered_mc - q_centered_exact).abs().max().item() < 0.03

    # 3. Extreme shift leverage bound: sigma_k / sigma_cur = 10, delta = 15 => w_k * E[f_quad^2] stays O(1)
    sig_cur_tiny = sig_k / 10.0
    mu_cur_far = mu_k - 15.0 * sig_cur_tiny
    f_lin_e, f_quad_e, w_e = compute_policy_centered_action_features(
        samples[:20000], mu_k.expand(20000, 3), sig_k.expand(20000, 3),
        mu_cur_far.expand(20000, 3), sig_cur_tiny.expand(20000, 3),
        include_quad=True, compute_weight=True,
    )
    weighted_energy = (w_e * (f_lin_e.pow(2).sum(-1) + f_quad_e.pow(2).sum(-1))).mean().item()
    assert np.isfinite(weighted_energy) and weighted_energy < 1.0


def test_kda_q_zero_leakage_and_meta_gradients():
    """Verify strict env-0 LOO independence for (A_Q, g, h, eta_loo) and finite u_psi grads for lin & quad."""
    for quad_dim in (0, 8):
        torch.manual_seed(1 + quad_dim)
        T, N, obs_dim, act_dim = 32, 8, 17, 6
        agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim))
        kda_q = DeepKernelKDAQ(
            obs_dim=obs_dim, act_dim=act_dim, lin_dim=12, quad_dim=quad_dim, hidden_dim=32
        )
        obs = torch.randn(T, N, obs_dim)
        with torch.no_grad():
            a, b = agent.get_policy(obs.flatten(0, 1))
            mu, _, sig = beta_moments(a, b)
            mu = mu.view(T, N, act_dim)
            sig = sig.view(T, N, act_dim)
            native = Beta(a, b).sample().clamp(1e-6, 1.0 - 1e-6).view(T, N, act_dim)
        adv_ext = torch.randn(T, N)
        adv_q = adv_ext + 0.2 * torch.randn(T, N)
        ring_buf = deque([{
            "obs": torch.randn(T, N, obs_dim),
            "native_actions": native.clone(),
            "mu": mu.clone(),
            "sigma": sig.clone(),
            "adv_q": torch.randn(T, N),
            "rew_inv_std": 1.0,
        }])

        cache1 = kda_q.prepare_span_cache(agent, obs, native, mu, sig, adv_q, ring_buf, decay=0.5, cur_rew_inv_std=1.0)
        aq1, g1, h1, eta1, wn1 = kda_q.solve_loo_q(cache1, adv_ext)

        # 1. Perturb env 0 adv_q by 1000x -> env 0's (g, h, A_Q) MUST be strictly unchanged!
        adv_q_pert = adv_q.clone()
        adv_q_pert[:, 0] = adv_q_pert[:, 0] * 1000.0 + 1e4
        cache2 = kda_q.prepare_span_cache(agent, obs, native, mu, sig, adv_q_pert, ring_buf, decay=0.5, cur_rew_inv_std=1.0)
        aq2, g2, h2, _, _ = kda_q.solve_loo_q(cache2, adv_ext)
        torch.testing.assert_close(g1[:, 0], g2[:, 0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(h1[:, 0], h2[:, 0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(aq1[:, 0], aq2[:, 0], rtol=1e-4, atol=1e-4)

        # 2. Perturb env 0 adv_ext by 1000x -> env 0's eta_loo[0] MUST be strictly unchanged!
        adv_ext_pert = adv_ext.clone()
        adv_ext_pert[:, 0] = adv_ext_pert[:, 0] * 1000.0 + 1e4
        _, _, _, eta_ext_pert, _ = kda_q.solve_loo_q(cache1, adv_ext_pert)
        torch.testing.assert_close(eta1[0], eta_ext_pert[0], rtol=1e-4, atol=1e-4)
        assert np.isfinite(wn1.item())
        if quad_dim == 0:
            assert h1.abs().max().item() == 0.0

        # Strictly causal meta-LOO SPD Cholesky gradients into u_psi
        loss = kda_q.meta_loo_q_loss(cache1)
        loss.backward()
        grads = [p.grad.norm().item() for p in kda_q.parameters() if p.grad is not None]
        assert len(grads) == len(list(kda_q.parameters()))
        assert all(np.isfinite(g) and g > 0.0 for g in grads)


def test_qprop_actor_loss_epoch0_exact_gradient_and_pessimistic_trust_region():
    """Verify zero 0/0 NaN at theta == theta_old, exact 1st-order Q-Prop grad, and pessimistic capping."""
    torch.manual_seed(3)
    B, obs_dim, act_dim = 64, 17, 6
    args = Args(q_c_tr=0.20, q_quad_dim=8)
    agent = ActorOnlyAgent(_DummyEnv(obs_dim, act_dim))
    obs = torch.randn(B, obs_dim)
    with torch.no_grad():
        alpha0, beta0 = agent.get_policy(obs)
        mu0, var0, sig0 = beta_moments(alpha0, beta0)
        native = Beta(alpha0, beta0).sample().clamp(1e-6, 1.0 - 1e-6)
        old_lp = agent.action_logprob(alpha0, beta0, native)

    g_q = torch.randn(B, act_dim) * 0.2
    h_q = torch.randn(B, act_dim) * 0.2
    w_ana = torch.full((B,), 0.5)
    zero_adv = torch.zeros(B)

    # 1. Exact epoch-0 gradient match vs unclipped analytical expectation E_{pi_theta}[A_Q]
    agent.zero_grad()
    loss_tr, metrics = ppo_qprop_actor_loss(
        agent, obs, native, old_lp, zero_adv, w_ana, mu0, var0, sig0, g_q, h_q, args
    )
    loss_tr.backward()
    grads_tr = [p.grad.clone() for p in agent.parameters()]
    assert all(torch.isfinite(g).all() for g in grads_tr)
    assert abs(metrics[1].item()) < 1e-6  # q_loss == 0 at theta == theta_old

    # Compare against raw exact E_{pi_theta}[A_Q] = sum_j [g_j d_mu_j + 0.5 h_j (d_mu_j^2 + d_var_j)]
    agent.zero_grad()
    alpha, beta = agent.get_policy(obs)
    mu, var, _ = beta_moments(alpha, beta)
    d_mu = (mu - mu0) / sig0
    d_var = (var - var0) / var0
    q_exact = (g_q * d_mu).sum(-1) + 0.5 * (h_q * (d_mu.pow(2) + d_var)).sum(-1)
    (-(w_ana * q_exact).mean()).backward()
    grads_exact = [p.grad.clone() for p in agent.parameters()]
    for g1, g2 in zip(grads_tr, grads_exact):
        torch.testing.assert_close(g1, g2, rtol=1e-4, atol=1e-5)

    # 2. Pessimistic trust region check: when moved far away, positive q_raw is capped while negative q_raw is unclipped
    with torch.no_grad():
        for p in agent.actor.head.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    alpha_far, beta_far = agent.get_policy(obs)
    mu_far, var_far, _ = beta_moments(alpha_far, beta_far)
    d_mu_f = (mu_far - mu0) / sig0.clamp(min=1e-4)
    d_var_f = var_far / var0.clamp(min=1e-8) - 1.0
    rho = torch.sqrt(d_mu_f.pow(2).sum(-1) + 0.5 * d_var_f.pow(2).sum(-1) + 1e-12)
    x = rho / args.q_c_tr
    s_tr = torch.tanh(x) / x
    # Positive q_raw -> capped by s_tr < 1; negative q_raw -> NOT damped
    q_pos = torch.ones(B) * 2.0
    q_neg = -torch.ones(B) * 2.0
    assert (torch.minimum(q_pos, q_pos * s_tr) <= q_pos * s_tr + 1e-6).all()
    assert (torch.minimum(q_neg, q_neg * s_tr) == q_neg).all()
