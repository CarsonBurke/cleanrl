"""Unit tests for Posterior-Risk Riemannian Metric Natural Policy Gradient (v1)."""

import torch

from cleanrl.post_metric.ppo_continuous_action_post_metric_v1 import compute_posterior_metric_blocks


def _make_beta_fisher(alpha: torch.Tensor, beta: torch.Tensor):
    common = -torch.polygamma(1, alpha + beta)
    aa = torch.polygamma(1, alpha) + common
    bb = torch.polygamma(1, beta) + common
    return aa, bb, common


def test_scale_invariance_and_spd():
    torch.manual_seed(0)
    alpha = torch.empty(64, 6, dtype=torch.float64).uniform_(1.2, 80.0)
    beta = torch.empty(64, 6, dtype=torch.float64).uniform_(1.2, 80.0)
    aa, bb, cross = _make_beta_fisher(alpha, beta)
    u_a = torch.randn(64, 6, dtype=torch.float64)
    u_b = torch.randn(64, 6, dtype=torch.float64)
    d_a = torch.randn(64, 6, dtype=torch.float64) * 0.5
    d_b = torch.randn(64, 6, dtype=torch.float64) * 0.5

    m_aa_1, m_bb_1, m_c_1, s1 = compute_posterior_metric_blocks(aa, bb, cross, u_a, u_b, d_a, d_b, kappa=1.5)
    # Scaling Q by 37x scales all gradients by 37x; metric M and Kalman gains must be identical.
    m_aa_2, m_bb_2, m_c_2, s2 = compute_posterior_metric_blocks(
        aa, bb, cross, 37.0 * u_a, 37.0 * u_b, 37.0 * d_a, 37.0 * d_b, kappa=1.5
    )
    assert torch.allclose(m_aa_1, m_aa_2, rtol=1e-12, atol=1e-12)
    assert torch.allclose(m_bb_1, m_bb_2, rtol=1e-12, atol=1e-12)
    assert torch.allclose(m_c_1, m_c_2, rtol=1e-12, atol=1e-12)
    assert torch.allclose(s1["kalman_gain_mean"], s2["kalman_gain_mean"], rtol=1e-12, atol=1e-12)
    assert torch.allclose(s1["epistemic_share"], s2["epistemic_share"], rtol=1e-12, atol=1e-12)

    # Verify strict SPD everywhere (trace > 0, det > 0).
    det = m_aa_1 * m_bb_1 - m_c_1.square()
    assert (m_aa_1 > 0).all() and (m_bb_1 > 0).all() and (det > 0).all()


def test_reparameterization_invariance_and_directional_kalman_shrinkage():
    torch.manual_seed(1)
    # Single 2x2 block under an arbitrary invertible linear coordinate transform T.
    alpha = torch.tensor([[5.0]], dtype=torch.float64)
    beta = torch.tensor([[12.0]], dtype=torch.float64)
    aa, bb, cross = _make_beta_fisher(alpha, beta)
    I = torch.tensor([[aa.item(), cross.item()], [cross.item(), bb.item()]], dtype=torch.float64)
    u_bar = torch.tensor([1.2, -0.7], dtype=torch.float64)
    delta_u = torch.tensor([0.8, 0.4], dtype=torch.float64)
    kappa = 1.0

    m_aa, m_bb, m_c, stats = compute_posterior_metric_blocks(
        aa, bb, cross, u_bar[0:1].unsqueeze(0), u_bar[1:2].unsqueeze(0), delta_u[0:1].unsqueeze(0), delta_u[1:2].unsqueeze(0), kappa=kappa
    )
    M = torch.tensor([[m_aa.item(), m_c.item()], [m_c.item(), m_bb.item()]], dtype=torch.float64)

    # Check Sherman-Morrison directional shrinkage in Fisher inner product:
    # M^{-1} delta_u == K * I^{-1} delta_u, where K = 1 / (1 + kappa * r^2).
    I_inv = torch.linalg.inv(I)
    M_inv = torch.linalg.inv(M)
    K = stats["kalman_gain_mean"].item()
    assert torch.allclose(M_inv @ delta_u, K * (I_inv @ delta_u), rtol=1e-12, atol=1e-12)

    # Construct a cotangent orthogonal to delta_u under I^{-1}: v_orth^T I^{-1} delta_u == 0.
    v_any = torch.tensor([0.3, -1.9], dtype=torch.float64)
    proj = ((v_any @ (I_inv @ delta_u)) / (delta_u @ (I_inv @ delta_u))) * delta_u
    v_orth = v_any - proj
    assert abs((v_orth @ (I_inv @ delta_u)).item()) < 1e-12
    # Orthogonal direction must NOT be shrunk at all!
    assert torch.allclose(M_inv @ v_orth, I_inv @ v_orth, rtol=1e-12, atol=1e-12)

    # Verify reparameterization covariance: under T, I' = T^T I T, u' = T^T u => M' = T^T M T.
    T = torch.tensor([[1.7, -0.4], [0.9, 2.3]], dtype=torch.float64)
    I_t = T.T @ I @ T
    u_t = T.T @ u_bar
    d_t = T.T @ delta_u
    m_aa_t, m_bb_t, m_c_t, stats_t = compute_posterior_metric_blocks(
        I_t[0:1, 0:1], I_t[1:2, 1:2], I_t[0:1, 1:2], u_t[0:1].unsqueeze(0), u_t[1:2].unsqueeze(0), d_t[0:1].unsqueeze(0), d_t[1:2].unsqueeze(0), kappa=kappa
    )
    M_t = torch.tensor([[m_aa_t.item(), m_c_t.item()], [m_c_t.item(), m_bb_t.item()]], dtype=torch.float64)
    assert torch.allclose(M_t, T.T @ M @ T, rtol=1e-12, atol=1e-12)
    assert torch.allclose(stats_t["kalman_gain_mean"], stats["kalman_gain_mean"], rtol=1e-12, atol=1e-12)


def test_kappa_zero_identity():
    alpha = torch.tensor([[3.0, 10.0]], dtype=torch.float64)
    beta = torch.tensor([[4.0, 2.0]], dtype=torch.float64)
    aa, bb, cross = _make_beta_fisher(alpha, beta)
    u_a = torch.randn_like(aa)
    u_b = torch.randn_like(aa)
    d_a = torch.randn_like(aa)
    d_b = torch.randn_like(aa)
    m_aa, m_bb, m_cross, _ = compute_posterior_metric_blocks(aa, bb, cross, u_a, u_b, d_a, d_b, kappa=0.0)
    assert torch.equal(m_aa, aa) and torch.equal(m_bb, bb) and torch.equal(m_cross, cross)


def _make_test_env_and_args():
    import gymnasium as gym
    import numpy as np
    from types import SimpleNamespace

    from cleanrl.post_metric.ppo_continuous_action_post_metric_v1 import Args

    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(17,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32),
    )
    args = Args(
        num_envs=4,
        num_steps=32,
        actor_gradient_passes=2,
        actor_gradient_batch_size=64,
        actor_validation_batch_size=64,
        actor_cg_iterations=20,
        compile=True,
        posterior_metric_kappa=1.0,
    )
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.actor_gradient_batch_size
    return envs, args


def test_gpu_gradient_parity():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm required")

    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
        ActorQView,
        Agent,
        flat_actor,
        pathwise_actor_loss,
    )
    from cleanrl.post_metric.ppo_continuous_action_post_metric_v1 import pathwise_q_pair

    device = torch.device("cuda")
    torch.manual_seed(7)
    envs, args = _make_test_env_and_args()
    agent = Agent(envs, args).to(device)
    with torch.no_grad():
        agent.actor.head.weight.normal_(0.0, 0.05)
        agent.actor.head.bias.normal_(0.0, 0.05)

    obs = torch.randn(64, 17, device=device)
    native = torch.empty(64, 6, device=device).uniform_(0.1, 0.9)
    old_lp = torch.zeros(64, device=device)
    zs = agent.actor_encoder.zs(obs)
    critic_view = ActorQView(agent)

    rng_state = torch.cuda.get_rng_state(device)
    loss_ref, _ = pathwise_actor_loss(agent, obs, native, old_lp, args, critic_view, obs, zs)
    grad_ref = flat_actor(torch.autograd.grad(loss_ref, tuple(agent.actor.parameters())))

    torch.cuda.set_rng_state(rng_state, device)
    alpha_raw, beta_raw = agent.policy(obs, zs)
    alpha = alpha_raw.detach().requires_grad_(True)
    beta = beta_raw.detach().requires_grad_(True)
    q_mean_sum, q_diff_sum, _ = pathwise_q_pair(agent, alpha, beta, obs, native, old_lp, args, critic_view)
    ga_m, gb_m = torch.autograd.grad(q_mean_sum, (alpha, beta), retain_graph=True)
    ga_d, gb_d = torch.autograd.grad(q_diff_sum, (alpha, beta), retain_graph=False)
    grad_new = flat_actor(
        torch.autograd.grad((alpha_raw, beta_raw), tuple(agent.actor.parameters()), grad_outputs=(-ga_m / 64.0, -gb_m / 64.0))
    )
    assert torch.allclose(grad_new, grad_ref, rtol=1e-5, atol=1e-5), (grad_new - grad_ref).abs().max().item()
    assert torch.isfinite(ga_d).all() and torch.isfinite(gb_d).all() and ga_d.abs().sum() > 0


def test_gpu_captured_rollout():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm required")

    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import Agent
    from cleanrl.post_metric.ppo_continuous_action_post_metric_v1 import PosteriorMetricActorTrainer

    device = torch.device("cuda")
    torch.manual_seed(9)
    envs, args = _make_test_env_and_args()
    agent = Agent(envs, args).to(device)
    with torch.no_grad():
        agent.actor.head.weight.normal_(0.0, 0.05)
        agent.actor.head.bias.normal_(0.0, 0.05)

    obs = torch.randn(args.batch_size, 17, device=device)
    native = torch.empty(args.batch_size, 6, device=device).uniform_(0.1, 0.9)
    old_lp = torch.zeros(args.batch_size, device=device)

    trainer = PosteriorMetricActorTrainer(agent, args, device)
    gen = torch.Generator(device=device).manual_seed(11)
    with torch.no_grad():
        old_a, old_b = (x.clone() for x in agent.policy(obs))
    accepted = trainer.train_rollout(obs, native, old_lp, gen, critic_observations=obs, old_alpha=old_a, old_beta=old_b, skip_distill=False)
    assert accepted in (0, 1)
    assert trainer.last_report["joint_kl"] <= args.actor_kl_target + 1e-5
    assert 0.0 < trainer.posterior_report["kalman_gain_mean"] <= 1.0
    assert trainer.posterior_report["metric_inflation"] >= 1.0 - 1e-6
    assert torch.equal(trainer.aa, trainer.pure_aa)

