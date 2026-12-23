"""Unit, mathematical-invariance, and CUDA-graph tests for q_sale_weight_critic_v1."""

import gc
import math
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.shared.staggered_envs import compute_phase_offsets, run_phase_warmup
from cleanrl.weight_critic.ppo_continuous_action_q_sale_weight_critic_v1 import (
    ActorLayout,
    Args,
    GPURolloutEngine,
    TrackingPooledObsNorm,
    WeightActorTrainer,
    WeightAgent,
    WeightCritic,
    WeightCriticTrainer,
    WeightReplayBuffer,
    compute_mc_returns,
    validate_args,
)


def _dummy_envs(state_dim=17, action_dim=6):
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(state_dim,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1.0, 1.0, shape=(action_dim,), dtype=np.float32),
    )


def _cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_actor_layout_and_init_balance():
    device = torch.device("cuda")
    torch.manual_seed(1)
    args = validate_args(Args(num_envs=16, num_steps=32))
    envs = _dummy_envs(17, 6)
    agent = WeightAgent(envs, args, device)
    assert agent.layout.param_dim == 5702

    # Check forward parity with explicit nn.Sequential
    obs = torch.randn(16, 17, device=device)
    theta = agent.mu.unsqueeze(0) + agent.sigma_full.unsqueeze(0) * torch.randn(16, 5702, device=device)
    a_batch = agent.layout.forward_batched(obs, theta, agent.action_mid, agent.action_half)

    for i in range(4):
        w1 = theta[i, agent.layout.w1_sl].view(64, 17)
        b1 = theta[i, agent.layout.b1_sl]
        w2 = theta[i, agent.layout.w2_sl].view(64, 64)
        b2 = theta[i, agent.layout.b2_sl]
        w3 = theta[i, agent.layout.w3_sl].view(6, 64)
        b3 = theta[i, agent.layout.b3_sl]
        h1 = torch.tanh(w1 @ obs[i] + b1)
        h2 = torch.tanh(w2 @ h1 + b2)
        a_ref = torch.tanh(w3 @ h2 + b3)
        assert torch.allclose(a_batch[i], a_ref, atol=1e-5)

    # Check initial action spread is healthy (not dead, not saturated bang-bang)
    obs_big = torch.randn(512, 17, device=device)
    theta_big = agent.mu.unsqueeze(0) + agent.sigma_full.unsqueeze(0) * torch.randn(512, 5702, device=device)
    a_big = agent.layout.forward_batched(obs_big, theta_big, agent.action_mid, agent.action_half)
    act_std = float(a_big.std())
    sat_frac = float((a_big.abs() > 0.95).float().mean())
    assert 0.20 < act_std < 0.70, f"unexpected init action std {act_std}"
    assert sat_frac < 0.20, f"init actions overly saturated: {sat_frac}"

    # Check W1+W2 contribute meaningful (>10%) action variance at init
    theta_only_w12 = agent.mu.unsqueeze(0).repeat(512, 1)
    noise = torch.randn(512, 5702, device=device) * agent.sigma_full.unsqueeze(0)
    theta_only_w12[:, : agent.layout.w3_sl.start] += noise[:, : agent.layout.w3_sl.start]
    a_w12 = agent.layout.forward_batched(obs_big, theta_only_w12, agent.action_mid, agent.action_half)
    a_mu = agent.layout.forward_batched(obs_big, agent.mu.unsqueeze(0).expand(512, -1), agent.action_mid, agent.action_half)
    var_total = float((a_big - a_mu).square().mean())
    var_w12 = float((a_w12 - a_mu).square().mean())
    assert var_w12 / var_total > 0.12, f"W1+W2 variance share too low: {var_w12 / var_total:.3f}"
    del agent
    _cleanup()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_obs_frame_transport_bit_exact():
    device = torch.device("cuda")
    torch.manual_seed(2)
    args = validate_args(Args(num_envs=8, num_steps=16))
    agent = WeightAgent(_dummy_envs(17, 6), args, device)
    layout = agent.layout

    raw_s = torch.randn(32, 17, device=device) * 3.0 + 1.5
    m_old = torch.randn(17, device=device) * 0.5
    d_old = torch.rand(17, device=device) * 1.5 + 0.5
    m_new = m_old + torch.randn(17, device=device) * 0.3
    d_new = d_old * (0.8 + 0.4 * torch.rand(17, device=device))

    theta = agent.mu.unsqueeze(0) + agent.sigma_full.unsqueeze(0) * torch.randn(32, layout.param_dim, device=device)
    x_old = (raw_s - m_old) / d_old
    x_new = (raw_s - m_new) / d_new
    a_old = layout.forward_batched(x_old, theta, agent.action_mid, agent.action_half)
    theta_tr = layout.transport_input_layer(theta, m_old, d_old, m_new, d_new)
    a_new = layout.forward_batched(x_new, theta_tr, agent.action_mid, agent.action_half)
    assert torch.allclose(a_old, a_new, atol=1e-5, rtol=1e-4)

    # Check WeightCritic.transport_obs_frame preserves q0(z) exactly (disable radial features for exactness check)
    critic = WeightCritic(layout, hdim=128, use_radial_features=False).to(device)
    critic.set_reference(agent.mu, agent.sigma_full)
    with torch.no_grad():
        c_before = critic(theta, input_noise_std=0.0)
        critic.transport_obs_frame(m_old, d_old, m_new, d_new, optimizer=None)
        c_after = critic(theta_tr, input_noise_std=0.0)
    assert torch.allclose(c_before, c_after, atol=1e-4, rtol=1e-4)
    del agent, critic
    _cleanup()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_critic_affine_transport_exact_and_adam_moments():
    device = torch.device("cuda")
    torch.manual_seed(3)
    args = validate_args(Args(num_envs=8, num_steps=16))
    agent = WeightAgent(_dummy_envs(17, 6), args, device)
    critic = WeightCritic(agent.layout, hdim=128, use_radial_features=False).to(device)
    critic.set_reference(agent.mu, agent.sigma_full)
    opt = torch.optim.AdamW(critic.parameters(), lr=1e-4, fused=True)

    # Take one step so Adam moments exist
    theta = agent.mu.unsqueeze(0) + agent.sigma_full.unsqueeze(0) * torch.randn(64, agent.layout.param_dim, device=device)
    loss = critic(theta).square().mean()
    loss.backward()
    opt.step()
    opt.zero_grad()

    new_c = agent.mu + 0.05 * torch.randn_like(agent.mu)
    new_s = agent.sigma_full * (0.85 + 0.30 * torch.rand_like(agent.sigma_full))
    with torch.no_grad():
        c_before = critic(theta)
        m_before = opt.state[critic.q01.weight]["exp_avg"].clone()
        v_before = opt.state[critic.q01.weight]["exp_avg_sq"].clone()
        ratio = agent.sigma_full / new_s
        critic.transport(new_c, new_s, optimizer=opt)
        c_after = critic(theta)
        assert torch.allclose(c_before, c_after, atol=1e-4, rtol=1e-4)
        assert torch.allclose(opt.state[critic.q01.weight]["exp_avg"], m_before * ratio.unsqueeze(0), atol=1e-6)
        assert torch.allclose(opt.state[critic.q01.weight]["exp_avg_sq"], v_before * ratio.square().unsqueeze(0), atol=1e-6)
    del agent, critic, opt
    _cleanup()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_rollout_ou_marginal_autocorr_and_term_reset():
    device = torch.device("cuda")
    torch.manual_seed(4)
    rho = 0.95
    num_envs = 16
    num_steps = 256
    args = validate_args(Args(num_envs=num_envs, num_steps=num_steps, rho=rho))
    agent = WeightAgent(_dummy_envs(17, 6), args, device)
    engine = GPURolloutEngine(agent, args, device)
    engine.begin_rollout()

    obs_np = np.zeros((num_envs, 17), dtype=np.float32)
    term_np = np.zeros(num_envs, dtype=np.float32)
    for step in range(num_steps):
        # Trigger terminations on env 0 at step 100
        if step == 100:
            term_np[0] = 1.0
        else:
            term_np[0] = 0.0
        act = engine.step_act(obs_np, term_np)
        assert act.shape == (num_envs, 6)
        assert np.isfinite(act).all()
    engine.finalize_rollout_tail(np.zeros(num_envs, dtype=np.float32))

    # Standardized z_t = (theta_t - mu) / sigma
    z = (engine.rollout_thetas[:num_steps] - agent.mu) / agent.sigma_full  # (T, N, P)
    # Check stationary marginal N(0, 1) on non-resetting envs 1..15
    z_clean = z[:, 1:, :]
    assert abs(float(z_clean.mean())) < 0.03
    assert abs(float(z_clean.std()) - 1.0) < 0.03

    # Check lag-1 and lag-5 autocorrelations match rho and rho^5
    ac1 = float((z_clean[:-1] * z_clean[1:]).mean())
    ac5 = float((z_clean[:-5] * z_clean[5:]).mean())
    assert abs(ac1 - rho) < 0.015, f"lag-1 autocorr {ac1} != {rho}"
    assert abs(ac5 - rho**5) < 0.025, f"lag-5 autocorr {ac5} != {rho**5}"

    # Check env 0 reset at step 100 decorrelates step 99 and step 100!
    corr_reset = float((z[99, 0] * z[100, 0]).mean())
    assert abs(corr_reset) < 0.06, f"termination did not redraw theta: corr={corr_reset}"
    # While env 1 stayed correlated at step 99->100
    corr_keep = float((z[99, 1] * z[100, 1]).mean())
    assert abs(corr_keep - rho) < 0.05
    del agent, engine
    _cleanup()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_quadratic_critic_pathwise_mu_and_sigma_descent():
    """Verify exact antithetic pathwise gradients climb a known concave quadratic C(theta)."""
    device = torch.device("cuda")
    torch.manual_seed(5)
    args = validate_args(
        Args(
            num_envs=8,
            num_steps=16,
            actor_grad_pairs=512,
            actor_grad_chunk=128,
            actor_val_pairs=256,
            delta_kl_mu=0.125,
            delta_kl_sigma=0.05,
            sigma_mode="per_layer",
        )
    )
    agent = WeightAgent(_dummy_envs(17, 6), args, device)
    theta_star = agent.mu + 0.5 * agent.sigma_full * torch.randn_like(agent.mu)

    # Monkeypatch critic with an exact concave quadratic twin C(theta) = -0.5 * ||(theta - theta*) / s0||^2
    s0 = agent.sigma_full.clone()

    class QuadraticCritic(WeightCritic):
        def forward(self, theta, *, input_noise_std=0.0):
            val = -0.5 * ((theta - theta_star) / s0).square().sum(dim=-1, keepdim=True)
            return val.expand(-1, 2)

    q_critic = QuadraticCritic(agent.layout, hdim=32, use_radial_features=False).to(device)
    q_critic.set_reference(agent.mu, agent.sigma_full)
    agent.critic = q_critic
    agent.critic_target = copy_critic = QuadraticCritic(agent.layout, hdim=32, use_radial_features=False).to(device)
    copy_critic.set_reference(agent.mu, agent.sigma_full)

    buf = WeightReplayBuffer(2, 16, 8, agent.layout.param_dim, 17, device)
    critic_trainer = WeightCriticTrainer(agent, buf, args, device)
    actor_trainer = WeightActorTrainer(agent, args, device)

    dist_before = float(((agent.mu - theta_star) / s0).norm())
    sig_before = float(agent.sigma_full.mean())
    metrics = actor_trainer.update(critic_trainer)
    dist_after = float(((agent.mu - theta_star) / s0).norm())
    sig_after = float(agent.sigma_full.mean())

    assert float(metrics["actor/twin_grad_cosine"]) > 0.999
    assert float(metrics["actor/alpha_mu"]) > 0.0
    assert dist_after < dist_before, f"mu did not move toward optimum: {dist_before} -> {dist_after}"
    assert float(metrics["actor/alpha_sigma"]) > 0.0
    assert sig_after < sig_before, f"concave quadratic should shrink sigma: {sig_before} -> {sig_after}"
    del agent, buf, critic_trainer, actor_trainer
    _cleanup()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_critic_and_mc_returns_and_warmup():
    """End-to-end test of CUDA-graphed critic blocks (MSE & LAP), growth across K chunks, and warmup."""
    device = torch.device("cuda")
    torch.manual_seed(6)
    args = validate_args(
        Args(
            num_envs=8,
            num_steps=32,
            history_span=3,
            critic_batch_size=64,
            critic_graph_block_size=4,
            critic_max_updates_per_rollout=16,
            target_update_samples=512,
            compile=True,
            critic_loss="mse",
            bootstrap_mode="fresh_ou",
        )
    )
    envs = gym.vector.SyncVectorEnv([lambda: gym.make("HalfCheetah-v4") for _ in range(args.num_envs)])
    try:
        agent = WeightAgent(envs, args, device)
        engine = GPURolloutEngine(agent, args, device)
        obs_norm = TrackingPooledObsNorm(args.num_envs, envs.single_observation_space.shape)
        phases = compute_phase_offsets(args.num_envs, 40, seed=1)
        warm = run_phase_warmup(
            envs, obs_norm=obs_norm, act_fn=engine.act_warmup, horizon=40, phase_offsets=phases, seed=1
        )
        assert warm.transitions == args.num_envs * 40
        assert np.isfinite(obs_norm.raw).all()

        buf = WeightReplayBuffer(args.history_span, args.num_steps, args.num_envs, agent.layout.param_dim, 17, device)
        trainer = WeightCriticTrainer(agent, buf, args, device)
        actor_trainer = WeightActorTrainer(agent, args, device)

        # Push 2 rollouts (buffer grows from 1 chunk -> 2 chunks without graph recapture)
        for _ in range(2):
            m_t = torch.as_tensor(obs_norm.means[0], dtype=torch.float32, device=device)
            s_t = torch.as_tensor(np.sqrt(obs_norm.variances[0] + obs_norm.epsilon), dtype=torch.float32, device=device)
            engine.set_obs_frame(obs_norm.means[0], np.sqrt(obs_norm.variances[0] + obs_norm.epsilon))
            trainer.set_obs_frame(obs_norm.means[0], np.sqrt(obs_norm.variances[0] + obs_norm.epsilon))
            engine.begin_rollout()
            raw_obs = obs_norm.raw.copy()
            prev_term = np.zeros(args.num_envs, dtype=np.float32)
            rews = torch.zeros(args.num_steps, args.num_envs, 1, device=device)
            terms = torch.zeros(args.num_steps, args.num_envs, 1, device=device)
            for step in range(args.num_steps):
                act = engine.step_act(raw_obs, prev_term)
                raw_next, r, term, trunc, _ = envs.step(act)
                rews[step, :, 0] = torch.as_tensor(r, dtype=torch.float32, device=device)
                terms[step, :, 0] = torch.as_tensor(term, dtype=torch.float32, device=device)
                raw_obs = np.asarray(raw_next, dtype=np.float32)
                prev_term = np.asarray(term, dtype=np.float32)
            engine.finalize_rollout_tail(prev_term)
            buf.add_rollout(engine.rollout_thetas, rews, terms, m_t, s_t, use_lap=False)
            c_metrics, n_upd = trainer.train_rollout()
            assert n_upd >= 4
            assert torch.isfinite(c_metrics).all()

        a_metrics = actor_trainer.update(trainer)
        for k, v in a_metrics.items():
            assert torch.isfinite(v).all(), f"nonfinite actor metric {k}"

        # Check compute_mc_returns truncation vs termination masking
        r = torch.ones(4, 2, device=device)
        term = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0]], device=device)
        trunc = torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], device=device)
        boot = torch.full((4, 2), 10.0, device=device)
        ret = compute_mc_returns(r, term, trunc, boot, gamma=0.9)
        assert abs(float(ret[1, 0]) - 1.0) < 1e-5  # terminated -> no bootstrap
        assert abs(float(ret[1, 1]) - (1.0 + 0.9 * 10.0)) < 1e-5  # truncated -> bootstraps boot[1, 1]
    finally:
        envs.close()
        del agent, engine, buf, trainer, actor_trainer
        _cleanup()
