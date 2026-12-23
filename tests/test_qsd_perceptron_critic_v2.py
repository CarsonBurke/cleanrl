"""Unit, mathematical-invariance, and CUDA-graph tests for qsd_perceptron_critic_v2."""

import gc
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.shared.staggered_envs import compute_phase_offsets, run_phase_warmup
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v2 import (
    Args,
    GPURolloutEngineV2,
    HindsightTrustV2,
    InvariantRecencyLAPBuffer,
    PerceptronAgentV2,
    PerceptronKFACActorTrainer,
    QSDPerceptronCriticTrainer,
    TrackingPooledObsNorm,
    solve_backward,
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
def test_local_reparam_matches_weight_sampling_distribution():
    """Verify forward_local_reparam matches exact marginal mean & covariance of theta ~ N(mu, sigma^2)."""
    device = torch.device("cuda")
    torch.manual_seed(1)
    args = validate_args(Args(num_envs=8, num_steps=16))
    agent = PerceptronAgentV2(_dummy_envs(), args, device)
    layout = agent.layout

    # Single fixed state x repeated 4096 times
    x_single = torch.randn(1, 17, device=device)
    x_batch = x_single.expand(4096, -1)

    # 1. Exact full 5,702D weight sampling
    thetas = agent.mu.unsqueeze(0) + agent.sigma_full.unsqueeze(0) * torch.randn(4096, layout.param_dim, device=device)
    _, a_wt, u_wt = layout.forward_batched_weights(x_batch, thetas, agent.action_mid, agent.action_half)

    # 2. Exact local reparameterization
    eps = torch.randn(4096, layout.act_total_dim, device=device)
    a_lr, (u1, u2, u3), _, _ = layout.forward_local_reparam(x_batch, agent.mu, agent.sigma_layer, eps)
    u_lr = torch.cat((u1, u2, u3), dim=-1)

    assert torch.allclose(a_wt.mean(0), a_lr.mean(0), atol=0.03)
    assert torch.allclose(a_wt.std(0), a_lr.std(0), atol=0.03)
    assert torch.allclose(u_wt.std(0), u_lr.std(0), atol=0.04)
    del agent
    _cleanup()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_exact_e_node_reconstruction_and_solve_backward():
    device = torch.device("cuda")
    torch.manual_seed(2)
    args = validate_args(Args(num_envs=8, num_steps=16))
    agent = PerceptronAgentV2(_dummy_envs(), args, device)
    layout = agent.layout

    x = torch.randn(64, 17, device=device)
    eps = torch.randn(64, layout.act_total_dim, device=device) * 0.5
    _, (u1, u2, u3), _, _ = layout.forward_local_reparam(x, agent.mu, agent.sigma_layer, eps)
    u_exec = torch.cat((u1, u2, u3), dim=-1)
    e_rec = layout.reconstruct_e_node(x, u_exec, agent.mu, agent.sigma_layer)
    assert torch.allclose(e_rec, eps, atol=1e-5, rtol=1e-4)

    # Check solve_backward exact parity with recursive loop
    t_len, cols = 128, 16
    delta = torch.randn(t_len, cols, device=device)
    weight = torch.rand(t_len, cols, device=device) * 0.9
    weight[-1] = 0.0
    fast = solve_backward(delta, weight)
    ref = torch.empty_like(delta)
    running = torch.zeros(cols, device=device)
    for t in range(t_len - 1, -1, -1):
        running = delta[t] + weight[t] * running
        ref[t] = running
    assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-4)
    del agent
    _cleanup()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("credit_mode", ["backprop", "local"])
def test_end_to_end_v2_cuda_graph_critic_and_kfac_actor(credit_mode):
    device = torch.device("cuda")
    torch.manual_seed(3)
    args = validate_args(
        Args(
            num_envs=8,
            num_steps=32,
            credit_mode=credit_mode,
            ensemble_heads=4,
            history_span=2,
            critic_batch_size=32,
            critic_graph_block_size=4,
            critic_updates_per_rollout=16,
            target_update_samples=256,
            actor_grad_states=64,
            actor_val_states=64,
            compile=True,
        )
    )
    envs = gym.vector.SyncVectorEnv([lambda: gym.make("HalfCheetah-v4") for _ in range(args.num_envs)])
    try:
        agent = PerceptronAgentV2(envs, args, device)
        engine = GPURolloutEngineV2(agent, args, device)
        obs_norm = TrackingPooledObsNorm(args.num_envs, envs.single_observation_space.shape)
        phases = compute_phase_offsets(args.num_envs, 24, seed=1)
        run_phase_warmup(envs, obs_norm=obs_norm, act_fn=engine.act_warmup, horizon=24, phase_offsets=phases, seed=1)

        buf = InvariantRecencyLAPBuffer(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.layout.act_total_dim,
            agent.action_dim,
            device,
        )
        c_trainer = QSDPerceptronCriticTrainer(agent, buf, args, device)
        a_trainer = PerceptronKFACActorTrainer(agent, args, device)
        hindsight = HindsightTrustV2(args)

        raw_obs = obs_norm.raw.copy()
        prev_term = np.zeros(args.num_envs, dtype=np.float32)

        for it in range(2):
            m_np = obs_norm.means[0].astype(np.float32)
            s_np = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32)
            engine.set_obs_frame(m_np, s_np)
            c_trainer.set_obs_frame(m_np, s_np)
            engine.begin_rollout()

            raw_o_list, raw_n_list, rew_list, term_list, trunc_list = [], [], [], [], []
            for _ in range(args.num_steps):
                act = engine.step_act(raw_obs, prev_term)
                raw_next, r, term, trunc, infos = envs.step(act)
                obs_norm.normalize_step(raw_next, term, trunc, infos)
                raw_o_list.append(raw_obs.copy())
                raw_n_list.append(np.asarray(raw_next, dtype=np.float32))
                rew_list.append(np.asarray(r, dtype=np.float32))
                term_list.append(np.asarray(term, dtype=np.float32))
                trunc_list.append(np.asarray(trunc, dtype=np.float32))
                raw_obs = np.asarray(raw_next, dtype=np.float32)
                prev_term = np.asarray(term, dtype=np.float32)

            buf.add_rollout(
                torch.as_tensor(np.stack(raw_o_list), device=device),
                torch.as_tensor(np.stack(raw_n_list), device=device),
                engine.rollout_u_exec,
                engine.rollout_a_unit,
                torch.as_tensor(np.stack(rew_list), device=device),
                torch.as_tensor(np.stack(term_list), device=device),
                torch.as_tensor(np.stack(trunc_list), device=device),
            )
            cm, n_upd = c_trainer.train_rollout()
            assert n_upd == 16
            assert torch.isfinite(cm).all()
            am = a_trainer.update(buf, c_trainer, hindsight)
            for k, v in am.items():
                assert torch.isfinite(v).all(), f"nonfinite {k} in {credit_mode}"
            # Verify prior zero-sum property across heads
            p_check = agent.critic.prior(c_trainer.cached_x[:32], c_trainer.cached_ctrl[:32])
            assert float(p_check.mean(dim=0).abs().max()) < 1e-5
    finally:
        envs.close()
        del agent, engine, buf, c_trainer, a_trainer
        _cleanup()
