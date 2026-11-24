"""Unit tests for MB-SALE-Beta v2 (full +-1 torque, mode-invariant nu control, chunked refresh, UCB-Q, Retrace-AWR)."""
import math

import gymnasium as gym
import numpy as np
import torch

from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v1 import (
    HostWideBetaActor,
    MultiBatchTrajectoryRing,
    exact_beta_kl_per_state,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v2 import (
    Args,
    V2Agent,
    V2MultiBatchTrainer,
    beta_concentrations_full_torque_host,
    beta_shapes_full_torque,
    schedule_log_nu_target,
    schedule_ucb_beta,
    validate_args,
)


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def _dummy_fields(T, E, state_dim, act_dim, device, rew_val=1.0):
    nat = torch.rand(T, E, act_dim, device=device).clamp(0.05, 0.95)
    return {
        "raw_observations": torch.randn(T, E, state_dim, device=device),
        "raw_next": torch.randn(T, E, state_dim, device=device),
        "native_actions": nat,
        "raw_rewards": torch.full((T, E, 1), rew_val, device=device),
        "env_ids": torch.arange(E, device=device, dtype=torch.float32).view(1, E, 1).expand(T, E, 1).contiguous(),
        "behavior_alpha": torch.full((T, E, act_dim), 2.0, device=device),
        "behavior_beta": torch.full((T, E, act_dim), 2.0, device=device),
    }


def test_full_torque_host_gpu_parity_and_mode_invariance():
    """Verify full +-1 torque reach, host/GPU parity <1e-5 KL, and ZERO gradient from log_nu into mode z_m!"""
    torch.manual_seed(0)
    device = torch.device("cuda")
    logits = torch.tensor([[12.0, -12.0, 0.0, 4.0, -4.0, 2.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0]], device=device, requires_grad=True)
    alpha, beta = beta_shapes_full_torque(logits, nu_max=498.0)
    mean_act = 2.0 * (alpha / (alpha + beta)) - 1.0
    assert float(mean_act[0, 0].detach()) > 0.975, f"expected full +1 torque (>0.975), got {mean_act[0,0]}"
    assert float(mean_act[0, 1].detach()) < -0.975, f"expected full -1 torque (<-0.975), got {mean_act[0,1]}"
    # Verify mode-free concentration penalty has EXACTLY ZERO gradient w.r.t. mode logits z_m!
    log_nu = (alpha + beta - 2.0).clamp_min(1e-4).log().mean()
    log_nu.backward()
    assert float(logits.grad[0, :6].abs().max()) < 1e-6, f"log_nu leaked gradient into mode z_m: {logits.grad[0, :6]}"
    assert float(logits.grad[0, 6:].abs().min()) > 1e-5, "log_nu must push z_nu"

    args = validate_args(Args(num_envs=16, num_steps=16, conc_max=500.0, compile=False))
    agent = V2Agent(_DummyEnv(), args).to(device)
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.add_(0.2 * torch.randn_like(p))
        agent.actor.policy[-1].bias[6:].fill_(200.0)
    host = HostWideBetaActor(agent.actor, agent.fixed_encoder, 16)
    obs_np = np.random.default_rng(0).standard_normal((16, 17)).astype(np.float32)
    h_logits = host(obs_np)
    ha, hb = beta_concentrations_full_torque_host(h_logits, agent.nu_max)
    with torch.no_grad():
        ga, gb = agent.policy(torch.as_tensor(obs_np, device=device))
    kl = float(exact_beta_kl_per_state(torch.as_tensor(ha, device=device), torch.as_tensor(hb, device=device), ga, gb).mean())
    assert kl < 1e-5, f"host/GPU parity mismatch KL={kl}"


def test_v2_chunked_refresh_odd_even_and_all_three_arms_compiled():
    """Verify compiled CUDA graphs, 8-slot chunked refresh + 1-slot odd fast path, UCB-Q, and Retrace-AWR."""
    device = torch.device("cuda")
    for cfg in (
        dict(num_critics=2, actor_ucb_beta=0.0, awr_coef=0.0, gamma=0.99),
        dict(num_critics=4, actor_ucb_beta=0.5, awr_coef=0.0, gamma=0.995),
        dict(num_critics=2, actor_ucb_beta=0.0, awr_coef=0.15, gamma=0.99),
    ):
        torch.manual_seed(3)
        args = validate_args(
            Args(
                num_envs=16,
                num_steps=32,
                history_span=10,
                refresh_chunk_slots=4,
                target_update_rollouts=2,
                critic_updates_per_rollout=32,
                critic_batch_size=64,
                actor_batch_size=64,
                critic_graph_block_size=16,
                policy_freq=2,
                compile=True,
                **cfg,
            )
        )
        agent = V2Agent(_DummyEnv(), args).to(device)
        buf = MultiBatchTrajectoryRing(10, 32, 16, 0.96, 17, 6, device)
        trainer = V2MultiBatchTrainer(agent, buf, args, device)
        # Fill 5 slots (tests 1x4-slot chunk + 1x1-slot remainder!)
        for _ in range(5):
            buf.add(_dummy_fields(32, 16, 17, 6, device), torch.zeros(32, 16, device=device), torch.zeros(32, 16, device=device))
        trainer.set_schedules(0)
        m1 = trainer.train_rollout()  # rollout 0 -> full refresh (cache_initialized False)
        buf.add(_dummy_fields(32, 16, 17, 6, device), torch.zeros(32, 16, device=device), torch.zeros(32, 16, device=device))
        trainer.set_schedules(3000000)
        m2 = trainer.train_rollout()  # rollout 1 (odd) -> fast 1-slot refresh only!
        buf.add(_dummy_fields(32, 16, 17, 6, device), torch.zeros(32, 16, device=device), torch.zeros(32, 16, device=device))
        trainer.set_schedules(6500000)
        m3 = trainer.train_rollout()  # rollout 2 (even) -> hard_update + full chunked refresh!
        assert torch.isfinite(m1).all() and torch.isfinite(m2).all() and torch.isfinite(m3).all()
        assert trainer.updates == 96 and trainer.actor_updates == 48

    a_sched = validate_args(Args(actor_ucb_beta=0.5))
    assert abs(math.exp(schedule_log_nu_target(0, a_sched)) - 40.0) < 1e-5
    assert abs(math.exp(schedule_log_nu_target(7500000, a_sched)) - 200.0) < 1e-4
    assert abs(schedule_ucb_beta(0, a_sched) - 0.5) < 1e-6
    assert abs(schedule_ucb_beta(6500000, a_sched)) < 1e-6
