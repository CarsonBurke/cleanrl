"""Unit tests for MB-SALE-Beta v3 (LayerNorm EnsembleCritic, CUDA-graph cosine LR tensors, pess_mix, S=1 chunk=16)."""
import gymnasium as gym
import numpy as np
import torch

from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v1 import MultiBatchTrajectoryRing
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v3 import (
    Args,
    V3Agent,
    V3MultiBatchTrainer,
    schedule_cosine_lr_step,
    validate_args,
)


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def _dummy_fields(T, E, state_dim, act_dim, device):
    nat = torch.rand(T, E, act_dim, device=device).clamp(0.05, 0.95)
    return {
        "raw_observations": torch.randn(T, E, state_dim, device=device),
        "raw_next": torch.randn(T, E, state_dim, device=device),
        "native_actions": nat,
        "raw_rewards": torch.ones(T, E, 1, device=device),
        "env_ids": torch.arange(E, device=device, dtype=torch.float32).view(1, E, 1).expand(T, E, 1).contiguous(),
        "behavior_alpha": torch.full((T, E, act_dim), 2.0, device=device),
        "behavior_beta": torch.full((T, E, act_dim), 2.0, device=device),
    }


def test_v3_cuda_graph_live_cosine_lr_and_soft_pess_weights():
    """Verify CUDA-graph-captured critic & actor optimizers obey live 0-d LR tensor updates and exact pess_mix weights."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    args = validate_args(
        Args(
            num_envs=16,
            num_steps=32,
            history_span=4,
            refresh_chunk_slots=4,
            critic_updates_per_rollout=16,
            critic_batch_size=64,
            actor_batch_size=64,
            critic_graph_block_size=16,
            policy_freq=2,
            num_critics=4,
            pess_mix=0.5,
            hidden_dim=512,
            critic_ln=True,
            next_policy_samples=1,
            retrace_lambda=0.85,
            compile=True,
        )
    )
    agent = V3Agent(_DummyEnv(), args).to(device)
    buf = MultiBatchTrajectoryRing(4, 32, 16, 0.96, 17, 6, device)
    trainer = V3MultiBatchTrainer(agent, buf, args, device)
    assert torch.allclose(trainer.agg_weights, torch.tensor([0.375, 0.29166667, 0.20833333, 0.125], device=device), atol=1e-5)

    for _ in range(4):
        buf.add(_dummy_fields(32, 16, 17, 6, device), torch.zeros(32, 16, device=device), torch.zeros(32, 16, device=device))
    m1 = trainer.train_rollout()
    assert torch.isfinite(m1).all()

    # Live LR=0.0 inside captured CUDA graph MUST freeze BOTH critic and actor bit-for-bit!
    trainer.critic_lr_tensor.fill_(0.0)
    trainer.actor_lr_tensor.fill_(0.0)
    c_before = [p.detach().clone() for p in agent.critic.parameters()]
    a_before = [p.detach().clone() for p in agent.actor.parameters()]
    trainer.block_graph.replay()
    assert max((p - b).abs().max().item() for p, b in zip(agent.critic.parameters(), c_before)) == 0.0
    assert max((p - b).abs().max().item() for p, b in zip(agent.actor.parameters(), a_before)) == 0.0

    # Live LR=3e-4 MUST resume updates!
    trainer.critic_lr_tensor.fill_(3e-4)
    trainer.actor_lr_tensor.fill_(3e-4)
    trainer.block_graph.replay()
    assert max((p - b).abs().max().item() for p, b in zip(agent.critic.parameters(), c_before)) > 1e-5
    assert max((p - b).abs().max().item() for p, b in zip(agent.actor.parameters(), a_before)) > 1e-5

    assert abs(schedule_cosine_lr_step(1000000, 2000000, 8000000, 3e-4, 5e-5) - 3e-4) < 1e-12
    assert abs(schedule_cosine_lr_step(8000000, 2000000, 8000000, 3e-4, 5e-5) - 5e-5) < 1e-12
