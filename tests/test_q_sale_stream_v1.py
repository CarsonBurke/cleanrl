from types import SimpleNamespace

import pytest
import torch

from cleanrl.ppo_continuous_action_q_sale_stream_v1 import (
    Args,
    PolicyBuffer,
    StreamCritic,
    join_chunks,
    validate_args,
)
from cleanrl.shared.rollout_transfer import RolloutBatch


def chunk(value):
    rewards = torch.full((2, 2), float(value), device="cuda")
    column = rewards[..., None]
    return RolloutBatch(
        rewards,
        rewards * 0,
        rewards * 0,
        column + 1,
        {
            "raw_observations": column,
            "raw_next": column + 1,
            "raw_rewards": column,
            "env_ids": column * 0,
            "native_actions": column * 0.5,
        },
    )


def test_chunks_are_disjoint_until_consolidation_and_never_cross_policy_boundary():
    args = validate_args(
        Args(chunks=2, num_envs=2, num_steps=4, actor_gradient_batch_size=4)
    )
    agent = SimpleNamespace(state_dim=1, action_dim=1)
    buffer = PolicyBuffer(args, agent, "cuda")
    trainer = SimpleNamespace(
        buffer=buffer,
        obs_means=torch.zeros(2, 1, device="cuda"),
        obs_scales=torch.ones(2, 1, device="cuda"),
        reward_scales=torch.ones(2, device="cuda"),
    )
    uniforms = torch.arange(1024, device="cuda") / 1024
    for policy in (0, 10):
        buffer.reset()
        batches = [chunk(policy + i) for i in range(2)]
        for i, batch in enumerate(batches):
            buffer.append(batch)
            indices, normalized = StreamCritic._sample_rows(trainer, uniforms)
            assert set(indices.tolist()) == set(range(i * 4, i * 4 + 4))
            assert (normalized[3] == policy + i).all()
            buffer.update_priorities(indices, torch.full_like(uniforms, 2 + i))
        buffer.consolidate()
        assert buffer.eff_priority.tolist() == [2] * 4 + [3] * 4
        assert (
            join_chunks(batches).rewards.flatten().tolist()
            == [policy] * 4 + [policy + 1] * 4
        )
        with pytest.raises(ValueError):
            buffer.append(batches[0])


def test_bootstrap_uses_encoder_paired_with_the_previous_critic():
    args = validate_args(Args())
    names = [
        "critic",
        "critic_target",
        "fixed_encoder_target",
        "fixed_encoder",
        "encoder",
    ]
    agent = SimpleNamespace(
        **{key: torch.nn.Linear(1, 1, bias=False, device="cuda") for key in names}
    )
    trainer = object.__new__(StreamCritic)
    trainer.agent, trainer.args = agent, args
    trainer.refresh_feature_cache = lambda **_: None
    trainer.min_target = trainer.max_target = torch.zeros((), device="cuda")
    trainer.running_min = trainer.running_max = torch.ones((), device="cuda")
    trainer.target_version = 0
    for step in range(64, 2049, 64):
        trainer.updates = step
        agent.critic.load_state_dict(agent.fixed_encoder.state_dict())
        with torch.no_grad():
            agent.encoder.weight.fill_(step)
        trainer.hard_update()
        torch.testing.assert_close(
            agent.critic_target.weight, agent.fixed_encoder_target.weight
        )
        if step >= 256:
            assert agent.fixed_encoder.weight.item() == step // 256 * 256
    assert (trainer.target_version, trainer.encoder_version) == (32, 8)


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunks": 3},
        {"local_updates": 128},
        {"encoder_interval": 96},
        {"target_update_samples": 1},
        {"staggered_starts": False},
    ],
)
def test_invalid_schedules(overrides):
    with pytest.raises(ValueError):
        validate_args(Args(**overrides))
