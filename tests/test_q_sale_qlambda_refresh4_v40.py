"""Contracts for q_sale v40: v33's precomputed qlambda targets, refreshed at the start of each critic segment."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.ppo_continuous_action_q_sale_qlambda_refresh4_v40 import (
    Agent,
    Args,
    CriticTrainer,
    LAPBuffer,
    validate_args,
)
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v40 trains on CUDA")


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(0)


def _critic(segments=3, updates=6, compile=False):
    args = validate_args(Args(num_envs=2, num_steps=8, actor_gradient_batch_size=16, hidden_dim=16, zs_dim=8,
                              critic_batch_size=4, critic_updates_per_rollout=updates, next_value_samples=4,
                              target_refreshes_per_rollout=segments, compile=compile))
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32))
    agent = Agent(spaces, args).cuda()
    buffer = LAPBuffer(args.batch_size, 4, 2, torch.device("cuda"))
    return args, agent, buffer, CriticTrainer(agent, buffer, args, torch.device("cuda"))


def _fill(args, buffer):
    shape = (args.num_steps, args.num_envs)
    envs = torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, -1)
    fields = {"raw_observations": torch.randn(*shape, 4, device="cuda"),
              "raw_next": torch.randn(*shape, 4, device="cuda"),
              "native_actions": torch.rand(*shape, 2, device="cuda").clamp(.01, .99),
              "raw_rewards": 5*torch.randn(*shape, 1, device="cuda"),
              "env_ids": envs, "clusters": envs}
    zeros = torch.zeros(*shape, device="cuda")
    buffer.add(fields, zeros, zeros, fresh=True)


def test_segments_must_divide_the_critic_phase():
    with pytest.raises(ValueError):
        validate_args(Args(critic_updates_per_rollout=1024, target_refreshes_per_rollout=3))
    assert Args().target_refreshes_per_rollout == 4 and Args().critic_target == "qlambda"


@pytest.mark.parametrize("compiled", [False, True])
def test_each_segment_starts_with_a_refresh_and_fits_that_refreshs_targets(compiled):
    args, agent, buffer, trainer = _critic(compile=compiled)
    per_segment = args.critic_updates_per_rollout//args.target_refreshes_per_rollout
    refreshes, segment_targets = [], []
    original = trainer.refresh

    earlier = []

    def recording_refresh():
        refreshes.append(trainer.updates)
        stats = original()
        # TD7 clip range: [0, 0] before any targets, then the cumulative range of earlier segments' targets.
        if earlier:
            seen = torch.cat(earlier)
            assert trainer.min_target.item() == seen.min().item() and trainer.max_target.item() == seen.max().item()
        else:
            assert trainer.min_target.item() == trainer.max_target.item() == 0.
        earlier.append(trainer.targets[:buffer.size].clone())
        # Refreshed pair: the target critic now equals the online critic.
        torch.testing.assert_close(dict(agent.critic_target.named_parameters()),
                                   dict(agent.critic.named_parameters()), rtol=0, atol=0)
        segment_targets.append(trainer.targets[:buffer.size].clone())
        return stats

    trainer.refresh = recording_refresh
    for rollout in range(2):
        _fill(args, buffer)
        segment_targets.clear()
        trainer.train_rollout()
        assert trainer.target_version == (rollout+1)*args.target_refreshes_per_rollout
        history = trainer.history
        for segment, targets in enumerate(segment_targets):
            rows = slice(segment*per_segment, (segment+1)*per_segment)
            torch.testing.assert_close(history["targets"][rows], targets[history["indices"][rows]], rtol=0, atol=0)
            versions = history["target_versions"][rows]
            assert bool((versions == rollout*args.target_refreshes_per_rollout+segment+1).all())
        # Later segments bootstrap from a critic that has trained in between.
        assert not torch.equal(segment_targets[1], segment_targets[-1])
        assert trainer.target_stats[-2].item() == trainer.min_target.item()
    assert refreshes == [i*per_segment for i in range(2*args.target_refreshes_per_rollout)]
