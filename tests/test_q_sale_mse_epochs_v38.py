"""Contracts for q_sale v38: v26 with squared TD error over whole shuffled epochs of the fresh rollout."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.ppo_continuous_action_q_sale_mse_epochs_v38 import (
    Agent,
    Args,
    CriticTrainer,
    RolloutBuffer,
    squared_td,
    validate_args,
)
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v38 trains on CUDA")


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(0)


def _critic(num_steps=8, num_envs=2, updates=12, batch=4, compile=False):
    args = validate_args(Args(num_envs=num_envs, num_steps=num_steps,
                              actor_gradient_batch_size=num_envs*num_steps, hidden_dim=16, zs_dim=8,
                              critic_batch_size=batch, critic_updates_per_rollout=updates,
                              target_update_samples=batch*5, compile=compile))
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32))
    agent = Agent(spaces, args).cuda()
    buffer = RolloutBuffer(args.batch_size, 4, 2, torch.device("cuda"))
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


def test_squared_td_is_quadratic_beyond_the_old_huber_threshold():
    td = torch.tensor([[.5, 3.], [10., 0.]], requires_grad=True)
    loss = squared_td(td)
    assert loss.item() == pytest.approx(0.5*(.25+9.+100.)/2)
    loss.backward()
    torch.testing.assert_close(td.grad, td.detach()/2)  # gradient linear in td everywhere


@pytest.mark.parametrize("compiled", [False, True])
def test_each_rollout_is_whole_shuffled_epochs_and_critic_trains(compiled):
    # 12 updates x 4 rows = 48 = 3 passes over the 16 fresh rows.
    args, agent, buffer, trainer = _critic(compile=compiled)
    orders = []
    for _ in range(2):
        _fill(args, buffer)
        before = [p.detach().clone() for p in agent.critic.parameters()]
        trainer.train_rollout()
        used = trainer.history["indices"].flatten()
        assert torch.equal(used.cpu(), trainer.order.flatten().cpu())
        passes = used.view(3, buffer.size)
        for p in passes:
            assert torch.equal(p.sort().values.cpu(), torch.arange(buffer.size))
        orders.append(used.clone())
        torch.testing.assert_close(trainer.history["observations"].flatten(0, 1)[:, 0],
                                   ((buffer.data[used, 0]-trainer.obs_means[0, 0])/trainer.obs_scales[0, 0]).clamp(-10, 10))
        assert any(not torch.equal(a, b) for a, b in zip(before, agent.critic.parameters()))
    assert not torch.equal(orders[0], orders[1])  # reshuffled each rollout


def test_partial_final_pass_draws_each_row_at_most_once_more():
    args, agent, buffer, trainer = _critic(updates=5)  # 20 rows = 1 pass + 4
    _fill(args, buffer)
    trainer.train_rollout()
    counts = torch.bincount(trainer.history["indices"].flatten(), minlength=buffer.size)
    assert int(counts.min()) >= 1 and int(counts.max()) <= 2 and int(counts.sum()) == 20
