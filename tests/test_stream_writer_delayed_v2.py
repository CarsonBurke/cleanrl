"""Compare single-slot online replay with the exact transition used by the actor."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

from cleanrl.ppo_continuous_action_stream_writer_delayed_v2 import Agent, Args, OnlineUpdate, DelayedWriter, delayed_advantage, make_policy
from cleanrl.shared.runtime import configure_runtime


def test_policy_and_update_graphs_use_the_current_transition_once():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    args = Args()
    n = args.num_envs
    env = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1, 1, (6,)),
        single_observation_space=gym.spaces.Box(-10, 10, (17,)),
    )

    def setup():
        torch.manual_seed(1)
        agent = Agent(env).cuda()
        agent.normalize_matrices()
        return agent, DelayedWriter(agent, args, "cuda")

    reference, eager = setup()
    agent, direct = setup()
    policy = make_policy(agent, n, (17,), "cuda")
    update = OnlineUpdate(agent, direct, policy)
    rng = np.random.default_rng(1)
    for step in range(36):
        torch.testing.assert_close(direct.metrics, eager.metrics)
        for p, q in zip(agent.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q)
        obs = rng.standard_normal((n, 17), dtype=np.float32)
        action = policy.step(obs)
        # The exact native draws drive the same reference transition. Recomputing
        # the inverse affine action transform would introduce rounding differences.
        native = policy.outputs["native"][0].clone()
        torch.testing.assert_close(torch.as_tensor(action, device="cuda"), 2 * native - 1)
        torch.testing.assert_close(policy.observations[0], torch.as_tensor(obs, device="cuda"))
        reward = rng.standard_normal(n, dtype=np.float32)
        successor = rng.standard_normal((n, 17), dtype=np.float32)
        terminated = np.arange(n) == step
        truncated = np.arange(n) == step + 1
        update(reward, successor, terminated, truncated)
        eager.step(torch.as_tensor(obs, device="cuda"), native, torch.as_tensor(reward, device="cuda"),
                   torch.as_tensor(successor, device="cuda"), torch.as_tensor(terminated, device="cuda"),
                   torch.as_tensor(truncated, device="cuda"))
        assert direct.metrics[-1] == step + 1
        torch.testing.assert_close(direct.rule, eager.rule)
    torch.testing.assert_close(direct.metrics, eager.metrics)
    for p, q in zip(agent.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p, q)


def test_advantages_do_not_cross_reset():
    delta = torch.tensor([[1., 1.], [2., 2.], [4., 4.]], device="cuda")
    done = torch.tensor([[True, False], [False, True], [False, False]], device="cuda")
    torch.testing.assert_close(delayed_advantage(delta, done, .5), delta.new_tensor([1., 2.]))
