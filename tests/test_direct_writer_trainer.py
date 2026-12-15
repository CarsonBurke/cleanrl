"""Compare manual graph replay against uncaptured compiled PPO updates on AMD."""
from types import SimpleNamespace

import gymnasium as gym
import torch

from cleanrl.ppo_continuous_action_direct_writer_v1 import Agent, Args, DirectUpdate, ppo_loss, validate_args
from cleanrl.shared.direct_writer import DirectWriter
from cleanrl.shared.runtime import configure_runtime


def make_learner(capture):
    torch.manual_seed(1)
    args = validate_args(Args(capture_update=capture, lifetime_writes=2))
    env = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1, 1, (6,)),
        single_observation_space=gym.spaces.Box(-10, 10, (17,)),
    )
    agent = Agent(env, args.splitk_chunks).cuda()
    agent.normalize_matrices()
    writer = DirectWriter(agent, args, "cuda")
    return args, agent, writer


@torch.no_grad()
def rollout(agent, size):
    obs = torch.randn(size, 17, device="cuda")
    native = torch.rand(size, 6, device="cuda").clamp(1e-4, 1 - 1e-4)
    alpha, beta, value = agent.get_policy_and_value(obs)
    return dict(
        observations=obs, native_actions=native, old_logprobs=agent.action_logprob(alpha, beta, native),
        advantages=torch.randn(size, device="cuda"), returns=torch.randn(size, device="cuda"),
        old_values=value.flatten(),
    )


def make_update(args, agent, writer, fields):
    def loss(**inputs):
        return ppo_loss(agent, args=args, **inputs)

    return DirectUpdate(agent, writer, loss, fields, args)


def test_capture_restores_state_and_replays_latest_rule_scale_and_data():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    reference, captured = make_learner(False), make_learner(True)
    size = reference[0].batch_size
    indices = torch.arange(size, device="cuda")
    fields = rollout(reference[1], size)
    updates = [make_update(*setup, fields) for setup in (reference, captured)]
    for epoch in range(2):
        if epoch:
            fields = rollout(reference[1], size)
        for update in updates:
            direct = update.writer
            assert direct.age.item() == 2 * epoch
            direct.lr.fill_(0.0024 / (epoch + 1))
            direct.observe(direct.lr.new_tensor(float(epoch)))
            update.stage(fields)
        for _ in range(2):
            expected, actual = (update(indices) for update in updates)
            torch.testing.assert_close(actual, expected)
            for a, b in zip(reference[1].parameters(), captured[1].parameters(), strict=True):
                torch.testing.assert_close(a, b)
            torch.testing.assert_close(reference[2].capture_tensors(), captured[2].capture_tensors())

    for update in updates:
        metrics = update.writer.observe(update.writer.lr.new_tensor(1.5), final=True)
        assert metrics["direct/writes"] == 2
        assert metrics["direct/replay_error"] < 1e-5
    torch.testing.assert_close(reference[2].rule, captured[2].rule)
