"""Provisional updates use sampled histories, and terminal credit replaces them."""
from types import SimpleNamespace

import gymnasium as gym
import torch

from cleanrl.ppo_continuous_action_stream_mediated_v2 import Agent, ProvisionalCredit
from cleanrl.shared.runtime import configure_runtime


def test_fixed_history_location_derivative_ignores_noise_score():
    center = torch.tensor([.4, -.2], device="cuda")
    a = ProvisionalCredit(center.clone(), .002)
    b = ProvisionalCredit(center + 1., .002)
    a.reset()
    b.reset()
    for i in range(3):
        path = center * (i + 1)
        for value, score in ((a, 3 * path), (b, -2 * path)):
            value.add(score, path, center[0], center[1], center[0])
        torch.testing.assert_close(b.center - a.center, torch.ones_like(center))
    assert not torch.equal(a.total, b.total)
    assert (a.center - a.start).abs().max() <= .002001


def test_captured_writes_grade_each_response_once_across_blocks():
    import numpy as np
    from cleanrl.ppo_continuous_action_stream_mediated_v2 import OnlineWriter, Args, OnlineUpdate, make_policy

    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    env = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1, 1, (6,)),
        single_observation_space=gym.spaces.Box(-10, 10, (17,)),
    )
    args = Args(num_envs=16, lifetime_steps=8, verify_steps=3)
    agent = Agent(env).cuda()
    agent.normalize_matrices()
    direct = OnlineWriter(agent, args, "cuda")
    policy = make_policy(agent, 16, (17,), "cuda")
    update = None
    rng = np.random.default_rng(1)
    flags = np.zeros(16, dtype=bool)
    count = 0
    for length in (8, 5):
        direct.start_block(length)
        initial = direct.rule.clone()
        records = []
        for i in range(length):
            policy.step(rng.standard_normal((16, 17), dtype=np.float32))
            raw = rng.standard_normal(16, dtype=np.float32) + i
            data = (raw / 10, rng.standard_normal((16, 17), dtype=np.float32), flags, flags, raw)
            if update is None:
                update = OnlineUpdate(agent, direct, policy, example=data)
            update(*data)
            count += 1
            records.append(raw.mean())
            assert torch.equal(direct.rule, initial) == (i == 0)
            assert direct.metrics[2] == count
            assert direct.metrics[1] < 1e-6
            assert torch.isfinite(direct.metrics).all()
        result = direct.finish_block()
        assert result["stream/graded_writes"] == length - 1
        assert result["stream/online_changes"] == length - 1
        assert result["stream/movement"] > 0
        torch.testing.assert_close((direct.rule - initial).norm(), result["stream/movement"])
        assert abs(result["stream/terminal"].item() - np.mean(records[-3:])) < 1e-5
