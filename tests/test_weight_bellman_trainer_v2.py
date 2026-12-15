"""GPU contracts for live weight-conditioned action and update graph replay."""
import numpy as np
import pytest
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.weight_bellman_v2 import ProximalWeightBellman
from cleanrl.weight_belief.weight_bellman_hc_v2 import Args, OnlineUpdate, make_policy


def params(learner):
    return [p for opt in learner.optimizers for group in opt.param_groups for p in group["params"]]


@pytest.mark.parametrize("recursive", [False, True])
def test_weight_bellman_online_replay_matches_eager_transitions(recursive):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    args = Args(recursive=recursive, calibration_steps=1, capacity=1024)
    device = torch.device("cuda")
    n = args.num_envs

    def setup():
        torch.manual_seed(args.seed)
        return ProximalWeightBellman(17, 6, args, device)

    eager, learner = setup(), setup()
    policy = make_policy(learner, n, (17,), device)
    probe = np.zeros((n, 17), dtype=np.float32)
    first = policy.step(probe).copy()
    assert not np.array_equal(first, policy.step(probe))
    learner.reset()
    eager.reset()
    rng = np.random.default_rng(args.seed)
    update = None
    # Cross a replay-buffer wrap, with distinct terminal and timeout lanes.
    for i in range(5):
        obs = rng.standard_normal((n, 17), dtype=np.float32)
        reward = rng.standard_normal(n, dtype=np.float32)
        successor = rng.standard_normal((n, 17), dtype=np.float32)
        terminated = np.arange(n) == i
        truncated = np.arange(n) == i + 1
        fields = (reward, successor, terminated, truncated)

        action_rng = torch.cuda.get_rng_state()
        action = policy.step(obs)
        assert np.isfinite(action).all() and np.max(np.abs(action)) <= 1
        stored = policy.outputs["executed"][0]
        torch.testing.assert_close(stored, torch.as_tensor(action, device=device), atol=0, rtol=0)
        obs_tensor = torch.as_tensor(obs, device=device)
        torch.testing.assert_close(policy.observations[0], obs_tensor)
        # Same exploration noise, but use the live eager policy parameters.
        torch.cuda.set_rng_state(action_rng)
        with torch.no_grad():
            torch.testing.assert_close(eager.act(obs_tensor), stored)

        update_rng = torch.cuda.get_rng_state()
        if update is None:
            update = OnlineUpdate(learner, policy, fields)
            assert torch.equal(torch.cuda.get_rng_state(), update_rng)
            torch.testing.assert_close(params(learner), params(eager))
        update(*fields)
        torch.cuda.set_rng_state(update_rng)
        eager.step(obs_tensor, stored, *(torch.as_tensor(field, device=device) for field in fields))
        torch.testing.assert_close(learner.metrics, eager.metrics)
        torch.testing.assert_close(params(learner), params(eager))
