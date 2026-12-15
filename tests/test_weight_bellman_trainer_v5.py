"""GPU contracts for live weight-conditioned action and update graph replay."""
from contextlib import closing

import numpy as np
import pytest
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm
from cleanrl.shared.weight_bellman_v5 import ScalarWeightBellman
from cleanrl.weight_belief.weight_bellman_hc_v5 import Args, OnlineUpdate, make_policy, save_audit_state
from scripts.audit_sepclip_physics import integration_state


def params(learner):
    return [p for opt in learner.optimizers for group in opt.param_groups for p in group["params"]]


@pytest.mark.parametrize("derivative_weight", [0.0, 1.0])
def test_weight_bellman_online_replay_matches_eager_transitions(derivative_weight):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    args = Args(derivative_weight=derivative_weight, calibration_steps=1, capacity=1024)
    device = torch.device("cuda")
    n = args.num_envs

    def setup():
        torch.manual_seed(args.seed)
        return ScalarWeightBellman(17, 6, args, device)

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
        torch.testing.assert_close(learner.w, eager.w)
        torch.testing.assert_close(learner.metrics, eager.metrics)
        torch.testing.assert_close(learner.target.state_dict(), eager.target.state_dict())
        torch.testing.assert_close(learner.target_writer.state_dict(), eager.target_writer.state_dict())
        torch.testing.assert_close(params(learner), params(eager))


def test_audit_snapshot_preserves_timeout_free_forks(tmp_path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    args = Args(capacity=1024)
    n = args.num_envs
    torch.manual_seed(args.seed)
    learner = ScalarWeightBellman(17, 6, args, torch.device("cuda"))
    obs_norm = VectorObsNorm(n, (17,))
    rew_norm = VectorRewardNorm(n, args.gamma)
    path = tmp_path / "state_512.pt"
    with closing(make_mujoco_vector_env(args.env_id, n, num_threads=2)) as envs:
        raw, _ = envs.reset(seed=args.seed)
        obs = obs_norm.normalize(raw)
        # Synthetic phase offsets stress the strict 512-step timeout boundary.
        envs._episode_lengths[:] = np.arange(n) * 2
        rew_norm.returns[:] = np.arange(n)
        save_audit_state(path, learner, envs, obs, obs_norm, rew_norm, 1512 * n)
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert state["args"] == vars(args)
        assert state["step"] == 1512 * n
        rows = np.linspace(0, 243, 96, dtype=int)
        np.testing.assert_array_equal(state["rows"], rows)
        np.testing.assert_array_equal(state["age"], rows * 2)
        np.testing.assert_array_equal(state["obs"], obs[rows])
        np.testing.assert_array_equal(state["physics"], np.stack([integration_state(envs._bases[i]) for i in rows]))
        torch.testing.assert_close(state["w"], learner.w[rows].cpu())
        for name in ("target", "target_writer"):
            expected = {k: v.cpu() for k, v in getattr(learner, name).state_dict().items()}
            torch.testing.assert_close(state[name], expected)
        for name, norm in (("obs_norm", obs_norm), ("rew_norm", rew_norm)):
            for field in ("means", "variances", "counts", "returns"):
                if hasattr(norm, field):
                    np.testing.assert_array_equal(state[name][field], getattr(norm, field)[rows])
