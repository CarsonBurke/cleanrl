"""Audit fused GPU observations, costs, autoreset, terminal bootstrap and wall throughput."""

import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cleanrl.shared.hc_newton_v1 import HalfCheetahVector
from cleanrl.shared.runtime import configure_runtime


def check(env, dtype):
    n = 4096
    engine = HalfCheetahVector(env.model, n, dtype)
    start = engine.state.clone()
    engine.reset(seed=1)
    assert torch.equal(start, engine.state)
    assert (start[:, :9].abs() <= 0.1).all() and (start[:, 18:] == 0).all()
    assert abs(start[:, 9:18].std().item() - 0.1) < 0.003
    rng = np.random.default_rng(1)
    actions = rng.uniform(-1.5, 1.5, (n, 6)).astype(np.float32)
    # Force a mixed batch across the horizon, including clipped actions.
    engine.ages[::2] = 999
    obs, rewards, trunc, terminal = engine.step(torch.as_tensor(actions, device="cuda"))
    assert torch.equal(trunc, torch.arange(n, device="cuda") % 2 == 0)
    assert torch.equal(engine.ages, (~trunc).int())
    assert (engine.state[::2, 18:] == 0).all()
    assert not torch.equal(engine.state[::2], start[::2])
    assert torch.equal(obs, engine.state[:, 1:18].float())
    actual = torch.where(trunc[:, None], terminal, obs).cpu().numpy()
    expected = np.empty_like(actual, dtype=np.float64)
    reward = np.empty(n)
    env.reset(seed=1)
    for i, state in enumerate(start.cpu().numpy()):
        env.set_state(state[:9], state[9:18])
        env.data.qacc_warmstart[:] = state[18:]
        expected[i], reward[i], _, _, _ = env.step(actions[i])
    errors = {
        "observation_max": float(np.abs(actual - expected).max()),
        "reward_max": float(np.abs(rewards.cpu().numpy() - reward).max()),
    }
    print(dtype, errors, flush=True)
    limit = 1e-5 if dtype == torch.float64 else 0.005
    if not all(value < limit for value in errors.values()):
        raise AssertionError(errors)
    return errors


def measure(model, dtype, n):
    engine = HalfCheetahVector(model, n, dtype)
    initial = engine.state.clone()
    generator = torch.Generator(device="cuda").manual_seed(1)
    # One full episode plus one step to verify that the reset actually happened.
    actions = torch.empty((1001, n, 6), device="cuda", dtype=torch.float32).uniform_(
        -1, 1, generator=generator
    )
    frames = actions.unbind()
    rates = []
    for _ in range(3):
        engine.reset(seed=1)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for frame in frames:
            engine.step(frame)
        torch.cuda.synchronize()
        rates.append(n * len(frames) / (time.perf_counter() - start))
        assert (engine.ages == 1).all() and not engine.truncated.any()
        assert (
            torch.isfinite(engine.terminal).all() and torch.isfinite(engine.state).all()
        )
        assert not torch.equal(engine.state, initial)
    return {"wall_sps": rates, "median_sps": float(np.median(rates))}


def main():
    configure_runtime()
    path = Path("runs") / f"HalfCheetah-v4__audit_hc_vector_v1__1__{time.time_ns()}"
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "seed": 1,
    }
    print(path, report, flush=True)
    with gym.make("HalfCheetah-v4") as wrapped, SummaryWriter(str(path)) as writer:
        env = wrapped.unwrapped
        for dtype in (torch.float64, torch.float32):
            row = report[str(dtype)] = check(env, dtype)
            for metric, value in row.items():
                writer.add_scalar(f"{dtype}/{metric}", value, 4096)
            for n in (16, 64, 4096, 32768):
                row[n] = measure(env.model, dtype, n)
                print(dtype, n, row[n], flush=True)
                writer.add_scalar(f"{dtype}/wall_sps", row[n]["median_sps"], n)
                writer.flush()
                (path / "audit.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n"
                )


if __name__ == "__main__":
    main()
