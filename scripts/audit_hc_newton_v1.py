"""Matched one-transition errors and resident physics rates for HalfCheetah-v4.

Run via mlq with --max-parallel-runs 1. Each timing advances independent
trajectories with fresh device-resident actions. It excludes reset, policy,
reward, normalization and learning. The parity data includes cold-start
contact/limit fixtures separately from native 1,000-step random trajectories.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cleanrl.shared.hc_newton_v1 import HalfCheetah
from cleanrl.shared.runtime import configure_runtime


def stress_state(model, data, rng):
    """Push one leg past a limit and place 1 to 6 capsule ends below ground."""
    mujoco.mj_resetData(model, data)
    lo, hi = model.jnt_range[3:].T
    data.qpos[2] = rng.uniform(-np.pi, np.pi)
    data.qpos[3:] = rng.uniform(lo, hi)
    j = rng.integers(3, 9)
    high = rng.integers(2)
    data.qpos[j] = model.jnt_range[j, high] + (2 * high - 1) * rng.uniform(0.001, 0.08)
    data.qvel[:] = rng.normal(0, 3, 9)
    mujoco.mj_fwdPosition(model, data)
    half = model.geom_size[1:, 1] * data.geom_xmat[1:, 8]
    bottom = data.geom_xpos[1:, 2] - model.geom_size[1:, 0]
    ends = np.sort(np.concatenate((bottom + half, bottom - half)))
    data.qpos[1] -= ends[rng.integers(6)] + rng.uniform(0.0001, 0.02)


def fixtures(env, episodes, stress):
    model, data = env.model, env.data
    rng = np.random.default_rng(1)
    count = episodes * 1000 + stress
    before = np.empty((count, 27))
    after = np.empty_like(before)
    actions = rng.uniform(-1, 1, (count, 6)).astype(np.float32)
    contacts = np.zeros(count, dtype=int)
    for i, action in enumerate(actions):
        if i >= episodes * 1000:
            stress_state(model, data, rng)
        elif i % 1000 == 0:
            env.reset(seed=1 if i == 0 else None)
        before[i] = np.concatenate((data.qpos, data.qvel, data.qacc_warmstart))
        data.ctrl[:] = action
        for _ in range(env.frame_skip):
            mujoco.mj_step(model, data)
            contacts[i] = max(contacts[i], data.ncon)
        after[i] = np.concatenate((data.qpos, data.qvel, data.qacc_warmstart))
        if any(w.number for w in data.warning):
            raise RuntimeError(
                f"MuJoCo warning at fixture {i}: {[w.number for w in data.warning]}"
            )
    if not (np.isfinite(before).all() and np.isfinite(after).all()):
        raise FloatingPointError("Nonfinite MuJoCo fixture")
    return before, actions, after, contacts


def quantiles(values):
    return dict(
        zip(("p50", "p95", "p99", "max"), np.quantile(values, (0.5, 0.95, 0.99, 1)))
    )


def parity(engine, dtype, dataset, split, dt, writer):
    before, actions, after, contacts = dataset
    initial = torch.as_tensor(before, device="cuda", dtype=dtype)
    result = torch.empty_like(initial)
    engine.step(initial, torch.as_tensor(actions, device="cuda", dtype=dtype), result)
    raw = result.cpu().numpy()
    actual = raw.astype(np.float64, copy=False)
    if not np.isfinite(actual).all():
        raise FloatingPointError(
            f"Nonfinite GPU state at fixture {np.where(~np.isfinite(actual))[0][0]}"
        )
    # Control penalties cancel for identical clipped float32 actions. Subtract
    # each backend's actual starting x to account for FP32 input rounding.
    displacement = actual[:, 0] - before[:, 0].astype(raw.dtype)
    delta = np.abs(actual - after)
    errors = {
        "observation": delta[:, 1:18].max(axis=1),
        "position": delta[:, :9].max(axis=1),
        "velocity": delta[:, 9:18].max(axis=1),
        "warmstart": delta[:, 18:].max(axis=1),
        "reward": np.abs(displacement - (after[:, 0] - before[:, 0])) / dt,
    }
    groups = {}
    for kind, mask in (
        ("random", np.arange(len(before)) < split),
        ("stress", np.arange(len(before)) >= split),
    ):
        for ncon in [None, *np.unique(contacts[mask])]:
            subset = mask if ncon is None else mask & (contacts == ncon)
            name = kind if ncon is None else f"{kind}/contacts_{ncon}"
            groups[name] = {
                "count": int(subset.sum()),
                **{k: quantiles(v[subset]) for k, v in errors.items()},
            }
            for metric in errors:
                writer.add_scalar(
                    f"{dtype}/{name}/{metric}_max",
                    groups[name][metric]["max"],
                    len(before),
                )
        worst = np.flatnonzero(mask)[errors["observation"][mask].argmax()]
        groups[kind]["worst_row"] = int(worst)
        print(dtype, kind, json.dumps(groups[kind]), flush=True)
    writer.flush()
    return groups


def throughput(engine, dtype, resets, n, steps, repeats):
    # Eager stream launches include any GPU idle time waiting for the host.
    # Keep every action on device before timing and alternate state buffers.
    generator = torch.Generator(device="cuda").manual_seed(1)
    actions = torch.empty((steps, n, 6), dtype=dtype, device="cuda").uniform_(
        -1, 1, generator=generator
    )
    start_state = torch.as_tensor(
        resets[np.arange(n) % len(resets)], dtype=dtype, device="cuda"
    )
    a, b = torch.empty_like(start_state), torch.empty_like(start_state)
    frames = actions.unbind()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    rates = []
    for trial in range(repeats + 1):
        a.copy_(start_state)
        start.record()
        for action in frames:
            engine.step(a, action, b)
            a, b = b, a
        end.record()
        end.synchronize()
        if not torch.isfinite(a).all().item():
            raise FloatingPointError(f"Nonfinite final state for {dtype}, N={n}")
        if trial:
            rates.append(n * steps * 1000 / start.elapsed_time(end))
    return {"sps": rates, "median_sps": np.median(rates)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--stress", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="+", default=[16, 64, 4096, 32768])
    parser.add_argument(
        "--dtypes",
        nargs="+",
        choices=["float64", "float32"],
        default=["float64", "float32"],
    )
    parser.add_argument("--parity-only", action="store_true")
    args = parser.parse_args()
    if min(args.episodes, args.stress, args.steps, args.repeats, *args.sizes) < 1:
        parser.error("sample counts must be positive")
    if mujoco.__version__ != "2.3.3" or gym.__version__ != "0.29.1":
        raise RuntimeError("Expected MuJoCo 2.3.3 and Gymnasium 0.29.1")
    configure_runtime()
    report = {
        "args": vars(args),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "seed": 1,
    }
    run = Path("runs") / f"HalfCheetah-v4__audit_hc_newton_v1__1__{time.time_ns()}"
    print(run, report, flush=True)
    with gym.make("HalfCheetah-v4") as wrapped, SummaryWriter(str(run)) as writer:
        env = wrapped.unwrapped
        data = fixtures(env, args.episodes, args.stress)
        split = args.episodes * 1000
        for name in args.dtypes:
            dtype = getattr(torch, name)
            start = time.perf_counter()
            engine = HalfCheetah(env.model, dtype)
            row = report[name] = {
                "init_seconds": time.perf_counter() - start,
                "throughput": {},
            }
            row["parity"] = parity(engine, dtype, data, split, env.dt, writer)
            if not args.parity_only:
                for n in args.sizes:
                    timing = throughput(
                        engine, dtype, data[0][:split:1000], n, args.steps, args.repeats
                    )
                    row["throughput"][n] = timing
                    print(name, n, timing, flush=True)
                    writer.add_scalar(f"{name}/physics_sps", timing["median_sps"], n)
            (run / "audit.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
