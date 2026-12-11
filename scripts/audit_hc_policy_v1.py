"""Paired closed-loop transfer of frozen SAC and SepClip controllers, seed 1."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from torch.nn.functional import linear, softplus
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cleanrl.shared.hc_newton_v1 import HalfCheetah, HalfCheetahVector
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import sample_beta_actions

SHA256 = "3ad05cad7c8618bb0fb00e04dfd95f673765cea67e6958c33ee57a23b230c491"


def controller(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the pinned sdpkjc HalfCheetah-v4 SAC seed-1 weights")
    actor, _, _ = torch.load(path, map_location="cuda", weights_only=True)

    def policy(obs):
        for layer in ("fc1", "fc2"):
            obs = linear(obs, actor[layer + ".weight"], actor[layer + ".bias"]).relu()
        return linear(obs, actor["fc_mean.weight"], actor["fc_mean.bias"]).tanh()

    return policy


def sepclip_controller(path, mode, n):
    """Replay every observation normalizer equally often, frozen at capture."""
    from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control

    with torch.serialization.safe_globals(
        [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.float64)),
        ]
    ):
        snapshot = torch.load(path, map_location="cuda", weights_only=True)
    if (
        snapshot["trainer_module"] != control.__name__
        or snapshot["args"]["env_id"] != "HalfCheetah-v4"
    ):
        raise ValueError("Expected a HalfCheetah-v4 SepClip control capture")
    actor = control.ResidualMLP(17, 12, output_std=0.01).cuda().eval()
    actor.load_state_dict(
        {
            k.removeprefix("actor."): v
            for k, v in snapshot["model"].items()
            if k.startswith("actor.")
        }
    )
    norm = snapshot["obs_norm"]
    lanes = len(norm["counts"])
    if n % lanes:
        raise ValueError("Every training lane must be represented equally")
    means, variances = (
        torch.as_tensor(norm[key], device="cuda").repeat(n // lanes, 1)
        for key in ("means", "variances")
    )
    scale = (variances + 1e-8).sqrt()
    low, high = snapshot["model"]["action_low"], snapshot["model"]["action_high"]

    def policy(obs):
        inputs = ((obs.double() - means) / scale).clamp(-10, 10).float()
        alpha, beta = (softplus(actor(inputs)) + 1).chunk(2, -1)
        if mode == "sepclip-beta":
            return sample_beta_actions(alpha, beta, low, high)[1]
        return low + (high - low) * (alpha / (alpha + beta))

    return policy, snapshot["global_step"]


def reference(env, policy, n, perturb=0.0):
    torch.cuda.manual_seed(1)
    # Vectorize policy inference on the same device with identical batch geometry.
    data = [mujoco.MjData(env.model) for _ in range(n)]
    for i, d in enumerate(data):
        env.reset(seed=1 if i == 0 else None)
        d.qpos[:] = env.data.qpos
        d.qpos[2] += perturb
        d.qvel[:] = env.data.qvel
    initial = np.stack(
        [np.concatenate((d.qpos, d.qvel, d.qacc_warmstart)) for d in data]
    )
    obs = initial[:, 1:18].copy()
    rewards = np.empty((1000, n))
    states = np.empty((1001, n, 27))
    states[0] = initial
    controls = np.empty((1000, n, 6), dtype=np.float32)
    for t in range(1000):
        actions = (
            policy(torch.as_tensor(obs, device="cuda", dtype=torch.float32))
            .cpu()
            .numpy()
        )
        controls[t] = actions
        for i, d in enumerate(data):
            d.ctrl[:] = actions[i]
            x = d.qpos[0]
            mujoco.mj_step(env.model, d, nstep=5)
            rewards[t, i] = (d.qpos[0] - x) / env.dt - 0.1 * np.square(actions[i]).sum()
            obs[i, :8] = d.qpos[1:]
            obs[i, 8:] = d.qvel
            states[t + 1, i, :9] = d.qpos
            states[t + 1, i, 9:18] = d.qvel
            states[t + 1, i, 18:] = d.qacc_warmstart
    return states, controls, rewards


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument(
        "--policy", choices=("sac", "sepclip-mean", "sepclip-beta"), default="sac"
    )
    args = parser.parse_args()
    configure_runtime(allow_tf32=False, matmul_precision="highest")
    n = 512
    if args.policy == "sac":
        policy, step = controller(args.weights), None
    else:
        policy, step = sepclip_controller(args.weights, args.policy, n)
    path = (
        Path("runs") / f"HalfCheetah-v4__audit_hc_{args.policy}_v1__1__{time.time_ns()}"
    )
    print(path, flush=True)
    with gym.make("HalfCheetah-v4") as wrapped, SummaryWriter(str(path)) as writer:
        env = wrapped.unwrapped
        states, controls, ref = reference(env, policy, n)
        initial = states[0]
        perturbed = reference(env, policy, n, 1e-12)[2]
        totals = ref.sum(0)
        report = {
            "native_mean": totals.mean(),
            "native_std": totals.std(),
            "native_min": totals.min(),
            "perturbed_mean": perturbed.sum(0).mean(),
            "perturbed_std": perturbed.sum(0).std(),
            "perturbed_min": perturbed.sum(0).min(),
            "perturbed_abs_median": np.median(abs(perturbed.sum(0) - totals)),
            "episodes": n,
            "weights": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
            "policy": args.policy,
            "training_step": step,
        }
        print(report, flush=True)
        for dtype in (torch.float64, torch.float32):
            engine = HalfCheetah(env.model, dtype)
            replay = torch.as_tensor(
                states[:-1].reshape(-1, 27), device="cuda", dtype=dtype
            )
            out = torch.empty_like(replay)
            engine.step(
                replay,
                torch.as_tensor(controls.reshape(-1, 6), device="cuda", dtype=dtype),
                out,
            )
            errors = abs(
                out.cpu().numpy()[:, 1:18] - states[1:].reshape(-1, 27)[:, 1:18]
            ).max(axis=1)
            sim = HalfCheetahVector(env.model, n, dtype)
            sim.state.copy_(torch.as_tensor(initial, device="cuda", dtype=dtype))
            sim.obs.copy_(sim.state[:, 1:18])
            rewards = torch.empty((1000, n), device="cuda")
            torch.cuda.manual_seed(1)
            for row in rewards:
                _, reward, _, _ = sim.step(policy(sim.obs))
                row.copy_(reward)
            assert sim.truncated.all() and torch.isfinite(rewards).all()
            raw = rewards.double().cpu().numpy()
            diff = raw.sum(0) - totals
            metrics = {
                "mean": raw.sum(0).mean(),
                "std": raw.sum(0).std(),
                "min": raw.sum(0).min(),
                "observation_max": errors.max(),
                "observation_p99": np.quantile(errors, 0.99),
                "paired_delta": diff.mean(),
                "paired_se": diff.std(ddof=1) / np.sqrt(n),
                "paired_abs_median": np.median(abs(diff)),
                "paired_abs_p95": np.quantile(abs(diff), 0.95),
            }
            for horizon in (1, 10, 100, 500, 1000):
                gap = np.abs((raw[:horizon] - ref[:horizon]).sum(0))
                writer.add_scalar(
                    f"{dtype}/median_abs_return_delta", np.median(gap), horizon
                )
                metrics[f"median_abs_delta_{horizon}"] = np.median(gap)
            report[str(dtype)] = metrics
            print(dtype, metrics, flush=True)
            (path / "audit.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
