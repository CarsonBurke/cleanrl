"""Paired HalfCheetah interventions on saved scalar Weight Bellman snapshots.

Run via mlq with --folder pointing to the trainer's snapshot directory.
Each output row is a central difference per unit of weight displacement.
The tail intervention fixes the first action in both the simulator and writer.
"""
import argparse
import json
import random
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.weight_bellman import direct_gradient, policy
from cleanrl.shared.weight_bellman_v5 import ScalarWeightBellman
from cleanrl.weight_belief.weight_bellman_hc_v5 import AUDIT_UPDATES, Args
from scripts.weight_belief.audit_hc import LENGTHS, N, pair


def directions(agent, obs, w, generator):
    weights = w.detach().requires_grad_()
    action = policy(obs, weights)
    q1, q2, _ = agent.target(obs, weights, action)
    full, da = torch.autograd.grad(torch.minimum(q1, q2).sum(), (weights, action))
    # Differentiate at fixed action independently so we can check the chain rule.
    q1, q2, _ = agent.target(obs, weights, action.detach())
    tail, = torch.autograd.grad(torch.minimum(q1, q2).sum(), weights)
    torch.testing.assert_close(full, tail + direct_gradient(obs, w, da))
    return {
        "zero": torch.zeros_like(w),
        "full": full,
        "tail": tail,
        "random": torch.randn(w.shape, dtype=w.dtype, device=w.device, generator=generator),
    }


def evaluate(env, advance, state, agent, generator):
    if len(state["rows"]) != N or len(np.unique(state["rows"])) != N:
        raise ValueError(f"Expected {N} distinct snapshot lanes")
    if np.any(state["age"] + max(LENGTHS) >= 1000):
        raise ValueError("A fork would reach the HalfCheetah time limit")
    agent.target.load_state_dict(state["target"])
    agent.target_writer.load_state_dict(state["target_writer"])
    obs = torch.as_tensor(state["obs"], dtype=torch.float32, device="cuda")
    w = state["w"].cuda()
    result = {}
    for mode, direction in directions(agent, obs, w, generator).items():
        if not direction.isfinite().all():
            raise FloatingPointError(f"Nonfinite {mode} direction")
        if mode in ("full", "tail"):
            result[f"{mode}_size"] = direction.flatten(1).norm(dim=1).cpu().numpy()
        for radius in ((0.01, 0.05) if mode == "full" else (0.01,)):
            data = pair(env, advance, state, agent, direction, radius, mode, max(LENGTHS))
            label = mode if radius == 0.01 else "full_large"
            for key, values in data.items():
                if not np.isfinite(values).all():
                    raise FloatingPointError(f"Nonfinite {label} {key}")
                if mode == "zero":
                    np.testing.assert_allclose(values, 0.0, atol=1e-6, err_msg=key)
                if mode == "tail" and key in ("raw_1", "norm_1"):
                    np.testing.assert_array_equal(values, 0.0, err_msg=key)
                result[f"{label}_{key}"] = values
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    folder = parser.parse_args().folder
    for i in AUDIT_UPDATES:
        path = folder / f"state_{i}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    first = torch.load(folder / f"state_{AUDIT_UPDATES[0]}.pt", map_location="cpu", weights_only=False)
    # Original seed-1 paired runs predate saved arguments and used default dynamics.
    cfg = Args(**first.get("args", {}))
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    generator = torch.Generator(device="cuda").manual_seed(cfg.seed)
    agent = ScalarWeightBellman(17, 6, cfg, "cuda")
    agent.target.eval()
    agent.target_writer.eval()
    summaries = {}
    with (
        closing(make_mujoco_vector_env(cfg.env_id, N, num_threads=cfg.env_threads)) as env,
        SummaryWriter(str(folder)) as log,
    ):
        env.reset(seed=cfg.seed)
        advance = make_rollout_step(env)
        for i in AUDIT_UPDATES:
            state = torch.load(folder / f"state_{i}.pt", map_location="cpu", weights_only=False)
            if state.get("args") != first.get("args"):
                raise ValueError("Inconsistent snapshot arguments")
            result = evaluate(env, advance, state, agent, generator)
            np.savez(folder / f"scalar_fork_{i}.npz", rows=state["rows"], age=state["age"], **result)
            summaries[i] = {}
            for key, values in result.items():
                summary = dict(mean=float(values.mean()), win=float((values > 0).mean()),
                               se=float(values.std(ddof=1) / np.sqrt(N)))
                summaries[i][key] = summary
                log.add_scalar(f"audit_scalar/{key}", summary["mean"], state["step"])
            for mode in ("full", "full_large", "tail", "random", "zero"):
                print("updates", i, mode, {key: summaries[i][f"{mode}_{key}"] for key in
                      ("q", "norm_512", "raw_512")}, flush=True)
    report = dict(seed=cfg.seed, lanes=N, checkpoints=summaries)
    (folder / "scalar_results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
