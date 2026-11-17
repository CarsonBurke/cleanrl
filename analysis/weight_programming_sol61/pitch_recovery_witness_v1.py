"""Replay pre-flip states from a known failure with and without pitch feedback.

These deliberately selected states are a mechanism diagnostic. Their seeds
have already been used for an endpoint, and no reset score is reported here.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.launch_endpoint_v1 import load_policy
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_programming_sol61.pitch_guard_v1 import PitchGuard
from analysis.weight_space import core

TICKS = (149, 150, 151, 152, 154)
HORIZON = 220


@torch.no_grad()
def replay(actor, ckpt, integration, row, batch_size, seed):
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", batch_size, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, batch_size, rows=np.full(batch_size, row))
    try:
        envs.reset(seed=seed)
        states = np.repeat(integration[:1], batch_size, axis=0)
        states[:len(integration)] = integration
        raw = core.restore_states(envs, states)
        graph = CapturedActor(actor, torch.zeros(batch_size, 34, device=core.DEVICE))
        rewards, pitches, velocities, activation = [], [], [], []
        for _ in range(HORIZON):
            x = np.column_stack((norm(raw), raw.astype(np.float32)))
            output = graph(torch.as_tensor(x, device=core.DEVICE)).cpu().numpy()
            raw, reward, term, trunc, _ = envs.step(output[:, :6])
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected pitch branch boundary")
            rewards.append(reward[:len(integration)].copy())
            pitches.append(raw[:len(integration), 1].copy())
            velocities.append(raw[:len(integration), 8].copy())
            activation.append(output[:len(integration), 6].copy())
    finally:
        envs.close()
    r, q, v, active = map(np.asarray, (rewards, pitches, velocities, activation))
    return {"return_per_step": r.mean(0).tolist(), "max_abs_pitch": np.abs(q).max(0).tolist(),
            "final_speed": v[-20:].mean(0).tolist(), "activation_count": active.sum(0).tolist(),
            "pitch": q.T.tolist(), "speed": v.T.tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    p.add_argument("guard", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    endpoint = json.loads(args.endpoint.read_text())
    guard = json.loads(args.guard.read_text())
    if any(x["sha256"] != ckpt.file_sha256 for x in (endpoint, guard)):
        raise ValueError("Source checkpoint mismatch")
    artifact, _ = load_policy(endpoint["artifact"])
    known = np.asarray(endpoint["arms"]["launch_c8_mean"]["modes"]["mean"]["returns"])
    row = int(known.argmin())
    snapshots = []

    def capture(tick, envs):
        if tick in TICKS:
            snapshots.extend(core.capture_states(envs, [row]))

    result = evaluate(artifact.actor, artifact, endpoint["episodes"], endpoint["seed"], on_state=capture)
    if not np.array_equal(result["return"], known):
        raise RuntimeError("Known trajectory failed exact replay")
    integration = np.asarray(snapshots)
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    source = SourceRule(ref, core.beta_mean)
    arms = [("source_c8_mean", Reference(ref, core.beta_mean)),
            ("pitch_guard", PitchGuard(source, guard["weights"], 0.20))]
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_pitch_witness__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "endpoint_sha256": core.sha256(args.endpoint),
              "guard_sha256": core.sha256(args.guard), "seed": endpoint["seed"] + row,
              "normalization_row": row % len(ckpt.obs_means), "branch_ticks": TICKS,
              "horizon": HORIZON, "tensorboard_run": str(run), "arms": {}}
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Each point is a selected pre-flip captured state from a used seed.", 0)
        for name, actor in arms:
            data = replay(actor, ckpt, integration, row % len(ckpt.obs_means), endpoint["episodes"], endpoint["seed"])
            report["arms"][name] = data
            for i, val in enumerate(data["return_per_step"]):
                writer.add_scalar(f"diagnostics/{name}/return_per_step", val, i)
            print(name, {key: data[key] for key in ("return_per_step", "max_abs_pitch", "activation_count")},
                  flush=True)
    core.write_json(args.output, report)


if __name__ == "__main__":
    main()
