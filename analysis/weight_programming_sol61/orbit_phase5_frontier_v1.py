"""Measure the actual phase-five handoff basin beyond the frozen entry gate."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_ramp_packed_v1 import PackedRamp, load_packed
from analysis.weight_space import core


class EntryProbe(PackedRamp):
    def continuation(self, distance, effort):
        allowed, _ = super().continuation(distance, effort)
        return allowed | self.first, None

    def update_stage(self, active, step, retreat):
        super().update_stage(active, step, retreat)
        self.first.zero_()


def collect(ckpt, source, policy, slots):
    path, scale, gain = (getattr(policy.actor, name).cpu().numpy() for name in ("path", "scale", "gain"))
    samples, rows, groups = [], [], []
    last = np.full((2, slots), -100)
    count = np.zeros((2, slots), dtype=int)

    def inspect(tick, envs):
        if not 90 <= tick < 950:
            return
        raw = envs.observations
        e = (raw[:, None] - path) / scale
        d = np.square(e).mean(-1)
        effort = np.abs(e[:, 5] @ gain[5].T).max(-1)
        near = (d.argmin(1) == 5) & (d[:, 5] < 0.30**2) & (effort < 0.28) & (raw[:, 8] >= 9.5)
        current = (d[:, 5] < 0.225**2) & (effort < 0.18)
        for i, mask in enumerate((current, ~current)):
            valid = near & mask & (tick - last[i] >= 34) & (count[i] < 4)
            selected = np.flatnonzero(valid)
            if len(selected):
                samples.extend(core.capture_states(envs, selected))
                rows.extend(selected.tolist())
                groups.extend([i] * len(selected))
                last[i, selected] = tick
                count[i, selected] += 1

    evaluate(Reference(source, core.beta_mean), ckpt, slots, 614464, on_state=inspect)
    return np.asarray(samples), np.asarray(rows), np.asarray(groups)


@torch.no_grad()
def probe(artifact, ckpt, states, rows):
    n = len(rows)
    policy, _ = load_packed(artifact, n, track_metrics=False)
    actor = policy.actor
    actor.__class__ = EntryProbe
    actor.register_buffer("first", torch.ones((), dtype=torch.bool, device=core.DEVICE))
    norm = core.FrozenObsNorm(ckpt, n, rows=rows)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    try:
        envs.reset(seed=614480)
        raw = core.restore_states(envs, states)
        x = torch.as_tensor(np.column_stack((norm(raw), raw.astype(np.float32))), device=core.DEVICE)
        graph = CapturedActor(actor, x)
        actor.reset()
        actor.phase.fill_(5)
        actor.first.fill_(True)
        streak = np.zeros(n, dtype=int)
        uninterrupted = np.ones(n, bool)
        ret = np.zeros(n)
        next_error = None
        for tick in range(180):
            x = torch.as_tensor(np.column_stack((norm(raw), raw.astype(np.float32))), device=core.DEVICE)
            output = graph(x).cpu().numpy()
            raw, reward, terminated, truncated, _ = envs.step(output[:, :6])
            if terminated.any() or truncated.any():
                raise RuntimeError("Unexpected frontier branch boundary")
            if tick == 0:
                next_error = (raw - actor.path[0].cpu().numpy()) / actor.scale.cpu().numpy()
            uninterrupted &= output[:, 6].astype(bool)
            streak += uninterrupted
            ret += reward
    finally:
        envs.close()
    return streak, ret / 180, next_error


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    endpoint = json.loads(args.endpoint.read_text())
    artifact = endpoint["artifact"]
    if endpoint["artifact_sha256"] != core.sha256(artifact):
        raise ValueError("Artifact hash mismatch")
    ckpt = core.load_control()
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    policy, _ = load_packed(artifact, 16)
    states, rows, groups = collect(ckpt, source, policy, 16)
    if not len(rows):
        raise RuntimeError("No phase-five approaches found")
    streak, reward, next_error = probe(artifact, ckpt, states, rows)
    path, scale, gain = (getattr(policy.actor, name).cpu().numpy() for name in ("path", "scale", "gain"))
    e = (states[:, 2:19] - path[5]) / scale
    d = np.square(e).mean(1)**0.5
    effort = np.abs(e @ gain[5].T).max(1)
    next_rms = np.square(next_error).mean(1)**0.5
    summary = {}
    for i, label in enumerate(("inside", "frontier")):
        selected = groups == i
        summary[label] = {"attempts": int(selected.sum()), "streak100": int((selected & (streak >= 100)).sum()),
                          "streak180": int((selected & (streak == 180)).sum()),
                          "mean_branch_reward": float(reward[selected].mean()) if selected.any() else None}
    data = [{"row": int(rows[i]), "group": int(groups[i]), "rms": float(d[i]),
             "effort": float(effort[i]), "next_rms": float(next_rms[i]),
             "error": e[i].tolist(), "next_error": next_error[i].tolist(),
             "streak": int(streak[i]), "branch_reward": float(reward[i])} for i in range(len(rows))]
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_phase5_frontier__1__{int(time.time())}"
    report = {"endpoint_sha256": core.sha256(args.endpoint), "code_sha256": core.sha256(__file__),
              "calibration_seed": 614464, "summary": summary, "states": data, "tensorboard_run": str(run)}
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        for i, item in enumerate(data):
            writer.add_scalar("diagnostics/streak", item["streak"], i)
            writer.add_scalar("diagnostics/next_rms", item["next_rms"], i)
            writer.add_scalar("diagnostics/branch_reward", item["branch_reward"], i)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
