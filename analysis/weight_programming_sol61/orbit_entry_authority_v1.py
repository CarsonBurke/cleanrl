"""Test whether a bounded phase-five correction can widen the real handoff basin."""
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
from analysis.weight_programming_sol61.orbit_landing_gate_v1 import LandingGate, load_landing
from analysis.weight_programming_sol61.orbit_phase5_frontier_v1 import EntryProbe, collect
from analysis.weight_space import core


class ForcedLanding(EntryProbe, LandingGate):
    pass


def transition(env, states, command):
    core.restore_states(env, states)
    raw, _, term, trunc, _ = env.step(command)
    if term.any() or trunc.any():
        raise RuntimeError("Unexpected entry boundary")
    return raw


def improve(env, states, command, target, scale):
    error = (transition(env, states, command) - target) / scale
    jac = []
    for direction in np.eye(6) * 0.012:
        plus = (command + direction).clip(-1, 1)
        minus = (command - direction).clip(-1, 1)
        width = (plus - minus).sum(1)
        jac.append((transition(env, states, plus) - transition(env, states, minus))
                   / (scale * width[:, None]))
    b = np.stack(jac, axis=-1)
    bt = b.transpose(0, 2, 1)
    delta = np.linalg.solve(bt @ b + 0.12 * np.eye(6), -(bt @ error[..., None]))[..., 0]
    chosen = command.copy()
    base = np.linalg.norm(error, axis=1)
    best = base.copy()
    for fraction in (1.0, 0.35):
        action = (command + fraction * delta.clip(-0.22, 0.22)).clip(-1, 1).astype(np.float32)
        residual = np.linalg.norm((transition(env, states, action) - target) / scale, axis=1)
        accept = residual < best
        chosen[accept] = action[accept]
        best = np.minimum(best, residual)
    return chosen.astype(np.float32), base / np.sqrt(17), best / np.sqrt(17)


@torch.no_grad()
def probe(artifact, ckpt, states, rows):
    count = len(states)
    policy, _ = load_landing(artifact, count, actor_type=ForcedLanding)
    actor = policy.actor
    actor.register_buffer("first", torch.ones((), dtype=torch.bool, device=core.DEVICE))
    norm = core.FrozenObsNorm(ckpt, count, rows=rows)
    env = core.make_mujoco_vector_env("HalfCheetah-v4", count, backend="native", num_threads=2)

    def input_tensor(raw):
        return torch.as_tensor(np.column_stack((norm(raw), raw.astype(np.float32))), device=core.DEVICE)

    def restore():
        actor.reset()
        actor.phase.fill_(5)
        actor.first.fill_(True)
        return core.restore_states(env, states)

    try:
        env.reset(seed=615744)
        graph = CapturedActor(actor, input_tensor(restore()))
        command = graph(input_tensor(restore())).cpu().numpy()[:, :6].copy()
        chosen, old_rms, new_rms = improve(
            env, states, command, actor.path[0].cpu().numpy(), actor.scale.cpu().numpy())
        results = {}
        for label, first_action in (("original", command), ("corrected", chosen)):
            raw = restore()
            live = np.ones(count, bool)
            streak = np.zeros(count, int)
            returns = np.zeros(count)
            for tick in range(180):
                output = graph(input_tensor(raw)).cpu().numpy()
                raw, reward, term, trunc, _ = env.step(first_action if tick == 0 else output[:, :6])
                if term.any() or trunc.any():
                    raise RuntimeError("Unexpected entry branch boundary")
                live &= output[:, 6].astype(bool)
                streak += live
                returns += reward
            results[label] = dict(streak=streak.tolist(), survived180=int((streak == 180).sum()),
                                  branch_return=returns.tolist())
    finally:
        env.close()
    return results, old_rms, new_rms, chosen - command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    args = p.parse_args()
    endpoint = json.loads(args.endpoint.read_text())
    artifact = endpoint["artifact"]
    if endpoint["artifact_sha256"] != core.sha256(artifact):
        raise ValueError("Artifact hash mismatch")
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    policy, _ = load_landing(artifact, 16)
    states, rows, groups = collect(ckpt, source, policy, 16)
    results, old, new, delta = probe(artifact, ckpt, states, rows)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_entry_authority__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), artifact_sha256=endpoint["artifact_sha256"],
                  tensorboard_run=str(run), arms=results, rows=rows.tolist(), groups=groups.tolist(),
                  old_rms=old.tolist(), new_rms=new.tolist(), delta=delta.tolist(),
                  observations=states[:, 2:19].tolist())
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Captured approach index. Oracle branch diagnostic.", 0)
        for i in range(len(rows)):
            writer.add_scalar("diagnostics/original_rms", old[i], i)
            writer.add_scalar("diagnostics/corrected_rms", new[i], i)
            for name, result in results.items():
                writer.add_scalar(f"diagnostics/{name}_streak", result["streak"][i], i)
    print({name: result["survived180"] for name, result in results.items()},
          "mean RMS", old.mean(), new.mean(), flush=True)


if __name__ == "__main__":
    main()
