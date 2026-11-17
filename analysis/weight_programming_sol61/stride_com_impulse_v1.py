"""Write contact-phase torque directions from whole-body horizontal impulse.

Motor torques can move the torso without accelerating the whole animal.
Measure center-of-mass response in MuJoCo, then penalize simultaneous
transverse posture changes before writing a small source-relative field.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_differential_value_v1 import ValueField
from analysis.weight_programming_sol61.orbit_phase_authority_v1 import collect
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_space import core

DIM, MOTORS = 17, 6


@torch.no_grad()
def identify(source, ckpt, rows, states, phases, path, scale):
    n = len(rows)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 2 * n, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, 2 * n, rows=np.tile(rows, 2))
    repeated = np.tile(states, (2, 1))
    velocity = np.empty(2 * n)
    phase_b = np.empty((len(path), MOTORS, DIM))
    phase_v = np.empty((len(path), MOTORS))
    try:
        envs.reset(seed=612608)
        raw = core.restore_states(envs, repeated)
        graph = CapturedActor(source, torch.zeros(2 * n, DIM, device=core.DEVICE))
        action = graph(torch.as_tensor(norm(raw), device=core.DEVICE)).cpu().numpy()
        for joint in range(MOTORS):
            core.restore_states(envs, repeated)
            pulse = action.copy()
            pulse[:n, joint] -= 0.16
            pulse[n:, joint] += 0.16
            pulse = pulse.clip(-1, 1)
            following, _, term, trunc, _ = envs.step(pulse)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected momentum-probe boundary")
            for i, wrapper in enumerate(envs.envs):
                env = wrapper.unwrapped
                mujoco.mj_forward(env.model, env.data)
                mujoco.mj_subtreeVel(env.model, env.data)
                velocity[i] = env.data.subtree_linvel[env.model.body("torso").id, 0]
            du = pulse[n:, joint] - pulse[:n, joint]
            dx = (following[n:] - following[:n]) / scale
            dv = velocity[n:] - velocity[:n]
            for k in range(len(path)):
                choose = phases == k
                width = du[choose]
                denominator = width @ width + 0.05
                phase_b[k, joint] = width @ dx[choose] / denominator
                phase_v[k, joint] = width @ dv[choose] / denominator
    finally:
        envs.close()
    tangent = (np.roll(path, -2, 0) - path) / scale
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    projection = np.eye(DIM) - tangent[:, :, None] * tangent[:, None, :]
    shape = phase_b @ projection
    # Center-of-mass velocity is the objective. Penalize torso and joint
    # disturbances while leaving the translation speed unconstrained.
    shape[:, :, 8] = 0
    shape[:, :, [0, 1, 9, 10]] *= 1.5
    q = shape @ shape.transpose(0, 2, 1) + 0.20 * np.eye(MOTORS)
    direction = np.linalg.solve(q, phase_v[..., None]).squeeze(-1)
    direction /= np.maximum(np.abs(direction).max(1, keepdims=True), 1e-6)
    gain = (direction * phase_v).sum(1)
    return direction, gain, phase_v, np.linalg.norm((direction[:, None] @ shape).squeeze(1), axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("--seed", type=int, default=612640)
    p.add_argument("--episodes", type=int, default=48)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.capture.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Orbit checkpoint mismatch")
    orbit = saved["orbits"]["11.0"]
    path, scale = np.asarray(orbit["path"]), np.asarray(orbit["scale"])
    agent = core.build_agent(ckpt.model)
    ref = ConcentrationReference(agent.actor, 8).eval()
    source = SourceRule(ref, core.beta_mean)
    rows, phases, states, _ = collect(SimpleNamespace(actor=ref, action_low=agent.action_low,
                                                       action_scale=agent.action_scale),
                                      ckpt, path, scale, seed=612592)
    direction, gain, response, shape = identify(source, ckpt, rows, states, phases, path, scale)
    order = np.argsort(gain / (0.15 + shape))[::-1]
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "capture_sha256": core.sha256(args.capture), "calibration_seed": 612592,
              "directional_com_speed_response": gain.tolist(), "shape_response": shape.tolist(),
              "motor_com_response": response.tolist(), "phase_order": order.tolist(),
              "directions": direction.tolist(), "arms": {}}
    print("phase responses", gain, shape, order, flush=True)
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for phases_used, amp in ((2, 0.04), (2, 0.10), (6, 0.04)):
        bias = np.zeros_like(direction)
        bias[order[:phases_used]] = direction[order[:phases_used]]
        actor = ValueField(source, path, scale, bias, np.zeros((len(path), DIM, MOTORS)), amp)
        arms.append((f"com_{phases_used}_a{amp:g}", actor, "mean",
                     {"phase_count": phases_used, "amplitude": amp, "bias": bias.tolist()}))
    for name, actor, mode, config in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if config:
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        scalars = 13263 + (sum(v.numel() for v in actor.buffers()) + 1 if config else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()
