"""Build an observation-phase controller from substep orbit samples.

A 50 ms command may begin between the six nominal samples. Fit an equivalent
held command at each of the 30 substep states. The local feedback penalizes
deviation transverse to the orbit and leaves timing error to phase selection.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import torch
from scipy.optimize import least_squares

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_policy_continuation_v1 import Mode
from analysis.weight_programming_sol61.periodic_lqr_v1 import DIM, MOTORS, STATE_COLUMNS, perturbations, shoot
from analysis.weight_space import core

SUBSTEPS = 5
LOCAL_DIM = DIM + MOTORS


def dense_reference(orbit):
    env = gymnasium.make("HalfCheetah-v4")
    try:
        base = env.unwrapped
        core.control.set_integration_state(base, np.asarray(orbit["physics"][0]))
        mujoco.mj_forward(base.model, base.data)
        core.control.set_integration_state(base, np.asarray(orbit["physics"][0]))
        states = []
        for command in orbit["tape"]:
            base.data.ctrl[:] = command
            for _ in range(SUBSTEPS):
                states.append(core.control.integration_state(base))
                mujoco.mj_step(base.model, base.data)
        states = np.asarray(states)
        raw = states[:, STATE_COLUMNS]
        error = np.max(np.abs(raw[::SUBSTEPS] - np.asarray(orbit["path"])))
        if error > 1e-6:
            raise RuntimeError(f"Reference substeps disagree with native rollout: {error:g}")
        return states, raw, float(error)
    finally:
        env.close()


def program(orbit, target):
    states, path, parity = dense_reference(orbit)
    scale = np.asarray(orbit["scale"])
    nominal = np.asarray(orbit["tape"])
    count = len(path)
    tangent = (np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0)) / scale
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    projection = np.eye(DIM) - tangent[:, :, None] * tangent[:, None, :]
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 2 * LOCAL_DIM, backend="native", num_threads=2)
    n = 2 * LOCAL_DIM
    limit = np.ones(LOCAL_DIM)
    zeros = np.zeros((n, DIM))
    tapes, dynamics, gains, defects = [], [], [], []
    try:
        envs.reset(seed=611696)
        for k, state in enumerate(states):
            successor = (k + SUBSTEPS) % count
            phase, substep = divmod(k, SUBSTEPS)
            fraction = substep / SUBSTEPS
            start = (1 - fraction) * nominal[phase] + fraction * nominal[(phase + 1) % len(nominal)]
            shift = (path[k] - path[successor]) / scale
            proj = projection[successor]

            def residual(commands):
                delta, _, _, _ = shoot(envs, state, zeros, scale, commands[:, None, :])
                return np.column_stack(((delta + shift) @ proj, 0.20 * (delta + shift),
                                        0.04 * (commands - start)))

            def fun(command):
                return residual(np.repeat(command[None], n, axis=0))[0]

            if substep:
                result = least_squares(fun, start, bounds=(-1.0, 1.0), diff_step=1e-4, max_nfev=12)
                command = result.x
            else:
                command = start
            point = np.r_[np.zeros(DIM), command]
            perturb, widths = perturbations(point, -limit, limit)
            offset = perturb[:, :DIM]
            delta, _, _, _ = shoot(envs, state, offset, scale, perturb[:, None, DIM:])
            plus, minus = np.split(delta + offset, 2)
            derivative = ((plus - minus) / widths[:, None]).T
            tapes.append(command)
            dynamics.append((derivative[:, :DIM], derivative[:, DIM:]))
            defects.append(float(np.linalg.norm(fun(command)[:DIM]) / np.sqrt(DIM)))
        # Five interleaved six-tick local models share a geometric path.
        gains = np.zeros((count, MOTORS, DIM))
        r = np.eye(MOTORS) * 2.0
        for offset in range(SUBSTEPS):
            p = np.eye(DIM)
            for _ in range(45):
                for k in reversed(range(offset, count, SUBSTEPS)):
                    a, b = dynamics[k]
                    successor = (k + SUBSTEPS) % count
                    # A tangent error can be absorbed by changing the observed phase.
                    p_next = projection[successor] @ p @ projection[successor]
                    gain = np.linalg.solve(r + b.T @ p_next @ b, b.T @ p_next @ a)
                    closed = a - b @ gain
                    p = projection[k] + gain.T @ r @ gain + closed.T @ p_next @ closed
                    gains[k] = gain @ projection[k]
    finally:
        envs.close()
    print("dense", target, "parity", parity, "transverse defects", np.quantile(defects, [0, .5, 1]), flush=True)
    return {"path": path.tolist(), "scale": scale.tolist(), "tape": np.asarray(tapes).tolist(),
            "gain": gains.tolist(), "defect": defects, "substep_parity": parity}


class Transverse(torch.nn.Module):
    def __init__(self, source, program, radius, strength, stride=1):
        super().__init__()
        self.source = source
        self.radius = radius
        self.strength = strength
        for key in ("path", "scale", "tape", "gain"):
            value = np.asarray(program[key])
            self.register_buffer(key, torch.tensor(value if key == "scale" else value[::stride],
                                                    dtype=torch.float32, device=core.DEVICE))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        error = (raw[:, None] - self.path) / self.scale
        distance, phase = error.square().mean(-1).min(-1)
        error = error.gather(1, phase[:, None, None].expand(-1, 1, DIM)).transpose(1, 2)
        candidate = (self.tape[phase] - (self.gain[phase] @ error).squeeze(-1)).clamp(-1, 1)
        z = ((self.radius**2 - distance) / (self.radius**2 - 0.08**2)).clamp(0, 1)
        weight = self.strength * z.square() * (3 - 2 * z)
        action = base + weight[:, None] * (candidate - base)
        return torch.cat((action, (distance < 0.12**2)[:, None],
                          torch.zeros_like(weight[:, None]), distance.sqrt()[:, None]), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("--seed", type=int, default=611728)
    p.add_argument("--episodes", type=int, default=32)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.capture.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Orbit checkpoint mismatch")
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8).eval()
    source = Mode(ref)
    programs = {target: program(saved["orbits"][str(target)], target) for target in (11.0, 12.4)}
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "capture_sha256": core.sha256(args.capture), "programs": programs, "arms": {}}
    core.write_json(args.output, report)
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for target, stride, strength in ((11.0, 1, 0.75), (11.0, 5, 0.75), (12.4, 1, 0.75), (12.4, 1, 0.35)):
        cfg = {"target": target, "stride": stride, "strength": strength, "radius": 0.32}
        arms.append((f"transverse_{target:g}_stride{stride}_g{strength:g}",
                     Transverse(source, programs[target], 0.32, strength, stride), "mode", cfg))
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
        scalars = 13263 + (sum(x.numel() for x in actor.buffers()) + 2 if config else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry["orbit_fraction"]["mean"],
              entry.get("paired_vs_source_c8_mode"), flush=True)


if __name__ == "__main__":
    main()
