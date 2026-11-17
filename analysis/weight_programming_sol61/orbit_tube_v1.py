"""Blend source feedback with a phase-local, source-regularized tracking step.

Choose phase from observation each decision. The controller prices deviation
at the next phase with the periodic Riccati value and prices changing the
source action separately. A smooth tube fades correction with state error.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.periodic_lqr_v1 import DIM, MOTORS, TICKS, linearize
from analysis.weight_space import core


def program(orbit, source_cost):
    a, b = linearize(*(np.asarray(orbit[k]) for k in ("physics", "tape", "scale")))
    p = np.eye(DIM)
    q = np.eye(DIM)
    r = np.eye(MOTORS) * 0.5
    states, commands = [], []
    for _ in range(50):
        states, commands = [], []
        for ap, bp in zip(a[::-1], b[::-1]):
            curvature = bp.T @ p @ bp
            gradient = bp.T @ p @ ap
            h = curvature + source_cost * np.eye(MOTORS)
            states.append(np.linalg.solve(h, gradient))
            commands.append(np.linalg.solve(h, curvature))
            gain = np.linalg.solve(curvature + r, gradient)
            closed = ap - bp @ gain
            p = q + gain.T @ r @ gain + closed.T @ p @ closed
    return np.asarray(states[::-1]), np.asarray(commands[::-1])


class Tube(torch.nn.Module):
    def __init__(self, source, orbit, matrices, radius, strength):
        super().__init__()
        self.source = source
        self.radius = radius
        self.strength = strength
        for name, value in zip(("path", "tape", "scale", "state_gain", "action_gain"),
                               (*(orbit[key] for key in ("path", "tape", "scale")), *matrices)):
            self.register_buffer(name, torch.tensor(value, device=core.DEVICE, dtype=torch.float32))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        alpha, beta = (F.softplus(self.source(obs)) + 1).chunk(2, -1)
        base = 2 * core.beta_mode(alpha, beta) - 1
        errors = (raw[:, None] - self.path) / self.scale
        distance, phase = errors.square().mean(-1).min(1)
        e = errors.gather(1, phase[:, None, None].expand(-1, 1, DIM)).transpose(1, 2)
        nominal = self.tape[phase]
        correction = -(self.state_gain[phase] @ e
                       + self.action_gain[phase] @ (base - nominal)[..., None]).squeeze(-1)
        weight = (1 - distance / self.radius**2).clamp(0, 1).square()
        action = (base + self.strength * weight[:, None] * correction.clamp(-0.5, 0.5)).clamp(-1, 1)
        in_core = distance < 0.12**2
        # Match the evaluation interface. A streak measures proximity here.
        return torch.cat((action, in_core[:, None], torch.zeros_like(weight[:, None]),
                          distance.sqrt()[:, None]), -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("orbits", type=Path)
    parser.add_argument("--seed", type=int, default=611000)
    parser.add_argument("--episodes", type=int, default=32)
    args = parser.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.orbits.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Orbit checkpoint mismatch")
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8).eval()
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "orbit_report_sha256": core.sha256(args.orbits), "arms": {}}
    settings = [(11.0, 0.40, 0.45), (11.7, 0.40, 0.45), (12.4, 0.40, 0.45),
                (12.4, 0.65, 0.45), (12.4, 0.40, 0.85)]
    arms = [("source_c8_mode", Reference(source, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(source, core.beta_mean), "mean", None)]
    matrices = {}
    for target, radius, strength in settings:
        orbit = saved["orbits"][str(target)]
        if target not in matrices:
            matrices[target] = program(orbit, source_cost=8.0)
        arms.append((f"tube_{target:g}_r{radius:g}_g{strength:g}",
                     Tube(source, orbit, matrices[target], radius, strength), "mode",
                     {"target": target, "radius": radius, "strength": strength,
                      "state_gain": matrices[target][0].tolist(),
                      "action_gain": matrices[target][1].tolist()}))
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
