"""Steer along a family of periodic motions with a small forward-speed lead.

Match each phase at approximately the speed the animal already has, then
interpolate a slightly faster local reference. Preserve source feedback
around that reference and fade the correction at the edge of the shape tube.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_centered_feedback_v1 import source_centers
from analysis.weight_programming_sol61.orbit_policy_continuation_v1 import Mode
from analysis.weight_programming_sol61.periodic_lqr_v1 import DIM, linearize, periodic_gains
from analysis.weight_space import core

TARGETS = (11.0, 11.7, 12.4)


class Ladder(torch.nn.Module):
    def __init__(self, source, program, lead, radius, retain):
        super().__init__()
        self.source = source
        self.lead = lead
        self.radius = radius
        self.retain = retain
        for key, value in program.items():
            self.register_buffer(key, torch.tensor(value, dtype=torch.float32, device=core.DEVICE))

    def interpolate(self, bank, phase, speed):
        # Every phase has its own root speed along the orbit family.
        speeds = self.path[:, phase, 8]
        low = (speed > speeds[1]).long()
        columns = torch.arange(len(phase), device=phase.device)
        fraction = ((speed - speeds[low, columns]) /
                    (speeds[low + 1, columns] - speeds[low, columns]).clamp_min(1e-4)).clamp(0, 1)
        start = bank[low, phase]
        stop = bank[low + 1, phase]
        return torch.lerp(start, stop, fraction.reshape(-1, *([1] * (start.ndim - 1))))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        speed = raw[:, 8]
        phase_grid = torch.arange(self.path.shape[1], device=raw.device).repeat(len(raw))
        current = self.interpolate(self.path, phase_grid, speed.repeat_interleave(self.path.shape[1]))
        errors = (raw[:, None] - current.reshape(len(raw), self.path.shape[1], DIM)) / self.scale
        distance, phase = errors.square().mean(-1).min(-1)
        request = speed + self.lead
        path = self.interpolate(self.path, phase, request)
        tape = self.interpolate(self.tape, phase, request)
        anchors = self.interpolate(self.anchors, phase, request)
        gain = self.interpolate(self.gain, phase, request)
        row = torch.arange(len(raw), device=raw.device) % anchors.shape[1]
        anchor = anchors[torch.arange(len(raw), device=raw.device), row]
        error = ((raw - path) / self.scale)[..., None]
        command = (tape + self.retain * (base - anchor) - (gain @ error).squeeze(-1)).clamp(-1, 1)
        z = ((self.radius**2 - distance) / (self.radius**2 - 0.10**2)).clamp(0, 1)
        weight = z.square() * (3 - 2 * z)
        action = base + weight[:, None] * (command - base)
        fast_error = ((raw[:, None] - self.path[-1]) / self.scale).square().mean(-1).min(-1).values
        return torch.cat((action, (fast_error < 0.12**2)[:, None],
                          torch.zeros_like(weight[:, None]), fast_error.sqrt()[:, None]), -1)


def build_program(source, saved, ckpt, retain):
    orbits = [saved["orbits"][str(target)] for target in TARGETS]
    paths = np.asarray([orbit["path"] for orbit in orbits])
    if not (np.diff(paths[..., 8], axis=0) > 0).all():
        raise ValueError("Expected forward speed to increase at every phase")
    centers, gains = [], []
    for orbit in orbits:
        anchors, derivative = source_centers(source, orbit, ckpt)
        a, b = linearize(*(np.asarray(orbit[key]) for key in ("physics", "tape", "scale")))
        centers.append(anchors)
        gains.append(periodic_gains(a + retain * (b @ derivative.mean(1)), b, 1.5))
    return {"path": paths.tolist(), "scale": orbits[0]["scale"],
            "tape": [orbit["tape"] for orbit in orbits], "anchors": np.asarray(centers).tolist(),
            "gain": np.asarray(gains).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("--seed", type=int, default=611440)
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
    retain = 0.65
    program = build_program(source, saved, ckpt, retain)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "orbit_report_sha256": core.sha256(args.capture), "program": program, "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for lead, radius in ((0.0, 0.30), (0.20, 0.30), (0.45, 0.30), (0.20, 0.40)):
        cfg = {"lead_mps": lead, "radius": radius, "retain": retain}
        arms.append((f"ladder_lead{lead:g}_r{radius:g}",
                     Ladder(source, program, lead, radius, retain), "mode", cfg))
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
        scalars = 13263 + (sum(x.numel() for x in actor.buffers()) + 3 if config else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry["orbit_fraction"]["mean"],
              entry.get("paired_vs_source_c8_mode"), flush=True)


if __name__ == "__main__":
    main()
