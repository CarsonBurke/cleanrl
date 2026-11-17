"""Retain source contact feedback while changing its local orbit equilibrium.

Subtract the source command at each nominal state, then add the exact periodic
tape. The source's state-dependent action differences remain in the loop. A
small Riccati correction is designed for that composed transition.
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
from analysis.weight_programming_sol61.orbit_policy_continuation_v1 import Mode
from analysis.weight_programming_sol61.periodic_lqr_v1 import DIM, linearize, periodic_gains
from analysis.weight_space import core


@torch.no_grad()
def source_centers(source, orbit, ckpt):
    path = np.asarray(orbit["path"])
    scale = np.asarray(orbit["scale"])
    rows = len(ckpt.obs_means)
    n = len(path)
    norm = core.FrozenObsNorm(ckpt, n * rows, rows=np.tile(np.arange(rows), n))
    raw = np.repeat(path, rows, axis=0)

    def action(states):
        return source(torch.as_tensor(norm(states), device=core.DEVICE)).cpu().numpy()

    center = action(raw).reshape(n, rows, -1)
    jacobian = []
    for axis in np.eye(DIM):
        # A wider secant than the physics derivative smooths saturated edges.
        delta = 0.015 * scale * axis
        jacobian.append(((action(raw + delta) - action(raw - delta)) / 0.03).reshape(n, rows, -1))
    return center, np.stack(jacobian, -1)


class CenteredController(torch.nn.Module):
    def __init__(self, source, orbit, anchors, gain, radius, retain):
        super().__init__()
        self.source = source
        self.radius = radius
        self.retain = retain
        for key, value in zip(("path", "tape", "scale", "anchors", "gain"),
                              (*(orbit[k] for k in ("path", "tape", "scale")), anchors, gain)):
            self.register_buffer(key, torch.tensor(value, dtype=torch.float32, device=core.DEVICE))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        error = (raw[:, None] - self.path) / self.scale
        distance, phase = error.square().mean(-1).min(-1)
        row = torch.arange(len(obs), device=obs.device) % self.anchors.shape[1]
        e = error.gather(1, phase[:, None, None].expand(-1, 1, DIM)).transpose(1, 2)
        delta = (self.gain[phase] @ e).squeeze(-1)
        candidate = (self.tape[phase] + self.retain * (base - self.anchors[phase, row]) - delta).clamp(-1, 1)
        z = ((self.radius**2 - distance) / (self.radius**2 - 0.10**2)).clamp(0, 1)
        weight = z.square() * (3 - 2 * z)
        action = base + weight[:, None] * (candidate - base)
        return torch.cat((action, (distance < 0.12**2)[:, None],
                          torch.zeros_like(weight[:, None]), distance.sqrt()[:, None]), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("--seed", type=int, default=611344)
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
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "orbit_report_sha256": core.sha256(args.capture), "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for target in (11.0, 11.7, 12.4):
        orbit = saved["orbits"][str(target)]
        anchors, derivative = source_centers(source, orbit, ckpt)
        a, b = linearize(*(np.asarray(orbit[k]) for k in ("physics", "tape", "scale")))
        for retain, radius in ((0.8, 0.28), (0.8, 0.40)):
            gain = periodic_gains(a + retain * (b @ derivative.mean(1)), b, 1.5)
            cfg = {"target": target, "retain": retain, "radius": radius,
                   "anchors": anchors.tolist(), "gain": gain.tolist(),
                   "orbit_source_action_rms": float(np.sqrt(np.mean((anchors - np.asarray(orbit["tape"])[:, None])**2)))}
            arms.append((f"centered_{target:g}_r{radius:g}",
                         CenteredController(source, orbit, anchors, gain, radius, retain), "mode", cfg))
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
