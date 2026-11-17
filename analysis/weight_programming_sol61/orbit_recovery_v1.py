"""Test a bounded orbit retreat before releasing control to PPO."""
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
from analysis.weight_programming_sol61.orbit_ramp_packed_v1 import PackedRamp, load_packed
from analysis.weight_space import core


class Recovery(PackedRamp):
    def continuation(self, distance, effort):
        ordinary, _ = super().continuation(distance, effort)
        # Keep one corrective command inside the actuator-limited tube, then
        # lower the speed reference. Require an established, elevated track.
        retreat = (~ordinary & (self.tracking_age >= 30) & (self.stage >= 0.5)
                   & (distance < self.radius**2) & (effort < 0.62))
        return ordinary | retreat, retreat

    def update_stage(self, active, step, retreat):
        proposed = (self.stage + self.rate * step).clamp_max(self.bank_path.shape[0] - 1)
        self.stage.copy_(active * torch.where(retreat, (self.stage - 0.5).clamp_min(0), proposed))
        self.tracking_age.copy_((active & ~retreat) * (self.tracking_age + 1))
        self.retreat_count.add_(retreat)

    def reset(self):
        super().reset()
        self.retreat_count.zero_()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    p.add_argument("--seed", type=int, default=614208)
    p.add_argument("--episodes", type=int, default=96)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    endpoint = json.loads(args.endpoint.read_text())
    if endpoint["artifact_sha256"] != core.sha256(endpoint["artifact"]):
        raise ValueError("Artifact hash mismatch")
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "endpoint_sha256": core.sha256(args.endpoint), "arms": {}}
    arms = [(f"source_c8_{mode}", Reference(source, rule), ckpt, mode, None)
            for mode, rule in (("mode", core.beta_mode), ("mean", core.beta_mean))]
    for name, radius in (("two_phase", None), ("retreat_narrow", 0.24), ("retreat_wide", 0.29)):
        policy, _ = load_packed(endpoint["artifact"], args.episodes, track_metrics=True)
        if radius is not None:
            policy.actor.__class__ = Recovery
            policy.actor.radius = radius
            policy.actor.register_buffer("retreat_count", torch.zeros(args.episodes, device=core.DEVICE))
        arms.append((name, policy.actor, policy, "mean", radius))
    for name, actor, norm, mode, radius in arms:
        start = time.perf_counter()
        result = evaluate(actor, norm, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(value) for key, value in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if hasattr(actor, "top_max"):
            top = actor.top_max.cpu().numpy()
            entry.update(top400=int((top >= 400).sum()), longest_top=top.tolist())
            for reference, rule in (("source_c8_mode", "mode"), ("source_c8_mean", "mean"), ("two_phase", "mean")):
                if reference != name:
                    entry[f"paired_vs_{reference}"] = core.paired(ret, report["arms"][reference]["modes"][rule]["returns"])
        if radius is not None:
            entry["retreats_by_episode"] = actor.retreat_count.cpu().tolist()
        report["arms"][name] = {"manifest": {"actor_scalars": 19592 if hasattr(actor, "top_max") else 13263},
                                "radius": radius, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"]["mean"], entry.get("top400"), entry.get("paired_vs_two_phase"), flush=True)


if __name__ == "__main__":
    main()
