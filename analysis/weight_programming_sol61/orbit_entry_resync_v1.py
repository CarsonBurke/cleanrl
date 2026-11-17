"""Test early phase repair and faster reacquisition after a short abort."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_ramp_packed_v1 import PackedRamp, load_packed
from analysis.weight_space import core


class Resync(PackedRamp):
    def align_phase(self, phase, nearest, reserve_distance, was_active):
        current = reserve_distance.gather(1, phase[:, None]).squeeze(1)
        alternative = reserve_distance.gather(1, nearest[:, None]).squeeze(1)
        adjacent = ((nearest - phase) % 6 == 1) | ((phase - nearest) % 6 == 1)
        repair = (was_active & (self.tracking_age <= 8) & (self.stage == 0)
                  & ~self.repaired & adjacent & (current >= 0.20**2)
                  & (alternative < 0.16**2))
        self.repair_count.add_(repair)
        self.repaired.copy_(was_active & (self.repaired | repair))
        return torch.where(repair, nearest, phase)

    def reset(self):
        super().reset()
        self.repaired.zero_()
        self.repair_count.zero_()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    p.add_argument("--seed", type=int, default=614336)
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
    for name, repair, delay in (("two_phase", False, 100), ("repair", True, 100),
                                ("cooldown35", False, 35), ("repair_cooldown35", True, 35)):
        policy, _ = load_packed(endpoint["artifact"], args.episodes, track_metrics=True)
        policy.actor.resume_after = delay
        if repair:
            policy.actor.__class__ = Resync
            policy.actor.register_buffer("repaired", torch.zeros(args.episodes, dtype=torch.bool, device=core.DEVICE))
            policy.actor.register_buffer("repair_count", torch.zeros(args.episodes, device=core.DEVICE))
        arms.append((name, policy.actor, policy, "mean", {"repair": repair, "cooldown": delay}))
    for name, actor, norm, mode, config in arms:
        start = time.perf_counter()
        outcome = evaluate(actor, norm, args.episodes, args.seed)
        ret = outcome["return"]
        entry = {key: core.summarize(value) for key, value in outcome.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if config:
            top = actor.top_max.cpu().numpy()
            entry.update(top400=int((top >= 400).sum()), longest_top=top.tolist(),
                         top_decisions=actor.top_count.cpu().tolist())
            for reference, rule in (("source_c8_mode", "mode"), ("source_c8_mean", "mean"), ("two_phase", "mean")):
                if reference != name:
                    entry[f"paired_vs_{reference}"] = core.paired(ret, report["arms"][reference]["modes"][rule]["returns"])
            if config["repair"]:
                entry["repair_count"] = actor.repair_count.cpu().tolist()
        report["arms"][name] = {"manifest": {"actor_scalars": 19592 if config else 13263},
                                "config": config, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"]["mean"], entry.get("top400"), entry.get("paired_vs_two_phase"), flush=True)


if __name__ == "__main__":
    main()
