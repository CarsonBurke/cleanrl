"""Evaluate a second handoff phase suggested by independent natural branches."""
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
from analysis.weight_programming_sol61.orbit_ramp_endpoint_v1 import load_policy
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    p.add_argument("scan", type=Path)
    p.add_argument("--seed", type=int, default=613920)
    p.add_argument("--episodes", type=int, default=96)
    p.add_argument("--try-phase-three", action="store_true")
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    endpoint = json.loads(args.endpoint.read_text())
    scan = json.loads(args.scan.read_text())
    if any(item["sha256"] != ckpt.file_sha256 for item in (endpoint, scan)):
        raise ValueError("Checkpoint mismatch")
    if core.sha256(endpoint["artifact"]) != endpoint["artifact_sha256"]:
        raise ValueError("Ramp artifact mismatch")
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "endpoint_sha256": core.sha256(args.endpoint), "scan_sha256": core.sha256(args.scan),
              "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), ckpt, "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), ckpt, "mean", None)]
    if args.try_phase_three:
        comparator = "ramp_two_phase"
        settings = (("phase3_tight", (0.285, 0.135)), ("phase3_wide", (0.31, 0.18)))
        phase_key = "phase_three"
    else:
        comparator = "ramp_phase0"
        settings = (("phase5_tight", (0.20, 0.14)), ("phase5_wide", (0.225, 0.18)))
        phase_key = "phase_five"
    for name, config in ((comparator, None), *settings):
        policy, _ = load_policy(endpoint["artifact"], args.episodes)
        setattr(policy.actor, phase_key, config)
        arms.append((name, policy.actor, policy, "mean", config))
    ignored = ("phase", "cooldown", "stage", "tracking_age", "top_age", "top_max", "top_count")
    for name, actor, norm, mode, config in arms:
        start = time.perf_counter()
        outcome = evaluate(actor, norm, args.episodes, args.seed)
        ret = outcome["return"]
        entry = {key: core.summarize(values) for key, values in outcome.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                     longest_orbit_streak_by_episode=outcome["longest_orbit_streak"].tolist(),
                     tracked_400=int((outcome["longest_orbit_streak"] >= 400).sum()))
        if hasattr(actor, "top_max"):
            top = actor.top_max.cpu().numpy()
            entry.update(top_400=int((top >= 400).sum()), longest_top_streak=top.tolist())
            for reference_name, rule in (("source_c8_mode", "mode"), ("source_c8_mean", "mean"), (comparator, "mean")):
                if name != reference_name:
                    baseline = report["arms"][reference_name]["modes"][rule]["returns"]
                    entry[f"paired_vs_{reference_name}"] = core.paired(ret, baseline)
        extra = sum(v.numel() for k, v in actor.named_buffers() if k not in ignored)
        report["arms"][name] = {"manifest": {"actor_scalars": 13263 + extra}, phase_key: config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], "tracked400", entry["tracked_400"], "top400", entry.get("top_400"),
              entry.get(f"paired_vs_{comparator}"), flush=True)


if __name__ == "__main__":
    main()
