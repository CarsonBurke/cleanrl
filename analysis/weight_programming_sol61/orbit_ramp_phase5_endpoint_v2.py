"""Archive and evaluate the frozen two-phase ramp acquisition program."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference, source_snapshot
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_ramp_endpoint_v1 import load_policy
from analysis.weight_space import core

IGNORED = ("phase", "cooldown", "stage", "tracking_age", "top_age", "top_max", "top_count")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("phase0_endpoint", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("--seed", type=int, default=780000)
    p.add_argument("--episodes", type=int, default=160)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    previous = json.loads(args.phase0_endpoint.read_text())
    selected = json.loads(args.selection.read_text())
    if (any(item["sha256"] != ckpt.file_sha256 for item in (previous, selected))
            or core.sha256(args.phase0_endpoint) != selected["endpoint_sha256"]
            or core.sha256(previous["artifact"]) != previous["artifact_sha256"]):
        raise ValueError("Phase-five selection lineage mismatch")
    payload = torch.load(previous["artifact"], map_location="cpu", weights_only=True)
    payload["phase_five"] = selected["arms"]["phase5_wide"]["phase_five"]
    payload["lineage"].update(phase0_artifact_sha256=previous["artifact_sha256"],
                              phase_five_selection_sha256=core.sha256(args.selection),
                              phase_scan_sha256=selected["scan_sha256"],
                              sources=source_snapshot())
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.artifact)
    phase0, _ = load_policy(previous["artifact"], args.episodes)
    candidate, _ = load_policy(args.artifact, args.episodes)
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "artifact": str(args.artifact), "artifact_sha256": core.sha256(args.artifact),
              "artifact_bytes": args.artifact.stat().st_size,
              "phase0_artifact_sha256": previous["artifact_sha256"],
              "selection_sha256": core.sha256(args.selection),
              "phase_five": payload["phase_five"], "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), ckpt, "mode"),
            ("source_c8_mean", Reference(ref, core.beta_mean), ckpt, "mean"),
            ("ramp_phase0", phase0.actor, phase0, "mean"),
            ("ramp_capture", candidate.actor, candidate, "mean")]
    for name, actor, norm, mode in arms:
        start = time.perf_counter()
        result = evaluate(actor, norm, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                     tracked_400=int((result["longest_orbit_streak"] >= 400).sum()),
                     longest_orbit_streak_by_episode=result["longest_orbit_streak"].tolist())
        if hasattr(actor, "top_max"):
            longest = actor.top_max.cpu().numpy()
            entry.update(top_400=int((longest >= 400).sum()), longest_top_streak=longest.tolist(),
                         top_decisions=actor.top_count.cpu().numpy().tolist())
            for comparator, rule in (("source_c8_mode", "mode"), ("source_c8_mean", "mean"), ("ramp_phase0", "mean")):
                if name != comparator:
                    baseline = report["arms"][comparator]["modes"][rule]["returns"]
                    entry[f"paired_vs_{comparator}"] = core.paired(ret, baseline)
        added = sum(value.numel() for key, value in actor.named_buffers() if key not in IGNORED)
        report["arms"][name] = {"manifest": {"actor_scalars": 13263 + added}, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], "tracked400", entry["tracked_400"], "top400", entry.get("top_400"),
              entry.get("paired_vs_source_c8_mean"), entry.get("paired_vs_ramp_phase0"), flush=True)


if __name__ == "__main__":
    main()
