"""Finalize compact policy provenance and verify the exact TensorWatch history."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from analysis.weight_space import core
from analysis.weight_programming_sol61 import events

ROOT = core.REPO / "benchmarks/weight_programming_sol61"
REPORTS = ["baseline", "clock_lens_v1", "target_lens_v2", "phase_lead_v3",
           "spherical_ratio_v4", "joint_posture_v5", "tangent_atlas_v6",
           "tangent_atlas_startup_v7", "exact_concentration_v8", "energy_pump_v9",
           "heldout_exact_v8", "compiled_latent_v10_holdout"]


def main():
    report_path = ROOT / "compiled_latent_v10_holdout.json"
    report = json.loads(report_path.read_text())
    artifact = core.REPO / report["artifact"]
    saved = torch.load(artifact, map_location="cpu", weights_only=True)
    before = core.state_sha256(saved["actor"])
    sources = saved["lineage"]["sources"]
    filtered = {name: source for name, source in sources.items()
                if not any(part in (".venv", "venv", "site-packages") for part in Path(name).parts)}
    if len(filtered) != len(sources):
        report["artifact_before_metadata_repack_sha256"] = core.sha256(artifact)
        saved["lineage"]["sources"] = filtered
        saved["lineage"]["metadata_repack"] = "Third-party environment source omitted; dependency versions retained. Actor, normalization and bounds unchanged."
        torch.save(saved, artifact)
    reloaded = torch.load(artifact, map_location="cpu", weights_only=True)
    after = core.state_sha256(reloaded["actor"])
    if before != after:
        raise AssertionError("Artifact repack changed policy weights")
    report["artifact_sha256"] = core.sha256(artifact)
    report["artifact_weight_state_sha256"] = after
    report["artifact_repository_source_count"] = len(filtered)
    core.write_json(report_path, report)

    run = Path((ROOT / "tensorboard_run.txt").read_text().strip())
    if run.parent != core.REPO / "runs" or "weight_programming_sol61_eval" not in run.name:
        raise ValueError("Unexpected TensorWatch destination")
    for event in run.glob("events.out.tfevents.*"):
        event.unlink()
    (ROOT / "tensorboard_logged.json").unlink(missing_ok=True)
    expected = 0
    episode_count = 0
    for name in REPORTS:
        path = ROOT / f"{name}.json"
        result = json.loads(path.read_text())
        for spec, arm in result["arms"].items():
            for mode, entry in arm["modes"].items():
                events.log_evaluation(path, result, spec, mode, entry)
                expected += 1
                episode_count += entry["return"]["n"]
    events.close_writers()
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    event_data = EventAccumulator(str(run), size_guidance={"scalars": 0}).Reload()
    points = event_data.Scalars("charts/episodic_return")
    if len(points) != expected or [p.step for p in points] != list(range(expected)):
        raise AssertionError("TensorWatch history is incomplete or out of order")
    summary = {"tensorboard_run": str(run), "candidate_evaluations": expected,
               "full_episodes": episode_count, "environment_steps": episode_count * 1000,
               "artifact": str(artifact), "artifact_file_bytes": artifact.stat().st_size,
               "artifact_repository_sources": len(filtered), "weight_state_sha256": after,
               "return_scalar_points": len(points), "last_candidate_index": points[-1].step,
               "last_return": points[-1].value}
    core.write_json(ROOT / "finalization.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
