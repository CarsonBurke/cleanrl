"""Freeze and test the measured landing gate against the two-phase program."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference, actor_latency, source_snapshot
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_landing_gate_v1 import load_landing
from analysis.weight_programming_sol61.orbit_ramp_packed_v1 import load_packed
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("--seed", type=int, default=790000)
    p.add_argument("--episodes", type=int, default=160)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    previous = json.loads(args.endpoint.read_text())
    selected = json.loads(args.selection.read_text())
    if (selected["sha256"] != ckpt.file_sha256
            or selected["endpoint_sha256"] != core.sha256(args.endpoint)
            or previous["artifact_sha256"] != core.sha256(previous["artifact"])):
        raise ValueError("Landing endpoint lineage mismatch")
    payload = torch.load(previous["artifact"], map_location="cpu", weights_only=True)
    payload["landing_weights"] = torch.tensor(selected["weights"], dtype=torch.float32)
    payload["lineage"].update(two_phase_artifact_sha256=previous["artifact_sha256"],
                              landing_selection_sha256=core.sha256(args.selection), sources=source_snapshot())
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.artifact)
    old, _ = load_packed(previous["artifact"], args.episodes, track_metrics=True)
    new, _ = load_landing(args.artifact, args.episodes, track_metrics=True)
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    timings = {}
    x = torch.zeros((16, 34), device=core.DEVICE)
    old_time, _ = load_packed(previous["artifact"], 16)
    new_time, _ = load_landing(args.artifact, 16)
    for name, actor in (("source", Reference(source, core.beta_mean)),
                        ("two_phase", old_time.actor), ("landing", new_time.actor)):
        graph = CapturedActor(actor, x)
        timings[name] = actor_latency(graph, x)["wall_us_per_forward"]
        del graph
        torch.cuda.empty_cache()
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "artifact": str(args.artifact), "artifact_sha256": core.sha256(args.artifact),
              "artifact_bytes": args.artifact.stat().st_size,
              "endpoint_sha256": core.sha256(args.endpoint), "selection_sha256": core.sha256(args.selection),
              "batch16_graph_us_inactive": timings, "arms": {}}
    arms = [(f"source_c8_{mode}", Reference(source, rule), ckpt, mode)
            for mode, rule in (("mode", core.beta_mode), ("mean", core.beta_mean))]
    arms += [("two_phase", old.actor, old, "mean"), ("landing", new.actor, new, "mean")]
    for name, actor, norm, mode in arms:
        start = time.perf_counter()
        result = evaluate(actor, norm, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(value) for key, value in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if hasattr(actor, "top_max"):
            top = actor.top_max.cpu().numpy()
            entry.update(top400=int((top >= 400).sum()), longest_top=top.tolist(),
                         top_decisions=actor.top_count.cpu().tolist())
            for reference, rule in (("source_c8_mode", "mode"), ("source_c8_mean", "mean"), ("two_phase", "mean")):
                if reference != name:
                    entry[f"paired_vs_{reference}"] = core.paired(ret, report["arms"][reference]["modes"][rule]["returns"])
        if name == "landing":
            entry["extra_candidates"] = actor.extra_candidates.cpu().tolist()
        count = (19592 if hasattr(actor, "top_max") else 13263) + (306 if name == "landing" else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": count}, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"]["mean"], entry.get("top400"), entry.get("paired_vs_two_phase"), flush=True)


if __name__ == "__main__":
    main()
