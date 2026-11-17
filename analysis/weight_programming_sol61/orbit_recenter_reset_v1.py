"""Test the recentered faster orbit bank from ordinary resets."""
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
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("landing_endpoint", type=Path)
    p.add_argument("recenter", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("--seed", type=int, default=614848)
    p.add_argument("--episodes", type=int, default=128)
    p.add_argument("--intermediate", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    old = json.loads(args.landing_endpoint.read_text())
    recenter = json.loads(args.recenter.read_text())
    if old["sha256"] != ckpt.file_sha256 or old["artifact_sha256"] != core.sha256(old["artifact"]):
        raise ValueError("Recenter source lineage mismatch")
    payload = torch.load(old["artifact"], map_location="cpu", weights_only=True)
    bank = {key: torch.as_tensor(value, dtype=torch.float32) for key, value in recenter["program"].items()}
    for key, previous in payload["bank"].items():
        initial = bank[key] if key == "scale" else bank[key][:len(previous)]
        if not torch.equal(previous, initial):
            raise ValueError(f"Recenter changed the frozen initial stages: {key}")
    payload["bank"] = bank
    payload["lineage"].update(landing_artifact_sha256=old["artifact_sha256"],
                              recenter_sha256=core.sha256(args.recenter), sources=source_snapshot())
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.artifact)
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    baseline, _ = load_landing(old["artifact"], args.episodes, track_metrics=True)
    candidate, _ = load_landing(args.artifact, args.episodes, track_metrics=True)
    x = torch.zeros((16, 34), device=core.DEVICE)
    timings = {}
    for name, path in (("landing", old["artifact"]), ("recenter", args.artifact)):
        policy, _ = load_landing(path, 16)
        graph = CapturedActor(policy.actor, x)
        policy.actor.reset()
        timings[name] = actor_latency(graph, x)["wall_us_per_forward"]
        del graph, policy
        torch.cuda.empty_cache()
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "landing_endpoint_sha256": core.sha256(args.landing_endpoint),
              "recenter_sha256": core.sha256(args.recenter), "artifact": str(args.artifact),
              "artifact_sha256": core.sha256(args.artifact), "batch16_graph_us_inactive": timings, "arms": {}}
    arms = [(f"source_c8_{mode}", Reference(source, rule), ckpt, mode)
            for mode, rule in (("mode", core.beta_mode), ("mean", core.beta_mean))]
    arms.append(("landing", baseline.actor, baseline, "mean"))
    references = [("source_c8_mode", "mode"), ("source_c8_mean", "mean"), ("landing", "mean")]
    if args.intermediate:
        intermediate, intermediate_payload = load_landing(args.intermediate, args.episodes, track_metrics=True)
        if intermediate_payload["lineage"]["source_sha256"] != ckpt.file_sha256:
            raise ValueError("Intermediate checkpoint mismatch")
        arms.append(("intermediate", intermediate.actor, intermediate, "mean"))
        references.append(("intermediate", "mean"))
        report["intermediate_sha256"] = core.sha256(args.intermediate)
    arms.append(("recenter", candidate.actor, candidate, "mean"))
    ignored = ("phase", "cooldown", "stage", "tracking_age", "top_age", "top_max", "top_count", "extra_candidates", "packed")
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
            for reference, rule in references:
                if reference != name and reference in report["arms"]:
                    entry[f"paired_vs_{reference}"] = core.paired(ret, report["arms"][reference]["modes"][rule]["returns"])
        extra = sum(v.numel() for key, v in actor.named_buffers() if key not in ignored)
        report["arms"][name] = {"manifest": {"actor_scalars": 13263 + extra}, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"]["mean"], entry.get("top400"), entry.get("paired_vs_landing"), flush=True)


if __name__ == "__main__":
    main()
