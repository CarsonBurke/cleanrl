"""Archive and evaluate the frozen actuator-reserve handoff on fresh resets."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference, actor_latency, source_snapshot
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_reserve_capture_v1 import ReserveTracker
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_space import core

FORMAT = "halfcheetah_reserve_capture_v1"
KEYS = ("path", "tape", "scale")


def load_policy(path, episodes):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT:
        raise ValueError(f"Unexpected orbit artifact format: {saved['format']}")
    actor = core.control.ResidualMLP(17, 12, output_std=0.01)
    actor.load_state_dict(saved["source_actor"])
    source = SourceRule(ConcentrationReference(actor.to(core.DEVICE).eval(), 8), core.beta_mean)
    orbit = {"orbit": {k: v.numpy() for k, v in saved["orbit"].items()},
             "controllers": {"local_exact": [v.numpy() for v in saved["feedback"]]}}
    controller = ReserveTracker(source, orbit, episodes, velocity_gate=False, resume_after=100)
    norm = saved["norm"]
    return SimpleNamespace(actor=controller, obs_means=norm["means"].numpy(),
                           obs_variances=norm["variances"].numpy(),
                           obs_counts=norm["counts"].numpy()), saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reserve", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("--seed", type=int, default=760000)
    p.add_argument("--episodes", type=int, default=160)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    reserve = json.loads(args.reserve.read_text())
    selection = json.loads(args.selection.read_text())
    if any(item["sha256"] != ckpt.file_sha256 for item in (reserve, selection)):
        raise ValueError("Source checkpoint mismatch")
    if selection["reserve_sha256"] != core.sha256(args.reserve):
        raise ValueError("Reserve selection mismatch")
    orbit = reserve["programs"]["0.85"]
    base = core.build_agent(ckpt.model)
    ref = ConcentrationReference(base.actor, 8)
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": FORMAT, "source_actor": {k: v.detach().cpu() for k, v in base.actor.state_dict().items()},
                "orbit": {k: torch.as_tensor(orbit["orbit"][k], dtype=torch.float32) for k in KEYS},
                "feedback": [torch.as_tensor(v, dtype=torch.float32) for v in orbit["controllers"]["local_exact"]],
                "norm": {"means": torch.from_numpy(ckpt.obs_means.copy()),
                         "variances": torch.from_numpy(ckpt.obs_variances.copy()),
                         "counts": torch.from_numpy(ckpt.obs_counts.copy())},
                "bounds": [-1.0, 1.0],
                "lineage": {"source_checkpoint": str(ckpt.path), "source_sha256": ckpt.file_sha256,
                            "source_step": ckpt.global_step, "reserve_sha256": core.sha256(args.reserve),
                            "selection_sha256": core.sha256(args.selection), "torch": str(torch.__version__),
                            "sources": source_snapshot()}}, args.artifact)
    candidate, _ = load_policy(args.artifact, args.episodes)
    timing_policy, _ = load_policy(args.artifact, 16)
    ref_mean = Reference(ref, core.beta_mean)
    inputs = torch.zeros((16, 34), device=core.DEVICE)
    latencies = {}
    for name, actor in (("source_c8_mean", ref_mean), ("reserve_capture", timing_policy.actor)):
        latency = actor_latency(CapturedActor(actor, inputs), inputs)
        latency["scope"] = "Warmed batch-16 CUDA graph replay with device input copy"
        latencies[name] = latency
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "artifact": str(args.artifact), "artifact_sha256": core.sha256(args.artifact),
              "artifact_bytes": args.artifact.stat().st_size, "graph_latency": latencies,
              "reserve_sha256": core.sha256(args.reserve), "selection_sha256": core.sha256(args.selection),
              "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode"),
            ("source_c8_mean", ref_mean, "mean"), ("reserve_capture", candidate.actor, "mean")]
    for name, actor, mode in arms:
        start = time.perf_counter()
        capture = name == "reserve_capture"
        result = evaluate(actor, candidate if capture else ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                     orbit_fraction_by_episode=result["orbit_fraction"].tolist(),
                     longest_orbit_streak_by_episode=result["longest_orbit_streak"].tolist(),
                     tracked_400=int((result["longest_orbit_streak"] >= 400).sum()))
        if capture:
            for rule in ("mode", "mean"):
                baseline = report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"]
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(ret, baseline)
        extras = sum(v.numel() for k, v in actor.named_buffers() if k not in ("phase", "cooldown"))
        report["arms"][name] = {"manifest": {"actor_scalars": 13263 + extras}, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], "tracked400", entry["tracked_400"],
              entry.get("paired_vs_source_c8_mode"), entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()
