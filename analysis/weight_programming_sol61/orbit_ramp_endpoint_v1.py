"""Freeze and evaluate the faster acquired-orbit continuation."""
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
from analysis.weight_programming_sol61.orbit_ramp_capture_v1 import RampCapture
from analysis.weight_programming_sol61.orbit_reserve_endpoint_v1 import load_policy as load_reserve
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_space import core

FORMAT = "halfcheetah_orbit_ramp_v1"


def load_policy(path, episodes, *, actor_type=RampCapture):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT:
        raise ValueError(f"Unexpected orbit artifact format: {saved['format']}")
    phase_count = saved.get("phase_count", saved["lineage"].get("phase_count", 6))
    if phase_count != getattr(actor_type, "phase_count", 6):
        raise ValueError(f"Controller phase count {phase_count} requires a matching loader")
    actor = core.control.ResidualMLP(17, 12, output_std=0.01)
    actor.load_state_dict(saved["source_actor"])
    source = SourceRule(ConcentrationReference(actor.to(core.DEVICE).eval(), 8), core.beta_mean)
    bank = {key: value.numpy() for key, value in saved["bank"].items()}
    orbit = {"orbit": {"path": bank["path"][0], "tape": bank["tape"][0], "scale": bank["scale"]},
             "controllers": {"local_exact": [bank[key][0] for key in ("gain", "transition", "gradient")]}}
    controller = actor_type(source, orbit, bank, episodes, saved["rate"],
                             phase_five=saved.get("phase_five"))
    norm = saved["norm"]
    return SimpleNamespace(actor=controller, obs_means=norm["means"].numpy(),
                           obs_variances=norm["variances"].numpy(),
                           obs_counts=norm["counts"].numpy()), saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("ramp", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("reserve_endpoint", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("--seed", type=int, default=770000)
    p.add_argument("--episodes", type=int, default=160)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    ramp = json.loads(args.ramp.read_text())
    selection = json.loads(args.selection.read_text())
    reserve = json.loads(args.reserve_endpoint.read_text())
    if (selection["sha256"] != ckpt.file_sha256 or reserve["sha256"] != ckpt.file_sha256
            or selection["ramp_sha256"] != core.sha256(args.ramp)
            or selection["reserve_sha256"] != reserve["reserve_sha256"]):
        raise ValueError("Ramp lineage mismatch")
    base = core.build_agent(ckpt.model)
    ref = ConcentrationReference(base.actor, 8)
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": FORMAT, "source_actor": {k: v.detach().cpu() for k, v in base.actor.state_dict().items()},
                "bank": {k: torch.as_tensor(v, dtype=torch.float32) for k, v in ramp["program"].items()},
                "rate": 0.028, "bounds": [-1.0, 1.0],
                "norm": {"means": torch.from_numpy(ckpt.obs_means.copy()),
                         "variances": torch.from_numpy(ckpt.obs_variances.copy()),
                         "counts": torch.from_numpy(ckpt.obs_counts.copy())},
                "lineage": {"source_checkpoint": str(ckpt.path), "source_sha256": ckpt.file_sha256,
                            "source_step": ckpt.global_step, "ramp_sha256": core.sha256(args.ramp),
                            "selection_sha256": core.sha256(args.selection), "torch": str(torch.__version__),
                            "sources": source_snapshot()}}, args.artifact)
    candidate, saved = load_policy(args.artifact, args.episodes)
    fixed, _ = load_reserve(reserve["artifact"], args.episodes)
    latency_actor, _ = load_policy(args.artifact, 16)
    fixed_actor, _ = load_reserve(reserve["artifact"], 16)
    mean = Reference(ref, core.beta_mean)
    inputs = torch.zeros((16, 34), device=core.DEVICE)
    latencies = {}
    for name, actor in (("source_c8_mean", mean), ("reserve_capture", fixed_actor.actor),
                        ("ramp_capture", latency_actor.actor)):
        latency = actor_latency(CapturedActor(actor, inputs), inputs)
        latency["scope"] = "Warmed batch-16 CUDA graph replay with input copy, inactive tracking"
        latencies[name] = latency
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "artifact": str(args.artifact), "artifact_sha256": core.sha256(args.artifact),
              "artifact_bytes": args.artifact.stat().st_size, "graph_latency": latencies,
              "lineage": {k: v for k, v in saved["lineage"].items() if k != "sources"}, "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), ckpt, "mode"),
            ("source_c8_mean", mean, ckpt, "mean"),
            ("reserve_capture", fixed.actor, fixed, "mean"),
            ("ramp_capture", candidate.actor, candidate, "mean")]
    ignored = ("phase", "cooldown", "stage", "tracking_age", "top_age", "top_max", "top_count")
    for name, actor, normalization, mode in arms:
        start = time.perf_counter()
        result = evaluate(actor, normalization, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                     longest_orbit_streak_by_episode=result["longest_orbit_streak"].tolist(),
                     tracked_400=int((result["longest_orbit_streak"] >= 400).sum()))
        if name == "ramp_capture":
            longest = actor.top_max.cpu().numpy()
            entry.update(top_400=int((longest >= 400).sum()), longest_top_streak=longest.tolist(),
                         top_decisions=actor.top_count.cpu().numpy().tolist())
        if name in ("reserve_capture", "ramp_capture"):
            for comparator, rule in (("source_c8_mode", "mode"), ("source_c8_mean", "mean"), ("reserve_capture", "mean")):
                if name != comparator:
                    baseline = report["arms"][comparator]["modes"][rule]["returns"]
                    entry[f"paired_vs_{comparator}"] = core.paired(ret, baseline)
        extras = sum(v.numel() for key, v in actor.named_buffers() if key not in ignored)
        report["arms"][name] = {"manifest": {"actor_scalars": 13263 + extras}, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], "tracked400", entry["tracked_400"], "top400", entry.get("top_400"),
              entry.get("paired_vs_source_c8_mean"), entry.get("paired_vs_reserve_capture"), flush=True)


if __name__ == "__main__":
    main()
