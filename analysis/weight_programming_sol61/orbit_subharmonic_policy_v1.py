"""Acquire the original gait and enter the measured twelve-decision speed branch."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference, actor_latency
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_landing_gate_v1 import LandingGate, load_landing
from analysis.weight_space import core


class TwelveLanding(LandingGate):
    phase_count = 12

    def track(self, raw, source):
        prior = self.phase.clone()
        result = super().track(raw, source)
        nearest = ((raw[:, None] - self.path) / self.scale).square().mean(-1).argmin(1)
        selected = torch.where(prior >= 0, prior, torch.where(nearest == 5, 5, 0))
        self.phase.copy_(torch.where(result[:, 6] > 0, (selected + 1) % 12, -1))
        return result


def load_twelve(path, n, *, track_metrics=False):
    return load_landing(path, n, track_metrics=track_metrics, actor_type=TwelveLanding)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    p.add_argument("join", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("--seed", type=int, default=616128)
    p.add_argument("--episodes", type=int, default=128)
    args = p.parse_args()
    endpoint = json.loads(args.endpoint.read_text())
    join = json.loads(args.join.read_text())
    full = next(row for row in join["trials"] if row["name"] == "full")
    if min(full["late_return_per_step"]) < 14.0:
        raise ValueError("Full captured-state join is not verified")
    if endpoint["artifact_sha256"] != core.sha256(endpoint["artifact"]):
        raise ValueError("Frozen source artifact mismatch")
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    old, payload = load_landing(endpoint["artifact"], args.episodes, track_metrics=True)
    if payload["lineage"]["source_sha256"] != ckpt.file_sha256:
        raise ValueError("Checkpoint lineage mismatch")
    previous = payload["bank"]
    if not torch.equal(previous["scale"], torch.tensor(join["bank"]["scale"], dtype=torch.float32)):
        raise ValueError("Gait join scale mismatch")
    bank = {}
    for key, value in previous.items():
        if key == "scale":
            bank[key] = value
        else:
            repeated = value.repeat(1, 2, *([1] * (value.ndim - 2)))
            stages = torch.tensor(join["bank"][key][1:], dtype=torch.float32)
            first = torch.tensor(join["bank"][key][0], dtype=torch.float32)
            if not torch.equal(first, repeated[-1]):
                raise ValueError(f"Join start does not match prior top stage: {key}")
            bank[key] = torch.cat((repeated, stages), dim=0)
    payload["bank"] = bank
    payload["phase_count"] = 12
    payload["lineage"]["subharmonic_join_sha256"] = core.sha256(args.join)
    payload["lineage"]["phase_count"] = 12
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.artifact)
    candidate, _ = load_twelve(args.artifact, args.episodes, track_metrics=True)
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    old_weight_count = 13263 + sum(value.numel() for value in previous.values()) + 306
    new_weight_count = 13263 + sum(value.numel() for value in bank.values()) + 306
    report = dict(seed=args.seed, episodes=args.episodes, code_sha256=core.sha256(__file__),
                  artifact=str(args.artifact), artifact_sha256=core.sha256(args.artifact),
                  join_sha256=core.sha256(args.join), arms={})
    for name, mode, actor, norm in (
        ("source_c8_mean", "mean", Reference(source, core.beta_mean), ckpt),
        ("source_c8_mode", "mode", Reference(source, core.beta_mode), ckpt),
        ("ladder", "mean", old.actor, old),
        ("twelve_landing", "mean", candidate.actor, candidate),
    ):
        before = time.perf_counter()
        result = evaluate(actor, norm, args.episodes, args.seed)
        returns = result["return"]
        entry = {key: core.summarize(value) for key, value in result.items()}
        entry.update(seconds=time.perf_counter() - before, returns=returns.tolist(),
                     fails=int((returns < 5000).sum()))
        if hasattr(actor, "top_max"):
            top = actor.top_max.cpu().numpy()
            entry.update(top400=int((top >= 400).sum()), longest_top=top.tolist())
        if name == "twelve_landing":
            for ref, arm in report["arms"].items():
                entry[f"paired_vs_{ref}"] = core.paired(returns, next(iter(arm["modes"].values()))["returns"])
        report["arms"][name] = {"manifest": {"actor_scalars": new_weight_count if name == "twelve_landing"
                                                  else old_weight_count if name == "ladder" else 13263},
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"]["mean"], entry.get("paired_vs_ladder"), flush=True)
    timings = {}
    for name, loader, artifact in (("ladder", load_landing, endpoint["artifact"]),
                                   ("twelve_landing", load_twelve, args.artifact)):
        policy, _ = loader(artifact, 16)
        x = torch.zeros((16, 34), device=core.DEVICE)
        graph = CapturedActor(policy.actor, x)
        timings[name] = actor_latency(graph, x)["wall_us_per_forward"]
        del graph, policy
        torch.cuda.empty_cache()
    report["batch16_graph_us_inactive"] = timings
    core.write_json(args.output, report)


if __name__ == "__main__":
    main()
