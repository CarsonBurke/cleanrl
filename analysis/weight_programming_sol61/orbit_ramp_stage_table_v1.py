"""Precompute exactly the ramp stages visited by the frozen policy."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference, actor_latency
from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_ramp_packed_v1 import PackedRamp, load_packed
from analysis.weight_space import core


class StageTable(PackedRamp):
    def parameters_for_stage(self, phase):
        index = torch.round(self.stage / self.rate).long()
        index = torch.where(self.stage == self.max_stage, len(self.stage_values) - 1, index)
        data = self.stage_table[index, phase]
        path, tape, gain, matrix, gradient = data.split((17, 6, 102, 36, 102), -1)
        return (path, tape, gain.reshape(-1, 6, 17).contiguous(), matrix.reshape(-1, 6, 6).contiguous(),
                gradient.reshape(-1, 6, 17).contiguous())


@torch.no_grad()
def load_table(path, episodes, *, track_metrics=False):
    policy, meta = load_packed(path, episodes, track_metrics=track_metrics, actor_type=StageTable)
    actor = policy.actor
    actor.max_stage = actor.bank_path.shape[0] - 1
    # Use the same FP32 additions as the recurrence, rather than stage = rate*i.
    values = [torch.zeros((), device=core.DEVICE)]
    for _ in range(int(actor.max_stage / actor.rate) + 3):
        values.append((values[-1] + actor.rate).clamp_max(actor.max_stage))
    stages = torch.stack(values).unique(sorted=True)
    lo = stages.floor().long().clamp_max(actor.max_stage - 1)
    table = torch.lerp(actor.packed[lo], actor.packed[lo + 1], (stages - lo)[:, None, None])
    indices = torch.round(stages[:-1] / actor.rate).long().cpu().numpy()
    if not np.array_equal(indices, np.arange(len(indices))):
        raise ValueError("Unexpected stage recurrence")
    actor.register_buffer("stage_values", stages)
    actor.register_buffer("stage_table", table)
    return policy, meta


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    endpoint = json.loads(args.endpoint.read_text())
    artifact = endpoint["artifact"]
    if core.sha256(artifact) != endpoint["artifact_sha256"]:
        raise ValueError("Artifact hash mismatch")
    n = 3072
    old, _ = load_packed(artifact, n, track_metrics=True)
    new, _ = load_table(artifact, n, track_metrics=True)
    ckpt = core.load_control()
    phases = torch.arange(n, device=core.DEVICE) % 6
    indices = torch.arange(n, device=core.DEVICE) % len(new.actor.stage_values)
    poses = new.actor.stage_table[indices, phases, :17].cpu().numpy().copy()
    poses += (np.random.default_rng(61).normal(0, 0.04, poses.shape)
              * new.actor.scale.cpu().numpy()).astype(np.float32)
    norm = core.FrozenObsNorm(ckpt, n)
    x = torch.as_tensor(np.column_stack((norm(poses), poses)), device=core.DEVICE)
    for policy in (old, new):
        policy.actor.phase.copy_(phases)
        policy.actor.stage.copy_(new.actor.stage_values[indices])
    a, b = old.actor(x), new.actor(x)
    parity = {"count": n, "active": int(a[:, 6].sum()), "differing": int((a != b).any(-1).sum()),
              "max_abs": float((a - b).abs().max())}
    print("pointwise", parity, flush=True)

    del old, new, a, b, x
    torch.cuda.empty_cache()
    old, _ = load_packed(artifact, 16)
    new, _ = load_table(artifact, 16)
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    x = torch.zeros((16, 34), device=core.DEVICE)
    actors = (("source", Reference(source, core.beta_mean)), ("packed", old.actor), ("table", new.actor))
    timings = {name: [] for name, _ in actors}
    for _ in range(3):
        for name, actor in actors:
            graph = CapturedActor(actor, x)
            timings[name].append(actor_latency(graph, x, iterations=500)["wall_us_per_forward"])
            del graph
            torch.cuda.empty_cache()
    means = {name: float(np.median(values)) for name, values in timings.items()}
    print("graph batch16 median us", means, flush=True)

    replay, _ = load_table(artifact, endpoint["episodes"], track_metrics=True)
    result = evaluate(replay.actor, replay, endpoint["episodes"], endpoint["seed"])
    expected = endpoint["arms"]["ramp_capture"]["modes"]["mean"]
    delta = result["return"] - np.asarray(expected["returns"])
    replay_result = {"episodes": len(delta), "differing": int(np.count_nonzero(delta)),
                     "max_abs": float(np.abs(delta).max()),
                     "top_streak_differing": int(np.count_nonzero(
                         replay.actor.top_max.cpu().numpy() - expected["longest_top_streak"]))}
    table_bytes = replay.actor.stage_table.numel() * replay.actor.stage_table.element_size()
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_stage_table__1__{int(time.time())}"
    report = {"endpoint_sha256": core.sha256(args.endpoint), "code_sha256": core.sha256(__file__),
              "pointwise": parity, "replay": replay_result, "batch16_graph_us": timings,
              "batch16_median_graph_us": means, "table_bytes": table_bytes, "tensorboard_run": str(run)}
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_scalar("diagnostics/return_differing", replay_result["differing"], 0)
        for name, value in means.items():
            writer.add_scalar(f"runtime/{name}/graph_us", value, 0)
    print(replay_result, "table bytes", table_bytes, flush=True)


if __name__ == "__main__":
    main()
