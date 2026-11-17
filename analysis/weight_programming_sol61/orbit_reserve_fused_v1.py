"""Fuse the reserve tracker's projected motor solve and verify replay parity."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference, actor_latency
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_reserve_capture_v1 import ReserveTracker
from analysis.weight_programming_sol61.orbit_reserve_endpoint_v1 import load_policy
from analysis.weight_space import core

DIM, PHASES = 17, 6


@triton.jit
def _project(source, active, tape_ptr, transition, grad, initial, out):
    row = tl.program_id(0)
    lanes = tl.arange(0, 8)
    valid = lanes < 6
    action = tl.load(source + row * 6 + lanes, valid, 0.0)
    if tl.load(active + row):
        tape = tl.load(tape_ptr + row * 6 + lanes, valid, 0.0)
        gradient = tl.load(grad + row * 6 + lanes, valid, 0.0)
        lower = tl.maximum(-1.0 - tape, -0.45)
        upper = tl.minimum(1.0 - tape, 0.45)
        delta = tl.load(initial + row * 6 + lanes, valid, 0.0)
        delta = tl.minimum(tl.maximum(delta, lower), upper)
        for _ in tl.static_range(5):
            product = tl.full((8,), 0.0, tl.float32)
            for k in tl.static_range(6):
                coefficient = tl.load(transition + row * 36 + lanes * 6 + k, valid, 0.0)
                value = tl.sum(tl.where(lanes == k, delta, 0.0), 0)
                product = tl.fma(coefficient, value, product)
            delta = tl.minimum(tl.maximum(product - gradient, lower), upper)
        action = tape + delta
    tl.store(out + row * 6 + lanes, action, valid)


class FusedReserve(ReserveTracker):
    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        source = self.source(obs)
        error = (raw[:, None] - self.path) / self.scale
        distance = error.square().mean(-1)
        nearest = distance.argmin(1)
        active_before = self.phase >= 0
        phase = self.phase.clamp_min(0)
        e = error.gather(1, phase[:, None, None].expand(-1, 1, DIM)).transpose(1, 2)
        delta = -(self.gain[phase] @ e).squeeze(-1)
        effort = delta.abs().amax(-1)
        entry = ((nearest == 0) & (distance[:, 0] < 0.15**2) & (effort < 0.29)
                 & (self.cooldown == 0) & (raw[:, 8] >= 9.5))
        if self.velocity_gate:
            entry &= (error[:, 0, 8] >= -0.34) & (error[:, 0, 8] <= -0.16)
        continuation = (distance.gather(1, phase[:, None]).squeeze(1) < 0.20**2) & (effort < 0.48)
        active = torch.where(active_before, continuation, entry)
        quit_now = active_before & ~active
        self.cooldown.copy_(torch.where(quit_now, self.resume_after, (self.cooldown - 1).clamp_min(0)))
        tape = self.tape[phase]
        matrix = self.transition[phase]
        grad = (self.gradient[phase] @ e).squeeze(-1)
        action = torch.empty_like(source)
        _project[(len(raw),)](source, active, tape, matrix, grad, delta, action,
                              num_warps=1, enable_fp_fusion=False)
        self.phase.copy_(torch.where(active, (phase + 1) % PHASES, -1))
        return torch.cat((action, active[:, None], (active & ~active_before)[:, None],
                          distance.min(1).values.sqrt()[:, None]), -1)


def load_fused(path, episodes):
    policy, saved = load_policy(path, episodes)
    orbit = {"orbit": {k: v.numpy() for k, v in saved["orbit"].items()},
             "controllers": {"local_exact": [v.numpy() for v in saved["feedback"]]}}
    policy.actor = FusedReserve(policy.actor.source, orbit, episodes, velocity_gate=False,
                                resume_after=100).eval()
    return policy, saved


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    endpoint = json.loads(args.endpoint.read_text())
    if core.sha256(endpoint["artifact"]) != endpoint["artifact_sha256"]:
        raise ValueError("Endpoint artifact hash mismatch")
    n = 3072
    original, saved = load_policy(endpoint["artifact"], n)
    fused, _ = load_fused(endpoint["artifact"], n)
    ckpt = core.load_control()
    phase = np.arange(n) % PHASES
    rng = np.random.default_rng(61)
    raw = saved["orbit"]["path"].numpy()[phase].copy()
    raw += rng.normal(0, 0.05, raw.shape) * saved["orbit"]["scale"].numpy()
    norm = core.FrozenObsNorm(ckpt, n)
    x = torch.as_tensor(np.column_stack((norm(raw), raw)), device=core.DEVICE)
    for actor in (original.actor, fused.actor):
        actor.phase.copy_(torch.as_tensor(phase, device=core.DEVICE))
    expected, actual = original.actor(x), fused.actor(x)
    parity = {"states": n, "active_states": int(expected[:, 6].sum()),
              "differing": int((expected != actual).any(-1).sum()),
              "max_abs": float((expected - actual).abs().max())}
    print("pointwise", parity, flush=True)
    graph_input = x[:16].contiguous()
    original_timing, _ = load_policy(endpoint["artifact"], 16)
    fused_timing, _ = load_fused(endpoint["artifact"], 16)
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    timings = {}
    for name, actor in (("source", Reference(ref, core.beta_mean)), ("original", original_timing.actor),
                        ("fused", fused_timing.actor)):
        result = actor_latency(CapturedActor(actor, graph_input), graph_input)
        result["scope"] = "Warmed batch-16 CUDA graph replay with device input copy"
        timings[name] = result
        print(name, result["wall_us_per_forward"], flush=True)
    replay_policy, _ = load_fused(endpoint["artifact"], endpoint["episodes"])
    result = evaluate(replay_policy.actor, replay_policy, endpoint["episodes"], endpoint["seed"])
    original_result = endpoint["arms"]["reserve_capture"]["modes"]["mean"]
    difference = result["return"] - np.asarray(original_result["returns"])
    replay = {"episodes": len(difference), "differing": int(np.count_nonzero(difference)),
              "return_max_abs": float(np.abs(difference).max()),
              "tracking_streak_differing": int(np.count_nonzero(
                  result["longest_orbit_streak"] - original_result["longest_orbit_streak_by_episode"]))}
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_reserve_fused_diagnostic__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "endpoint_sha256": core.sha256(args.endpoint),
              "pointwise": parity, "replay": replay, "graph_latency": timings, "tensorboard_run": str(run)}
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Pointwise parity and replay of a used endpoint.", 0)
        writer.add_scalar("diagnostics/pointwise_differing", parity["differing"], 0)
        writer.add_scalar("diagnostics/return_differing", replay["differing"], 0)
        for name, timing in timings.items():
            writer.add_scalar(f"runtime/{name}/graph_us", timing["wall_us_per_forward"], 0)
    print(replay, flush=True)


if __name__ == "__main__":
    main()
