"""Fuse the landing state machine while retaining every tracking matvec."""
from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference, actor_latency
from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_landing_gate_v1 import LandingGate, load_landing
from analysis.weight_space import core


@triton.jit
def _commit(base, orbit, raw, reserve, nearest, chosen, effort, distance, predicted,
            phase, cooldown, stage, age, top_age, top_max, top_count, extras, out,
            rate: tl.constexpr, max_stage: tl.constexpr, metrics: tl.constexpr):
    row = tl.program_id(0)
    k = tl.load(nearest + row)
    selected = tl.load(chosen + row)
    u = tl.load(effort + row)
    d = tl.load(distance + row)
    cd = tl.load(cooldown + row)
    s = tl.load(stage + row)
    t = tl.load(age + row)
    prior = tl.load(phase + row) >= 0
    d0 = tl.load(reserve + row * 6)
    d5 = tl.load(reserve + row * 6 + 5)
    ordinary = ((k == 0) & (d0 < 0.15**2) & (u < 0.29)) | ((k == 5) & (d5 < 0.225**2) & (u < 0.18))
    frontier = (~ordinary & (k == 5) & (d5 < 0.30**2) & (u < 0.28)
                & (tl.load(predicted + row) < 0.17**2))
    entry = (ordinary | frontier) & (cd == 0) & (tl.load(raw + row * 34 + 17 + 8) >= 9.5)
    active = tl.where(prior, (d < 0.20**2) & (u < 0.48), entry)
    tl.store(cooldown + row, tl.where(prior & ~active, 100, tl.maximum(cd - 1, 0)))
    tl.store(phase + row, tl.where(active, (selected + 1) % 6, -1))
    step = (t >= 30.0) & (d < 0.085**2)
    tl.store(stage + row, tl.where(active, tl.minimum(s + tl.where(step, rate, 0.0), max_stage), 0.0))
    tl.store(age + row, tl.where(active, t + 1.0, 0.0))
    if metrics:
        on_top = active & (s >= max_stage)
        streak = tl.where(on_top, tl.load(top_age + row) + 1.0, 0.0)
        tl.store(top_age + row, streak)
        tl.store(top_max + row, tl.maximum(tl.load(top_max + row), streak))
        tl.store(top_count + row, tl.load(top_count + row) + on_top.to(tl.float32))
        tl.store(extras + row, tl.load(extras + row) + (frontier & ~prior & (cd == 0)).to(tl.float32))
    j = tl.arange(0, 8)
    action = tl.where(active, tl.load(orbit + row * 6 + j, j < 6, 0),
                      tl.load(base + row * 6 + j, j < 6, 0))
    tl.store(out + row * 9 + j, action, j < 6)
    tl.store(out + row * 9 + 6, active.to(tl.float32))
    tl.store(out + row * 9 + 7, (active & ~prior).to(tl.float32))
    tl.store(out + row * 9 + 8, tl.sqrt(d))


class CommitLanding(LandingGate):
    def project(self, matrix, grad, delta, lower, upper):
        for _ in range(5):
            delta = ((matrix @ delta[..., None]).squeeze(-1) - grad).clamp(lower, upper)
        return delta

    def forward(self, inputs):
        obs, raw = inputs.split(17, -1)
        source = self.source(obs)
        reserve_error = (raw[:, None] - self.path) / self.scale
        reserve_distance = reserve_error.square().mean(-1)
        nearest = reserve_distance.argmin(1)
        phase = torch.where((self.phase < 0) & (nearest == 5), 5, self.phase.clamp_min(0))
        path, tape, gain, matrix, gradient = self.parameters_for_stage(phase)
        error = ((raw - path) / self.scale)[..., None]
        delta = -(gain @ error).squeeze(-1)
        effort = delta.abs().amax(-1)
        distance = error.square().mean(1).squeeze(-1)
        predicted = (reserve_error[:, 5] @ self.landing_matrix + self.landing_bias).square().mean(1)
        lower, upper = (-1 - tape).clamp_min(-0.45), (1 - tape).clamp_max(0.45)
        grad = (gradient @ error).squeeze(-1)
        delta = self.project(matrix, grad, delta.clamp(lower, upper), lower, upper)
        out = torch.empty((len(raw), 9), dtype=torch.float32, device=raw.device)
        _commit[(len(raw),)](source, tape + delta, inputs.contiguous(), reserve_distance, nearest, phase,
                             effort, distance, predicted, self.phase, self.cooldown, self.stage,
                             self.tracking_age, self.top_age, self.top_max, self.top_count,
                             self.extra_candidates, out, self.rate, self.bank_path.shape[0] - 1, self.track_metrics,
                             num_warps=1, enable_fp_fusion=False)
        return out


def load_commit(path, episodes, *, track_metrics=False):
    policy, meta = load_landing(path, episodes, track_metrics=track_metrics, actor_type=CommitLanding)
    actor = policy.actor
    if tuple(actor.phase_five or ()) != (0.225, 0.18) or actor.bank_path.shape[0] < 3:
        raise ValueError("Fused commit requires the frozen two-phase landing controller")
    return policy, meta


@torch.no_grad()
def main(loader=load_commit, label="landing_commit"):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    p.add_argument("--arm", default="landing")
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    endpoint = json.loads(args.endpoint.read_text())
    artifact = endpoint["artifact"]
    if endpoint["artifact_sha256"] != core.sha256(artifact):
        raise ValueError("Artifact hash mismatch")
    ckpt = core.load_control()
    n = 3072
    old, saved = load_landing(artifact, n, track_metrics=True)
    new, _ = loader(artifact, n, track_metrics=True)
    phase = torch.arange(n, device=core.DEVICE) % 6
    rng = np.random.default_rng(61)
    stage = rng.uniform(0, saved["bank"]["path"].shape[0] - 1, n).astype(np.float32)
    path = saved["bank"]["path"].numpy()
    k = stage.astype(int)
    p0 = phase.cpu().numpy()
    raw = path[k, p0] + (stage - k)[:, None] * (path[k + 1, p0] - path[k, p0])
    raw += rng.normal(0, 0.04, raw.shape) * saved["bank"]["scale"].numpy()
    norm = core.FrozenObsNorm(ckpt, n)
    x = torch.as_tensor(np.column_stack((norm(raw), raw.astype(np.float32))), device=core.DEVICE)
    for policy in (old, new):
        policy.actor.phase.copy_(phase)
        policy.actor.stage.copy_(torch.as_tensor(stage, device=core.DEVICE))
        policy.actor.tracking_age.fill_(40)
    a, b = old.actor(x), new.actor(x)
    keys = ("phase", "cooldown", "stage", "tracking_age", "top_age", "top_max", "top_count", "extra_candidates")
    state_diff = {key: int((getattr(old.actor, key) != getattr(new.actor, key)).sum()) for key in keys}
    parity = {"count": n, "active": int(a[:, 6].sum()),
              "action_or_flag_differing": int((a[:, :8] != b[:, :8]).any(-1).sum()),
              "diagnostic_rms_max_abs": float((a[:, 8] - b[:, 8]).abs().max()), "state_diff": state_diff}
    print("pointwise", parity, flush=True)
    del old, new, a, b, x
    torch.cuda.empty_cache()
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    old, _ = load_landing(artifact, 16)
    new, _ = loader(artifact, 16)
    x = torch.zeros((16, 34), device=core.DEVICE)
    timings = {}
    for name, actor in (("source", Reference(source, core.beta_mean)), ("landing", old.actor), ("commit", new.actor)):
        graph = CapturedActor(actor, x)
        timings[name] = actor_latency(graph, x)["wall_us_per_forward"]
        del graph
        torch.cuda.empty_cache()
    replay, _ = loader(artifact, endpoint["episodes"], track_metrics=True)
    result = evaluate(replay.actor, replay, endpoint["episodes"], endpoint["seed"])
    expected = endpoint["arms"][args.arm]["modes"]["mean"]
    difference = result["return"] - np.asarray(expected["returns"])
    replay = {"episodes": len(difference), "differing": int(np.count_nonzero(difference)),
              "max_abs": float(np.abs(difference).max()),
              "top_streak_differing": int(np.count_nonzero(
                  replay.actor.top_max.cpu().numpy() - expected["longest_top"]))}
    small_seed = 615680
    small_replay = {}
    for name, load in (("reference", load_landing), ("fast", loader)):
        policy, _ = load(artifact, 16, track_metrics=True)
        result = evaluate(policy.actor, policy, 16, small_seed)
        small_replay[name] = (result["return"], policy.actor.top_max.cpu().numpy())
        del policy
    small_returns, small_streaks = (
        int(np.count_nonzero(a != b))
        for a, b in zip(small_replay["reference"], small_replay["fast"])
    )
    dependencies = {
        Path(path).name: core.sha256(path)
        for path in (inspect.getfile(loader), inspect.getfile(type(new.actor)),
                     inspect.getfile(load_landing))
    }
    if label == "fast_replay":
        from analysis.weight_programming_sol61.orbit_source_pair_v1 import pair_source
        path = inspect.getfile(pair_source)
        dependencies[Path(path).name] = core.sha256(path)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_{label}__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "endpoint_sha256": core.sha256(args.endpoint),
              "pointwise": parity, "replay": replay,
              "batch16_replay": {"seed": small_seed, "episodes": 16, "differing": small_returns,
                                 "top_streak_differing": small_streaks},
              "implementation_sha256": dependencies,
              "stack": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "triton": triton.__version__, "device": torch.cuda.get_device_name()},
              "batch16_graph_us": timings, "tensorboard_run": str(run)}
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_scalar("diagnostics/return_differing", replay["differing"], 0)
        for name, value in timings.items():
            writer.add_scalar(f"runtime/{name}/graph_us", value, 0)
    print("timings", timings, "replay", replay, flush=True)


if __name__ == "__main__":
    main()
