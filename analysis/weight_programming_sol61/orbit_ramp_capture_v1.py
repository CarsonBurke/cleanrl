"""Acquire the reserve orbit, then raise its reference while tracking remains close."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_reserve_capture_v1 import ReserveTracker
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_space import core

DIM, PHASES = 17, 6


class RampCapture(ReserveTracker):
    def __init__(self, source, reserve, bank, episodes, rate, *, phase_five=None):
        super().__init__(source, reserve, episodes, velocity_gate=False, resume_after=100)
        self.rate = rate
        self.phase_five = phase_five
        self.phase_three = None
        self.track_metrics = True
        for name in ("path", "tape", "gain", "transition", "gradient"):
            self.register_buffer(f"bank_{name}", torch.tensor(bank[name], dtype=torch.float32, device=core.DEVICE))
        for name in ("stage", "tracking_age", "top_age", "top_max", "top_count"):
            self.register_buffer(name, torch.zeros(episodes, device=core.DEVICE))

    def reset(self):
        super().reset()
        self.stage.zero_()
        self.tracking_age.zero_()
        self.top_age.zero_()
        self.top_max.zero_()
        self.top_count.zero_()

    def interpolate(self, bank, phase, lo, frac):
        start, end = bank[lo, phase], bank[lo + 1, phase]
        return torch.lerp(start, end, frac.reshape(-1, *([1] * (start.ndim - 1))))

    def parameters_at(self, phase, lo, fraction):
        return tuple(self.interpolate(bank, phase, lo, fraction) for bank in
                     (self.bank_path, self.bank_tape, self.bank_gain, self.bank_transition, self.bank_gradient))

    def parameters_for_stage(self, phase):
        lo = self.stage.floor().long().clamp_max(self.bank_path.shape[0] - 2)
        return self.parameters_at(phase, lo, self.stage - lo)

    def allow_entry(self, entry, nearest, reserve_distance, reserve_error, effort):
        return entry

    def align_phase(self, phase, nearest, reserve_distance, was_active):
        return phase

    def continuation(self, distance, effort):
        return (distance < 0.20**2) & (effort < 0.48), None

    def update_stage(self, active, step, retreat):
        self.stage.copy_(active * (self.stage + self.rate * step).clamp_max(self.bank_path.shape[0] - 1))
        self.tracking_age.copy_(active * (self.tracking_age + 1))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        return self.track(raw, self.source(obs))

    def track(self, raw, source):
        reserve_error = (raw[:, None] - self.path) / self.scale
        reserve_distance = reserve_error.square().mean(-1)
        nearest = reserve_distance.argmin(1)
        was_active = self.phase >= 0
        phase = self.phase.clamp_min(0)
        if self.phase_five is not None:
            phase = torch.where((~was_active) & (nearest == 5), 5, phase)
        if self.phase_three is not None:
            phase = torch.where((~was_active) & (nearest == 3), 3, phase)
        phase = self.align_phase(phase, nearest, reserve_distance, was_active)
        path, tape, gain, matrix, gradient = self.parameters_for_stage(phase)
        error = ((raw - path) / self.scale)[..., None]
        delta = -(gain @ error).squeeze(-1)
        effort = delta.abs().amax(-1)
        entry = (nearest == 0) & (reserve_distance[:, 0] < 0.15**2) & (effort < 0.29)
        if self.phase_five is not None:
            radius, effort_limit = self.phase_five
            entry |= (nearest == 5) & (reserve_distance[:, 5] < radius**2) & (effort < effort_limit)
        if self.phase_three is not None:
            radius, effort_limit = self.phase_three
            entry |= (nearest == 3) & (reserve_distance[:, 3] < radius**2) & (effort < effort_limit)
        entry = self.allow_entry(entry, nearest, reserve_distance, reserve_error, effort)
        entry &= (self.cooldown == 0) & (raw[:, 8] >= 9.5)
        distance = error.square().mean(1).squeeze(-1)
        continuation, retreat = self.continuation(distance, effort)
        active = torch.where(was_active, continuation, entry)
        quit_now = was_active & ~active
        self.cooldown.copy_(torch.where(quit_now, self.resume_after, (self.cooldown - 1).clamp_min(0)))
        lower, upper = (-1 - tape).clamp_min(-0.45), (1 - tape).clamp_max(0.45)
        grad = (gradient @ error).squeeze(-1)
        delta = delta.clamp(lower, upper)
        for _ in range(5):
            delta = ((matrix @ delta[..., None]).squeeze(-1) - grad).clamp(lower, upper)
        action = torch.where(active[:, None], tape + delta, source)
        self.phase.copy_(torch.where(active, (phase + 1) % PHASES, -1))
        if self.track_metrics:
            top = active & (self.stage >= self.bank_path.shape[0] - 1)
            self.top_count.add_(top)
            self.top_age.copy_(top * (self.top_age + 1))
            self.top_max.copy_(torch.maximum(self.top_max, self.top_age))
        step = (self.tracking_age >= 30) & (distance < 0.085**2)
        self.update_stage(active, step, retreat)
        return torch.cat((action, active[:, None], (active & ~was_active)[:, None],
                          distance.sqrt()[:, None]), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reserve", type=Path)
    p.add_argument("ramp", type=Path)
    p.add_argument("--seed", type=int, default=613696)
    p.add_argument("--episodes", type=int, default=96)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    reserve = json.loads(args.reserve.read_text())
    ramp = json.loads(args.ramp.read_text())
    if reserve["sha256"] != ckpt.file_sha256 or ramp["reserve_sha256"] != core.sha256(args.reserve):
        raise ValueError("Ramp lineage mismatch")
    orbit = reserve["programs"]["0.85"]
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8).eval()
    source = SourceRule(ref, core.beta_mean)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "reserve_sha256": core.sha256(args.reserve), "ramp_sha256": core.sha256(args.ramp), "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None),
            ("reserve_capture", ReserveTracker(source, orbit, args.episodes, False, 100), "mean", {"rate": 0.0})]
    for rate in (0.012, 0.028):
        cfg = {"rate": rate}
        arms.append((f"ramp_{rate:g}", RampCapture(source, orbit, ramp["program"], args.episodes, rate), "mean", cfg))
    for name, actor, mode, config in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                     longest_orbit_streak_by_episode=result["longest_orbit_streak"].tolist(),
                     tracked_400=int((result["longest_orbit_streak"] >= 400).sum()))
        if isinstance(actor, RampCapture):
            top = actor.top_max.cpu().numpy()
            entry.update(top_400=int((top >= 400).sum()), longest_top_streak=top.tolist(),
                         top_decisions=actor.top_count.cpu().numpy().tolist())
        if config:
            for ref_name, rule in (("source_c8_mode", "mode"), ("source_c8_mean", "mean"), ("reserve_capture", "mean")):
                if name != ref_name:
                    reference = report["arms"][ref_name]["modes"][rule]["returns"]
                    entry[f"paired_vs_{ref_name}"] = core.paired(ret, reference)
        ignored = ("phase", "cooldown", "stage", "tracking_age", "top_age", "top_max", "top_count")
        extra = sum(v.numel() for k, v in actor.named_buffers() if k not in ignored)
        report["arms"][name] = {"manifest": {"actor_scalars": 13263 + extra}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], "tracked400", entry["tracked_400"], "top400", entry.get("top_400"),
              entry.get("paired_vs_source_c8_mean"), entry.get("paired_vs_reserve_capture"), flush=True)


if __name__ == "__main__":
    main()
