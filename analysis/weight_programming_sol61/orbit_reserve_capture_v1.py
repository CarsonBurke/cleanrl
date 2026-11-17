"""Attempt guarded acquisition of the actuator-reserve orbit from reset."""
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
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_space import core

DIM, MOTORS, PHASES = 17, 6, 6


class ReserveTracker(torch.nn.Module):
    def __init__(self, source, saved, episodes, velocity_gate, resume_after):
        super().__init__()
        self.source = source
        self.velocity_gate = velocity_gate
        self.resume_after = resume_after
        orbit = saved["orbit"]
        gain, transition, gradient = saved["controllers"]["local_exact"]
        for name, value in (("path", orbit["path"]), ("scale", orbit["scale"]),
                            ("tape", orbit["tape"]), ("gain", gain),
                            ("transition", transition), ("gradient", gradient)):
            self.register_buffer(name, torch.tensor(value, device=core.DEVICE, dtype=torch.float32))
        self.register_buffer("phase", torch.full((episodes,), -1, device=core.DEVICE, dtype=torch.long))
        self.register_buffer("cooldown", torch.zeros(episodes, device=core.DEVICE, dtype=torch.long))

    def reset(self):
        self.phase.fill_(-1)
        self.cooldown.zero_()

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
        lower, upper = (-1 - tape).clamp_min(-0.45), (1 - tape).clamp_max(0.45)
        matrix = self.transition[phase]
        grad = (self.gradient[phase] @ e).squeeze(-1)
        delta = delta.clamp(lower, upper)
        for _ in range(5):
            delta = ((matrix @ delta[..., None]).squeeze(-1) - grad).clamp(lower, upper)
        action = torch.where(active[:, None], tape + delta, source)
        self.phase.copy_(torch.where(active, (phase + 1) % PHASES, -1))
        return torch.cat((action, active[:, None], (active & ~active_before)[:, None],
                          distance.min(1).values.sqrt()[:, None]), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reserve", type=Path)
    p.add_argument("--seed", type=int, default=613536)
    p.add_argument("--episodes", type=int, default=64)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.reserve.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Reserve checkpoint mismatch")
    orbit = saved["programs"]["0.85"]
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8).eval()
    source = SourceRule(ref, core.beta_mean)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "reserve_sha256": core.sha256(args.reserve), "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for gate, cooldown in ((True, 100), (False, 100)):
        cfg = {"velocity_gate": gate, "cooldown": cooldown}
        arms.append((f"reserve_speed_gate_{gate}",
                     ReserveTracker(source, orbit, args.episodes, gate, cooldown), "mean", cfg))
    for name, actor, mode, config in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                     orbit_fraction_by_episode=result["orbit_fraction"].tolist(),
                     longest_orbit_streak_by_episode=result["longest_orbit_streak"].tolist())
        if config:
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        extras = sum(v.numel() for k, v in actor.named_buffers() if k not in ("phase", "cooldown"))
        report["arms"][name] = {"manifest": {"actor_scalars": 13263 + extras}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], "occupancy", entry["orbit_fraction"]["mean"],
              "max streak", max(result["longest_orbit_streak"]),
              entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()
