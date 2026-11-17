"""Confirm sparse pitch recovery and monotone takeoff on a new reset block."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.launch_handover_v2 import LaunchHandover
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_programming_sol61.pitch_guard_v1 import PitchGuard, features
from analysis.weight_space import core

DIM = 17


class GuardedLaunch(LaunchHandover):
    def __init__(self, source, launch_weights, guard_weights, episodes):
        super().__init__(source, launch_weights, 0.20, episodes, 8.5)
        self.register_buffer("guard_weights", torch.tensor(guard_weights, dtype=torch.float32, device=core.DEVICE))

    def forward(self, inputs):
        output = super().forward(inputs)
        raw = inputs[:, DIM:]
        risk = raw[:, 1] + 0.10 * raw[:, 10]
        gate = ((risk - 0.78) / 0.24).clamp(0, 1) * ((raw[:, 1] - 0.23) / 0.17).clamp(0, 1)
        gate *= (raw[:, 10] > 0) & (raw[:, 1] < 1.50)
        gate *= ((raw[:, 8] - 4) / 3).clamp(0, 1)
        correction = 0.20 * (features(raw) @ self.guard_weights).tanh()
        action = (output[:, :6] + gate[:, None] * correction).clamp(-1, 1)
        return torch.cat((action, output[:, 6:7], (gate > 0)[:, None], output[:, 8:9]), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("launch", type=Path)
    p.add_argument("guard", type=Path)
    p.add_argument("--seed", type=int, default=612896)
    p.add_argument("--episodes", type=int, default=128)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    launch = json.loads(args.launch.read_text())
    guard = json.loads(args.guard.read_text())
    if any(item["sha256"] != ckpt.file_sha256 for item in (launch, guard)):
        raise ValueError("Controller checkpoint mismatch")
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    source = SourceRule(ref, core.beta_mean)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "launch_sha256": core.sha256(args.launch), "guard_sha256": core.sha256(args.guard), "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", 0),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", 0),
            ("pitch_guard", PitchGuard(source, guard["weights"], 0.20), "mean", 37),
            ("peak_launch", LaunchHandover(source, launch["weights"], 0.20, args.episodes, 8.5), "mean", 44),
            ("peak_launch_guard", GuardedLaunch(source, launch["weights"], guard["weights"], args.episodes),
             "mean", 81)]
    for name, actor, mode, added in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed, startup_metrics=True)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                     return_first_100_by_episode=result["return_first_100"].tolist())
        if added:
            for rule in ("mode", "mean"):
                baseline = report["arms"][f"source_c8_{rule}"]["modes"][rule]
                early = np.asarray(baseline["return_first_100_by_episode"])
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(ret, baseline["returns"])
                entry[f"paired_early_vs_source_c8_{rule}"] = core.paired(result["return_first_100"], early)
                entry[f"paired_late_vs_source_c8_{rule}"] = core.paired(
                    ret - result["return_first_100"], np.asarray(baseline["returns"]) - early)
        report["arms"][name] = {"manifest": {"actor_scalars": 13263 + added}, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], "fails", entry["fails"],
              entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()
