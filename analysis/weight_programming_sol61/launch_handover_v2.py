"""Test monotone takeoff handover with frozen launch coefficients."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.launch_feedback_v1 import Launch, feedback_features
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_space import core

DIM = 17


class LaunchHandover(Launch):
    def __init__(self, source, weights, amplitude, episodes, stop_speed):
        super().__init__(source, weights, amplitude)
        self.stop_speed = stop_speed
        self.register_buffer("peak_speed", torch.zeros(episodes, device=core.DEVICE))

    def reset(self):
        super().reset()
        self.peak_speed.zero_()

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        self.peak_speed.copy_(torch.maximum(self.peak_speed, raw[:, 8]))
        taper = ((self.stop_speed - self.peak_speed) / 2).clamp(0, 1)
        time_weight = ((70 - self.tick) / 12).clamp(0, 1)
        self.tick.add_(1)
        weight = taper * time_weight
        action = (base + self.amplitude * weight[:, None] * (feedback_features(raw) @ self.weights).tanh()).clamp(-1, 1)
        return torch.cat((action, (weight > 0)[:, None], torch.zeros_like(weight[:, None]),
                          torch.zeros_like(weight[:, None])), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("field", type=Path)
    p.add_argument("--seed", type=int, default=612512)
    p.add_argument("--episodes", type=int, default=96)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.field.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Takeoff checkpoint mismatch")
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    source = SourceRule(ref, core.beta_mean)
    weights = saved["weights"]
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "field_sha256": core.sha256(args.field), "weights": weights, "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None),
            ("launch_original", Launch(source, weights, 0.20), "mean", {"amplitude": 0.20})]
    for stop in (7.5, 8.5):
        arms.append((f"launch_peak{stop:g}", LaunchHandover(source, weights, 0.20, args.episodes, stop),
                     "mean", {"amplitude": 0.20, "stop_speed": stop}))
    for name, actor, mode, config in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed, startup_metrics=True)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                     first_8_mps_by_episode=result["first_8_mps"].tolist(),
                     return_first_100_by_episode=result["return_first_100"].tolist())
        if config:
            for rule in ("mode", "mean"):
                baseline = report["arms"][f"source_c8_{rule}"]["modes"][rule]
                early = np.asarray(baseline["return_first_100_by_episode"])
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(ret, baseline["returns"])
                entry[f"paired_early_vs_source_c8_{rule}"] = core.paired(result["return_first_100"], early)
                entry[f"paired_late_vs_source_c8_{rule}"] = core.paired(
                    ret - result["return_first_100"], np.asarray(baseline["returns"]) - early)
                entry[f"paired_first_8_mps_vs_source_c8_{rule}"] = core.paired(
                    result["first_8_mps"], baseline["first_8_mps_by_episode"])
        scalars = 13263 + (43 + int("stop_speed" in config) if config else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry["first_8_mps"]["mean"],
              entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()
