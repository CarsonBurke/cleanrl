"""Reevaluate a frozen value field and check its sign on separate reset seeds."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_differential_value_v1 import ValueField
from analysis.weight_space import core


class SourceRule(torch.nn.Module):
    def __init__(self, actor, rule):
        super().__init__()
        self.actor = actor
        self.rule = rule

    def forward(self, x):
        a, b = (F.softplus(self.actor(x)) + 1).chunk(2, -1)
        return 2 * self.rule(a, b) - 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("field", type=Path)
    p.add_argument("--seed", type=int, default=611888)
    p.add_argument("--episodes", type=int, default=64)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.field.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Value field checkpoint mismatch")
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8).eval()
    program = saved["program"]
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "field_sha256": core.sha256(args.field), "arms": {}}
    rules = {"mode": core.beta_mode, "mean": core.beta_mean}
    arms = [(f"source_c8_{name}", Reference(ref, rule), name, None) for name, rule in rules.items()]
    for name, rule in rules.items():
        for amp in (0.03, -0.03):
            actor = ValueField(SourceRule(ref, rule), **program, amplitude=amp)
            arms.append((f"value_{name}_{amp:+g}", actor, name, {"amplitude": amp, "fallback": name}))
    for name, actor, mode, config in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if config:
            entry["correction_fraction"] = entry.pop("orbit_fraction")
            for rule in rules:
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        scalars = 13263 + (sum(v.numel() for v in actor.buffers()) + 1 if config else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("paired_vs_source_c8_mode"),
              entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()
