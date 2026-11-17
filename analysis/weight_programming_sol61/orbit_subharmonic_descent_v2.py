"""Descend the stable faster-gait branch toward an independently reachable speed."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_subharmonic_continuation_v1 import continuation
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("continuation", type=Path)
    args = p.parse_args()
    previous = json.loads(args.continuation.read_text())
    low = previous["directions"]["down"][-1]
    if not low["accepted"] or abs(low["recentered_return"] - 12.9) > 0.1:
        raise ValueError("Expected verified 12.9 starting gait")
    core.configure()
    torch.set_num_threads(1)
    current = low["realized"]
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_subharmonic_descent__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), continuation_sha256=core.sha256(args.continuation),
                  tensorboard_run=str(run), trials=[])
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "One locally verified downward continuation.", 0)
        for i, target in enumerate((12.5, 12.0, 11.5, 11.0, 10.5, 10.0)):
            result = continuation(current, target)
            report["trials"].append(result)
            core.write_json(args.output, report)
            writer.add_scalar("diagnostics/recentered_return", result["recentered_return"], i)
            writer.add_scalar("diagnostics/closure", result["closure"], i)
            writer.add_scalar("diagnostics/half_cycle_rms", result["half_cycle_rms"], i)
            writer.flush()
            print(target, "actual", result["recentered_return"], "closure", result["closure"],
                  "half_cycle_rms", result["half_cycle_rms"], "accepted", result["accepted"], flush=True)
            if not result["accepted"]:
                break
            current = result["realized"]


if __name__ == "__main__":
    main()
