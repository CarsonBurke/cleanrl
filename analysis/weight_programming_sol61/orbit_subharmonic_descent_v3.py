"""Continue the independently measured gait branch toward standing-speed acquisition."""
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
    p.add_argument("previous", type=Path)
    p.add_argument("--targets", nargs="+", type=float, default=(9.5, 9.0, 8.0, 7.0, 6.0, 5.0))
    args = p.parse_args()
    previous = json.loads(args.previous.read_text())
    accepted = [trial for trial in previous["trials"] if trial["accepted"]]
    if not accepted:
        raise ValueError("Descent requires a verified starting orbit")
    initial = accepted[-1]
    current = initial["realized"]
    core.configure()
    torch.set_num_threads(1)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_subharmonic_descent_v3__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), previous_sha256=core.sha256(args.previous),
                  tensorboard_run=str(run), trials=[])
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Downward continuation from the preceding verified orbit.", 0)
        for i, target in enumerate(args.targets):
            result = continuation(current, target)
            report["trials"].append(result)
            core.write_json(args.output, report)
            for key in ("recentered_return", "closure", "half_cycle_rms"):
                writer.add_scalar(f"diagnostics/{key}", result[key], i)
            writer.flush()
            print(target, "actual", result["recentered_return"], "closure", result["closure"],
                  "half", result["half_cycle_rms"], "accepted", result["accepted"], flush=True)
            if not result["accepted"]:
                break
            current = result["realized"]


if __name__ == "__main__":
    main()
