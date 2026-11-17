"""Reset stride timing from measured motion while preserving forward phase order."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import Ramp, branch
from analysis.weight_space import core


class AdaptiveRamp(Ramp):
    def __init__(self, bank, phases, rate, cap=None):
        super().__init__(bank, phases, rate, cap)
        self.register_buffer("phase_offsets", torch.tensor([-1, 0, 1], device=core.DEVICE))
        self.register_buffer("phase_penalty", torch.tensor([0.015**2, 0.0, 0.015**2], device=core.DEVICE))

    def forward(self, raw):
        count = self.path.shape[1]
        candidates = (self.phase[:, None] + self.phase_offsets) % count
        low = self.stage.floor().long().clamp_max(len(self.path) - 2)
        fraction = self.stage - low
        reference = torch.lerp(self.path[low[:, None], candidates],
                               self.path[low[:, None] + 1, candidates], fraction[:, None, None])
        error = (raw[:, None] - reference) / self.scale
        # Root translation speed does not identify phase. Position and leg
        # velocity jointly distinguish compression from recovery.
        distance = (error[:, :, :8].square().mean(-1) + 0.35 * error[:, :, 9:].square().mean(-1)) / 1.35
        selected = (distance + self.phase_penalty).argmin(1)
        phase = candidates.gather(1, selected[:, None]).squeeze(1)
        self.phase.copy_(phase)
        return super().forward(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("entries", type=Path)
    args = p.parse_args()
    previous = json.loads(args.entries.read_text())
    core.configure()
    torch.set_num_threads(1)
    bank = previous["bank"]
    fixed = {key: value if key == "scale" else [value[0], value[0]] for key, value in bank.items()}
    states, phases = np.asarray(previous["states"]), np.asarray(previous["phases"])
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_adaptive_phase__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), entries_sha256=core.sha256(args.entries),
                  tensorboard_run=str(run), branches={})
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Captured approach row, timing-feedback diagnostic.", 0)
        for name, selected, rate in (("adaptive_fixed", fixed, 0.0), ("adaptive_full", bank, 0.028)):
            result = branch(selected, states, phases, rate, horizon=720, actor_type=AdaptiveRamp)
            report["branches"][name] = result
            core.write_json(args.output, report)
            for i, late in enumerate(result["late_return_per_step"]):
                writer.add_scalar(f"diagnostics/{name}/late_pace_1000", late * 1000, i)
            writer.flush()
            print(name, result["late_return_per_step"], result["stage_at_checkpoints"][-1], flush=True)


if __name__ == "__main__":
    main()
