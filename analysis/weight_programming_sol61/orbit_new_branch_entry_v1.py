"""Test whether natural source states enter the separately continued gait branch."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_recenter_v1 import BANK_KEYS, append
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("continuation", type=Path)
    p.add_argument("descent", type=Path)
    p.add_argument("lower", type=Path)
    p.add_argument("bridge", type=Path)
    args = p.parse_args()
    c, d, low, bridge = [json.loads(path.read_text()) for path in
                         (args.continuation, args.descent, args.lower, args.bridge)]
    if (low["previous_sha256"] != core.sha256(args.descent)
            or d["continuation_sha256"] != core.sha256(args.continuation)
            or c["bridge_sha256"] != core.sha256(args.bridge)):
        raise ValueError("Entry lineage mismatch")
    stages = [t["realized"] for t in reversed(low["trials"]) if t["accepted"]]
    stages += [t["realized"] for t in reversed(d["trials"]) if t["accepted"]]
    stages += [t["realized"] for t in reversed(c["directions"]["down"]) if t["accepted"]]
    stages += [bridge["realized"]]
    stages += [t["realized"] for t in c["directions"]["up"] if t["accepted"]]
    core.configure()
    torch.set_num_threads(1)
    bank = {"scale": stages[0]["scale"], **{key: [] for key in BANK_KEYS}}
    for orbit in stages:
        bank = append(bank, orbit)
    path, scale = np.asarray(bank["path"][0]), np.asarray(bank["scale"])
    n, seed = 16, 616768
    ckpt = core.load_control()
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    states, steps, phases = [None] * n, np.zeros(n, int), np.zeros(n, int)
    best = np.full(n, np.inf)

    def observe(tick, env):
        if not 80 <= tick <= 900:
            return
        distance = np.sqrt(np.square((env.observations[:, None] - path) / scale).mean(-1))
        phase = distance.argmin(1)
        candidate = distance[np.arange(n), phase]
        rows = np.flatnonzero(candidate < best)
        if not len(rows):
            return
        for row, state in zip(rows, core.capture_states(env, rows)):
            best[row], phases[row], steps[row], states[row] = candidate[row], phase[row], tick, state

    evaluate(Reference(source, core.beta_mean), ckpt, n, seed, on_state=observe)
    starts = np.asarray(states)
    fixed = {key: [value[0], value[0]] if key != "scale" else value for key, value in bank.items()}
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_new_branch_entry__1__{int(time.time())}"
    report = dict(seed=seed, episodes=n, code_sha256=core.sha256(__file__),
                  source_sha256=ckpt.file_sha256, tensorboard_run=str(run),
                  lower_sha256=core.sha256(args.lower), states=starts.tolist(),
                  phases=phases.tolist(), steps=steps.tolist(), initial_rms=best.tolist(), bank=bank, branches={})
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Captured approach row. Entry feasibility, not reset return.", 0)
        for name, selected, rate in (("fixed_low", fixed, 0.0), ("full_branch", bank, 0.028)):
            result = branch(selected, starts, phases, rate, horizon=720)
            report["branches"][name] = result
            core.write_json(args.output, report)
            for row, late in enumerate(result["late_return_per_step"]):
                writer.add_scalar(f"diagnostics/{name}/late_pace_1000", late * 1000, row)
            writer.flush()
            print(name, "initial", best.tolist(), "late", result["late_return_per_step"],
                  "stage", result["stage_at_checkpoints"][-1], flush=True)


if __name__ == "__main__":
    main()
