"""Map which observed stride phases admit a stable reserve-orbit handoff."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.orbit_box_feedback_v1 import validate
from analysis.weight_programming_sol61.orbit_phase_authority_v1 import collect
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reserve", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.reserve.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Reserve checkpoint mismatch")
    program = saved["programs"]["0.85"]
    orbit = program["orbit"]
    path, scale = (np.asarray(orbit[key]) for key in ("path", "scale"))
    agent = core.build_agent(ckpt.model)
    ref = ConcentrationReference(agent.actor, 8)
    source = SimpleNamespace(actor=ref, action_low=agent.action_low, action_scale=agent.action_scale)
    rows, phases, states, _ = collect(source, ckpt, path, scale, seed=613824)
    horizon = 240
    nominal = core.branch_rollout(source, ckpt, states, rows, steps=horizon, mode="mean", seed=613856)
    ctrl = program["controllers"]["local_exact"]
    branches = validate(orbit, [ctrl], ["reserve"], states, phases, projected=True, horizon=horizon)["reserve"]
    error = (states[:, 2:19] - path[phases]) / scale
    rms = np.sqrt(np.square(error).mean(-1))
    effort = np.abs((np.asarray(ctrl[0])[phases] @ error[..., None]).squeeze(-1)).max(-1)
    ret = nominal["return"] / horizon
    branches = np.asarray(branches)
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_reserve_phase_scan__1__{int(time.time())}"
    summary = {}
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Each index is one nominal orbit phase; branches start from observed states.", 0)
        for k in range(len(path)):
            mask = phases == k
            matched = mask & (rms < 0.15) & (effort < 0.29)
            tracked = branches > 10.8
            row = {"count": int(mask.sum()), "tracked": int((mask & tracked).sum()),
                   "within_entry": int(matched.sum()), "tracked_within_entry": int((matched & tracked).sum()),
                   "source_mean": float(ret[mask].mean()), "reserve_mean": float(branches[mask].mean())}
            summary[k] = row
            writer.add_scalar("diagnostics/source_per_step", row["source_mean"], k)
            writer.add_scalar("diagnostics/reserve_per_step", row["reserve_mean"], k)
            writer.add_scalar("diagnostics/tracked", row["tracked"], k)
            print(k, row, flush=True)
    core.write_json(args.output, {"base": str(ckpt.path), "sha256": ckpt.file_sha256,
                                  "code_sha256": core.sha256(__file__), "reserve_sha256": core.sha256(args.reserve),
                                  "calibration_seed": 613824, "horizon": horizon, "tensorboard_run": str(run),
                                  "summary": summary, "rows": rows.tolist(), "phases": phases.tolist(),
                                  "rms": rms.tolist(), "effort": effort.tolist(),
                                  "source_per_step": ret.tolist(), "reserve_per_step": branches.tolist()})


if __name__ == "__main__":
    main()
