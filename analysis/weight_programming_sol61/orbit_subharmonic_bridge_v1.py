"""Bridge the established six-decision gait to a realized twelve-decision gait."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_contact_boundary_v1 import restore_realized
from analysis.weight_programming_sol61.orbit_free_shoot_v1 import Tracker
from analysis.weight_programming_sol61.orbit_recenter_v1 import BANK_KEYS, append
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_space import core


@torch.no_grad()
def recenter(trial, settle):
    physics, path, tape, scale = (np.asarray(trial[key]) for key in ("physics", "path", "tape", "scale"))
    gain = np.asarray(trial["tracked"]["gain"])
    env = core.make_mujoco_vector_env("HalfCheetah-v4", 1, backend="native", num_threads=2)
    try:
        env.reset(seed=616192)
        raw = core.restore_states(env, physics[:1])
        actor = Tracker(path, tape, gain, scale, 1)
        graph = CapturedActor(actor, torch.as_tensor(raw, device=core.DEVICE, dtype=torch.float32))
        actor.phase.zero_()
        states, commands, samples, rewards = [], [], [], []
        for tick in range(settle + len(tape)):
            x = torch.as_tensor(raw, device=core.DEVICE, dtype=torch.float32)
            action = graph(x).cpu().numpy()
            if tick >= settle:
                states.append(core.capture_states(env, [0])[0])
                commands.append(action[0].copy())
                samples.append(raw[0].copy())
            raw, reward, term, trunc, _ = env.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected recenter boundary")
            if tick >= settle:
                rewards.append(float(reward[0]))
        result = dict(physics=np.asarray(states).tolist(), tape=np.asarray(commands).tolist(),
                      path=np.asarray(samples).tolist(), scale=scale.tolist())
        closure = float(np.sqrt(np.square((raw[0] - samples[0]) / scale).mean()))
        return result, closure, float(np.mean(rewards))
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("subharmonic", type=Path)
    p.add_argument("ladder", type=Path)
    p.add_argument("reserve", type=Path)
    args = p.parse_args()
    trial = json.loads(args.subharmonic.read_text())
    ladder = json.loads(args.ladder.read_text())
    if (trial["ladder_sha256"] != core.sha256(args.ladder)
            or ladder["reserve_sha256"] != core.sha256(args.reserve)):
        raise ValueError("Bridge lineage mismatch")
    core.configure()
    torch.set_num_threads(1)
    reserve = json.loads(args.reserve.read_text())
    initial = np.asarray(reserve["programs"]["0.85"]["orbit"]["physics"][0])
    stable = restore_realized(ladder, initial)
    realized, closure, reward = recenter(trial["trials"][1], 144)
    if reward < 13.5 or closure > 0.015:
        raise RuntimeError(f"No verified twelve-decision attractor ({reward:.3f}, {closure:.5f})")
    stable_path = np.asarray(stable["path"] * 2)
    path = np.asarray(realized["path"])
    scale = np.asarray(stable["scale"])
    distance = [np.square((stable_path - np.roll(path, k, axis=0)) / scale).mean() for k in range(12)]
    shift = int(np.argmin(distance))
    aligned = {key: np.roll(value, shift, axis=0).tolist() if key != "scale" else value
               for key, value in realized.items()}
    bank = {key: [ladder["program"][key][-1] * 2] for key in BANK_KEYS}
    bank["scale"] = stable["scale"]
    bank = append(bank, aligned)
    fixed = {**bank, **{key: [bank[key][-1], bank[key][-1]] for key in BANK_KEYS}}
    hold = branch(fixed, np.asarray(aligned["physics"]), np.arange(12), 0.0)
    print("fixed late", hold["late_return_per_step"], flush=True)
    states = np.asarray(stable["physics"] * 2)
    phases = np.arange(12)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_subharmonic_bridge__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), subharmonic_sha256=core.sha256(args.subharmonic),
                  ladder_sha256=core.sha256(args.ladder), tensorboard_run=str(run),
                  realized=aligned, closure=closure, reward=reward, phase_shift=shift,
                  alignment_rms=float(np.sqrt(distance[shift])), bank=bank, hold=hold, trials=[])
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Captured-state bridge variant index.", 0)
        for i, rate in enumerate((0.012, 0.028)):
            result = branch(bank, states, phases, rate)
            late = np.asarray(result["late_return_per_step"])
            report["trials"].append(dict(rate=rate, **result))
            core.write_json(args.output, report)
            writer.add_scalar("diagnostics/late_mean", late.mean(), i)
            writer.add_scalar("diagnostics/success_count", (late > 13.5).sum(), i)
            writer.flush()
            print("realized", reward, "closure", closure, "rate", rate, "late", late.tolist(), flush=True)


if __name__ == "__main__":
    main()
