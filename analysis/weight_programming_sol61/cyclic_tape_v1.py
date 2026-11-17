"""Look for fast, recurrent six/seven-tick control tapes in the actual simulator.

The starting state and command tape come from naturally reached source
trajectories. Shooting holds the state fixed and optimizes the bounded command
tape against both return and normalized section-state recurrence. A long replay
tests whether any short-cycle win survives when the tape repeats.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_space import core

SLOTS = 6
POPULATION = 48
WINDOW_START = 100
WINDOW_STOP = 180
PERIODS = (6, 7)


def tape_score(envs, norm, anchor, tapes, cycles):
    # envs.step consumes commands before the next reuse of the CPU buffer.
    raw = core.restore_states(envs, np.repeat(anchor[None], len(tapes), axis=0))
    initial = norm(raw)
    ret = np.zeros(len(tapes))
    defect = np.zeros(len(tapes))
    for _ in range(cycles):
        for action in tapes.transpose(1, 0, 2):
            raw, reward, term, trunc, _ = envs.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected shooting boundary")
            ret += reward
        defect += np.sqrt(np.square(norm(raw) - initial).mean(1))
    return ret / (cycles * tapes.shape[1]), defect / cycles


def solve(ckpt, anchor, row, reference, rng):
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", POPULATION, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, POPULATION, rows=np.full(POPULATION, row))
    try:
        envs.reset(seed=610752)
        center = incumbent = reference.copy()
        history = []
        for iteration in range(12):
            # Two scales of exploration: local motor variations, and per-joint
            # cadence shifts shared across the tape.
            noise = rng.normal(size=(23, *reference.shape)).astype(np.float32)
            bias = rng.normal(size=(23, 1, 6)).astype(np.float32)
            delta = (0.85 * noise + 0.25 * bias) * (0.24 * 0.89**iteration)
            candidates = np.concatenate((incumbent[None], center[None],
                                         center + delta, center - delta)).clip(-1, 1)
            returns, defect = tape_score(envs, norm, anchor, candidates, cycles=2)
            # A normalized-unit orbit departure is expensive. Using two
            # recurrences rejects many one-cycle transients.
            score = returns - 3.0 * defect
            elite = np.argsort(score)[-6:]
            winner = elite[-1]
            incumbent = candidates[winner]
            center = 0.45 * center + 0.55 * candidates[elite].mean(0)
            history.append({"iteration": iteration, "return_per_step": float(returns[winner]),
                            "section_defect": float(defect[winner]), "objective": float(score[winner])})
        comparison = np.repeat(np.stack((reference, incumbent)), POPULATION // 2, axis=0)
        replays = {}
        for cycles in (1, 4, 20):
            returns, defect = tape_score(envs, norm, anchor, comparison, cycles)
            replays[cycles] = {"reference_return_per_step": float(returns[0]),
                               "shot_return_per_step": float(returns[-1]),
                               "reference_defect": float(defect[0]), "shot_defect": float(defect[-1])}
    finally:
        envs.close()
    return incumbent, history, replays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    source = core.build_agent(ckpt.model)
    agent = SimpleNamespace(actor=ConcentrationReference(source.actor, 8),
                            action_low=source.action_low, action_scale=source.action_scale)
    states = {}

    def capture(t, envs):
        if WINDOW_START <= t < WINDOW_STOP:
            states[t] = core.capture_states(envs, np.arange(SLOTS))

    result = core.rollout(agent, ckpt, episodes=SLOTS, seed=610736, mode="mode",
                          record=True, on_step=capture)
    observations = result["log"]["obs"]
    actions = result["log"]["action"]
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256,
              "code_sha256": core.sha256(__file__), "source_seed": 610736,
              "source_returns": result["return"].tolist(), "anchors": []}
    rng = np.random.default_rng(61)
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_cycle_diagnostic__1__{int(time.time())}"
    report["tensorboard_run"] = str(run)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Each step is one captured-state orbit anchor. These are branch diagnostics, not reset episodes.", 0)
        for period in PERIODS:
            start, stop = WINDOW_START, WINDOW_STOP - period
            before = observations[:, start:stop]
            after = observations[:, start + period:stop + period]
            defect = np.sqrt(np.square(before - after).mean(-1))
            speed = result["log"]["raw_obs"][:, start:stop, 8]
            score = defect + np.maximum(9.5 - speed, 0.0) * 0.25
            for slot in np.argsort(score.min(1))[:3]:
                t = int(score[slot].argmin() + start)
                reference = actions[slot, t:t + period]
                tape, history, replay = solve(ckpt, states[t][slot], slot, reference, rng)
                source_branch = core.branch_rollout(agent, ckpt, states[t][slot:slot+1], [slot],
                                                    steps=20 * period, mode="mode", seed=610752)
                entry = {"period": period, "time": t, "row": int(slot),
                         "observed_cycle_defect": float(defect[slot, t - start]),
                         "source_feedback_return_per_step": float(source_branch["return"][0] / (20 * period)),
                         "reference_tape": reference.tolist(), "tape": tape.tolist(),
                         "shoot_history": history, "open_loop_replay": replay}
                report["anchors"].append(entry)
                core.write_json(args.output, report)
                index = len(report["anchors"]) - 1
                writer.add_scalar("diagnostics/source_20_cycles_per_step", entry["source_feedback_return_per_step"], index)
                for cycles, values in replay.items():
                    for key, value in values.items():
                        writer.add_scalar(f"diagnostics/cycles_{cycles}/{key}", value, index)
                writer.flush()
                print(period, t, int(slot), entry["observed_cycle_defect"],
                      entry["source_feedback_return_per_step"], replay, flush=True)


if __name__ == "__main__":
    main()
