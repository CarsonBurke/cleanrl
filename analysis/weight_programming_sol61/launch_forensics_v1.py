"""Locate takeoff endpoint losses in exact replay, without reusing it for scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.launch_endpoint_v1 import load_policy
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_space import core


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    report = json.loads(args.endpoint.read_text())
    ckpt = core.load_control()
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    candidate, _ = load_policy(report["artifact"])
    episodes, seed = report["episodes"], report["seed"]
    names = ("source_c8_mean", "launch_c8_mean")
    rewards, state = {}, {}
    for name, actor, norm in zip(names, (Reference(source, core.beta_mean), candidate.actor), (ckpt, candidate)):
        rews, raw = [], []

        def observe(tick, obs, action, reward):
            rews.append(reward.copy())
            raw.append(obs[:, [0, 1, 2, 5, 8, 10, 11, 14]].copy())

        result = evaluate(actor, norm, episodes, seed, observe=observe)
        expected = report["arms"][name]["modes"]["mean"]["returns"]
        if not np.array_equal(result["return"], expected):
            raise RuntimeError("Replay changed endpoint return")
        rewards[name], state[name] = np.stack(rews), np.stack(raw)
    diff = rewards[names[1]] - rewards[names[0]]
    cumulative = np.cumsum(diff, axis=0)
    late_start = 100
    rolling = np.cumsum(np.pad(rewards[names[1]], ((1, 0), (0, 0))), axis=0)
    rolling = (rolling[40:] - rolling[:-40]) / 40
    worst = np.argsort(cumulative[-1])[:8]
    entries = []
    for i in worst:
        slow = np.flatnonzero(rolling[late_start:, i] < 4) + late_start
        bad_tick = int(slow[0]) if len(slow) else None
        sample = {"row": int(i), "seed": seed + int(i),
                  "cumulative_difference": {t: float(cumulative[t-1, i]) for t in (25, 50, 70, 100, 200, 500, 1000)},
                  "first_low_40step_window": bad_tick,
                  "source_at_70": state[names[0]][70, i].tolist(),
                  "launch_at_70": state[names[1]][70, i].tolist()}
        if bad_tick is not None:
            sample["launch_at_low_window"] = state[names[1]][bad_tick, i].tolist()
        entries.append(sample)
        print(sample, flush=True)
    archive = args.output.with_suffix(".npz")
    np.savez_compressed(archive, source_state=state[names[0]], launch_state=state[names[1]],
                        source_reward=rewards[names[0]], launch_reward=rewards[names[1]])
    core.write_json(args.output, {"endpoint_sha256": core.sha256(args.endpoint),
                                  "code_sha256": core.sha256(__file__), "seed": seed,
                                  "trace": str(archive), "trace_sha256": core.sha256(archive),
                                  "state_columns": [0, 1, 2, 5, 8, 10, 11, 14], "worst": entries})


if __name__ == "__main__":
    main()
