"""Use full-episode shooting to combine phase responses around a frozen actor.

The six search axes are measured pulse-response fields (three horizons, two
legs). A different block of exploratory resets is used for every selection
step, followed by a larger confirmation block. No source weights are updated.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.steady_stride_v1 import evaluate_batch
from analysis.weight_space import core

AMPLITUDE = 0.4


def phase_basis(calibration):
    fields = []
    for horizon in (4, 12, 32):
        coefficients = np.asarray(calibration["diagnostics"][str(horizon)]["coefficients"])
        for leg in (slice(0, 3), slice(3, 6)):
            masked = np.zeros_like(coefficients)
            masked[:, leg] = coefficients[:, leg]
            fields.append(masked)
    return np.asarray(fields)


def program(name, coordinates, basis):
    return name, np.einsum("i,iba->ba", coordinates, basis), AMPLITUDE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("calibration", type=Path)
    args = parser.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    calibration = json.loads(args.calibration.read_text())
    if calibration["sha256"] != ckpt.file_sha256:
        raise ValueError("Calibration checkpoint mismatch")
    basis = phase_basis(calibration)
    source = core.build_agent(ckpt.model).actor
    incumbent = np.zeros(len(basis))
    control = program("source_c8", incumbent, basis)
    history = []
    rng = np.random.default_rng(61)

    for iteration in range(4):
        seed = 610560 + iteration * 16
        if iteration == 0:
            # The strongest exploratory leads were the two individual h32 axes.
            directions = np.array([[0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1],
                                   [0, 0, 0, 0, 1, -1], [0, 0, 0, 0, 1, 1]])
        else:
            directions = rng.choice([-1.0, 1.0], size=(4, len(basis))) / np.sqrt(len(basis))
        step = (0.55, 0.55, 0.42, 0.32)[iteration]
        offsets = np.concatenate((directions, -directions)) * step
        coordinates = np.vstack((np.zeros(len(basis)), incumbent, incumbent + offsets))
        batch = [program(str(i), coordinate, basis) for i, coordinate in enumerate(coordinates)]
        result = evaluate_batch(source, ckpt, batch, 16, seed)
        ret = result["return"]
        paired = ret - ret[0]
        quality = paired.mean(1) - paired.std(1, ddof=1) / 8
        winner = int(quality.argmax())
        incumbent = coordinates[winner]
        history.append({"seed": seed, "coordinates": coordinates.tolist(), "returns": ret.tolist(),
                        "forward_returns": result["run"].tolist(), "winner": winner})
        print(f"stage {iteration} winner={winner} return={ret[winner].mean():.1f} "
              f"paired={paired[winner].mean():+.1f}", flush=True)

    seed, episodes = 610656, 48
    finalists = [control]
    seen = {tuple(np.zeros(len(basis)))}
    for stage in reversed(history):
        point = tuple(stage["coordinates"][stage["winner"]])
        if point not in seen:
            finalists.append(program(f"shoot_winner_seed{stage['seed']}", point, basis))
            seen.add(point)
    # Keep the two prior positive leads as separately testable comparators.
    for i, leg in enumerate(("rear", "front"), start=4):
        finalists.append((f"h32_{leg}_v1", basis[i], 0.18))
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": seed,
              "episodes": episodes, "history": history, "basis": basis.tolist(),
              "code_sha256": core.sha256(__file__), "calibration_sha256": core.sha256(args.calibration),
              "arms": {}}
    core.write_json(args.output, report)
    # Keep the native batch at <= 144 environments.
    for start in range(1, len(finalists), 2):
        batch = [control, *finalists[start:start + 2]]
        clock = time.perf_counter()
        result = evaluate_batch(source, ckpt, batch, episodes, seed)
        elapsed = time.perf_counter() - clock
        for i, (name, coefficients, amp) in enumerate(batch):
            if name in report["arms"]:
                continue
            ret = result["return"][i]
            entry = {key: core.summarize(values[i]) for key, values in result.items()}
            entry.update(seconds=elapsed, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                         paired_vs_source_c8=core.paired(ret, result["return"][0]))
            report["arms"][name] = {"manifest": {"actor_scalars": 13263 if i == 0 else 13294},
                                    "coefficients": coefficients.tolist(), "amplitude": amp,
                                    "modes": {"mode": entry}}
            core.write_json(args.output, report)
            log_evaluation(args.output, report, name, "mode", entry)
            print(name, entry["return"], entry["paired_vs_source_c8"], flush=True)


if __name__ == "__main__":
    main()
