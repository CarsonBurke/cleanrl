"""Check a stalled native planner's projected adjoint against nonlinear descent.

No new trajectories are optimized here: finite feasible perturbations test the
local derivative model before attributing a stall to mechanics or topology.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import gymnasium
import numpy as np
from analysis.weight_programming_sol61.native_ilqr_acquisition_v2 import Planner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = json.loads(args.input.read_text())
    env = gymnasium.make('HalfCheetah-v4')
    planner = Planner(env.unwrapped.model)
    before = time.perf_counter()
    results = []
    for selected in (0, -1):
        record = source['plans'][selected]
        commands = np.asarray(record['planned_tape'])
        states = planner.open_loop(np.asarray(record['planned_states'][0]), commands)
        value = planner.objective(states, commands)
        a, b = planner.linearize(states, commands)
        end, epsilon = states[-1], 1e-6
        velocity = planner.com_velocity(end)
        derivative = np.empty(18)
        for i in range(18):
            delta = np.eye(18)[i] * planner.scale * epsilon
            derivative[i] = (planner.com_velocity(end + delta) - planner.com_velocity(end - delta)) / (2 * epsilon)
        costate = .32 * (velocity - 25) * derivative
        costate[0] -= planner.scale[0] / planner.dt
        gradient = np.empty_like(commands)
        for tick in reversed(range(len(commands))):
            gradient[tick] = .2 * commands[tick] + b[tick].T @ costate
            costate = a[tick].T @ costate
        projected = np.clip(commands - gradient, -1, 1) - commands
        maximum = float(abs(projected).max())
        direction = projected / max(maximum, 1e-12)
        slope = float((gradient * direction).sum())
        checks = []
        for alpha in (1, .1, .01, .001, .0001, .00001, .000001, .0000001):
            tape = np.clip(commands + alpha * direction, -1, 1)
            path = planner.open_loop(states[0], tape)
            cost = planner.objective(path, tape)
            checks.append(dict(alpha=alpha, cost=float(cost), actual_change=float(cost-value),
                               predicted_change=float((gradient * (tape-commands)).sum())))
        results.append(dict(plan=selected, cost=float(value), projected_gradient_max=maximum,
                            predicted_slope=slope, checks=checks))
        print(json.dumps(results[-1]),flush=True)
    report = dict(input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  native_ms=(time.perf_counter()-before)*1000, results=results)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    env.close()
    print('native_ms',report['native_ms'])


if __name__ == '__main__':
    main()
