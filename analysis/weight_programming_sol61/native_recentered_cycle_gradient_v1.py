"""Follow a native gait by recentering its validated steady reward gradient.

Each accepted native limit cycle supplies its actual states AND actual torques
as the next reference. Fresh periodic feedback and a periodic reward adjoint
replace continuation under a progressively obsolete fixed stabilizer. Native
clipped replay is the acceptance authority; no reset benchmark is implied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np

from analysis.weight_programming_sol61.native_closed_cycle_gradient_v1 import (
    METRIC, adjoint_gradient, compact, directional_prediction, local_model,
    periodic_gains, replay, state_error,
)


def fp32_hold(model, data, initial, reference, tape, gain, bias=None):
    reference, tape, gain = (a.astype(np.float32) for a in (reference, tape, gain))
    scale = METRIC[1:].astype(np.float32)
    bias = np.zeros_like(tape) if bias is None else np.asarray(bias, dtype=np.float32)
    mujoco.mj_resetData(model, data)
    data.qpos[:], data.qvel[:] = initial[:9], initial[9:]
    rewards, starts = [], []
    for tick in range(len(tape) * 24):
        phase = tick % len(tape)
        raw = np.r_[data.qpos[1:], data.qvel].astype(np.float32)
        error = raw - reference[phase, 1:]
        error[1] = (error[1] + np.float32(np.pi)) % np.float32(2 * np.pi) - np.float32(np.pi)
        command = np.clip(tape[phase] + bias[phase] - gain[phase] @ (error / scale), -1, 1)
        if tick % len(tape) == 0:
            starts.append(np.r_[data.qpos, data.qvel])
        data.ctrl[:] = command
        x0 = data.qpos[0]
        mujoco.mj_step(model, data, nstep=5)
        rewards.append((data.qpos[0] - x0) / (5 * model.opt.timestep) - .1 * command.astype(float) @ command.astype(float))
    final = np.r_[data.qpos, data.qvel]
    return dict(pace=float(np.mean(rewards[-6 * len(tape):])),
                recurrence_rms=float(np.sqrt(np.mean(state_error(final, starts[-1]) ** 2))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--gradient', type=Path, default=Path('benchmarks/weight_programming_sol61/native_closed_cycle_gradient_v1.json'))
    parser.add_argument('--iterations', type=int, default=8)
    parser.add_argument('--budget-ms', type=float, default=950.)
    args = parser.parse_args()
    previous = json.loads(args.gradient.read_text())
    orbit_path = Path(previous['input_orbit'])
    if hashlib.sha256(orbit_path.read_bytes()).hexdigest() != previous['orbit_sha256']:
        raise ValueError('Gradient orbit lineage mismatch')
    orbit = json.loads(orbit_path.read_text())['realized']
    reference = np.asarray(orbit['physics'])[:, 1:19]
    tape, gain = np.asarray(orbit['tape']), np.asarray(previous['gain'])
    env = gymnasium.make('HalfCheetah-v4')
    model, data = env.unwrapped.model, env.unwrapped.data
    report = dict(protocol='restored-state recentered steady gait continuation, not ordinary-reset return',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  input_gradient_sha256=hashlib.sha256(args.gradient.read_bytes()).hexdigest(),
                  orbit_sha256=previous['orbit_sha256'],
                  blas_environment={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
                  iterations=[], status='started', metric=METRIC.tolist())
    before = time.perf_counter()

    def remaining_ms():
        return args.budget_ms - (time.perf_counter() - before) * 1000

    try:
        settled = replay(model, data, reference[0], reference, tape, gain, np.asarray(previous['accepted_bias']))
        report['initial_accepted_cycle'] = compact(settled)
        if settled['recurrence_rms'] > 1e-5 or settled['pace'] < 14.4:
            report['status'] = 'initial_cycle_failed'
            return
        step = .001
        for iteration in range(min(args.iterations, 8)):
            if remaining_ms() < 90:
                report['status'] = 'budget_ready_for_queue'
                break
            tick = time.perf_counter()
            # Recenter in physical FP64 coordinates without projecting closure.
            reference = settled['last_states'][:-1].copy()
            tape = settled['last_actions'].copy()
            initial = settled['last_states'][-1].copy()
            a18, b18 = local_model(model, data, settled['last_states'], tape)
            gain, riccati_iterations = periodic_gains(a18[:, 1:, 1:], b18[:, 1:])
            baseline = replay(model, data, initial, reference, tape, gain, np.zeros_like(tape))
            row = dict(index=iteration, recenter_defect=settled['recurrence_rms'],
                       recentered_baseline=compact(baseline), maximum_gain=float(abs(gain).max()),
                       riccati_iterations=riccati_iterations, probes=[], accepted=False)
            report['iterations'].append(row)
            if baseline['recurrence_rms'] > 1e-5 or abs(baseline['pace'] - settled['pace']) > .02:
                report['status'] = 'recentered_stabilizer_failed'
                break
            a18, b18 = local_model(model, data, baseline['last_states'], baseline['last_actions'])
            gradient, radius, closure, rx, ru = adjoint_gradient(a18, b18, baseline['last_actions'], gain, 5 * model.opt.timestep)
            direction = gradient.copy()
            direction = np.where(tape >= 1 - 1e-8, np.minimum(direction, 0), direction)
            direction = np.where(tape <= -1 + 1e-8, np.maximum(direction, 0), direction)
            direction /= max(abs(direction).max(), 1e-12)
            slope, tangent_iterations = directional_prediction(a18[:, 1:, 1:], b18[:, 1:], rx, ru, gain,
                                                              baseline['last_unclipped'], direction)
            row.update(predicted_clipped_slope=slope, unclipped_floquet_radius=radius,
                       adjoint_closure=closure, tangent_iterations=tangent_iterations,
                       gradient=gradient.tolist(), direction=direction.tolist())
            if slope <= 0:
                report['status'] = 'nonpositive_direction'
                break
            # A bounded line search follows one informed direction. Only one
            # change is accepted before rebuilding the entire local controller.
            for backtrack in range(5):
                if remaining_ms() < 25:
                    report['status'] = 'budget_ready_for_queue'
                    break
                trial_step = step * (.5 ** backtrack)
                candidate = replay(model, data, baseline['last_states'][-1], reference, tape, gain,
                                   trial_step * direction)
                change = candidate['pace'] - baseline['pace']
                ratio = change / (trial_step * slope)
                accepted = (candidate['recurrence_rms'] < 1e-5 and change > .05 * trial_step * slope)
                row['probes'].append(dict(step=trial_step, predicted_change=trial_step * slope,
                                          actual_change=change, slope_ratio=ratio, accepted=accepted,
                                          **compact(candidate)))
                if accepted:
                    row['accepted'] = True
                    settled = candidate
                    step = min(.01, trial_step * (1.6 if ratio > .5 else 1.0))
                    report['accepted_controller'] = dict(reference=reference.tolist(), tape=tape.tolist(),
                                                         gain=gain.tolist(), bias=(trial_step * direction).tolist(),
                                                         last_cycle_states=candidate['last_states'].tolist(),
                                                         last_cycle_actions=candidate['last_actions'].tolist())
                    break
            row['native_ms'] = (time.perf_counter() - tick) * 1000
            print('iteration', iteration, 'baseline', baseline['pace'], 'accepted', row['accepted'],
                  'pace', settled['pace'], 'ms', row['native_ms'], flush=True)
            if not row['accepted']:
                if report['status'] != 'budget_ready_for_queue':
                    report['status'] = 'line_search_failed'
                break
        else:
            report['status'] = 'iteration_limit'
        report['final_cycle'] = compact(settled)
        if 'accepted_controller' in report and remaining_ms() > 25:
            accepted = report['accepted_controller']
            # Actual torques from the settled cycle are the deployable nominal
            # tape, not the previous tape plus an already-absorbed bias.
            nominal = np.asarray(accepted['last_cycle_actions'])
            actual_path = np.asarray(accepted['last_cycle_states'])
            report['fp32_recentered_final_hold'] = fp32_hold(model, data, actual_path[-1], actual_path[:-1], nominal, gain)
            report['fp32_accepted_policy_hold'] = fp32_hold(
                model, data, actual_path[-1], np.asarray(accepted['reference']), np.asarray(accepted['tape']),
                np.asarray(accepted['gain']), np.asarray(accepted['bias']))
    finally:
        report['native_ms'] = (time.perf_counter() - before) * 1000
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        env.close()
        print('native_ms', report['native_ms'], 'status', report['status'])


if __name__ == '__main__':
    main()
