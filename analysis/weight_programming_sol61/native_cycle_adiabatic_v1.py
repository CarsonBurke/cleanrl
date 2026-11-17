"""Separate an abrupt bias-entry failure from loss along a slowly followed gait.

The validated closed-cycle gradient direction, feedback gains, and reference
remain fixed. Only the feedforward bias amplitude changes. All observations
come from uninterrupted native physics; these are restored-state diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np

from analysis.weight_programming_sol61.native_closed_cycle_gradient_v1 import METRIC, state_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--gradient', type=Path, default=Path('benchmarks/weight_programming_sol61/native_closed_cycle_gradient_v1.json'))
    parser.add_argument('--budget-ms', type=float, default=150.)
    args = parser.parse_args()
    gradient = json.loads(args.gradient.read_text())
    if gradient['status'] != 'steady_improvement' or gradient['probes'][0]['slope_ratio'] < .7:
        raise ValueError('A validated local closed-cycle direction is required')
    orbit_path = Path(gradient['input_orbit'])
    if hashlib.sha256(orbit_path.read_bytes()).hexdigest() != gradient['orbit_sha256']:
        raise ValueError('Gradient orbit lineage mismatch')
    orbit = json.loads(orbit_path.read_text())['realized']
    reference = np.asarray(orbit['physics'])[:, 1:19]
    tape, gain, direction = (np.asarray(x) for x in (orbit['tape'], gradient['gain'], gradient['direction']))
    env = gymnasium.make('HalfCheetah-v4')
    model, data = env.unwrapped.model, env.unwrapped.data
    mujoco.mj_resetData(model, data)
    data.qpos[:], data.qvel[:] = reference[0, :9], reference[0, 9:]
    period = len(tape)
    ground = model.geom('floor').id
    force = np.empty(6)
    names = {i: model.geom(i).name for i in range(model.ngeom)}
    records = []
    before = time.perf_counter()
    report = dict(protocol='uninterrupted restored-state bias ramp, not ordinary-reset return',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  gradient_sha256=hashlib.sha256(args.gradient.read_bytes()).hexdigest(),
                  orbit_sha256=gradient['orbit_sha256'], cycles=records,
                  fixed_reference=True, fixed_feedback=True,
                  contact_sampling='Positive normal force after each five-substep decision; not integrated impulse.',
                  direct_jump=gradient['probes'][1], status='started')

    def cycle(amplitude, stage):
        start = np.r_[data.qpos, data.qvel]
        reward, saturation, contacts = 0., 0, []
        max_error = 0.
        for phase in range(period):
            current = np.r_[data.qpos, data.qvel]
            error = state_error(current, reference[phase])
            command = np.clip(tape[phase] + amplitude * direction[phase] - gain[phase] @ error, -1, 1)
            saturation += int((abs(command) >= 1 - 1e-10).sum())
            max_error = max(max_error, float(np.sqrt(np.mean(error ** 2))))
            data.ctrl[:] = command
            x0 = data.qpos[0]
            mujoco.mj_step(model, data, nstep=5)
            reward += (data.qpos[0] - x0) / (5 * model.opt.timestep) - .1 * command @ command
            touched = set()
            for index, contact in enumerate(data.contact):
                if ground not in (contact.geom1, contact.geom2):
                    continue
                mujoco.mj_contactForce(model, data, index, force)
                if force[0] > 0:
                    other = contact.geom2 if contact.geom1 == ground else contact.geom1
                    touched.add(names[other])
            contacts.append(sorted(touched))
        final = np.r_[data.qpos, data.qvel]
        record = dict(index=len(records), stage=stage, amplitude=float(amplitude), pace=float(reward / period),
                      recurrence_rms=float(np.sqrt(np.mean(state_error(final, start) ** 2))),
                      max_reference_rms=max_error, saturated_fraction=saturation / tape.size,
                      contacts=contacts, final_state=final.tolist())
        records.append(record)
        return record

    def budget_ok():
        return (time.perf_counter() - before) * 1000 < args.budget_ms

    def collapsed():
        # A sustained loss of at least 3 m/s under fixed local tracking is a
        # failure of this continuation, without imposing a body-pose criterion.
        return len(records) >= 3 and all(row['pace'] < 11.5 for row in records[-3:])

    try:
        for _ in range(24):
            if not budget_ok():
                report['status'] = 'budget_during_baseline'
                return
            cycle(0., 'baseline')
        baseline = float(np.mean([row['pace'] for row in records[-6:]]))
        report['baseline_pace'] = baseline
        if baseline < 14.4 or records[-1]['recurrence_rms'] > 1e-4:
            report['status'] = 'baseline_failed'
            return
        previous = 0.
        for target in (.001, .01):
            for index in range(100):
                if not budget_ok():
                    report['status'] = 'budget_during_ramp'
                    return
                cycle(previous + (target - previous) * (index + 1) / 100, f'ramp_{target:g}')
                if collapsed():
                    report['status'] = 'collapsed_during_ramp'
                    report['failure_amplitude'] = records[-1]['amplitude']
                    return
            for _ in range(24):
                if not budget_ok():
                    report['status'] = 'budget_during_hold'
                    return
                cycle(target, f'hold_{target:g}')
                if collapsed():
                    report['status'] = 'collapsed_during_hold'
                    report['failure_amplitude'] = target
                    return
            late = records[-6:]
            stable = (abs(late[-1]['pace'] - late[0]['pace']) < 1e-5
                      and max(row['recurrence_rms'] for row in late) < 1e-4
                      and float(np.mean([row['pace'] for row in late])) > baseline - .1)
            report[f'hold_{target:g}'] = dict(stable=bool(stable),
                                             pace=float(np.mean([row['pace'] for row in late])),
                                             maximum_recurrence_rms=max(row['recurrence_rms'] for row in late))
            if not stable:
                report['status'] = 'nonstationary_hold_stop'
                return
            previous = target
        report['status'] = 'both_ramps_stable'
    finally:
        report['native_ms'] = (time.perf_counter() - before) * 1000
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        env.close()
        print(json.dumps({k: v for k, v in report.items() if k not in ('cycles', 'direct_jump')}))


if __name__ == '__main__':
    main()
