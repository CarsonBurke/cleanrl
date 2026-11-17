"""Test a quantized speed prefix with one actual gait cycle between bridges.

The first proven six-decision bridge is followed by twelve native FP32 gait
decisions. The second bridge is synthesized from that reached unsettled state,
not from the canonical stage2 orbit. Entire-prefix perturbation replays and
fixed target holds are restored-state diagnostics, never reset-return claims.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.native_settled_ladder_v1 import fixed_hold, normalized_error, stage_command
from analysis.weight_programming_sol61.native_settled_transition_v1 import QuantizedPlanner, motor32, native_step, restore
from analysis.weight_space import core


def execute_bridge(model, data, path, tape, gain, scale):
    states, actions, errors = [np.r_[data.qpos, data.qvel]], [], []
    for reference, base, feedback in zip(path, tape, gain):
        error = normalized_error(np.r_[data.qpos[1:], data.qvel].astype(np.float32), reference, scale)
        command = motor32(np.clip(base + feedback @ error, -1, 1))
        native_step(model, data, command)
        states.append(np.r_[data.qpos, data.qvel]); actions.append(command)
        errors.append(float(np.sqrt(np.square(error.astype(float)).mean())))
    return np.asarray(states), np.asarray(actions), np.asarray(errors)


def gait_cycle(model, data, bank, phase):
    states, actions, errors = [np.r_[data.qpos, data.qvel]], [], []
    for tick in range(12):
        command, rms = stage_command(data, bank, 2, (phase + tick) % 12)
        native_step(model, data, command)
        states.append(np.r_[data.qpos, data.qvel]); actions.append(command); errors.append(rms)
    return np.asarray(states), np.asarray(actions), np.asarray(errors)


def entire_replay(model, bank, start, first, second, reference_states, noise):
    data = mujoco.MjData(model)
    restore(model, data, start)
    delta = np.random.default_rng(61).normal(size=17) * noise * bank['scale'].astype(float)
    data.qpos[1:] += delta[:8]; data.qvel[:] += delta[8:]
    mujoco.mj_forward(model, data)
    one, one_actions, one_errors = execute_bridge(model, data, *first, bank['scale'])
    dwell, dwell_actions, dwell_errors = gait_cycle(model, data, bank, 5)
    two, two_actions, two_errors = execute_bridge(model, data, *second, bank['scale'])
    reached = np.vstack((one, dwell[1:], two[1:]))
    actions = np.vstack((one_actions, dwell_actions, two_actions))
    transverse = np.asarray([np.sqrt(np.square(normalized_error(raw[1:].astype(np.float32), ref[1:].astype(np.float32), bank['scale']).astype(float)).mean())
                             for raw, ref in zip(reached, reference_states)])
    first_divergence = next((i for i, value in enumerate(transverse) if value > .01), None)
    target_phase = (11 + len(actions)) % 12
    hold, hold_states, hold_errors = fixed_hold(model, data, bank, 4, target_phase)
    hold.update(policy_dtype='float32', motor_dtype='float32', initial_normalized_noise=noise,
                prefix_decisions=len(actions), first_transverse_rms_over_001=first_divergence,
                maximum_prefix_transverse_rms=float(transverse.max()),
                maximum_first_bridge_tracking_rms=float(one_errors.max()),
                maximum_second_bridge_tracking_rms=float(two_errors.max()),
                second_bridge_source_reference_rms=float(transverse[18]),
                second_bridge_actual_source=two[0].tolist(), target_phase=target_phase)
    return hold, reached, actions, transverse, hold_states, hold_errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--artifact', type=Path, default=Path('benchmarks/weight_programming_sol61/native_short_dwell_prefix_v1.npz'))
    p.add_argument('--ladder', type=Path, default=Path('benchmarks/weight_programming_sol61/native_settled_ladder_v1.npz'))
    p.add_argument('--entries', type=Path, default=Path('benchmarks/weight_programming_sol61/orbit_new_branch_entry_v1.json'))
    p.add_argument('--iterations', type=int, default=192)
    args = p.parse_args()
    original = json.loads(args.entries.read_text())['bank']
    bank = {key: np.asarray(value, dtype=np.float32) for key, value in original.items()}
    ladder = np.load(args.ladder)
    first = tuple(ladder['transition0_' + name] for name in ('path', 'tape', 'gain'))
    if first[0].shape != (6, 17):
        raise ValueError('Expected the proven six-decision stage0-to2 bridge')
    env = gymnasium.make('HalfCheetah-v4'); model, actual = env.unwrapped.model, env.unwrapped.data
    start = np.r_[0., original['path'][0][11]]
    restore(model, actual, start)
    before = time.perf_counter()
    initial_states, initial_actions, initial_errors = execute_bridge(model, actual, *first, bank['scale'])
    dwell_states, dwell_actions, dwell_errors = gait_cycle(model, actual, bank, 5)
    current = np.r_[actual.qpos, actual.qvel].copy()
    second_source = current.copy()
    phase = 5
    planner = QuantizedPlanner(model, 6, args.iterations)
    planner.scale = np.r_[1., original['scale']]
    run = core.REPO / 'runs' / f'HalfCheetah-v4__weight_programming_sol61_native_short_dwell_prefix_v1__1__{int(time.time())}'
    report = dict(protocol='restored stage0 phase11; actual FP32 0-to2 bridge, one actual stage2 cycle, native 2-to4 synthesis; not reset performance',
                  seed=1, diagnostic_direction_seed=61, code_sha256=core.sha256(__file__),
                  entries_sha256=core.sha256(args.entries), ladder_sha256=core.sha256(args.ladder),
                  tensorboard_run=str(run), source_phase=11, first_target_phase=5, second_source_phase=phase,
                  restored_start=start.tolist(), first_bridge_reference_source=ladder['transition0_canonical_start'].tolist(),
                  second_bridge_actual_source=second_source.tolist(),
                  stage2_canonical_reference=bank['path'][2, phase].astype(float).tolist(),
                  second_source_canonical_rms=float(np.sqrt(np.square(normalized_error(second_source[1:].astype(np.float32), bank['path'][2, phase], bank['scale']).astype(float)).mean())),
                  first_bridge_actual_maximum_tracking_rms=float(initial_errors.max()),
                  dwell_decisions=12, dwell_target_rms=dwell_errors.tolist(), attempts=[], status='started')
    archive = dict(scale=bank['scale'], restored_start=start,
                   first_bridge_path=first[0], first_bridge_tape=first[1], first_bridge_gain=first[2],
                   first_bridge_actual_states=initial_states, first_bridge_actual_actions=initial_actions,
                   dwell_actual_states=dwell_states, dwell_actual_actions=dwell_actions,
                   dwell_target_rms=dwell_errors, second_bridge_canonical_start=second_source)
    for stage, label in ((2, 'dwell_gait'), (4, 'terminal_gait')):
        for name in ('path', 'tape', 'gain', 'transition', 'gradient'):
            archive[label + '_' + name] = bank[name][stage]
    state_parts, command_parts, gain_parts = [current[None]], [], []
    try:
        with SummaryWriter(str(run)) as writer:
            writer.add_text('protocol/evaluation', report['protocol'], 0)
            writer.add_scalar('diagnostics/second_source_canonical_rms', report['second_source_canonical_rms'], 18)
            for chunk in range(4):
                planner.goal = np.r_[0., original['path'][4][(phase + 6) % 12]]
                commands = motor32(np.asarray(original['tape'][4])[(phase + np.arange(6)) % 12])
                planner.ledger.clear(); tick = time.perf_counter()
                states, commands, gain, old, cost = planner.plan(current, commands)
                state_parts.append(states[1:]); command_parts.append(commands); gain_parts.append(gain)
                physical, tape, feedback = np.vstack(state_parts), np.concatenate(command_parts), np.concatenate(gain_parts)
                second = (physical[:-1, 1:].astype(np.float32), tape.astype(np.float32), feedback[:, :, 1:].astype(np.float32))
                reference_states = np.vstack((initial_states, dwell_states[1:], physical[1:]))
                record = dict(chunk=chunk, second_bridge_decisions=len(tape), prefix_decisions=18 + len(tape),
                              target_phase=(phase + 6) % 12, solve_seconds=time.perf_counter() - tick,
                              old_cost=old, cost=cost, iterations=list(planner.ledger), branch_holds=[])
                for noise in (0., 1e-4):
                    result, reached, actions, transverse, hold_states, hold_errors = entire_replay(
                        model, bank, start, first, second, reference_states, noise)
                    record['branch_holds'].append(result)
                    key = f'chunk{chunk}_noise{noise:g}'
                    archive.update({key + '_prefix_states': reached, key + '_prefix_actions': actions,
                                    key + '_transverse_rms': transverse, key + '_hold_states': hold_states,
                                    key + '_hold_rms': hold_errors})
                    writer.add_scalar(f'diagnostics/late_pace_noise{noise:g}', result['late_pace'], 18 + len(tape))
                record['robust_capture'] = all(row['captured'] for row in record['branch_holds'])
                report['attempts'].append(record)
                archive.update(second_bridge_path=second[0], second_bridge_tape=second[1], second_bridge_gain=second[2],
                               second_bridge_physical_path=physical, nominal_prefix_reference_states=reference_states)
                print('prefix', 18 + len(tape), 'sourceRMS', report['second_source_canonical_rms'],
                      'holds', [(r['late_pace'], r['maximum_prefix_transverse_rms'], r['first_transverse_rms_over_001']) for r in record['branch_holds']],
                      'captured', record['robust_capture'], flush=True)
                report['native_seconds'] = time.perf_counter() - before
                np.savez_compressed(args.artifact, **archive); core.write_json(args.output, report); writer.flush()
                if record['robust_capture']:
                    # Continue the original actual simulator; only diagnostics
                    # above used restored branches. The chosen prefix never resets.
                    reached, actions, errors = execute_bridge(model, actual, *second, bank['scale'])
                    target_phase = (11 + 18 + len(tape)) % 12
                    actual_hold, hold_states, hold_errors = fixed_hold(model, actual, bank, 4, target_phase)
                    report['actual_continuous_hold'] = actual_hold
                    report['actual_second_bridge_maximum_tracking_rms'] = float(errors.max())
                    report['prefix_decisions'] = 18 + len(tape)
                    report['prefix_below_50_decisions'] = report['prefix_decisions'] < 50
                    report['actual_continuous_decisions_including_validation_hold'] = 18 + len(tape) + 720
                    archive.update(actual_continuous_prefix_states=np.vstack((initial_states, dwell_states[1:], reached[1:])),
                                   actual_continuous_prefix_actions=np.vstack((initial_actions, dwell_actions, actions)),
                                   actual_terminal_hold_states=hold_states, actual_terminal_hold_rms=hold_errors)
                    report['status'] = 'robust_short_dwell_prefix' if actual_hold['captured'] else 'actual_continuous_hold_failed'
                    break
                current, phase = states[-1].copy(), (phase + 6) % 12
            else:
                report['status'] = 'four_chunk_budget_exhausted'
    finally:
        report['timing'] = planner.timing
        report['native_seconds'] = time.perf_counter() - before
        np.savez_compressed(args.artifact, **archive)
        report['artifact'], report['artifact_sha256'] = str(args.artifact), core.sha256(args.artifact)
        core.write_json(args.output, report); env.close()
        print('status', report['status'], 'seconds', report['native_seconds'], flush=True)


if __name__ == '__main__':
    main()
