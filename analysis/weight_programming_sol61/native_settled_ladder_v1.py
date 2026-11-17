"""Quantized native bridges with observable settlement between speed stages.

This is a restored-stage diagnostic, not a reset score. A separate actual
history executes every accepted FP32 bridge and 720 fixed-gait decisions
without resets. Branch holds test the same bridge with normalized noise1e-4.
The first two consecutive low-error gait cycles estimate a runtime dwell gate;
offline 720-decision dwell costs remain explicit rather than hidden.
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

from analysis.weight_programming_sol61.native_settled_transition_v1 import QuantizedPlanner, motor32, native_step, restore
from analysis.weight_space import core


def normalized_error(raw, reference, scale):
    error = raw - reference
    error[1] = (error[1] + np.float32(np.pi)) % np.float32(2 * np.pi) - np.float32(np.pi)
    return error / scale


def stage_command(data, bank, stage, phase):
    error = normalized_error(np.r_[data.qpos[1:], data.qvel].astype(np.float32),
                             bank['path'][stage, phase], bank['scale'])
    base = bank['tape'][stage, phase]
    low, high = np.maximum(-1 - base, -.45), np.minimum(1 - base, .45)
    change = np.clip(-bank['gain'][stage, phase] @ error, low, high)
    gradient = bank['gradient'][stage, phase] @ error
    for _ in range(5):
        change = np.clip(bank['transition'][stage, phase] @ change - gradient, low, high)
    return motor32(base + change), float(np.sqrt(np.square(error.astype(float)).mean()))


def gate(errors):
    """Confirm a whole low-error cycle followed by another low-error cycle."""
    first = next((i for i in range(len(errors) - 23) if np.max(errors[i:i + 24]) < 1e-4), None)
    return dict(threshold=1e-4, required_cycles=2, cycle_decisions=12,
                first_cycle_start=first, confirmed_after_decisions=None if first is None else first + 24)


def fixed_hold(model, data, bank, stage, phase, horizon=720):
    rewards, errors, states = [], [], [np.r_[data.qpos, data.qvel]]
    for tick in range(horizon):
        command, error = stage_command(data, bank, stage, (phase + tick) % 12)
        rewards.append(native_step(model, data, command))
        errors.append(error)
        states.append(np.r_[data.qpos, data.qvel])
    expected = float(bank['path'][stage, :, 8].mean() - .1 * np.square(bank['tape'][stage]).sum(1).mean())
    record = dict(stage=stage, initial_phase=phase, final_phase=(phase + horizon) % 12,
                  decisions=horizon, late_pace=float(np.mean(rewards[-120:])), expected_pace=expected,
                  captured=float(np.mean(rewards[-120:])) > expected - .25,
                  final_rms=errors[-1], maximum_rms=max(errors), settlement_gate=gate(errors))
    return record, np.asarray(states), np.asarray(errors)


def bridge(model, data, states, commands, gain, scale):
    path, tape, feedback = states[:-1, 1:].astype(np.float32), commands.astype(np.float32), gain[:, :, 1:].astype(np.float32)
    reached, errors, rewards = [np.r_[data.qpos, data.qvel]], [], []
    for tick in range(len(commands)):
        error = normalized_error(np.r_[data.qpos[1:], data.qvel].astype(np.float32), path[tick], scale)
        action = motor32(np.clip(tape[tick] + feedback[tick] @ error, -1, 1))
        rewards.append(native_step(model, data, action))
        errors.append(float(np.sqrt(np.square(error.astype(float)).mean())))
        reached.append(np.r_[data.qpos, data.qvel])
    return np.asarray(reached), np.asarray(errors), np.asarray(rewards)


def branch_test(model, bank, source, source_phase, target, states, commands, gain, noise):
    data = mujoco.MjData(model)
    restore(model, data, source)
    delta = np.random.default_rng(61).normal(size=17) * noise * bank['scale'].astype(float)
    data.qpos[1:] += delta[:8]
    data.qvel[:] += delta[8:]
    mujoco.mj_forward(model, data)
    reached, error, rewards = bridge(model, data, states, commands, gain, bank['scale'])
    phase = (source_phase + len(commands)) % 12
    record, hold_states, hold_errors = fixed_hold(model, data, bank, target, phase)
    record.update(initial_normalized_noise=noise, policy_dtype='float32', motor_dtype='float32',
                  bridge_decisions=len(commands), maximum_bridge_rms=float(error.max()),
                  bridge_return=float(rewards.sum()))
    return record, reached, error, hold_states, hold_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--artifact', type=Path, default=Path('benchmarks/weight_programming_sol61/native_settled_ladder_v1.npz'))
    parser.add_argument('--entries', type=Path, default=Path('benchmarks/weight_programming_sol61/orbit_new_branch_entry_v1.json'))
    parser.add_argument('--iterations', type=int, default=192)
    parser.add_argument('--max-chunks', type=int, default=4)
    args = parser.parse_args()
    original = json.loads(args.entries.read_text())['bank']
    bank = {key: np.asarray(value, dtype=np.float32) for key, value in original.items()}
    env = gymnasium.make('HalfCheetah-v4')
    model, actual = env.unwrapped.model, env.unwrapped.data
    phase, stage = 11, 0
    canonical = np.r_[0., original['path'][stage][phase]]
    restore(model, actual, canonical)
    before = time.perf_counter()
    initial_hold, initial_states, initial_errors = fixed_hold(model, actual, bank, stage, phase)
    planner = QuantizedPlanner(model, 6, args.iterations)
    planner.scale = np.r_[1., original['scale']]
    run = core.REPO / 'runs' / f'HalfCheetah-v4__weight_programming_sol61_native_settled_ladder_v1__1__{int(time.time())}'
    report = dict(protocol='restored canonical stage0; accepted bridges and fixed holds form uninterrupted native FP32 history; not full-reset performance',
                  seed=1, diagnostic_direction_seed=61, code_sha256=core.sha256(__file__),
                  entries_sha256=core.sha256(args.entries), planner_dependency_sha256=core.sha256(Path(__file__).with_name('native_settled_transition_v1.py')),
                  tensorboard_run=str(run), requested_targets=[2, 4, 6, 8, 10, 12],
                  max_six_decision_chunks_per_jump=args.max_chunks, initial_canonical_phase=phase,
                  initial_hold=initial_hold, attempts=[], accepted_transitions=[], status='started',
                  caveat='branch holds restore the captured source; actual accepted history never resets or overwrites qpos/qvel')
    archive = dict(scale=bank['scale'], initial_canonical=canonical,
                   initial_hold_states=initial_states, initial_hold_errors=initial_errors)
    actual_history = [initial_states]
    bridge_cost, estimated_gate_cost = 0, 0
    gate_available = True

    def save():
        report['native_seconds'] = time.perf_counter() - before
        offline = sum(len(part) - 1 for part in actual_history)
        report['costs'] = dict(actual_offline_decisions=offline, actual_bridge_decisions=bridge_cost,
                               actual_offline_exceeds_1000=offline > 1000,
                               estimated_runtime_bridge_and_gate_decisions=estimated_gate_cost if gate_available else None,
                               estimated_runtime_excludes_initial_restored_stage0_hold=True,
                               estimated_runtime_exceeds_1000=estimated_gate_cost > 1000 if gate_available else None)
        archive['actual_continuous_states'] = np.vstack([actual_history[0]] + [part[1:] for part in actual_history[1:]])
        np.savez_compressed(args.artifact, **archive)
        report['artifact'], report['artifact_sha256'] = str(args.artifact), core.sha256(args.artifact)
        core.write_json(args.output, report)

    try:
        with SummaryWriter(str(run)) as writer:
            writer.add_text('protocol/evaluation', report['protocol'], 0)
            if not initial_hold['captured']:
                report['status'] = 'canonical_stage0_hold_failed'
                return
            for intended in report['requested_targets']:
                backoff = False
                for target in (intended, stage + 1):
                    if backoff and target >= intended:
                        report['status'] = 'failed_jump_without_intermediate'
                        break
                    source = np.r_[actual.qpos, actual.qvel].copy()
                    source_phase, source_stage = phase, stage
                    current, chunk_phase = source.copy(), phase
                    state_parts, command_parts, gain_parts = [source[None]], [], []
                    accepted = False
                    attempt = dict(source_stage=stage, target_stage=target, source_phase=phase,
                                   intended_target=intended, intermediate_backoff=backoff,
                                   source_canonical_state=source.tolist(), chunks=[])
                    report['attempts'].append(attempt)
                    for chunk in range(args.max_chunks):
                        target_phase = (chunk_phase + 6) % 12
                        planner.goal = np.r_[0., original['path'][target][target_phase]]
                        commands = motor32(np.asarray(original['tape'][target])[(chunk_phase + np.arange(6)) % 12])
                        planner.ledger.clear()
                        tick = time.perf_counter()
                        states, commands, gain, old, value = planner.plan(current, commands)
                        state_parts.append(states[1:]); command_parts.append(commands); gain_parts.append(gain)
                        full_states, full_commands, full_gain = np.vstack(state_parts), np.concatenate(command_parts), np.concatenate(gain_parts)
                        result = dict(chunk=chunk, decisions=len(full_commands), solve_seconds=time.perf_counter() - tick,
                                      old_cost=old, cost=value, iterations=list(planner.ledger), branch_holds=[])
                        for noise in (0., 1e-4):
                            record, reached, errors, hold_states, hold_errors = branch_test(
                                model, bank, source, source_phase, target, full_states, full_commands, full_gain, noise)
                            result['branch_holds'].append(record)
                            key = f'attempt{len(report["attempts"])-1}_chunk{chunk}_noise{noise:g}'
                            archive.update({key + '_bridge_states': reached, key + '_bridge_rms': errors,
                                            key + '_hold_states': hold_states, key + '_hold_rms': hold_errors})
                        accepted = all(row['captured'] for row in result['branch_holds'])
                        result['accepted'] = accepted
                        attempt['chunks'].append(result)
                        print('jump', source_stage, target, 'decisions', len(full_commands), 'holds',
                              [(r['late_pace'], r['settlement_gate']['confirmed_after_decisions']) for r in result['branch_holds']],
                              'accepted', accepted, flush=True)
                        writer.add_scalar('diagnostics/target_stage', target, len(report['attempts']) * 10 + chunk)
                        for row in result['branch_holds']:
                            writer.add_scalar(f'diagnostics/late_pace_noise{row["initial_normalized_noise"]:g}', row['late_pace'],
                                              len(report['attempts']) * 10 + chunk)
                        writer.flush(); save()
                        if accepted:
                            break
                        current, chunk_phase = states[-1].copy(), target_phase
                    if accepted:
                        # This uses the separate actual simulator already sitting at
                        # the source reached by the previous accepted fixed hold.
                        reached, errors, rewards = bridge(model, actual, full_states, full_commands, full_gain, bank['scale'])
                        actual_history.append(reached)
                        phase = (source_phase + len(full_commands)) % 12
                        actual_hold, hold_states, hold_errors = fixed_hold(model, actual, bank, target, phase)
                        actual_history.append(hold_states)
                        bridge_cost += len(full_commands)
                        gates = [row['settlement_gate']['confirmed_after_decisions'] for row in result['branch_holds']]
                        gates.append(actual_hold['settlement_gate']['confirmed_after_decisions'])
                        if any(value is None for value in gates):
                            gate_available = False
                        else:
                            estimated_gate_cost += len(full_commands) + max(gates)
                        key = f'transition{len(report["accepted_transitions"])}'
                        archive.update({key + '_canonical_start': source, key + '_path': full_states[:-1, 1:].astype(np.float32),
                                        key + '_physical_path': full_states, key + '_tape': full_commands.astype(np.float32),
                                        key + '_gain': full_gain[:, :, 1:].astype(np.float32),
                                        key + '_actual_bridge_states': reached, key + '_actual_bridge_rms': errors,
                                        key + '_actual_hold_states': hold_states, key + '_actual_hold_rms': hold_errors,
                                        key + '_target_canonical_reference': bank['path'][target, phase]})
                        for name in ('path', 'tape', 'gain', 'transition', 'gradient'):
                            archive[key + '_terminal_gait_' + name] = bank[name][target]
                        accepted_record = dict(artifact_prefix=key, source_stage=source_stage, target_stage=target,
                                               source_phase=source_phase, target_phase=phase, decisions=len(full_commands),
                                               actual_bridge_maximum_rms=float(errors.max()), actual_hold=actual_hold,
                                               branch_holds=result['branch_holds'],
                                               canonical_start=source.tolist(), terminal_canonical_state=hold_states[-1].tolist())
                        report['accepted_transitions'].append(accepted_record)
                        stage = target
                        if not actual_hold['captured']:
                            report['status'] = 'actual_continuous_hold_failed'
                            break
                        report['status'] = 'intermediate_reachability_passed' if backoff else 'ladder_in_progress'
                        save()
                        break
                    backoff = True
                    report['status'] = 'jump_failed_testing_single_intermediate'
                else:
                    report['status'] = 'jump_and_intermediate_failed'
                if report['status'] != 'ladder_in_progress':
                    break
            else:
                report['status'] = 'complete'
    finally:
        report['timing'] = planner.timing
        save()
        env.close()
        print('status', report['status'], 'costs', report['costs'], 'seconds', report['native_seconds'], flush=True)


if __name__ == '__main__':
    main()
