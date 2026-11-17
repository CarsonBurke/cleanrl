"""Compile a native hybrid speed ladder with one feedback gait cycle per jump.

Opcode0 executes a quantized bridge's affine tracking controller. Opcode1
executes the actual fixed-stage projected box controller, never a recorded
open-loop dwell tape. Every accepted extension passes whole-prefix FP32
replay with normalized initial noise1e-4. All evidence starts at a restored
canonical stage0 state; no full-reset or held-out endpoint is evaluated.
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

from analysis.weight_programming_sol61.native_settled_ladder_v1 import fixed_hold, normalized_error
from analysis.weight_programming_sol61.native_settled_transition_v1 import QuantizedPlanner, motor32, native_step, restore
from analysis.weight_space import core


FIELDS = ('opcode', 'stage', 'phase', 'path', 'tape', 'gain', 'transition', 'gradient')


def bridge_segment(path, tape, gain, target, phase):
    n = len(tape)
    return dict(opcode=np.zeros(n, dtype=np.int8), stage=np.full(n, target, dtype=np.int16),
                phase=((phase + np.arange(n)) % 12).astype(np.int16),
                path=np.asarray(path, dtype=np.float32), tape=np.asarray(tape, dtype=np.float32),
                gain=np.asarray(gain, dtype=np.float32), transition=np.zeros((n, 6, 6), dtype=np.float32),
                gradient=np.zeros((n, 6, 17), dtype=np.float32))


def gait_segment(bank, stage, phase):
    phases = (phase + np.arange(12)) % 12
    return dict(opcode=np.ones(12, dtype=np.int8), stage=np.full(12, stage, dtype=np.int16),
                phase=phases.astype(np.int16),
                **{name: bank[name][stage, phases] for name in ('path', 'tape', 'gain', 'transition', 'gradient')})


def concatenate(*segments):
    return {name: np.concatenate([segment[name] for segment in segments]) for name in FIELDS}


def execute(model, data, program, scale):
    states, actions, reference_errors = [np.r_[data.qpos, data.qvel]], [], []
    for i, opcode in enumerate(program['opcode']):
        error = normalized_error(np.r_[data.qpos[1:], data.qvel].astype(np.float32), program['path'][i], scale)
        base = program['tape'][i]
        if opcode == 0:
            action = motor32(np.clip(base + program['gain'][i] @ error, -1, 1))
        elif opcode == 1:
            low, high = np.maximum(-1 - base, -.45), np.minimum(1 - base, .45)
            change = np.clip(-program['gain'][i] @ error, low, high)
            gradient = program['gradient'][i] @ error
            for _ in range(5):
                change = np.clip(program['transition'][i] @ change - gradient, low, high)
            action = motor32(base + change)
        else:
            raise ValueError('Unknown hybrid opcode')
        native_step(model, data, action)
        states.append(np.r_[data.qpos, data.qvel]); actions.append(action)
        reference_errors.append(float(np.sqrt(np.square(error.astype(float)).mean())))
    return np.asarray(states), np.asarray(actions), np.asarray(reference_errors)


def cloned_check(model, bank, start, program, stage, phase, noise, reference=None):
    data = mujoco.MjData(model)
    restore(model, data, start)
    delta = np.random.default_rng(61).normal(size=17) * noise * bank['scale'].astype(float)
    data.qpos[1:] += delta[:8]; data.qvel[:] += delta[8:]
    mujoco.mj_forward(model, data)
    states, actions, reference_errors = execute(model, data, program, bank['scale'])
    if reference is None:
        transverse = np.zeros(len(states))
    else:
        transverse = np.asarray([np.sqrt(np.square(normalized_error(raw[1:].astype(np.float32), expected[1:].astype(np.float32), bank['scale']).astype(float)).mean())
                                 for raw, expected in zip(states, reference)])
    divergence = next((i for i, value in enumerate(transverse) if value > .01), None)
    hold, hold_states, hold_errors = fixed_hold(model, data, bank, stage, phase)
    hold.update(protocol='cloned whole-prefix replay then diagnostic720 fixed-stage hold',
                initial_normalized_noise=noise, policy_dtype='float32', motor_dtype='float32',
                prefix_decisions=len(actions), maximum_prefix_transverse_rms=float(transverse.max()),
                first_transverse_rms_over_001=divergence,
                first_divergence_opcode=None if divergence is None or divergence >= len(actions) else int(program['opcode'][divergence]),
                first_divergence_stage=None if divergence is None or divergence >= len(actions) else int(program['stage'][divergence]))
    return hold, states, actions, transverse, reference_errors, hold_states, hold_errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--artifact', type=Path, default=Path('benchmarks/weight_programming_sol61/native_short_dwell_ladder_v1.npz'))
    p.add_argument('--prefix', type=Path, default=Path('benchmarks/weight_programming_sol61/native_short_dwell_prefix_v1.npz'))
    p.add_argument('--entries', type=Path, default=Path('benchmarks/weight_programming_sol61/orbit_new_branch_entry_v1.json'))
    p.add_argument('--iterations', type=int, default=192)
    p.add_argument('--max-total-chunks', type=int, default=20)
    args = p.parse_args()
    original = json.loads(args.entries.read_text())['bank']
    bank = {name: np.asarray(value, dtype=np.float32) for name, value in original.items()}
    prefix = np.load(args.prefix)
    first = bridge_segment(*(prefix['first_bridge_' + name] for name in ('path', 'tape', 'gain')), 2, 11)
    second = bridge_segment(*(prefix['second_bridge_' + name] for name in ('path', 'tape', 'gain')), 4, 5)
    program = concatenate(first, gait_segment(bank, 2, 5), second)
    if len(program['opcode']) != 30:
        raise ValueError('Need the proven30-decision prefix')
    start = prefix['restored_start']
    env = gymnasium.make('HalfCheetah-v4'); model, actual = env.unwrapped.model, env.unwrapped.data
    restore(model, actual, start)
    before = time.perf_counter()
    initial_states, initial_actions, initial_errors = execute(model, actual, program, bank['scale'])
    stage, phase = 4, 5
    planner = QuantizedPlanner(model, 6, args.iterations)
    planner.scale = np.r_[1., original['scale']]
    run = core.REPO / 'runs' / f'HalfCheetah-v4__weight_programming_sol61_native_short_dwell_ladder_v1__1__{int(time.time())}'
    report = dict(protocol='restored canonical stage0; uninterrupted hybrid FP32 actual prefix with12-decision state-feedback gait captures; not reset performance',
                  seed=1, diagnostic_direction_seed=61, code_sha256=core.sha256(__file__),
                  entries_sha256=core.sha256(args.entries), prefix_sha256=core.sha256(args.prefix),
                  tensorboard_run=str(run), max_total_chunks=args.max_total_chunks, max_chunks_per_jump=4,
                  opcodes={'0': 'action=clip(tape+gain@normalized_error,-1,1)',
                           '1': 'delta=clip(-gain@normalized_error,low,high); five projected transition@delta-gradient@error iterations; action=tape+delta'},
                  all_policy_arrays_dtype='float32', gait_lower='maximum(-1-tape,-.45)', gait_upper='minimum(1-tape,.45)',
                  phase_semantics='phase before this decision; advances modulo12 including every bridge decision',
                  initial_prefix_decisions=30, initial_actual_endpoint_reference_difference=float(abs(initial_states[-1]-prefix['actual_continuous_prefix_states'][-1]).max()),
                  attempts=[], accepted_transitions=[], status='started')
    archive = dict(scale=bank['scale'], restored_start=start)
    actual_states, actual_actions = [initial_states], [initial_actions]
    chunks = 0

    def save():
        report.update(native_seconds=time.perf_counter() - before, total_planned_chunks=chunks,
                      terminal_stage=stage, terminal_phase=phase, prefix_decisions=len(program['opcode']),
                      prefix_below_250_decisions=len(program['opcode']) < 250)
        archive.update({'program_' + name: value for name, value in program.items()})
        archive.update(terminal_stage=np.asarray(stage, dtype=np.int16), terminal_phase=np.asarray(phase, dtype=np.int16),
                       actual_continuous_prefix_states=np.vstack([actual_states[0]]+[item[1:] for item in actual_states[1:]]),
                       actual_continuous_prefix_actions=np.concatenate(actual_actions))
        for name in ('path', 'tape', 'gain', 'transition', 'gradient'):
            archive['terminal_gait_' + name] = bank[name][stage]
        np.savez_compressed(args.artifact, **archive)
        report['artifact'], report['artifact_sha256'] = str(args.artifact), core.sha256(args.artifact)
        core.write_json(args.output, report)

    try:
        with SummaryWriter(str(run)) as writer:
            writer.add_text('protocol/evaluation', report['protocol'], 0)
            while stage < 12 and chunks < args.max_total_chunks:
                # This capture runs in the actual continuing simulator. It is a
                # live controller segment, not twelve previously recorded torques.
                dwell = gait_segment(bank, stage, phase)
                reached, actions, errors = execute(model, actual, dwell, bank['scale'])
                actual_states.append(reached); actual_actions.append(actions)
                program = concatenate(program, dwell)
                source = reached[-1].copy()
                source_stage, source_phase = stage, phase
                intended = min(stage + 2, 12)
                succeeded = False
                targets = (intended,) if intended == stage + 1 else (intended, stage + 1)
                for target in targets:
                    backoff = target != intended
                    attempt = dict(source_stage=source_stage, target_stage=target, intended_target=intended,
                                   source_phase=source_phase, intermediate_backoff=backoff,
                                   source_actual_state=source.tolist(), source_stage_canonical_reference=bank['path'][stage, phase].astype(float).tolist(),
                                   source_canonical_rms=float(np.sqrt(np.square(normalized_error(source[1:].astype(np.float32), bank['path'][stage, phase], bank['scale']).astype(float)).mean())), capture_cycle_decisions=12,
                                   capture_cycle_target_rms=errors.tolist(), chunks=[])
                    report['attempts'].append(attempt)
                    current, chunk_phase = source.copy(), source_phase
                    state_parts, tape_parts, gain_parts = [current[None]], [], []
                    for chunk in range(4):
                        if chunks >= args.max_total_chunks:
                            break
                        chunks += 1
                        target_phase = (chunk_phase + 6) % 12
                        planner.goal = np.r_[0., original['path'][target][target_phase]]
                        tape = motor32(np.asarray(original['tape'][target])[(chunk_phase + np.arange(6)) % 12])
                        planner.ledger.clear(); tick = time.perf_counter()
                        states, tape, gain, old, cost = planner.plan(current, tape)
                        state_parts.append(states[1:]); tape_parts.append(tape); gain_parts.append(gain)
                        physical, all_tape, all_gain = np.vstack(state_parts), np.concatenate(tape_parts), np.concatenate(gain_parts)
                        proposed = bridge_segment(physical[:-1, 1:], all_tape, all_gain[:, :, 1:], target, source_phase)
                        candidate = concatenate(program, proposed)
                        nominal = cloned_check(model, bank, start, candidate, target, target_phase, 0.)
                        perturbed = cloned_check(model, bank, start, candidate, target, target_phase, 1e-4, nominal[1])
                        record = dict(chunk=chunk, total_chunk_index=chunks, bridge_decisions=len(all_tape),
                                      prefix_decisions=len(candidate['opcode']), target_phase=target_phase,
                                      solve_seconds=time.perf_counter()-tick, old_cost=old, cost=cost,
                                      iterations=list(planner.ledger), whole_prefix_checks=[nominal[0], perturbed[0]])
                        accepted = all(check[0]['captured'] for check in (nominal, perturbed))
                        record['accepted'] = accepted; attempt['chunks'].append(record)
                        key = f'attempt{len(report["attempts"])-1}_chunk{chunk}'
                        for label, check in (('nominal', nominal), ('noise1e-4', perturbed)):
                            for name, value in zip(('prefix_states', 'prefix_actions', 'transverse_rms', 'reference_rms', 'hold_states', 'hold_rms'), check[1:]):
                                archive[key + '_' + label + '_' + name] = value
                        print('jump', source_stage, target, 'bridge', len(all_tape), 'prefix', len(candidate['opcode']),
                              'holds', [(check[0]['late_pace'], check[0]['maximum_prefix_transverse_rms'], check[0]['first_transverse_rms_over_001']) for check in (nominal, perturbed)],
                              'accepted', accepted, flush=True)
                        for label, check in (('nominal', nominal), ('noise1e-4', perturbed)):
                            writer.add_scalar('diagnostics/late_pace_' + label, check[0]['late_pace'], chunks)
                        writer.flush(); save()
                        if accepted:
                            reached, actions, errors = execute(model, actual, proposed, bank['scale'])
                            actual_states.append(reached); actual_actions.append(actions)
                            program = candidate
                            stage, phase = target, target_phase
                            report['accepted_transitions'].append(dict(source_stage=source_stage, target_stage=stage,
                                source_phase=source_phase, target_phase=phase, bridge_decisions=len(all_tape),
                                prefix_decisions=len(program['opcode']), actual_bridge_maximum_reference_rms=float(errors.max()),
                                actual_endpoint_vs_cloned_nominal_maximum_raw_difference=float(abs(reached[-1] - nominal[1][-1]).max()),
                                whole_prefix_checks=record['whole_prefix_checks']))
                            succeeded = True
                            save()
                            break
                        current, chunk_phase = states[-1].copy(), target_phase
                    if succeeded:
                        break
                    attempt['intended_failed'] = not backoff
                    if intended == source_stage + 1:
                        break
                if not succeeded:
                    report['status'] = 'total_chunk_budget_exhausted' if chunks >= args.max_total_chunks else 'jump_and_intermediate_failed'
                    break
            else:
                report['status'] = 'complete' if stage == 12 else 'total_chunk_budget_exhausted'
            if stage == 12:
                # A final validation hold continues the actual simulator; this
                # hold is diagnostic and is excluded from deployed prefix cost.
                hold, states, errors = fixed_hold(model, actual, bank, stage, phase)
                report['actual_final_validation_hold'] = hold
                report['actual_decisions_including_final_validation_hold'] = len(program['opcode']) + 720
                archive['actual_final_hold_states'], archive['actual_final_hold_rms'] = states, errors
                if not hold['captured']:
                    report['status'] = 'actual_final_hold_failed'
    finally:
        report['timing'] = planner.timing
        save(); env.close()
        print('status', report['status'], 'terminal_stage', stage, 'prefix_decisions', len(program['opcode']),
              'chunks', chunks, 'seconds', report['native_seconds'], flush=True)


if __name__ == '__main__':
    main()
