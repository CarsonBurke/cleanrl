"""Queued CUDA build, state/action parity, and hybrid steering latency.

All seven saved accepted acquisition tapes are reused without optimization.
Every entry decision,102 hybrid decisions,12 terminal phases, and waiting
states are checked at batches8/16 with nominal and one fixed normalized1e-4
perturbation. This is numerical/runtime validation, not return evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference, actor_latency
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.native_hybrid_kernel_v1 import HybridGraph, prepare_library
from analysis.weight_programming_sol61.native_program_reset_v5 import Program
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference
from analysis.weight_space import core


@torch.no_grad()
def populate(actor, entries):
    n = len(actor.age)
    mapping = np.arange(n) % 8
    lengths = np.zeros(n, dtype=np.int64)
    starts = np.empty((n, 17))
    normalizer_rows = mapping.copy()
    for row, original in enumerate(mapping):
        key = f'entry_{original}'
        if key + '_path' not in entries:
            starts[row] = entries['entry_0_start']
            continue
        path, tape, gain = (entries[key + '_' + name] for name in ('path', 'tape', 'gain'))
        lengths[row] = len(tape)
        starts[row] = entries[key + '_start']
        normalizer_rows[row] = int(entries[key + '_normalizer_row'])
        for name, value in (('path', path), ('tape', tape), ('gain', gain)):
            getattr(actor, 'entry_' + name)[row, :len(tape)].copy_(torch.as_tensor(value, device=core.DEVICE))
    actor.entry_length.copy_(torch.as_tensor(lengths, device=core.DEVICE))
    return mapping, lengths, starts, normalizer_rows


def cases(entries, mapping, lengths, starts, program, saved, terminal_path, terminal_phase, norm):
    labels, families, age_rows, inputs = [], [], [], []
    direction = np.random.default_rng(61).normal(size=17)
    perturbation = direction * entries['scale'].astype(float) * 1e-4

    def add(label, family, ages, raw):
        for noise in (0., 1e-4):
            actual = raw.copy() if noise == 0 else raw + perturbation
            labels.append(f'{label}_noise{noise:g}'); families.append(family)
            age_rows.append(ages.copy())
            inputs.append(np.concatenate((norm(actual), actual.astype(np.float32)), axis=-1))

    n = len(mapping)
    add('waiting', 'waiting', np.full(n, -1, dtype=np.int64), starts)
    for tick in range(int(lengths.max())):
        raw = starts.copy()
        ages = np.full(n, -1, dtype=np.int64)
        for row, original in enumerate(mapping):
            if tick < lengths[row]:
                raw[row] = entries[f'entry_{original}_path'][tick]
                ages[row] = tick
        add(f'entry{tick}', 'entry', ages, raw)
    actual_prefix = saved['actual_continuous_prefix_states'][:-1, 1:]
    if len(actual_prefix) != len(program['program_path']):
        raise ValueError('Actual hybrid prefix trace and program lengths differ')
    for tick, raw in enumerate(actual_prefix):
        opcode = int(program['program_opcode'][tick])
        add(f'hybrid{tick}_opcode{opcode}', 'bridge' if opcode == 0 else 'gait',
            lengths + tick, np.broadcast_to(raw, (n, 17)).copy())
    for tick in range(len(terminal_path)):
        phase = (terminal_phase + tick) % len(terminal_path)
        add(f'terminal_phase{phase}', 'terminal', lengths + len(actual_prefix) + tick,
            np.broadcast_to(terminal_path[phase], (n, 17)).copy())
    return labels, families, np.asarray(age_rows), np.asarray(inputs, dtype=np.float32)


@torch.no_grad()
def parity(actor, baseline, fused, source_graph, labels, families, ages, inputs):
    device_ages = torch.as_tensor(ages, device=core.DEVICE)
    device_inputs = torch.as_tensor(inputs, device=core.DEVICE)
    expected, actual, age_errors, flags_errors, waiting_source_errors = [], [], [], [], []
    for index, family in enumerate(families):
        initial = device_ages[index]
        desired_age = torch.where(initial >= 0, initial + 1, initial)
        # Both graphs share the exact mutable buffers. Restore the SAME age
        # before each call; comparing successive calls would test different ages.
        actor.age.copy_(initial)
        reference = baseline(device_inputs[index]).clone()
        reference_age_error = (actor.age != desired_age).clone()
        actor.age.copy_(initial)
        observed = fused(device_inputs[index]).clone()
        fused_age_error = (actor.age != desired_age).clone()
        expected.append(reference); actual.append(observed)
        age_errors.append(torch.stack((reference_age_error, fused_age_error)))
        flags_errors.append(reference[:, 6:8] != observed[:, 6:8])
        if family == 'waiting':
            source = source_graph(device_inputs[index]).clone()
            waiting_source_errors.append(torch.stack((reference[:, :6]-source[:, :6], observed[:, :6]-source[:, :6])))
    expected = torch.stack(expected).cpu().numpy()
    actual = torch.stack(actual).cpu().numpy()
    age_errors = torch.stack(age_errors).cpu().numpy()
    flags_errors = torch.stack(flags_errors).cpu().numpy()
    waiting_source_errors = torch.stack(waiting_source_errors).cpu().numpy()
    difference = abs(actual-expected)
    flat = int(np.nanargmax(difference[:, :, :6]))
    case, row, motor = np.unravel_index(flat, difference[:, :, :6].shape)
    worst = dict(case=labels[case], family=families[case], row=int(row), motor=int(motor),
                 age_before=int(ages[case, row]), max_abs=float(difference[case, row, motor]),
                 expected=expected[case, row, :6].tolist(), actual=actual[case, row, :6].tolist(),
                 raw=inputs[case, row, 17:].astype(float).tolist())
    action_maximum = float(difference[:, :, :6].max())
    rms_maximum = float(difference[:, :, 8].max())
    result = dict(cases=len(labels), state_rows=len(labels)*len(actor.age), action_max_abs=action_maximum,
                  rms_metadata_max_abs=rms_maximum, exact_flag_mismatches=int(flags_errors.sum()),
                  reference_age_mismatches=int(age_errors[:, 0].sum()), fused_age_mismatches=int(age_errors[:, 1].sum()),
                  waiting_reference_vs_source_max_abs=float(abs(waiting_source_errors[:, 0]).max()),
                  waiting_fused_vs_source_max_abs=float(abs(waiting_source_errors[:, 1]).max()),
                  nonfinite_outputs=int((~np.isfinite(expected)).sum()+(~np.isfinite(actual)).sum()), worst_action=worst,
                  by_family={})
    for family in sorted(set(families)):
        mask = np.asarray(families) == family
        result['by_family'][family] = dict(cases=int(mask.sum()), action_max_abs=float(difference[mask, :, :6].max()),
                                          rms_metadata_max_abs=float(difference[mask, :, 8].max()),
                                          exact_flag_mismatches=int(flags_errors[mask].sum()),
                                          age_mismatches=int(age_errors[mask].sum()))
    result['passed'] = (action_maximum <= 1e-5 and rms_maximum <= 1e-5
                        and result['exact_flag_mismatches'] == result['reference_age_mismatches'] == result['fused_age_mismatches'] == 0
                        and result['waiting_reference_vs_source_max_abs'] == result['waiting_fused_vs_source_max_abs'] == 0
                        and result['nonfinite_outputs'] == 0)
    return result


@torch.no_grad()
def latency(actor, baseline, fused, source, inputs, ages, families):
    rows = len(actor.age)
    result = {}
    for label, family in (('waiting', 'waiting'), ('terminal', 'terminal')):
        index = families.index(family)
        x = torch.as_tensor(inputs[index], device=core.DEVICE)
        initial = torch.as_tensor(ages[index], device=core.DEVICE)
        result[label] = {}
        for name, graph in (('source', source), ('reference', baseline), ('fused', fused)):
            repetitions = []
            for _ in range(3):
                actor.age.copy_(initial)
                repetitions.append(actor_latency(graph, x, warmup=30, iterations=300))
            result[label][name] = dict(
                wall_us_median=float(np.median([r['wall_us_per_forward'] for r in repetitions])),
                cuda_us_median=float(np.median([r['cuda_interval_us_per_forward'] for r in repetitions])),
                repetitions=repetitions, batch=rows,
                scope='CUDA graph replay including input device copy and graph launch; unchanged frozen source network plus steering where applicable; excludes normalization, host/device transfer, environment, and ALL acquisition planning/build cost')
        result[label]['reference_over_fused_wall'] = result[label]['reference']['wall_us_median']/result[label]['fused']['wall_us_median']
    return result


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    core.configure(); torch.set_num_threads(1)
    root = Path('benchmarks/weight_programming_sol61')
    artifact, entry_path = root/'native_short_dwell_ladder_v1.npz', root/'native_program_reset_v5_entries.npz'
    saved, entries = dict(np.load(artifact)), dict(np.load(entry_path))
    bank = json.loads((root/'orbit_new_branch_entry_v1.json').read_text())['bank']
    terminal_stage, terminal_phase = int(saved['terminal_stage']), int(saved['terminal_phase'])
    terminal_bank = {key:value if key == 'scale' else value[:terminal_stage+1] for key,value in bank.items()}
    program = {key:saved[key] for key in ('program_path','program_tape','program_gain','program_transition','program_gradient','program_opcode')}
    ckpt = core.load_control()
    run = core.REPO/'runs'/f'HalfCheetah-v4__weight_programming_sol61_native_hybrid_kernel_bench_v1__1__{int(time.time())}'
    report = dict(protocol='queued CUDA build, frozen-state numerical parity, and graph latency; no native return or heldout claims',
                  code_sha256=core.sha256(__file__), kernel_python_sha256=core.sha256(Path(__file__).with_name('native_hybrid_kernel_v1.py')),
                  kernel_cuda_sha256=core.sha256(Path(__file__).with_name('native_hybrid_kernel_v1.cu')),
                  reference_program_sha256=core.sha256(Path(__file__).with_name('native_program_reset_v5.py')),
                  artifact_sha256=core.sha256(artifact), entries_sha256=core.sha256(entry_path), source_sha256=ckpt.file_sha256,
                  tensorboard_run=str(run), thresholds=dict(action_max_abs=1e-5, rms_metadata_max_abs=1e-5,
                  waiting_action_vs_source='bit exact', flags='exact', age_updates='exact'), batches=[], status='started')
    before = time.perf_counter()
    try:
        tick = time.perf_counter(); library = prepare_library('cuda')
        report['build_or_cached_load_seconds'] = time.perf_counter()-tick
        with SummaryWriter(str(run)) as writer:
            writer.add_text('protocol/evaluation', report['protocol'], 0)
            for n in (8, 16):
                reference = Reference(ConcentrationReference(core.build_agent(ckpt.model).actor, 8), core.beta_mean)
                actor = Program(reference, terminal_bank, program, n, terminal_phase)
                mapping, lengths, starts, norm_rows = populate(actor, entries)
                norm = core.FrozenObsNorm(ckpt, n, rows=norm_rows)
                labels, families, ages, inputs = cases(entries, mapping, lengths, starts, program, saved,
                                                       np.asarray(bank['path'][terminal_stage]), terminal_phase, norm)
                example = torch.zeros((n, 34), device=core.DEVICE)
                baseline, source_graph = CapturedActor(actor, example), CapturedActor(reference, example)
                actor.reset()
                batch = dict(batch=n, original_entry_row_mapping=mapping.tolist(), entry_lengths=lengths.tolist(),
                             normalization_rows=norm_rows.tolist(), missing_entry_rows='original row4 remains waiting in entry cases', schedules=[])
                report['batches'].append(batch)
                # One serial FMA schedule, and only on failure one justified
                # two-accumulator feedback schedule. No large arithmetic grid.
                for feedback in ('serial_fma', 'interleaved_fma'):
                    fused = HybridGraph(actor, example, library=library, feedback_order=feedback, projection_order='interleaved_fma')
                    actor.reset()
                    result = parity(actor, baseline, fused, source_graph, labels, families, ages, inputs)
                    result.update(feedback_order=feedback, projection_order='interleaved_fma')
                    batch['schedules'].append(result)
                    print('parity', n, feedback, {key:value for key,value in result.items() if key!='by_family'}, flush=True)
                    core.write_json(args.output, report)
                    if result['passed']:
                        break
                    del fused
                    torch.cuda.empty_cache()
                else:
                    batch['passed'] = False
                    report['status'] = 'numerical_parity_failed'
                    break
                batch['passed'] = True
                batch['selected_feedback_order'] = feedback
                batch['latency'] = latency(actor, baseline, fused, source_graph, inputs, ages, families)
                for label, timings in batch['latency'].items():
                    print('latency', n, label, {key:value['wall_us_median'] for key,value in timings.items() if isinstance(value,dict)}, flush=True)
                    for name in ('source','reference','fused'):
                        writer.add_scalar(f'runtime/batch{n}_{label}_{name}_graph_us', timings[name]['wall_us_median'], n)
                writer.add_scalar(f'diagnostics/batch{n}_action_max_abs', result['action_max_abs'], n)
                writer.flush(); core.write_json(args.output, report)
                del fused, baseline, source_graph, actor, reference
                torch.cuda.empty_cache()
            else:
                report['status'] = 'numerical_parity_and_latency_complete'
    except Exception as error:
        report['status'] = 'error'
        report['error'] = repr(error)
        raise
    finally:
        report['seconds'] = time.perf_counter()-before
        core.write_json(args.output, report)
        print('status', report['status'], 'seconds', report['seconds'], flush=True)


if __name__ == '__main__':
    main()
