"""Rebuild robust state tracking for the native staged speed program.

Fresh physical 1e-6 transition derivatives cover the complete actual path.
Tracking LQR penalizes normalized path error and command deviation, with the
final gait's periodic Riccati value as terminal cost. Native FP32 arithmetic
and small initial perturbations test the compiled controller independently.
These captured-state replays are not ordinary-reset benchmark scores.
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

from analysis.weight_programming_sol61.native_closed_cycle_gradient_v1 import METRIC, local_model


def normalized_model(model, data, states, commands, scale):
    a18, b18 = local_model(model, data, states, commands)
    ratio = METRIC[1:] / scale
    a = a18[:, 1:, 1:] * ratio[None, :, None] / ratio[None, None, :]
    b = b18[:, 1:] * ratio[None, :, None]
    return a, b


def periodic_terminal(a, b, phase):
    p = np.eye(17)
    values = np.empty((len(a), 17, 17))
    for iteration in range(300):
        old = p.copy()
        for t in reversed(range(len(a))):
            h = .7 * np.eye(6) + b[t].T @ p @ b[t]
            g = b[t].T @ p @ a[t]
            p = np.eye(17) + a[t].T @ p @ a[t] - g.T @ np.linalg.solve(h, g)
            p = .5 * (p + p.T)
            values[t] = p
        if abs(p - old).max() < 1e-9:
            return values[phase], iteration + 1
    raise RuntimeError('Final gait periodic Riccati iteration did not converge')


def tracking_gains(a, b, terminal):
    p = terminal.copy()
    gains = np.empty((len(a), 6, 17))
    hessians, gradients = np.empty((len(a), 6, 6)), np.empty_like(gains)
    for t in reversed(range(len(a))):
        h = .7 * np.eye(6) + b[t].T @ p @ b[t]
        g = b[t].T @ p @ a[t]
        gains[t] = -np.linalg.solve(h, g)
        hessians[t], gradients[t] = h, g
        p = np.eye(17) + a[t].T @ p @ a[t] + g.T @ gains[t]
        p = .5 * (p + p.T)
    return gains, hessians, gradients


def replay(model, data, desired, tape, gains, scale, bank, initial, dtype, noise, qp=None):
    path, commands, feedback, norm = (x.astype(dtype) for x in (desired[:, 1:], tape, gains, scale))
    last = {k: np.asarray(bank[k][-1], dtype=dtype) for k in ('path', 'tape', 'gain', 'transition', 'gradient')}
    mujoco.mj_resetData(model, data)
    data.qpos[:], data.qvel[:] = initial[:9], initial[9:]
    perturbation = np.random.default_rng(61).normal(size=17) * noise * scale
    data.qpos[1:] += perturbation[:8]
    data.qvel[:] += perturbation[8:]
    mujoco.mj_forward(model, data)
    rewards, errors, actions = [], [], []
    first_divergence = None
    for tick in range(len(tape) + 720):
        raw = np.r_[data.qpos[1:], data.qvel].astype(dtype)
        if tick < len(tape):
            error = raw - path[tick]
            error[1] = (error[1] + dtype(np.pi)) % dtype(2 * np.pi) - dtype(np.pi)
            error /= norm
            if qp is None:
                command = np.clip(commands[tick] + feedback[tick] @ error, -1, 1)
            else:
                from scipy.optimize import lsq_linear
                hessians, gradients = qp
                factor = np.linalg.cholesky(hessians[tick])
                gradient = gradients[tick] @ error.astype(float)
                result = lsq_linear(factor.T, -np.linalg.solve(factor, gradient),
                                    bounds=(-1 - tape[tick], 1 - tape[tick]), method='bvls', tol=1e-11, max_iter=100)
                residual = hessians[tick] @ result.x + gradient
                if abs(result.x - np.clip(result.x - residual, -1 - tape[tick], 1 - tape[tick])).max() > 1e-6:
                    raise RuntimeError('Tracking torque QP failed KKT tolerance')
                command = (tape[tick] + result.x).astype(dtype)
            rms = float(np.sqrt(np.mean(error ** 2)))
            if first_divergence is None and rms > .01:
                first_divergence = dict(step=tick, rms=rms, action=command.astype(float).tolist(),
                                        largest_error_coordinate=int(abs(error).argmax()),
                                        normalized_error=error.astype(float).tolist())
        else:
            phase = (tick - len(tape) + 11) % 12
            error = raw - last['path'][phase]
            error[1] = (error[1] + dtype(np.pi)) % dtype(2 * np.pi) - dtype(np.pi)
            error /= norm
            base = last['tape'][phase]
            delta = -last['gain'][phase] @ error
            low, high = np.maximum(-1 - base, -.45), np.minimum(1 - base, .45)
            delta = np.clip(delta, low, high)
            gradient = last['gradient'][phase] @ error
            for _ in range(5):
                delta = np.clip(last['transition'][phase] @ delta - gradient, low, high)
            command = base + delta
            rms = float(np.sqrt(np.mean(error ** 2)))
        errors.append(rms)
        actions.append(command.astype(float))
        data.ctrl[:] = command
        x0 = data.qpos[0]
        mujoco.mj_step(model, data, nstep=5)
        rewards.append((data.qpos[0] - x0) / (5 * model.opt.timestep) - .1 * command.astype(float) @ command.astype(float))
    end = len(tape)
    return dict(dtype=np.dtype(dtype).name, initial_normalized_noise=noise,
                program_return=float(sum(rewards[:end])), late_pace=float(np.mean(rewards[-120:])),
                maximum_program_rms=max(errors[:end]), first_program_rms_over_001=first_divergence,
                first_program_rms_over_1=next((i for i, value in enumerate(errors[:end]) if value > 1), None),
                program_rms=errors[:end], final_gait_rms=errors[-1],
                maximum_gait_rms=max(errors[end:]),
                program_saturated_fraction=float(np.mean(abs(np.asarray(actions[:end])) >= 1 - 1e-7)),
                program_rewards=rewards[:end])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--artifact', type=Path, default=Path('benchmarks/weight_programming_sol61/native_program_tracking_v1.npz'))
    parser.add_argument('--budget-ms', type=float, default=600.)
    parser.add_argument('--load-artifact', action='store_true', help='Reuse derivatives and gains without recomputing native transitions')
    args = parser.parse_args()
    root = Path('benchmarks/weight_programming_sol61')
    files = [root / f'native_stage_capture_v{i}.json' for i in (1, 2)]
    stage_sources = [json.loads(p.read_text()) for p in files]
    if not stage_sources[-1]['completed'] or stage_sources[-1]['resume_sha256'] != hashlib.sha256(files[0].read_bytes()).hexdigest():
        raise ValueError('Need a complete, correctly linked staged program')
    stages = stage_sources[0]['stages'] + stage_sources[1]['stages']
    for left, right in zip(stages, stages[1:]):
        if not np.allclose(left['states'][-1], right['states'][0], rtol=0, atol=1e-10):
            raise ValueError('Staged program is discontinuous')
    desired = np.vstack((np.concatenate([np.asarray(s['states'])[:-1] for s in stages]), stages[-1]['states'][-1]))
    tape = np.concatenate([s['commands'] for s in stages])
    old = np.concatenate([np.asarray(s['gain'])[:, :, 1:] for s in stages])
    bank_path = root / 'orbit_new_branch_entry_v1.json'
    bank = json.loads(bank_path.read_text())['bank']
    scale = np.asarray(bank['scale'])
    env = gymnasium.make('HalfCheetah-v4')
    model, data = env.unwrapped.model, env.unwrapped.data
    report = dict(protocol='restored-state staged controller tracking test, not reset return',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  stage_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in files],
                  bank_sha256=hashlib.sha256(bank_path.read_bytes()).hexdigest(),
                  q='identity in frozen bank-normalized 17D observation coordinates', r=.7,
                  phase=11, decisions=len(tape), records=[], status='started')
    before = time.perf_counter()
    try:
        if args.load_artifact:
            saved = np.load(args.artifact)
            if not (np.array_equal(saved['program_path'], desired[:-1, 1:].astype(np.float32))
                    and np.array_equal(saved['program_tape'], tape.astype(np.float32))
                    and np.array_equal(saved['scale'], scale)):
                raise ValueError('Saved tracking artifact does not match this staged program')
            a, b, terminal = saved['a'], saved['b'], saved['terminal_value']
            iterations = None
            report['reused_artifact_sha256'] = hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        else:
            a, b = normalized_model(model, data, desired, tape, scale)
            final_reference = np.column_stack((np.zeros(12), np.asarray(bank['path'][-1])))
            final_a, final_b = normalized_model(model, data, np.vstack((final_reference, final_reference[0])),
                                               np.asarray(bank['tape'][-1]), scale)
            terminal, iterations = periodic_terminal(final_a, final_b, 11)
        gains, hessians, gradients = tracking_gains(a, b, terminal)
        report.update(terminal_value='periodic final-gait Riccati P at phase11', riccati_iterations=iterations,
                      maximum_old_gain=float(abs(old).max()), maximum_tracking_gain=float(abs(gains).max()),
                      derivatives_and_synthesis_ms=(time.perf_counter() - before) * 1000)
        if not args.load_artifact:
            np.savez_compressed(args.artifact, gain=gains, program_gain=gains.astype(np.float32),
                                program_path=desired[:-1, 1:].astype(np.float32), program_tape=tape.astype(np.float32),
                                scale=scale, terminal_value=terminal, a=a, b=b)
        report['artifact'] = str(args.artifact)
        report['artifact_sha256'] = hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        for label, gain, dtype, noise in (('old_fp32', old, np.float32, 0.),
                                          ('tracking_fp64', gains, np.float64, 0.),
                                          ('tracking_fp32', gains, np.float32, 0.),
                                          ('tracking_fp32_noise1e-5', gains, np.float32, 1e-5)):
            if (time.perf_counter() - before) * 1000 > args.budget_ms:
                report['status'] = 'budget_remaining_arms_ready_for_queue'
                break
            record = replay(model, data, desired, tape, gain, scale, bank, desired[0], dtype, noise)
            record['controller'] = label
            report['records'].append(record)
            print({k: v for k, v in record.items() if k not in ('program_rms', 'program_rewards')}, flush=True)
        else:
            report['status'] = 'replay_completed'
        clipped_failed = any(row['controller'] == 'tracking_fp32' and row['late_pace'] < 14
                             for row in report['records'])
        if clipped_failed and (time.perf_counter() - before) * 1000 < args.budget_ms:
            record = replay(model, data, desired, tape, gains, scale, bank, desired[0], np.float32, 0.,
                            qp=(hessians, gradients))
            record['controller'] = 'tracking_fp32_exact_box_qp'
            report['records'].append(record)
            print({k: v for k, v in record.items() if k not in ('program_rms', 'program_rewards')}, flush=True)
    finally:
        report['native_ms'] = (time.perf_counter() - before) * 1000
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        env.close()
        print('native_ms', report['native_ms'], 'status', report['status'])


if __name__ == '__main__':
    main()
