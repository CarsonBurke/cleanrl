"""Differentiate an independent native gait's steady closed-loop reward.

A periodic adjoint programs twelve independent six-motor feedforward biases.
The fixed periodic feedback belongs to the gait, with no frozen neural actor.
Native uninterrupted replay decides whether the local prediction is useful.
These restored-state diagnostics are never ordinary-reset benchmark returns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import gymnasium
import mujoco
from mujoco.rollout import rollout
import numpy as np


METRIC = np.r_[1., .1, .3, np.full(6, .6), 3., 2., 6., np.full(6, 15.)]


def local_model(model, data, states, actions):
    """Physical 1e-6 secants, expressed in METRIC-normalized coordinates."""
    period, width, epsilon = len(actions), 24, 1e-6
    points = np.column_stack((states[:-1], actions))
    pairs = points[:, None] + epsilon * np.r_[np.eye(width), -np.eye(width)][None]
    pairs[:, :, 18:] = np.clip(pairs[:, :, 18:], -1, 1)
    denominator = (pairs[:, :width] - pairs[:, width:]).diagonal(axis1=1, axis2=2)
    outputs, _ = rollout(model, data, pairs[:, :, :18].reshape(-1, 18),
                         np.repeat(pairs[:, :, 18:].reshape(-1, 1, 6), 5, axis=1))
    outputs = outputs[:, -1].reshape(period, 2 * width, 18)
    jac = ((outputs[:, :width] - outputs[:, width:]) / denominator[:, :, None]).transpose(0, 2, 1)
    a = jac[:, :, :18] * METRIC[None, None, :] / METRIC[None, :, None]
    b = jac[:, :, 18:] / METRIC[None, :, None]
    return a, b


def periodic_gains(a, b):
    """Same Q=I, R=.7I periodic Riccati equation as the positive control."""
    p = np.eye(17)
    gains = np.empty((len(a), 6, 17))
    for iteration in range(300):
        old = p.copy()
        for t in reversed(range(len(a))):
            h = .7 * np.eye(6) + b[t].T @ p @ b[t]
            g = b[t].T @ p @ a[t]
            gains[t] = np.linalg.solve(h, g)
            p = np.eye(17) + a[t].T @ p @ a[t] - g.T @ gains[t]
            p = .5 * (p + p.T)
        if abs(p - old).max() < 1e-9:
            return gains, iteration + 1
    raise RuntimeError('Periodic Riccati value did not converge')


def state_error(current, reference):
    error = current[1:] - reference[1:]
    error[1] = (error[1] + np.pi) % (2 * np.pi) - np.pi
    return error / METRIC[1:]


def replay(model, data, initial, reference, tape, gain, bias, cycles=24):
    mujoco.mj_resetData(model, data)
    data.qpos[:], data.qvel[:] = initial[:9], initial[9:]
    rewards, states, commands, unclipped = [], [], [], []
    period = len(tape)
    for tick in range(cycles * period):
        phase = tick % period
        current = np.r_[data.qpos, data.qvel]
        preclip = tape[phase] + bias[phase] - gain[phase] @ state_error(current, reference[phase])
        command = preclip.clip(-1, 1)
        data.ctrl[:] = command
        x0 = data.qpos[0]
        mujoco.mj_step(model, data, nstep=5)
        rewards.append((data.qpos[0] - x0) / (5 * model.opt.timestep) - .1 * command @ command)
        if tick >= (cycles - 1) * period:
            states.append(current)
            commands.append(command)
            unclipped.append(preclip)
    last = np.r_[data.qpos, data.qvel]
    return dict(pace=float(np.mean(rewards[-6 * period:])),
                recurrence_rms=float(np.sqrt(np.mean(state_error(last, states[0]) ** 2))),
                saturated_fraction=float(np.mean(abs(np.asarray(commands)) >= 1 - 1e-10)),
                last_states=np.vstack((states, last)), last_actions=np.asarray(commands),
                last_unclipped=np.asarray(unclipped), cycle_paces=np.asarray(rewards).reshape(-1, period).mean(1))


def adjoint_gradient(a18, b18, actions, gain, dt):
    a, b = a18[:, 1:, 1:], b18[:, 1:]
    # Reward uses the native root-x successor, with translation removed from e.
    rx = a18[:, 0, 1:] * METRIC[0] / dt
    ru = b18[:, 0] * METRIC[0] / dt - .2 * actions
    f = a - b @ gain
    re = rx - np.einsum('ti,tij->tj', ru, gain)
    # One backward sweep gives lambda_0 = c + M.T lambda_0.
    constant, monodromy = np.zeros(17), np.eye(17)
    for t in reversed(range(len(a))):
        constant = re[t] + f[t].T @ constant
    for ft in f:
        monodromy = ft @ monodromy
    radius = float(abs(np.linalg.eigvals(monodromy)).max())
    if radius >= 1:
        raise RuntimeError(f'Unclipped periodic model is unstable: radius={radius}')
    lam0 = np.linalg.solve(np.eye(17) - monodromy.T, constant)
    following = lam0.copy()
    gradient = np.empty_like(actions)
    for t in reversed(range(len(a))):
        gradient[t] = (ru[t] + b[t].T @ following) / len(a)
        following = re[t] + f[t].T @ following
    return gradient, radius, float(abs(following - lam0).max()), rx, ru


def directional_prediction(a, b, rx, ru, gain, preclip, direction):
    """Periodic one-sided tangent replay respects the clip at active bounds.

    The unconstrained adjoint generates a direction. At exact motor limits the
    reward is only directionally differentiable, so its actual slope uses this
    piecewise linear periodic solve rather than claiming a smooth gradient.
    """
    error = np.zeros(17)
    for iteration in range(120):
        initial, total = error.copy(), 0.
        for t in range(len(a)):
            change = direction[t] - gain[t] @ error
            change = np.where(preclip[t] >= 1 - 1e-6, np.minimum(change, 0), change)
            change = np.where(preclip[t] <= -1 + 1e-6, np.maximum(change, 0), change)
            total += rx[t] @ error + ru[t] @ change
            error = a[t] @ error + b[t] @ change
        if abs(error - initial).max() < 1e-9:
            return float(total / len(a)), iteration + 1
    raise RuntimeError('Directional clipped periodic tangent did not converge')


def compact(result):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in result.items()
            if k not in ('last_states', 'last_actions', 'last_unclipped')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--orbit', type=Path, default=Path('benchmarks/weight_programming_sol61/native_cycle_confirm_accepted_v1.json'))
    parser.add_argument('--budget-ms', type=float, default=300.)
    args = parser.parse_args()
    saved = json.loads(args.orbit.read_text())
    if not saved.get('confirmed'):
        raise ValueError('A confirmed independent gait is required')
    orbit = saved['realized']
    initial = np.asarray(orbit['physics'][0])[1:19]
    reference = np.asarray(orbit['physics'])[:, 1:19]
    tape = np.asarray(orbit['tape'])
    env = gymnasium.make('HalfCheetah-v4')
    model, data = env.unwrapped.model, env.unwrapped.data
    report = dict(protocol='restored-state periodic gait derivative, not ordinary-reset return',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  orbit_sha256=hashlib.sha256(args.orbit.read_bytes()).hexdigest(),
                  input_orbit=str(args.orbit), probes=[], status='started')
    before = time.perf_counter()

    def within_budget():
        return (time.perf_counter() - before) * 1000 < args.budget_ms

    try:
        native, _ = rollout(model, data, initial, np.repeat(tape, 5, axis=0))
        path = np.vstack((initial, native[4::5]))
        a18, b18 = local_model(model, data, path, tape)
        gain, iterations = periodic_gains(a18[:, 1:, 1:], b18[:, 1:])
        report['riccati_iterations'] = iterations
        baseline = replay(model, data, initial, reference, tape, gain, np.zeros_like(tape))
        report['baseline'] = compact(baseline)
        if baseline['pace'] < 14.4 or baseline['recurrence_rms'] > 1e-4:
            report['status'] = 'linear_clip_baseline_failed_no_gradient_claim'
            return
        if not within_budget():
            report['status'] = 'budget_after_baseline_ready_for_queue'
            return
        a18, b18 = local_model(model, data, baseline['last_states'], baseline['last_actions'])
        gradient, radius, closure, rx, ru = adjoint_gradient(a18, b18, baseline['last_actions'], gain, 5 * model.opt.timestep)
        direction = gradient.copy()
        direction = np.where(tape >= 1 - 1e-8, np.minimum(direction, 0), direction)
        direction = np.where(tape <= -1 + 1e-8, np.maximum(direction, 0), direction)
        direction /= max(abs(direction).max(), 1e-12)
        slope, tangent_iterations = directional_prediction(a18[:, 1:, 1:], b18[:, 1:], rx, ru, gain,
                                                          baseline['last_unclipped'], direction)
        report.update(unclipped_gradient=gradient.tolist(), direction=direction.tolist(), gain=gain.tolist(),
                      unclipped_floquet_radius=radius, adjoint_closure=closure,
                      unclipped_predicted_slope=float(np.sum(gradient * direction)),
                      clipped_predicted_slope=slope, tangent_iterations=tangent_iterations,
                      clipping_note='Smooth adjoint is conditional; one-sided periodic tangent predicts the tested clipped direction.')
        if slope <= 0:
            report['status'] = 'nonpositive_clipped_direction_no_replay'
            return
        for step in (1e-6, 1e-3, 1e-4):
            if not within_budget():
                report['status'] = 'budget_ready_for_queue'
                break
            candidate = replay(model, data, baseline['last_states'][0], reference, tape, gain, step * direction)
            change = candidate['pace'] - baseline['pace']
            ratio = change / (step * slope)
            report['probes'].append(dict(step=step, predicted_change=step * slope, actual_change=change,
                                         actual_slope=change / step, slope_ratio=ratio, **compact(candidate)))
            if step == 1e-6 and not (.7 < ratio < 1.3):
                report['status'] = 'tiny_slope_mismatch_no_large_step'
                break
            if step > 1e-6 and change > 0 and candidate['recurrence_rms'] < 1e-4:
                report['status'] = 'steady_improvement'
                report['accepted_bias'] = (step * direction).tolist()
                break
        else:
            report['status'] = 'no_larger_step_improvement'
    finally:
        report['native_ms'] = (time.perf_counter() - before) * 1000
        report['sources'] = {'mujoco_version': mujoco.__version__, 'numpy_version': np.__version__}
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        env.close()
        print(json.dumps({k: v for k, v in report.items() if k not in ('gain', 'unclipped_gradient', 'direction', 'accepted_bias')}))


if __name__ == '__main__':
    main()
