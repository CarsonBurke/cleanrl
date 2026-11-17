"""Test one quantized native transition after genuinely settling stage one.

The restored canonical start is diagnostic only. From there, settling, the
six-decision stage transition, and its fixed-stage hold all use native forward
physics. Motor commands are rounded to FP32 inside every planning rollout;
control finite differences divide by their actual rounded perturbation width.
No full-reset return or held-out endpoint is evaluated here.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
from mujoco.rollout import rollout
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.native_forward_transfer_v3 import TransferPlanner
from analysis.weight_space import core


def motor32(command):
    return np.asarray(command, dtype=np.float32).astype(np.float64)


class QuantizedPlanner(TransferPlanner):
    def open_loop(self, start, commands):
        return super().open_loop(start, motor32(commands))

    def linearize(self, states, commands):
        before = time.perf_counter()
        n, width, epsilon = len(commands), 24, 1e-6
        points = np.concatenate((states[:-1] / self.scale, commands), axis=1)
        widths = np.r_[epsilon / self.scale, np.full(6, epsilon)]
        perturbations = np.concatenate((np.eye(width), -np.eye(width))) * widths
        batch = points[:, None, :] + perturbations[None]
        batch[:, :, 18:] = motor32(np.clip(batch[:, :, 18:], -1, 1))
        denominators = (batch[:, :width] - batch[:, width:]).diagonal(axis1=1, axis2=2)
        if (denominators == 0).any():
            raise RuntimeError('Rounded finite-difference perturbation vanished')
        initial = (batch[:, :, :18] * self.scale).reshape(-1, 18)
        controls = np.repeat(batch[:, :, 18:].reshape(-1, 1, 6), 5, axis=1)
        following, _ = rollout(self.model, self.data, initial, controls)
        following = following[:, -1].reshape(n, 2 * width, 18) / self.scale
        derivatives = ((following[:, :width] - following[:, width:]) /
                       denominators[:, :, None]).transpose(0, 2, 1)
        self.timing['derivatives'] += time.perf_counter() - before
        return derivatives[:, :, :18], derivatives[:, :, 18:]

    def forward(self, start, states, commands, feedforward, gain, alpha):
        before = time.perf_counter()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:], self.data.qvel[:] = start[:9], start[9:]
        path, tape = [start.copy()], []
        for t, old_command in enumerate(commands):
            error = (path[-1] - states[t]) / self.scale
            command = motor32(np.clip(old_command + alpha * feedforward[t] + gain[t] @ error, -1, 1))
            self.data.ctrl[:] = command
            mujoco.mj_step(self.model, self.data, nstep=5)
            path.append(np.r_[self.data.qpos, self.data.qvel])
            tape.append(command)
        self.timing['forward'] += time.perf_counter() - before
        return np.asarray(path), np.asarray(tape)


def restore(model, data, state):
    mujoco.mj_resetData(model, data)
    data.qpos[:], data.qvel[:] = state[:9], state[9:]
    mujoco.mj_forward(model, data)


def native_step(model, data, action):
    x0 = data.qpos[0]
    data.ctrl[:] = action
    mujoco.mj_step(model, data, nstep=5)
    return float((data.qpos[0] - x0) / (5 * model.opt.timestep) - .1 * np.square(action).sum())


def stage_command(data, bank, stage, phase, dtype):
    fields = {name: np.asarray(bank[name][stage][phase], dtype=dtype)
              for name in ('path', 'tape', 'gain', 'transition', 'gradient')}
    error = np.r_[data.qpos[1:], data.qvel].astype(dtype) - fields['path']
    error[1] = (error[1] + dtype(np.pi)) % dtype(2 * np.pi) - dtype(np.pi)
    error /= np.asarray(bank['scale'], dtype=dtype)
    base = fields['tape']
    low, high = np.maximum(-1 - base, -.45), np.minimum(1 - base, .45)
    change = np.clip(-fields['gain'] @ error, low, high)
    gradient = fields['gradient'] @ error
    for _ in range(5):
        change = np.clip(fields['transition'] @ change - gradient, low, high)
    return motor32(base + change), float(np.sqrt(np.square(error.astype(float)).mean()))


def settle(model, data, bank, phase, steps):
    rewards, errors, states = [], [], [np.r_[data.qpos, data.qvel]]
    for tick in range(steps):
        command, error = stage_command(data, bank, 1, (phase + tick) % 12, np.float32)
        rewards.append(native_step(model, data, command))
        errors.append(error)
        states.append(np.r_[data.qpos, data.qvel])
    return dict(steps=steps, phase=(phase + steps) % 12,
                late_pace=float(np.mean(rewards[-120:])), final_rms=errors[-1],
                maximum_rms=max(errors)), np.asarray(states)


def replay(model, data, bank, start, phase, states, commands, gain, dtype, noise):
    restore(model, data, start)
    delta = np.random.default_rng(61).normal(size=17) * noise * np.asarray(bank['scale'])
    data.qpos[1:] += delta[:8]
    data.qvel[:] += delta[8:]
    mujoco.mj_forward(model, data)
    target, tape, feedback = (a.astype(dtype) for a in (states[:-1, 1:], commands, gain[:, :, 1:]))
    scale = np.asarray(bank['scale'], dtype=dtype)
    rewards, errors, action_trace, reached = [], [], [], [np.r_[data.qpos, data.qvel]]
    for tick in range(len(commands) + 720):
        if tick < len(commands):
            error = np.r_[data.qpos[1:], data.qvel].astype(dtype) - target[tick]
            error[1] = (error[1] + dtype(np.pi)) % dtype(2 * np.pi) - dtype(np.pi)
            error /= scale
            command = motor32(np.clip(tape[tick] + feedback[tick] @ error, -1, 1))
            rms = float(np.sqrt(np.square(error.astype(float)).mean()))
        else:
            command, rms = stage_command(data, bank, 2, (phase + tick) % 12, dtype)
        errors.append(rms)
        action_trace.append(command)
        rewards.append(native_step(model, data, command))
        reached.append(np.r_[data.qpos, data.qvel])
    expected = float(np.asarray(bank['path'][2])[:, 8].mean() -
                     .1 * np.square(bank['tape'][2]).sum(1).mean())
    result = dict(policy_dtype=np.dtype(dtype).name, motor_dtype='float32',
                  initial_normalized_noise=noise, late_pace=float(np.mean(rewards[-120:])),
                  expected_pace=expected, captured=float(np.mean(rewards[-120:])) > expected - .25,
                  maximum_transition_rms=max(errors[:len(commands)]),
                  first_transition_rms_over_001=next((i for i, x in enumerate(errors[:len(commands)]) if x > .01), None),
                  final_hold_rms=errors[-1], maximum_hold_rms=max(errors[len(commands):]),
                  transition_saturated_fraction=float(np.mean(abs(np.asarray(action_trace[:len(commands)])) >= 1 - 1e-7)))
    return result, np.asarray(reached), np.asarray(errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--artifact', type=Path, default=Path('benchmarks/weight_programming_sol61/native_settled_transition_v1.npz'))
    p.add_argument('--entries', type=Path, default=Path('benchmarks/weight_programming_sol61/orbit_new_branch_entry_v1.json'))
    p.add_argument('--iterations', type=int, default=192)
    p.add_argument('--settle-steps', type=int, default=720)
    args = p.parse_args()
    bank = json.loads(args.entries.read_text())['bank']
    env = gymnasium.make('HalfCheetah-v4')
    model, data = env.unwrapped.model, env.unwrapped.data
    phase = 5
    canonical = np.r_[0., bank['path'][1][phase]]
    restore(model, data, canonical)
    before = time.perf_counter()
    settled, settle_states = settle(model, data, bank, phase, args.settle_steps)
    phase = settled['phase']
    current = settle_states[-1].copy()
    start = current.copy()
    planner = QuantizedPlanner(model, 6, args.iterations)
    planner.scale = np.r_[1., bank['scale']]
    run = core.REPO / 'runs' / f'HalfCheetah-v4__weight_programming_sol61_native_settled_transition_v1__1__{int(time.time())}'
    report = dict(protocol='restored canonical stage1 then actual native settling and transition; not reset returns',
                  seed=1, diagnostic_direction_seed=61, stage_indices=[1, 2], start_phase=phase,
                  code_sha256=core.sha256(__file__), entries_sha256=core.sha256(args.entries),
                  planner='full bounded six-decision iLQR with FP32 motor quantization in native forward objective',
                  nominal_model_state='public qpos/qvel only', tensorboard_run=str(run),
                  settled=settled, attempts=[], status='started')
    archive = dict(canonical=canonical, settled_start=start, settle_states=settle_states,
                   scale=np.asarray(bank['scale']))
    all_states, all_commands, all_gain = [current[None]], [], []
    try:
        with SummaryWriter(str(run)) as writer:
            writer.add_text('protocol/evaluation', report['protocol'], 0)
            writer.add_scalar('diagnostics/stage1_settled_late_pace', settled['late_pace'], 0)
            for correction in range(2):
                planner.goal = np.r_[0., bank['path'][2][(phase + 6) % 12]]
                seed_commands = motor32(np.asarray(bank['tape'][2])[(phase + np.arange(6)) % 12])
                planner.ledger.clear()
                tick = time.perf_counter()
                states, commands, gain, old, value = planner.plan(current, seed_commands)
                all_states.append(states[1:])
                all_commands.append(commands)
                all_gain.append(gain)
                program_states = np.vstack(all_states)
                program_commands = np.concatenate(all_commands)
                program_gain = np.concatenate(all_gain)
                delta = states[-1] - planner.goal
                delta[2] = (delta[2] + np.pi) % (2 * np.pi) - np.pi
                result = dict(correction=correction, decisions=len(program_commands),
                              solve_seconds=time.perf_counter() - tick, old_cost=old, cost=value,
                              terminal_rms=float(np.sqrt(np.square(delta[1:] / planner.scale[1:]).mean())),
                              iterations=list(planner.ledger), records=[])
                for dtype, noise in ((np.float64, 0.), (np.float32, 0.),
                                     (np.float32, 1e-5), (np.float32, 1e-4)):
                    record, reached, errors = replay(model, data, bank, start, report['start_phase'],
                                                      program_states, program_commands, program_gain, dtype, noise)
                    result['records'].append(record)
                    key = f'correction{correction}_{np.dtype(dtype).name}_noise{noise:g}'
                    archive[key + '_states'], archive[key + '_rms'] = reached, errors
                    writer.add_scalar('diagnostics/late_pace_' + key, record['late_pace'], len(program_commands))
                    print('replay', len(program_commands), record, flush=True)
                result['robust_capture'] = all(row['captured'] for row in result['records'])
                report['attempts'].append(result)
                archive.update(program_states=program_states, program_commands=program_commands, program_gain=program_gain)
                report['native_seconds'] = time.perf_counter() - before
                core.write_json(args.output, report)
                np.savez_compressed(args.artifact, **archive)
                writer.flush()
                if result['robust_capture']:
                    report['status'] = 'robust_capture'
                    break
                # The correction starts at the previous planned native endpoint,
                # not at a teleported orbit target or the failed diagnostic hold.
                current, phase = states[-1].copy(), (phase + 6) % 12
            else:
                report['status'] = 'two_chunk_budget_exhausted'
    finally:
        report['native_seconds'] = time.perf_counter() - before
        report['timing'] = planner.timing
        report['artifact'] = str(args.artifact)
        report['artifact_sha256'] = core.sha256(args.artifact) if args.artifact.exists() else None
        core.write_json(args.output, report)
        env.close()
        print('status', report['status'], 'native_seconds', report['native_seconds'], flush=True)


if __name__ == '__main__':
    main()
