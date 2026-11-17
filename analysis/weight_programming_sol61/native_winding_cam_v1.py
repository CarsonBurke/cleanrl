"""Try repeating a real powered roll with an angle-indexed motor/shape cam.

The witness is a source-free, ordinary-reset native iLQR trajectory. Body
pitch selects the cam phase; no elapsed-time oscillator or neural actor is
used. A C1 seam repair makes the joint-shape target periodic. Shape gains use
native passive springs, damping, and floating-root effective joint inertia;
angular-speed feedback uses the native motor-to-root acceleration map.
The original roll is not a periodic orbit, and its closure defect is reported.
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


class Cam:
    def __init__(self, witness, model):
        rows = witness['trace']
        raw = np.asarray([row['raw'] for row in rows])
        chosen = None
        for start in range(len(raw) - 1):
            if raw[start, 10] <= 0:
                continue
            stop = start + 1
            while stop < len(raw) and raw[stop, 1] > raw[stop - 1, 1]:
                if raw[stop, 1] - raw[start, 1] >= 2 * np.pi:
                    chosen = start, stop
                    break
                stop += 1
            if chosen is not None:
                break
        if chosen is None:
            raise ValueError('No complete monotonic forward rotation with positive initial angular speed')
        self.start, self.stop = chosen
        self.origin = raw[self.start, 1]
        fraction = (self.origin + 2 * np.pi - raw[self.stop - 1, 1]) / (raw[self.stop, 1] - raw[self.stop - 1, 1])
        endpoint = raw[self.stop - 1] + fraction * (raw[self.stop] - raw[self.stop - 1])
        samples = np.vstack((raw[self.start:self.stop], endpoint))
        self.phase = samples[:, 1] - self.origin
        self.phase[-1] = 2 * np.pi
        self.shape = samples[:, 2:8].copy()
        self.slope = samples[:, 11:17] / samples[:, 10, None]
        # raw[k] is AFTER action[k]; action[k+1] is the command from that state.
        commands = np.asarray([row['action'] for row in rows])
        self.torque = np.vstack((commands[self.start + 1:self.stop + 1], commands[self.start + 1]))
        if len(self.torque) != len(self.phase):
            raise ValueError('Witness action alignment mismatch')
        self.witness_velocity = samples[:, 11:17]
        self.delta_shape = self.shape[-1] - self.shape[0]
        self.delta_slope = self.slope[-1] - self.slope[0]
        self.period = (self.stop - 1 - self.start + fraction) * model.opt.timestep * 5
        self.omega = 2 * np.pi / self.period
        self.tau = 1 / self.omega
        self.initial = np.r_[0., raw[self.start]]
        self.model = model
        self.scratch = mujoco.MjData(model)
        self.mass = np.empty((9, 9))
        self.gears = model.actuator_gear[:, 0].copy()
        self.injection = np.vstack((np.zeros((3, 6)), np.diag(self.gears)))
        self.stiffness = model.jnt_stiffness[3:].copy()
        self.damping = model.dof_damping[3:].copy()
        self.mass_at(self.initial)
        effective = self.mass[3:, 3:] - self.mass[3:, :3] @ np.linalg.solve(self.mass[:3, :3], self.mass[:3, 3:])
        self.kp = .25 * self.stiffness
        critical = 2 * np.sqrt(np.diag(effective) * (self.stiffness + self.kp))
        self.kd = np.maximum(0., critical - self.damping)
        self.metadata = dict(start_after_decision=int(rows[self.start]['step']), end_after_decision=int(rows[self.stop]['step']),
                             endpoint_interpolation=float(fraction), origin_pitch=float(self.origin),
                             witness_period=self.period, desired_omega=self.omega,
                             original_shape_seam=self.delta_shape.tolist(), original_slope_seam=self.delta_slope.tolist(),
                             original_velocity_seam=(samples[-1, 8:] - samples[0, 8:]).tolist(),
                             original_height_seam=float(samples[-1, 0] - samples[0, 0]),
                             kp=self.kp.tolist(), kd=self.kd.tolist(),
                             phase_knots=self.phase.tolist(), witness_shape=self.shape.tolist(),
                             witness_shape_slope=self.slope.tolist(), motor_cam=self.torque.tolist(),
                             seam_repair='Subtract cubic Hermite endpoint-value and endpoint-slope defects; periodic C1 joint target.',
                             action_alignment='Action[k+1] is applied from post-action observation raw[k].')

    def mass_at(self, state):
        self.scratch.qpos[:], self.scratch.qvel[:] = state[:9], state[9:]
        mujoco.mj_kinematics(self.model, self.scratch)
        mujoco.mj_comPos(self.model, self.scratch)
        mujoco.mj_crb(self.model, self.scratch)
        mujoco.mj_fullM(self.model, self.mass, self.scratch.qM)

    def target(self, angle):
        phi = (angle - self.origin) % (2 * np.pi)
        index = min(len(self.phase) - 2, int(np.searchsorted(self.phase, phi, side='right') - 1))
        width = self.phase[index + 1] - self.phase[index]
        s = (phi - self.phase[index]) / width
        q0, q1 = self.shape[index:index + 2]
        d0, d1 = self.slope[index:index + 2]
        q = ((2*s**3 - 3*s**2 + 1)*q0 + (s**3 - 2*s**2 + s)*width*d0
             + (-2*s**3 + 3*s**2)*q1 + (s**3 - s**2)*width*d1)
        derivative = (((6*s*s - 6*s)*q0 + (3*s*s - 4*s + 1)*width*d0
                       + (-6*s*s + 6*s)*q1 + (3*s*s - 2*s)*width*d1) / width)
        f = phi / (2 * np.pi)
        q -= (3*f*f - 2*f**3)*self.delta_shape + (f**3 - f*f)*(2*np.pi)*self.delta_slope
        derivative -= ((6*f - 6*f*f)/(2*np.pi))*self.delta_shape + (3*f*f - 2*f)*self.delta_slope
        command = (1-s)*self.torque[index] + s*self.torque[index+1]
        nominal_velocity = (1-s)*self.witness_velocity[index] + s*self.witness_velocity[index+1]
        return command, q, derivative, nominal_velocity

    def action(self, state, feedback):
        command, desired, tangent, nominal_velocity = self.target(state[2])
        if not feedback:
            return command.clip(-1, 1)
        velocity = tangent * state[11]
        correction = (self.kp*(desired-state[3:9]) + self.kd*(velocity-state[12:18])
                      + self.damping*(velocity-nominal_velocity)) / self.gears
        self.mass_at(state)
        reaction = np.linalg.solve(self.mass, self.injection)[2]
        # Minimum additional command effort to correct body angular speed over
        # one phase time constant, using inertial motor reaction at this pose.
        correction += (self.tau * reaction * (self.omega - state[11] - self.tau * reaction @ correction)
                       / (1 + self.tau**2 * (reaction @ reaction)))
        return (command + correction).clip(-1, 1)


def trial(model, data, cam, initial, feedback, decisions):
    mujoco.mj_resetData(model, data)
    data.qpos[:], data.qvel[:] = initial[:9], initial[9:]
    before = time.perf_counter()
    start_angle, start_x = data.qpos[2], data.qpos[0]
    rewards, angles, speeds, saturation, actions = [], [], [], [], []
    max_forward_turns = 0.
    for _ in range(decisions):
        state = np.r_[data.qpos, data.qvel]
        action = cam.action(state, feedback)
        data.ctrl[:] = action
        x0 = data.qpos[0]
        mujoco.mj_step(model, data, nstep=5)
        rewards.append((data.qpos[0]-x0)/(5*model.opt.timestep) - .1*action@action)
        angles.append(float(data.qpos[2]));speeds.append(float(data.qvel[0]))
        saturation.append(float(np.mean(abs(action) >= 1 - 1e-10)))
        max_forward_turns = max(max_forward_turns, (data.qpos[2]-start_angle)/(2*np.pi))
        actions.append(action.tolist())
    return dict(decisions=decisions, return_=float(sum(rewards)), native_ms=(time.perf_counter()-before)*1000,
                full_episode=decisions == 1000, late_pace=float(np.mean(rewards[-min(120, decisions):])),
                displacement=float(data.qpos[0]-start_x), net_turns=float((data.qpos[2]-start_angle)/(2*np.pi)),
                maximum_forward_turns=float(max_forward_turns), final_vx=float(data.qvel[0]),
                mean_saturation=float(np.mean(saturation)), pitch=angles, velocity=speeds,
                rewards=rewards, actions=actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--witness', type=Path, default=Path('benchmarks/weight_programming_sol61/native_ilqr_short_contact_v3.json'))
    args = parser.parse_args()
    witness = json.loads(args.witness.read_text())
    if witness['arguments']['start'] != 'reset':
        raise ValueError('Need a source-free ordinary-reset witness')
    env = gymnasium.make('HalfCheetah-v4')
    model, data = env.unwrapped.model, env.unwrapped.data
    before = time.perf_counter()
    cam = Cam(witness, model)
    report = dict(protocol='native source-free winding-cam restored-state diagnostic; reset score only if explicitly measured',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  witness_sha256=hashlib.sha256(args.witness.read_bytes()).hexdigest(),
                  source_free=True, phase='observed body pitch modulo2pi; no elapsed-time input',
                  cam=cam.metadata, restored={},
                  blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    try:
        for name, feedback in (('motor_cam', False), ('shape_speed_cam', True)):
            result = trial(model, data, cam, cam.initial, feedback, 240)
            report['restored'][name] = result
            print(name, {k:v for k,v in result.items() if not isinstance(v,list)}, flush=True)
        best = max(report['restored'], key=lambda key: report['restored'][key]['late_pace'])
        credible = report['restored'][best]['maximum_forward_turns'] >= 2 and report['restored'][best]['late_pace'] > 2
        if credible and (time.perf_counter()-before) < .25:
            reset_seed = 617152
            env.reset(seed=reset_seed)
            initial = np.r_[data.qpos, data.qvel]
            report['ordinary_reset'] = dict(seed=reset_seed, controller=best,
                                             **trial(model, data, cam, initial, best == 'shape_speed_cam', 1000))
        else:
            report['ordinary_reset_not_run'] = 'Repeated positive winding was not established; no full-reset benchmark justified.'
    finally:
        report['native_ms'] = (time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        env.close()
        print('native_ms',report['native_ms'])


if __name__ == '__main__':
    main()
