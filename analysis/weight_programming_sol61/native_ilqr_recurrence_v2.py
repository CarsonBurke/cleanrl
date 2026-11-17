"""Self-recurrent native control with feedback completion of the shifted horizon.

The next plan's appended cycle uses the optimized terminal cycle's feedback,
instead of abruptly reverting to a source tape that cannot stabilize its error.

The terminal state must recur after one cycle, allowing horizontal translation
and any integer number of torso rotations. An augmented Riccati state captures
the trajectory's own penultimate-cycle state; no reference pose is prescribed.
All line-search states are actual native forward rollouts, without defects.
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


class Planner:
    def __init__(self, model, horizon=40, iterations=10):
        self.model, self.data = model, mujoco.MjData(model)
        self.horizon, self.iterations = horizon, iterations
        self.dt = model.opt.timestep * 5
        self.scale = np.r_[np.ones(9) * 0.4, np.ones(9) * 12]
        self.scale[0] = 1
        self.regularization = 0.1
        self.timing = {'derivatives': 0., 'backward': 0., 'forward': 0.}
        self.ledger = []

    def com_velocity(self, state):
        self.data.qpos[:], self.data.qvel[:] = state[:9], state[9:]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)
        mujoco.mj_subtreeVel(self.model, self.data)
        return float(self.data.subtree_linvel[1, 0])

    def recurrence(self, states):
        difference = states[-1] - states[-1-self.period]
        difference[0] = 0
        difference[2] = (difference[2] + np.pi) % (2*np.pi) - np.pi
        return difference / self.recurrence_scale

    def objective(self, states, commands):
        displacement = (states[-1, 0] - states[0, 0]) / self.dt
        return (-displacement + .1*np.square(commands).sum()
                + .5*self.recurrence_weight*np.square(self.recurrence(states)).sum())

    def open_loop(self, start, commands):
        states, _ = rollout(self.model, self.data, start, np.repeat(commands, 5, axis=0))
        return np.vstack((start, states[4::5]))

    def linearize(self, states, commands):
        before = time.perf_counter()
        n, width, epsilon = len(commands), 24, 1e-6
        points = np.concatenate((states[:-1] / self.scale, commands), axis=1)
        # Perturb physical coordinates by 1e-6, including contact-sensitive q.
        widths = np.r_[epsilon / self.scale, np.full(6, epsilon)]
        perturbations = np.concatenate((np.eye(width), -np.eye(width))) * widths
        batch = points[:, None, :] + perturbations[None]
        batch[:, :, 18:] = np.clip(batch[:, :, 18:], -1, 1)
        denominators = (batch[:, :width] - batch[:, width:]).diagonal(axis1=1, axis2=2)
        initial = (batch[:, :, :18] * self.scale).reshape(-1, 18)
        controls = np.repeat(batch[:, :, 18:].reshape(-1, 1, 6), 5, axis=1)
        following, _ = rollout(self.model, self.data, initial, controls)
        following = following[:, -1].reshape(n, 2 * width, 18) / self.scale
        derivatives = ((following[:, :width] - following[:, width:]) / denominators[:, :, None]).transpose(0, 2, 1)
        self.timing['derivatives'] += time.perf_counter() - before
        return derivatives[:, :, :18], derivatives[:, :, 18:]

    @staticmethod
    def box_step(hessian, gradient, lower, upper):
        # Six-variable convex box QP. Coordinate descent supplies a feasible
        # active set, then its free coordinates get the exact Newton solution.
        value = np.clip(-np.linalg.solve(hessian, gradient), lower, upper)
        for _ in range(30):
            previous = value.copy()
            for i in range(6):
                value[i] = np.clip(value[i] - (hessian[i] @ value + gradient[i]) / hessian[i, i], lower[i], upper[i])
            if np.max(abs(value - previous)) < 1e-8:
                break
        residual = hessian @ value + gradient
        free = ((value > lower + 1e-7) & (value < upper - 1e-7)) | ((value <= lower + 1e-7) & (residual < 0)) | ((value >= upper - 1e-7) & (residual > 0))
        return value, free

    def backward(self, states, commands, a, b):
        before = time.perf_counter()
        difference = states[-1] - states[-1-self.period]
        difference[0] = 0
        difference[2] = (difference[2] + np.pi) % (2*np.pi) - np.pi
        metric = self.recurrence_weight * np.square(self.scale/self.recurrence_scale)
        metric[0] = 0
        gradient = metric * difference / self.scale
        vx = np.r_[gradient, -gradient]
        vx[0] -= self.scale[0] / self.dt
        curvature = np.diag(metric)
        vxx = np.block([[curvature, -curvature], [-curvature, curvature]])
        feedforward, gain = np.zeros_like(commands), np.zeros((len(commands), 6, 36))
        for t in reversed(range(len(commands))):
            augmented_a, augmented_b = np.zeros((36,36)), np.zeros((36,6))
            augmented_a[:18,:18], augmented_b[:18] = a[t], b[t]
            if t == len(commands)-self.period-1:
                augmented_a[18:,:18], augmented_b[18:] = a[t], b[t]
            else:
                augmented_a[18:,18:] = np.eye(18)
            qx = augmented_a.T @ vx
            qu = .2*commands[t] + augmented_b.T @ vx
            qxx = augmented_a.T @ vxx @ augmented_a
            quu = .2*np.eye(6) + augmented_b.T @ vxx @ augmented_b
            qux = augmented_b.T @ vxx @ augmented_a
            stable = quu + self.regularization*np.eye(6)
            k, free = self.box_step(stable, qu, -1-commands[t], 1-commands[t])
            feedback = np.zeros((6,36))
            if free.any():
                feedback[free] = -np.linalg.solve(stable[np.ix_(free,free)], qux[free])
            feedforward[t], gain[t] = k, feedback
            vx = qx + feedback.T @ qu + qux.T @ k + feedback.T @ quu @ k
            vxx = qxx + feedback.T @ qux + qux.T @ feedback + feedback.T @ quu @ feedback
            vxx = .5*(vxx+vxx.T)
        self.timing['backward'] += time.perf_counter()-before
        return feedforward, gain

    def forward(self, start, states, commands, feedforward, gain, alpha):
        before = time.perf_counter()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:], self.data.qvel[:] = start[:9], start[9:]
        path, tape = [start.copy()], []
        for t, old_command in enumerate(commands):
            physical_error = (path[-1] - states[t]) / self.scale
            capture = len(commands)-self.period
            anchor_error = ((path[capture] - states[capture])/self.scale
                            if t >= capture else np.zeros(18))
            error = np.r_[physical_error, anchor_error]
            command = np.clip(old_command + alpha * feedforward[t] + gain[t] @ error, -1, 1)
            self.data.ctrl[:] = command
            mujoco.mj_step(self.model, self.data, nstep=5)
            path.append(np.r_[self.data.qpos, self.data.qvel])
            tape.append(command)
        self.timing['forward'] += time.perf_counter() - before
        return np.asarray(path), np.asarray(tape)

    def plan(self, start, commands):
        # A shifted horizon is a new local optimization problem.
        self.regularization = .1
        states = self.open_loop(start, commands)
        initial = value = self.objective(states, commands)
        gain = np.zeros((len(commands), 6, 36))
        for iteration in range(self.iterations):
            a, b = self.linearize(states, commands)
            try:
                feedforward, proposed_gain = self.backward(states, commands, a, b)
            except np.linalg.LinAlgError:
                self.regularization *= 10
                continue
            accepted = False
            for backtrack in range(24):
                alpha = 0.5 ** backtrack
                path, tape = self.forward(start, states, commands, feedforward, proposed_gain, alpha)
                cost = self.objective(path, tape)
                if np.isfinite(cost) and cost < value - 1e-9:
                    states, commands, value, gain = path, tape, cost, proposed_gain
                    self.regularization = max(.01, self.regularization / 2)
                    accepted = True
                    break
            self.ledger.append(dict(iteration=iteration, cost=float(value), accepted=accepted,
                                    regularization=self.regularization,
                                    terminal_com_vx=self.com_velocity(states[-1])))
            if not accepted:
                self.regularization *= 10
                if self.regularization > 1e6:
                    break
        return states, commands, gain, float(initial), float(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--horizon', type=int, default=24)
    parser.add_argument('--period', type=int, default=12)
    parser.add_argument('--recurrence-weight', type=float, default=1000)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--replans', type=int, default=6)
    parser.add_argument('--execute', type=int, default=8)
    parser.add_argument('--seed', type=int, default=617024)
    parser.add_argument('--start', choices=['reset', 'orbit', 'lift20'], default='orbit')
    parser.add_argument('--orbit', type=Path, default=Path('benchmarks/weight_programming_sol61/native_cycle_confirm_accepted_v1.json'))
    args = parser.parse_args()
    env = gymnasium.make('HalfCheetah-v4')
    raw, _ = env.reset(seed=args.seed)
    base = env.unwrapped
    planner = Planner(base.model, args.horizon, args.iterations)
    if not 0 < args.period < args.horizon or args.execute >= args.horizon-args.period:
        raise ValueError('Need an uncaptured anchor while executing the plan prefix')
    planner.period = args.period
    planner.recurrence_weight = args.recurrence_weight
    planner.recurrence_scale = np.r_[1., .1, .3, np.full(6,.6), 3.,2.,6.,np.full(6,15.)]
    tape, trace, plans = np.zeros((args.horizon, 6)), [], []
    if args.start != 'reset':
        orbit = json.loads(args.orbit.read_text())['realized']
        physical = np.asarray(orbit['physics'][0])
        base.data.qpos[:], base.data.qvel[:] = physical[1:10], physical[10:19]
        if args.start == 'lift20':
            mujoco.mj_forward(base.model, base.data)
            inertia = np.empty((base.model.nv, base.model.nv))
            mujoco.mj_fullM(base.model, inertia, base.data.qM)
            jacobians = []
            for contact in base.data.contact:
                if contact.geom1 != 0 and contact.geom2 != 0:
                    continue
                geom = contact.geom2 if contact.geom1 == 0 else contact.geom1
                jac = np.zeros((3, base.model.nv))
                mujoco.mj_jac(base.model, base.data, jac, None, contact.pos, int(base.model.geom_bodyid[geom]))
                jacobians.append(jac[[0, 2]])
            jac = np.concatenate(jacobians)
            metric = np.linalg.inv(inertia[3:, 3:])
            local = jac[:, 3:]
            lift = -metric @ local.T @ np.linalg.pinv(local @ metric @ local.T) @ jac[:, 0]
            increment = 20 - base.data.qvel[0]
            base.data.qvel[0] += increment
            base.data.qvel[3:] += increment * lift
        mujoco.mj_forward(base.model, base.data)
        original_tape = np.asarray(orbit['tape'])
        tape = original_tape[np.arange(args.horizon) % len(original_tape)].copy()
    before = time.perf_counter()
    for replan in range(args.replans):
        start = np.r_[base.data.qpos, base.data.qvel]
        tick = time.perf_counter()
        states, tape, gain, old_cost, cost = planner.plan(start, tape)
        solve_ms = (time.perf_counter() - tick) * 1000
        for t in range(args.execute):
            current = np.r_[base.data.qpos, base.data.qvel]
            command = np.clip(tape[t] + gain[t,:,:18] @ ((current - states[t]) / planner.scale), -1, 1)
            raw, reward, term, trunc, _ = env.step(command)
            actual = np.r_[base.data.qpos, base.data.qvel]
            trace.append(dict(step=len(trace), reward=float(reward), raw=raw.tolist(),
                              com_vx=planner.com_velocity(actual), action=command.tolist(),
                              forecast_rms=float(np.sqrt(np.square((actual - states[t + 1]) / planner.scale).mean()))))
            if term or trunc:
                raise RuntimeError('Unexpected diagnostic episode boundary')
        plans.append(dict(index=replan, solve_ms=solve_ms, old_cost=old_cost, cost=cost,
                          recurrence_rms=float(np.sqrt(np.square(planner.recurrence(states)).mean())),
                          cycle_turns=float((states[-1,2]-states[-1-planner.period,2])/(2*np.pi)),
                          terminal_com_vx=planner.com_velocity(states[-1]),
                          planned_states=states.tolist(), planned_tape=tape.tolist(), planned_gain=gain.tolist()))
        print('replan',replan,'ms',round(solve_ms,1),'cost',round(old_cost,2),round(cost,2),
              'actual_com_vx',round(trace[-1]['com_vx'],3),'planned_com_vx',round(plans[-1]['terminal_com_vx'],3),flush=True)
        # Continue the accepted trajectory through its own terminal-cycle
        # feedback. The end defect must be corrected before shifting a horizon;
        # a bare repeated torque tape magnifies it along unstable contact modes.
        terminal_data = planner.data
        terminal_data.qpos[:], terminal_data.qvel[:] = states[-1,:9], states[-1,9:]
        mujoco.mj_forward(base.model, terminal_data)
        tail = []
        for offset in range(args.execute):
            phase = args.horizon-args.period+offset
            current = np.r_[terminal_data.qpos, terminal_data.qvel]
            correction = gain[phase,:,:18] @ ((current-states[phase])/planner.scale)
            command = np.clip(tape[phase]+correction, -1,1)
            tail.append(command)
            terminal_data.ctrl[:] = command
            mujoco.mj_step(base.model, terminal_data, nstep=5)
        tail = np.asarray(tail)
        tape = np.vstack((tape[args.execute:], tail))
    report = dict(protocol=f'{args.start} acquisition diagnostic, not full-episode score', seed=args.seed,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  arguments=vars(args) | {'output': str(args.output), 'orbit': str(args.orbit)},
                  total_ms=(time.perf_counter()-before)*1000, timing=planner.timing,
                  return_so_far=float(sum(row['reward'] for row in trace)), trace=trace, plans=plans, iterations=planner.ledger)
    env.close()
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print('return_so_far',report['return_so_far'],'total_ms',report['total_ms'],flush=True)


if __name__ == '__main__':
    main()
