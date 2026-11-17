"""Native next-position closure with an explicit integer torso-winding seam.

Neighboring poses determine exact backward-Euler velocities. Native one-step
rollouts determine the achieved next poses, including contact and implicit
damping. This changes the inverse-force trust metric without changing the
zero-defect dynamics. Held torques remain independent bounded unknowns; a
Schur complement eliminates pose steps before an exact small box QP. A complete
temporal basis changes conditioning, never the allowable pose space.
Partial collocation descent is not an uninterrupted gait or reset return.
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
from mujoco.rollout import rollout
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import lsq_linear

from analysis.weight_programming_sol61.native_modal_closure_v1 import temporal_basis
from analysis.weight_programming_sol61.native_position_cycle_v1 import BudgetExpired, Cycle, Q_SCALE


class ForwardCycle:
    def __init__(self, model, q, u, deadline):
        if model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER:
            raise ValueError("Position elimination requires the native Euler integrator")
        self.model, self.data = model, mujoco.MjData(model)
        self.q, self.u = q[:-1].copy(), u.copy()
        self.n = len(self.q)
        self.wrap = q[-1]-q[0]
        winding = int(np.rint(self.wrap[2]/(2*np.pi)))
        expected = np.zeros(9)
        expected[0], expected[2] = self.wrap[0], 2*np.pi*winding
        if np.max(abs(self.wrap-expected)) > 1e-10:
            raise ValueError("Require translation and integer torso winding; all other coordinates must close")
        self.winding = winding
        self.dt = model.opt.timestep
        self.deadline = deadline

    def check(self, reserve=0.):
        if time.perf_counter()+reserve >= self.deadline:
            raise BudgetExpired

    def unpack(self, point):
        q = self.q+point[:self.n*9].reshape(-1, 9)*Q_SCALE
        u = self.u+point[self.n*9:].reshape(-1, 6)
        prev, following = np.roll(q, 1, axis=0), np.roll(q, -1, axis=0)
        prev[0] -= self.wrap
        following[-1] += self.wrap
        v = (q-prev)/self.dt
        return q, v, u, following

    def advance(self, state, action):
        result, _ = rollout(self.model, self.data, np.ascontiguousarray(state),
                            np.ascontiguousarray(action[:, None, :]))
        # MuJoCo 2.3 squeezes singleton rollout dimensions, including nstep=1.
        return result.reshape(len(state), -1, 18)[:, -1, :9]

    def residual(self, point):
        self.check()
        q, v, u, target = self.unpack(point)
        achieved = self.advance(np.column_stack((q, v)), np.repeat(u, 5, axis=0))
        return ((achieved-target)/Q_SCALE).ravel()

    def jacobian(self, point):
        self.check(.03)
        q, v, u, _ = self.unpack(point)
        physical = np.column_stack((q, v, np.repeat(u, 5, axis=0)))
        eps = 1e-6
        perturb = np.r_[np.eye(24), -np.eye(24)]*eps
        batch = physical[:, None, :]+perturb[None]
        batch[:, :, 18:] = np.clip(batch[:, :, 18:], -1., 1.)
        denominator = (batch[:, :24]-batch[:, 24:]).diagonal(axis1=1, axis2=2)
        following = self.advance(batch[:, :, :18].reshape(-1, 18), batch[:, :, 18:].reshape(-1, 6))
        following = following.reshape(self.n, 48, 9)
        derivative = ((following[:, :24]-following[:, 24:])/denominator[:, :, None]).transpose(0, 2, 1)
        matrix = np.zeros((self.n*9, len(point)))
        for i in range(self.n):
            rows = slice(i*9, (i+1)*9)
            aq, av, b = derivative[i, :, :9], derivative[i, :, 9:18], derivative[i, :, 18:]
            for phase, block in ((i, aq+av/self.dt), ((i-1)%self.n, -av/self.dt),
                                 ((i+1)%self.n, -np.eye(9))):
                matrix[rows, phase*9:(phase+1)*9] += block*Q_SCALE[None]/Q_SCALE[:, None]
            offset = self.n*9+(i//5)*6
            matrix[rows, offset:offset+6] = b/Q_SCALE[:, None]
        return matrix


def step_qp(jacobian, residual, q_basis, u, damping):
    nq = len(q_basis)
    j = np.column_stack((jacobian[:, :nq]@q_basis, jacobian[:, nq:]))
    norm = np.maximum(np.linalg.norm(j, axis=0), 1e-10)
    j /= norm
    h, g = j.T@j, j.T@residual
    h.flat[::len(h)+1] += damping
    split = q_basis.shape[1]
    factor = cho_factor(h[:split, :split], lower=True, check_finite=False)
    solved = cho_solve(factor, np.column_stack((g[:split], h[:split, split:])), check_finite=False)
    schur = h[split:, split:]-h[split:, :split]@solved[:, 1:]
    schur = (schur+schur.T)*.5
    reduced_g = g[split:]-h[split:, :split]@solved[:, 0]
    root = np.linalg.cholesky(schur)
    target = solve_triangular(root, -reduced_g, lower=True, check_finite=False)
    lower, upper = (-1-u.ravel())*norm[split:], (1-u.ravel())*norm[split:]
    answer = lsq_linear(root.T, target, bounds=(lower, upper), method="bvls", tol=1e-11, max_iter=100)
    zu = np.clip(answer.x, lower, upper)
    zq = -solved[:, 0]-solved[:, 1:]@zu
    z = np.r_[zq, zu]
    gradient = h@z+g
    projected = zu-np.clip(zu-gradient[split:], lower, upper)
    relative_kkt = max(float(abs(gradient[:split]).max()), float(abs(projected).max()))/max(1., float(abs(g).max()))
    if relative_kkt > 1e-8:
        raise np.linalg.LinAlgError(f"Bounded global step failed KKT: {relative_kkt}")
    delta = np.r_[q_basis@(zq/norm[:split]), zu/norm[split:]]
    return delta, dict(relative_kkt=relative_kkt, iterations=answer.nit, status=answer.status)


def metrics(cycle, point, residual):
    error = residual.reshape(-1, 9)*Q_SCALE
    q, v, u, _ = cycle.unpack(point)
    return dict(normalized_next_position_rms=float(np.sqrt(np.mean(residual**2))),
                physical_coordinate_rms=np.sqrt(np.mean(error**2, axis=0)).tolist(),
                max_action=float(abs(u).max()), saturation_fraction=float(np.mean(abs(u)>1-1e-8)),
                mean_speed=float(cycle.wrap[0]/(cycle.n*cycle.dt)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--budget-ms", type=float, default=250.)
    parser.add_argument("--damping", type=float, default=.3)
    parser.add_argument("--iterations", type=int, default=12)
    args = parser.parse_args()
    if not 50 <= args.budget_ms <= 250 or args.damping <= 0 or not 1 <= args.iterations <= 12:
        raise ValueError("Native calculation budget must be 50..250ms")
    saved = np.load(args.source)
    env = gymnasium.make("HalfCheetah-v4")
    before = time.perf_counter()
    cycle = ForwardCycle(env.unwrapped.model, saved['q'], saved['u'], before+(args.budget_ms-8)/1000)
    point = np.zeros(cycle.n*9+cycle.u.size)
    residual = None
    report = dict(protocol="Bounded native next-position collocation; not a forward gait or benchmark",
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source=str(args.source), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  budget_ms=args.budget_ms, pitch_winding=cycle.winding, q_priors_or_bounds=False, initial_damping=args.damping, max_iterations=args.iterations, steps=[],
                  blas_environment={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    try:
        # Independent source trajectory validates the native one-step protocol.
        source = json.loads(Path('benchmarks/weight_programming_sol61/native_gravity_cadence_v1.json').read_text())['audits'][0]
        tape = np.asarray(json.loads(Path('benchmarks/weight_programming_sol61/native_cycle_confirm_accepted_v1.json').read_text())['realized']['tape'])
        q, v = np.asarray(source['q']), np.asarray(source['v'])
        actual = cycle.advance(np.column_stack((q[:-1], v[:-1])), np.repeat(tape, 5, axis=0))
        report['positive_control_max_position_error'] = float(abs(actual-q[1:]).max())
        if report['positive_control_max_position_error'] > 1e-7:
            report['status'] = 'native_one_step_positive_control_failed'
            return
        residual = cycle.residual(point)
        report['initial'] = metrics(cycle, point, residual)
        basis = temporal_basis(cycle.n)
        damping = args.damping
        for iteration in range(args.iterations):
            cycle.check(.05)
            tick = time.perf_counter()
            jacobian = cycle.jacobian(point)
            _, _, u, _ = cycle.unpack(point)
            delta, qp = step_qp(jacobian, residual, basis, u, damping)
            mapped = jacobian@delta
            row = dict(index=iteration, damping=damping, qp=qp, checks=[])
            report['steps'].append(row)
            eps = min(1e-5, 1e-7/max(float(abs(delta[:cycle.n*9].reshape(-1, 9)*Q_SCALE).max()), 1e-12))
            following = cycle.residual(point+eps*delta)
            actual = (following-residual)/eps
            row['directional_relative_error'] = float(np.linalg.norm(actual-mapped)/max(np.linalg.norm(actual), 1e-12))
            if row['directional_relative_error'] > 1e-2:
                report['status'] = 'native_jacobian_locality_failed'
                break
            cost = .5*float(residual@residual)
            for backtrack in range(25):
                cycle.check(.007)
                alpha = .5**backtrack
                candidate = point+alpha*delta
                following = cycle.residual(candidate)
                new = .5*float(following@following)
                row['checks'].append(dict(alpha=alpha, actual_reduction=cost-new,
                    predicted_reduction=-alpha*float(residual@mapped)-.5*alpha**2*float(mapped@mapped),
                    **metrics(cycle, candidate, following)))
                if new < cost-1e-20:
                    point, residual = candidate, following
                    damping *= 10 if alpha < .25 else .3
                    row['accepted_alpha'] = alpha
                    break
            else:
                report['status'] = 'no_native_descent'
                break
            row['native_ms'] = (time.perf_counter()-tick)*1000
        else:
            report['status'] = 'bounded_native_continuation_steps'
    except BudgetExpired:
        report['status'] = 'wall_budget_partial_calculation'
    finally:
        q, v, u, _ = cycle.unpack(point)
        artifact = args.output.with_suffix('.npz')
        np.savez_compressed(artifact, q=np.vstack((q, q[0]+cycle.wrap)), v=np.vstack((v, v[0])),
                            u=u, point=point, next_position_residual=residual if residual is not None else np.array([]))
        if residual is not None:
            report['final'] = metrics(cycle, point, residual)
            audit = Cycle(env.unwrapped.model, np.vstack((q, q[0]+cycle.wrap)), u, cycle.winding,
                          before+args.budget_ms/1000)
            try:
                forces = audit.residual(np.zeros(cycle.n*9+u.size)).reshape(-1, 9)
                report['final']['normalized_inverse_force_rms'] = float(np.sqrt(np.mean(forces**2)))
                report['final']['root_inverse_force_rms'] = np.sqrt(np.mean((forces[:, :3]*audit.scale[:3])**2, axis=0)).tolist()
            except BudgetExpired:
                report['final']['inverse_force_audit'] = 'remaining_wall_budget_exhausted'
        report['artifact_sha256'] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        report['native_ms'] = (time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report, indent=2)+'\n')
        env.close()
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
