"""Bounded native closure with exact linearized whole-cycle momentum balance.

All poses and bounded held torques remain free. Backward Euler eliminates
velocities. Net physical COM momentum change is redundant at exact periodic
native closure; its equality targets accumulated discrete momentum drift while reducing
local joint defects. It does not guarantee zero external contact impulse. A Schur box QP enforces its linearization, with
an exact-penalty merit line search accepting only actual native improvement.
Partial collocation progress is neither a forward gait nor a reset return.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import numpy as np
from mujoco.rollout import rollout
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import lsq_linear

from analysis.weight_programming_sol61.native_forward_closure_v2 import ForwardCycle, metrics
from analysis.weight_programming_sol61.native_modal_closure_v1 import temporal_basis
from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry
from analysis.weight_programming_sol61.native_position_cycle_v1 import BudgetExpired, Q_SCALE
from analysis.weight_programming_sol61.native_stance_slip_audit_v1 import audit


class MomentumCycle(ForwardCycle):
    def __init__(self, *args):
        super().__init__(*args)
        self.geometry = PlanarGeometry(self.model)
        self.mass = float(self.model.body_mass.sum())
        self.momentum_scale = self.mass * np.linalg.norm(self.model.opt.gravity) * self.n * self.dt

    def advance_full(self, state, action):
        following, _ = rollout(self.model, self.data, np.ascontiguousarray(state),
                               np.ascontiguousarray(action[:, None, :]))
        return following.reshape(len(state), -1, 18)[:, -1]

    def momentum(self, states):
        jac = self.geometry.total_com(states[:, :9], order=1).jacobian
        return self.mass * np.einsum('bij,bj->bi', jac[:, [0, 2]], states[:, 9:])

    def evaluate(self, point):
        self.check()
        q, v, u, target = self.unpack(point)
        state = np.column_stack((q, v))
        following = self.advance_full(state, np.repeat(u, 5, axis=0))
        residual = ((following[:, :9]-target)/Q_SCALE).ravel()
        momentum = (self.momentum(following)-self.momentum(state)).sum(axis=0)/self.momentum_scale
        return residual, momentum

    def derivatives(self, point):
        self.check(.04)
        q, v, u, _ = self.unpack(point)
        physical = np.column_stack((q, v, np.repeat(u, 5, axis=0)))
        batch = physical[:, None] + 1e-6*np.r_[np.eye(24), -np.eye(24)][None]
        batch[:, :, 18:] = np.clip(batch[:, :, 18:], -1., 1.)
        denominator = (batch[:, :24]-batch[:, 24:]).diagonal(axis1=1, axis2=2)
        states = batch[:, :, :18].reshape(-1, 18)
        following = self.advance_full(states, batch[:, :, 18:].reshape(-1, 6))
        momentum = ((self.momentum(following)-self.momentum(states))/self.momentum_scale).reshape(self.n, 48, 2)
        following = following[:, :9].reshape(self.n, 48, 9)
        derivative = ((following[:, :24]-following[:, 24:])/denominator[:, :, None]).transpose(0, 2, 1)
        md = ((momentum[:, :24]-momentum[:, 24:])/denominator[:, :, None]).transpose(0, 2, 1)
        j = np.zeros((self.n*9, len(point)))
        e = np.zeros((2, len(point)))
        for i in range(self.n):
            rows = slice(i*9, (i+1)*9)
            aq, av, b = derivative[i, :, :9], derivative[i, :, 9:18], derivative[i, :, 18:]
            mq, mv, mb = md[i, :, :9], md[i, :, 9:18], md[i, :, 18:]
            for phase, block in ((i, aq+av/self.dt), ((i-1)%self.n, -av/self.dt), ((i+1)%self.n, -np.eye(9))):
                j[rows, phase*9:(phase+1)*9] += block*Q_SCALE[None]/Q_SCALE[:, None]
            for phase, block in ((i, mq+mv/self.dt), ((i-1)%self.n, -mv/self.dt)):
                e[:, phase*9:(phase+1)*9] += block*Q_SCALE[None]
            offset = self.n*9+(i//5)*6
            j[rows, offset:offset+6] = b/Q_SCALE[:, None]
            e[:, offset:offset+6] += mb
        return j, e


def equality_step(j, r, e, c, basis, u, damping):
    nq = len(basis)
    j = np.column_stack((j[:, :nq]@basis, j[:, nq:]))
    e = np.column_stack((e[:, :nq]@basis, e[:, nq:]))
    norm = np.maximum(np.linalg.norm(j, axis=0), 1e-10)
    j, e = j/norm, e/norm
    h, g = j.T@j, j.T@r
    h.flat[::len(h)+1] += damping
    split = basis.shape[1]
    eq, eu = e[:, :split], e[:, split:]
    factor = cho_factor(h[:split, :split], lower=True, check_finite=False)
    solved = cho_solve(factor, np.column_stack((g[:split], h[:split, split:], eq.T)), check_finite=False)
    ig, ih, ie = solved[:, 0], solved[:, 1:-2], solved[:, -2:]
    w = eq@ie
    c0, d = c-eq@ig, eu-eq@ih
    wi_c, wi_d = np.linalg.solve(w, c0), np.linalg.solve(w, d)
    s = h[split:, split:]-h[split:, :split]@ih + d.T@wi_d
    s = (s+s.T)*.5
    reduced_g = g[split:]-h[split:, :split]@ig+d.T@wi_c
    root = np.linalg.cholesky(s)
    target = solve_triangular(root, -reduced_g, lower=True, check_finite=False)
    lower, upper = (-1-u.ravel())*norm[split:], (1-u.ravel())*norm[split:]
    answer = lsq_linear(root.T, target, bounds=(lower, upper), method='bvls', tol=1e-11, max_iter=100)
    zu = np.clip(answer.x, lower, upper)
    dual = np.linalg.solve(w, c0+d@zu)
    zq = -ig-ih@zu-ie@dual
    z = np.r_[zq, zu]
    gradient = h@z+g+e.T@dual
    projected = zu-np.clip(zu-gradient[split:], lower, upper)
    kkt = max(float(abs(gradient[:split]).max()), float(abs(projected).max()))/max(1., float(abs(g).max()), float(abs(e.T@dual).max()))
    equality = float(abs(c+e@z).max())
    if kkt > 1e-8 or equality > 1e-8:
        raise np.linalg.LinAlgError(f'Equality box QP failed: KKT={kkt}, constraint={equality}')
    delta = np.r_[basis@(zq/norm[:split]), zu/norm[split:]]
    return delta, dual, dict(relative_kkt=kkt, linear_equality_max=equality, dual=dual.tolist(),
                            dual_schur_condition=float(np.linalg.cond(w)), bvls_iterations=answer.nit, bvls_status=answer.status)


def summary(cycle, point, residual, momentum):
    return dict(**metrics(cycle, point, residual), normalized_momentum=momentum.tolist(),
                momentum_norm=float(np.linalg.norm(momentum)),
                discrete_momentum_rate_xz=(momentum*cycle.mass*np.linalg.norm(cycle.model.opt.gravity)).tolist())


def main():
    root = Path('benchmarks/weight_programming_sol61')
    source = root/'native_stance_warp_closure_v2.npz'
    output = root/'native_momentum_closure_v1.json'
    saved = np.load(source)
    env = gymnasium.make('HalfCheetah-v4')
    before = time.perf_counter()
    cycle = MomentumCycle(env.unwrapped.model, saved['q'], saved['u'], before+.235)
    point = np.zeros(cycle.n*9+cycle.u.size)
    r = c = None
    report = dict(protocol='Native collocation with exact linearized global momentum equality; not a gait or reset return',
                  source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), budget_ms=250,
                  free_q=True, pose_priors=False, held_torque_variables=int(cycle.u.size),
                  momentum_normalization='sum physical COM momentum change / (m g period)', steps=[],
                  blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    damping = .0531441
    diagnostics = {}
    try:
        r, c = cycle.evaluate(point)
        report['initial'] = summary(cycle, point, r, c)
        basis = temporal_basis(cycle.n)
        penalty = 1.
        for index in range(4):
            cycle.check(.06)
            tick = time.perf_counter()
            j, e = cycle.derivatives(point)
            u = cycle.unpack(point)[2]
            delta, dual, qp = equality_step(j, r, e, c, basis, u, damping)
            jr, ec = j@delta, e@delta
            diagnostics = dict(last_delta=delta, last_jdelta=jr, last_momentum_jdelta=ec, last_momentum_jacobian=e)
            row = dict(index=index, damping=damping, qp=qp, checks=[])
            report['steps'].append(row)
            eps = min(1e-5, 1e-7/max(float(abs(delta[:cycle.n*9].reshape(-1,9)*Q_SCALE).max()), 1e-12))
            rt, ct = cycle.evaluate(point+eps*delta)
            row['directional_position_relative_error'] = float(np.linalg.norm((rt-r)/eps-jr)/max(np.linalg.norm(jr),1e-12))
            row['directional_momentum_relative_error'] = float(np.linalg.norm((ct-c)/eps-ec)/max(np.linalg.norm(ec),1e-12))
            row['directional_momentum_absolute_error'] = ((ct-c)/eps-ec).tolist()
            if max(row['directional_position_relative_error'], row['directional_momentum_relative_error']) > .01:
                report['status'] = 'native_directional_check_failed'
                break
            penalty = max(penalty, 1.5*float(abs(dual).max()))
            row['exact_penalty'] = penalty
            cost = .5*float(r@r)
            merit = cost+penalty*float(abs(c).sum())
            slope = float(r@jr)-penalty*float(abs(c).sum())
            row['merit_directional_slope'] = slope
            if slope >= 0:
                report['status'] = 'non_descent_equality_direction'
                break
            for backtrack in range(25):
                cycle.check(.008)
                alpha = .5**backtrack
                candidate = point+alpha*delta
                rt, ct = cycle.evaluate(candidate)
                next_cost = .5*float(rt@rt)
                next_merit = next_cost+penalty*float(abs(ct).sum())
                row['checks'].append(dict(alpha=alpha, position_cost_reduction=cost-next_cost,
                    merit_reduction=merit-next_merit, predicted_linear_momentum=(c+alpha*ec).tolist(),
                    **summary(cycle, candidate, rt, ct)))
                if next_merit <= merit+1e-4*alpha*slope:
                    point, r, c = candidate, rt, ct
                    damping *= 10 if alpha < .25 else .3
                    row['accepted_alpha'] = alpha
                    break
            else:
                report['status'] = 'no_native_merit_descent'
                break
            row['native_ms'] = (time.perf_counter()-tick)*1000
        else:
            report['status'] = 'bounded_steps_complete'
    except BudgetExpired:
        report['status'] = 'wall_budget_partial_calculation'
    finally:
        q, v, u, _ = cycle.unpack(point)
        closedq, closedv = np.vstack((q, q[0]+cycle.wrap)), np.vstack((v,v[0]))
        if r is not None:
            report['final'] = summary(cycle, point, r, c)
            try:
                contact = audit(cycle.model, closedq, closedv, u, before+.245)
                report['final_contact_audit'] = contact
                report['discrete_vs_force_caveat'] = ('The finite Euler step does not conserve physical COM momentum exactly. '
                    'Its momentum rate includes integration drift and differs from native external contact force. '
                    'The momentum equality is redundant at exact cyclic state closure, but is not by itself an external-impulse guarantee.')
            except TimeoutError:
                report['final_contact_audit'] = 'remaining_budget_exhausted'
        report['native_ms'] = (time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'), q=closedq, v=closedv, u=u, point=point,
                            next_position_residual=r, momentum_residual=c, **diagnostics)
        report['artifact_sha256'] = hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('final_contact_audit','steps')},indent=2))
        env.close()


if __name__ == '__main__':
    main()
