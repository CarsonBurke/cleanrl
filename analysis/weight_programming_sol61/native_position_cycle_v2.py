"""Project held torques out of a bounded position-only native closure step.

For fixed positions, each normalized motor-force residual is minimized by the
clipped mean inverse motor force over its five held substeps. Only positions
remain unknown. The projected Jacobian removes the group mean for interior
torques; saturated means have zero torque derivative. Exact native replay of
the force calculation controls nonlinear backtracking. No gait is claimed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr

from analysis.weight_programming_sol61.native_position_cycle_v1 import Cycle, BudgetExpired, Q_SCALE


class ProjectedCycle(Cycle):
    def projected_residual(self,point):
        q=self.q+point.reshape(self.n,9)*Q_SCALE
        velocity,acceleration,corrected,_=self.derivatives(q)
        inverse=[]
        for i in range(self.n):
            self.check();inverse.append(self.full_inverse(q[i],velocity[i],corrected[i]))
        raw=np.asarray(inverse)/self.scale
        means=raw[:,3:].reshape(-1,5,6).mean(1)
        u=np.clip(means,-1,1)
        result=raw.copy();result[:,3:]-=np.repeat(u,5,axis=0)
        self.calls+=1
        info=dict(mean_raw_action=means,action=u,interior=abs(means)<1,
                  boundary_margin=float(abs(abs(means)-1).min()),
                  boundary_groups=np.argwhere(abs(abs(means)-1)<1e-7).tolist())
        return result.ravel(),info

    def projected_jacobian(self,point,projection):
        full=np.r_[point,np.zeros(self.u.size)]
        raw=super().jacobian(full)[:,:self.n*9].toarray()
        projected=raw.copy().reshape(self.n,9,self.n*9)
        motor=projected[:,3:,:].reshape(self.n//5,5,6,self.n*9)
        mean=raw.reshape(self.n,9,self.n*9)[:,3:,:].reshape(self.n//5,5,6,self.n*9).mean(1)
        motor-=projection['interior'][:,None,:,None]*mean[:,None,:,:]
        return sparse.csr_matrix(projected.reshape(self.n*9,self.n*9)),mean


def summarize(cycle,residual,projection):
    physical=residual.reshape(cycle.n,9)*cycle.scale
    return dict(normalized_force_rms=float(np.sqrt(np.mean(residual**2))),
                root_force_rms=np.sqrt(np.mean(physical[:,:3]**2,axis=0)).tolist(),
                motor_force_rms=np.sqrt(np.mean(physical[:,3:]**2,axis=0)).tolist(),
                maximum_held_action=float(abs(projection['action']).max()),
                saturated_held_fraction=float(np.mean(abs(projection['mean_raw_action'])>=1)),
                interior_held_groups=int(projection['interior'].sum()),
                mean_boundary_margin=projection['boundary_margin'],boundary_groups=projection['boundary_groups'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/native_position_cycle_v2.npz'))
    parser.add_argument('--budget-ms',type=float,default=250.)
    args=parser.parse_args()
    if not 0<args.budget_ms<=250:raise ValueError('Native calculation wall budget must be in (0,250]ms')
    root=Path('benchmarks/weight_programming_sol61');source_path=root/'native_position_cycle_v1.npz'
    source=np.load(source_path);previous=json.loads((root/'native_position_cycle_v1.json').read_text())
    position=source['q'];env=gymnasium.make('HalfCheetah-v4');model=env.unwrapped.model
    before=time.perf_counter();deadline=before+args.budget_ms/1000
    cycle=ProjectedCycle(model,position,np.zeros((len(position[:-1])//5,6)),previous['pitch_winding'],deadline)
    point=np.zeros(cycle.n*9);residual=None;projection=None
    report=dict(protocol='bounded native position-only closure with exact held-torque projection; not a validated gait',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                native_inverse_source_sha256=hashlib.sha256(Path('analysis/weight_programming_sol61/native_position_cycle_v1.py').read_bytes()).hexdigest(),
                input_artifact_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                comparison_v1_normalized_force_rms=previous['final']['normalized_force_rms'],
                free_q_unknowns=cycle.n*9-1,eliminated_held_torques=cycle.u.size,q_priors_or_bounds=False,
                mean_horizontal_speed=cycle.wrap[0]/(cycle.n*cycle.dt),budget_ms=args.budget_ms,steps=[],
                blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    try:
        residual,projection=cycle.projected_residual(point)
        report['initial_projected']=summarize(cycle,residual,projection)
        report['skip_maximum_force_error']=cycle.verify_skip(np.r_[point,np.zeros(cycle.u.size)])
        if report['skip_maximum_force_error']>1e-7:
            report['status']='cache_skip_failed';return
        damping=1e-3
        for iteration in range(4):
            cycle.check(.045);tick=time.perf_counter()
            jacobian,mean_jacobian=cycle.projected_jacobian(point,projection)
            row=dict(index=iteration,jacobian_ms=(time.perf_counter()-tick)*1000,
                     initial=summarize(cycle,residual,projection),checks=[])
            report['steps'].append(row)
            if iteration==0:
                direction=np.random.default_rng(61).normal(size=len(point));direction[0]=0;direction/=np.linalg.norm(direction)
                mean_derivative=mean_jacobian@direction
                margin=abs(abs(projection['mean_raw_action'])-1)
                allowable=.1*float(np.min(margin/np.maximum(abs(mean_derivative),1e-12)))
                epsilon=min(1e-7,allowable)
                row['boundary_aware_derivative_check']=dict(step=epsilon,mean_boundary_margin=projection['boundary_margin'],
                                                          boundary_groups=projection['boundary_groups'])
                if epsilon<1e-10:
                    report['status']='mean_bound_nondifferentiability_no_newton_claim';break
                plus,plus_info=cycle.projected_residual(point+epsilon*direction)
                minus,minus_info=cycle.projected_residual(point-epsilon*direction)
                actual=(plus-minus)/(2*epsilon);predicted=jacobian@direction
                error=float(np.linalg.norm(actual-predicted)/max(np.linalg.norm(actual),1e-12))
                crossed=int(np.sum(plus_info['interior']!=minus_info['interior']))
                row['boundary_aware_derivative_check'].update(relative_error=error,mean_active_set_crossings=crossed)
                if crossed or error>1e-3:
                    report['status']='projected_derivative_locality_failed';break
            free=np.arange(1,len(point));j=jacobian[:,free]
            norm=np.sqrt(np.asarray(j.power(2).sum(0))).ravel();norm=np.maximum(norm,1e-6)
            matrix=j@sparse.diags(1/norm)
            cycle.check(.02);tick=time.perf_counter()
            linear=lsmr(matrix,-residual,damp=np.sqrt(damping),atol=1e-8,btol=1e-8,maxiter=200)
            change=np.zeros_like(point);change[free]=linear[0]/norm
            row['linear_solve']=dict(native_ms=(time.perf_counter()-tick)*1000,stop_code=linear[1],iterations=linear[2],
                                    residual_norm=float(linear[3]),normal_residual_norm=float(linear[4]),condition_estimate=float(linear[6]))
            old=.5*float(residual@residual);mapped=jacobian@change;gradient=residual@mapped
            accepted=False
            for backtrack in range(10):
                cycle.check(.006);alpha=.5**backtrack
                candidate=point+alpha*change;following,following_info=cycle.projected_residual(candidate)
                cost=.5*float(following@following)
                predicted=-alpha*float(gradient)-.5*alpha**2*float(mapped@mapped)
                row['checks'].append(dict(alpha=alpha,cost=cost,**summarize(cycle,following,following_info)))
                if cost<old-1e-9:
                    ratio=(old-cost)/max(predicted,1e-12)
                    point,residual,projection=candidate,following,following_info
                    damping*=.3 if ratio>.75 else (3. if ratio<.1 else 1.)
                    row.update(accepted=True,actual_to_predicted_reduction=ratio,relative_lm_damping=damping)
                    accepted=True;break
            row['solve_and_backtracking_ms']=(time.perf_counter()-tick)*1000
            print('step',iteration,'accepted',accepted,'force_rms',np.sqrt(np.mean(residual**2)),flush=True)
            if not accepted:
                report['status']='nonlinear_backtracking_failed';break
        else:report['status']='bounded_four_step_partial_cycle'
    except BudgetExpired:
        report['status']='wall_budget_partial_cycle'
    finally:
        if residual is not None:report['final']=summarize(cycle,residual,projection)
        q=cycle.q+point.reshape(cycle.n,9)*Q_SCALE;v,a,_,_=cycle.derivatives(q)
        previous_q=np.roll(q,1,axis=0);previous_q[0]-=cycle.wrap
        report['implicit_kinematic_residual_max']=float(abs(q-previous_q-cycle.dt*v).max())
        np.savez_compressed(args.artifact,q=np.vstack((q,q[0]+cycle.wrap)),v=np.vstack((v,v[0])),
                            u=projection['action'] if projection is not None else cycle.u,a=a,point=point,
                            projected_force_residual=residual if residual is not None else np.array([]))
        report['artifact']=str(args.artifact);report['artifact_sha256']=hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        report['native_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n');env.close()
        print('native_ms',report['native_ms'],'status',report['status'])


if __name__=='__main__':main()
