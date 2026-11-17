"""Continue native projected force closure within one finite CPU wall budget.

Start from the saved v2 endpoint, with no geometry regeneration or pose priors.
All phase positions remain free, held torques are projected exactly, and Euler
kinematics remain algebraically exact. Tiny native directional checks and
contact/torque active-set diagnostics distinguish model locality failures from
ordinary finite-step rejection. No orbit or benchmark performance is claimed.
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
from scipy import sparse
from scipy.sparse.linalg import lsmr

from analysis.weight_programming_sol61.native_position_cycle_v1 import BudgetExpired,Q_SCALE
from analysis.weight_programming_sol61.native_position_cycle_v2 import ProjectedCycle,summarize
from analysis.weight_programming_sol61.native_gravity_cadence_v1 import capsule


class ContactCycle(ProjectedCycle):
    def __init__(self,*args):
        super().__init__(*args);self.capture=False;self.observed=[]

    def full_inverse(self,q,v,a):
        result=super().full_inverse(q,v,a)
        if self.capture:
            forces={};force=np.empty(6)
            for index,contact in enumerate(self.data.contact):
                if 0 not in (contact.geom1,contact.geom2):continue
                mujoco.mj_contactForce(self.model,self.data,index,force)
                if force[0]<=1e-6:continue
                geom=contact.geom2 if contact.geom1==0 else contact.geom1
                name=self.model.geom(geom).name
                forces[name]=forces.get(name,0.)+float(force[0])
            gaps=[float(capsule(self.model,self.data,name)[1][2]) for name in ('bfoot','ffoot')]
            self.observed.append(dict(loaded=forces,foot_gaps=gaps))
        return result

    def projected_residual(self,point):
        self.observed=[];self.capture=True
        try:residual,info=super().projected_residual(point)
        finally:self.capture=False
        info['contacts']=self.observed
        return residual,info


def contacts(info):
    totals={}
    for row in info['contacts']:
        for name in row['loaded']:totals[name]=totals.get(name,0)+1
    return dict(native_inverse_loaded_counts=totals,
                minimum_foot_gaps=np.asarray([row['foot_gaps'] for row in info['contacts']]).min(0).tolist())


def changes(left,right):
    contact=[i for i,(a,b) in enumerate(zip(left['contacts'],right['contacts'])) if set(a['loaded'])!=set(b['loaded'])]
    torque=np.argwhere(left['interior']!=right['interior']).tolist()
    return dict(changed_loaded_contact_phases=contact,changed_torque_mean_groups=torque)


def audit_failed_direction(model,source,artifact,report):
    """Reproduce the saved failed linear proposal; probe without optimization."""
    before=time.perf_counter()
    cycle=ContactCycle(model,source['q'],np.zeros_like(source['u']),0,before+.075)
    saved=np.load(artifact);point=saved['point'];arrays={k:saved[k] for k in saved.files}
    residual,projection=cycle.projected_residual(point)
    failed=report['steps'][-1]
    damping=report['steps'][-2]['relative_lm_damping']
    jacobian,_=cycle.projected_jacobian(point,projection)
    free=np.arange(1,len(point));j=jacobian[:,free]
    norm=np.maximum(np.sqrt(np.asarray(j.power(2).sum(0))).ravel(),1e-6)
    linear=lsmr(j@sparse.diags(1/norm),-residual,damp=np.sqrt(damping),atol=1e-8,btol=1e-8,maxiter=200)
    change=np.zeros_like(point);change[free]=linear[0]/norm;mapped=jacobian@change
    dot=float(residual@mapped);quadratic=float(mapped@mapped);old=.5*float(residual@residual)
    force=residual.reshape(cycle.n,9)*cycle.scale
    result=dict(root_force_mean=force[:,:3].mean(0).tolist(),root_force_rms=np.sqrt(np.mean(force[:,:3]**2,axis=0)).tolist(),
                mean_native_inverse_normal_force=float(sum(sum(row['loaded'].values()) for row in projection['contacts'])/cycle.n),
                weight=float(model.body_mass.sum()*9.81),residual_dot_Jdelta=dot,
                Jdelta_norm_squared=quadratic,maximum_physical_delta_q=float(abs(change.reshape(cycle.n,9)*Q_SCALE).max()),
                maximum_physical_delta_by_coordinate=abs(change.reshape(cycle.n,9)*Q_SCALE).max(0).tolist(),
                reproduced_alpha1_predicted_reduction=-dot-.5*quadratic,
                saved_alpha1_predicted_reduction=failed['checks'][0]['predicted_reduction'],
                linear_normal_residual_norm=float(linear[4]),linear_iterations=linear[2],probes=[])
    fidelity=abs(result['reproduced_alpha1_predicted_reduction']-result['saved_alpha1_predicted_reduction'])
    result['proposal_reconstruction_predicted_reduction_error']=fidelity
    if fidelity>1e-6*max(abs(result['saved_alpha1_predicted_reduction']),1.):
        result['status']='proposal_reconstruction_differs_no_actual_direction_claim'
    else:
        for alpha in (failed['checks'][-1]['alpha'],1e-3,1e-4,1e-5,1e-6,1e-7):
            following,info=cycle.projected_residual(point+alpha*change);cost=.5*float(following@following)
            result['probes'].append(dict(alpha=alpha,predicted_reduction=-alpha*dot-.5*alpha**2*quadratic,
                                         actual_reduction=old-cost,**summarize(cycle,following,info),
                                         **contacts(info),**changes(projection,info)))
        result['status']='failed_proposal_probed_without_updating_cycle'
    arrays['failed_newton_direction']=change;arrays['failed_Jdelta']=mapped
    np.savez_compressed(artifact,**arrays)
    result['native_ms']=(time.perf_counter()-before)*1000
    report['failed_direction_audit']=result
    report['artifact_sha256']=hashlib.sha256(Path(artifact).read_bytes()).hexdigest()
    report['direction_audit_code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/native_position_cycle_v3.npz'))
    parser.add_argument('--budget-ms',type=float,default=250.)
    parser.add_argument('--audit-failed-direction',action='store_true',help='Probe the saved failed proposal without accepting new cycle steps')
    args=parser.parse_args()
    if not 0<args.budget_ms<=250:raise ValueError('One native calculation must fit a wall budget in (0,250]ms')
    root=Path('benchmarks/weight_programming_sol61');source_path=root/'native_position_cycle_v2.npz'
    source=np.load(source_path);previous=json.loads((root/'native_position_cycle_v2.json').read_text())
    env=gymnasium.make('HalfCheetah-v4');model=env.unwrapped.model
    if args.audit_failed_direction:
        report=json.loads(args.output.read_text())
        try:result=audit_failed_direction(model,source,args.artifact,report)
        finally:
            args.output.write_text(json.dumps(report,indent=2)+'\n');env.close()
        print(json.dumps(result,indent=2))
        return
    before=time.perf_counter();deadline=before+(args.budget_ms-5)/1000
    cycle=ContactCycle(model,source['q'],np.zeros_like(source['u']),0,deadline)
    point=np.zeros(cycle.n*9);residual=None;projection=None
    q_history=[];force_history=[];action_history=[]
    report=dict(protocol='bounded native q-only projected force continuation; not a validated cycle or reset score',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                input_artifact_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                starting_v2_force_rms=previous['final']['normalized_force_rms'],
                q_priors_or_bounds=False,mean_horizontal_speed=cycle.wrap[0]/(cycle.n*cycle.dt),
                contact_note='Loaded counts are native inverse-constraint forces for each candidate q/v/a, not forward-policy rollout evidence.',
                budget_ms=args.budget_ms,steps=[],
                blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    try:
        residual,projection=cycle.projected_residual(point)
        report['initial']={**summarize(cycle,residual,projection),**contacts(projection)}
        q_history.append(cycle.q.copy());force_history.append(residual.copy());action_history.append(projection['action'].copy())
        damping=previous['steps'][-1]['relative_lm_damping']
        for iteration in range(8):
            if np.sqrt(np.mean(residual**2))<1e-8:
                report['status']='force_tolerance_candidate_only';break
            cycle.check(.032);iteration_start=time.perf_counter()
            jacobian,mean_jacobian=cycle.projected_jacobian(point,projection)
            row=dict(index=iteration,jacobian_ms=(time.perf_counter()-iteration_start)*1000,
                     initial={**summarize(cycle,residual,projection),**contacts(projection)},checks=[])
            report['steps'].append(row)
            free=np.arange(1,len(point));j=jacobian[:,free]
            norm=np.maximum(np.sqrt(np.asarray(j.power(2).sum(0))).ravel(),1e-6)
            matrix=j@sparse.diags(1/norm);cycle.check(.018);tick=time.perf_counter()
            linear=lsmr(matrix,-residual,damp=np.sqrt(damping),atol=1e-8,btol=1e-8,maxiter=200)
            change=np.zeros_like(point);change[free]=linear[0]/norm;mapped=jacobian@change
            row['linear_solve']=dict(native_ms=(time.perf_counter()-tick)*1000,stop_code=linear[1],iterations=linear[2],
                                    residual_norm=float(linear[3]),normal_residual_norm=float(linear[4]),condition_estimate=float(linear[6]))
            mean_direction=mean_jacobian@change
            margin=abs(abs(projection['mean_raw_action'])-1)
            epsilon=min(1e-5,1e-7/max(float(abs(change.reshape(cycle.n,9)*Q_SCALE).max()),1e-12),
                        .1*float(np.min(margin/np.maximum(abs(mean_direction),1e-12))))
            if epsilon<1e-11:
                row['directional_check']=dict(step=epsilon,boundary_groups=projection['boundary_groups'])
                report['status']='torque_mean_boundary_no_smooth_step';break
            tiny,tiny_info=cycle.projected_residual(point+epsilon*change)
            actual=(tiny-residual)/epsilon
            error=float(np.linalg.norm(actual-mapped)/max(np.linalg.norm(actual),1e-12))
            row['directional_check']=dict(step=epsilon,relative_error=error,**changes(projection,tiny_info))
            if error>1e-2:
                report['status']='native_contact_or_torque_model_locality_failed_no_regularization_change';break
            old=.5*float(residual@residual);gradient=float(residual@mapped);accepted=False
            for backtrack in range(10):
                cycle.check(.008);alpha=.5**backtrack
                candidate=point+alpha*change;following,following_info=cycle.projected_residual(candidate)
                cost=.5*float(following@following)
                predicted=-alpha*gradient-.5*alpha**2*float(mapped@mapped)
                row['checks'].append(dict(alpha=alpha,cost=cost,predicted_reduction=predicted,
                                           actual_reduction=old-cost,**summarize(cycle,following,following_info),
                                           **contacts(following_info),**changes(projection,following_info)))
                if cost<old-1e-12:
                    ratio=(old-cost)/max(predicted,1e-12)
                    point,residual,projection=candidate,following,following_info;accepted=True
                    # Backtracking resolves large active-set crossings first.
                    # Damping changes only after a checked native descent.
                    damping*=.3 if ratio>.75 else (3. if ratio<.1 else 1.)
                    row.update(accepted=True,actual_to_predicted_reduction=ratio,relative_lm_damping=damping)
                    q_history.append(cycle.q+point.reshape(cycle.n,9)*Q_SCALE)
                    force_history.append(residual.copy());action_history.append(projection['action'].copy())
                    break
            row['iteration_native_ms']=(time.perf_counter()-iteration_start)*1000
            print('step',iteration,'accepted',accepted,'forceRMS',np.sqrt(np.mean(residual**2)),
                  'directionerror',error,'ms',row['iteration_native_ms'],flush=True)
            if not accepted:
                report['status']='nonlinear_backtracking_no_descent';break
        else:report['status']='bounded_eight_step_partial_cycle'
    except BudgetExpired:
        report['status']='wall_budget_partial_cycle'
    finally:
        q=cycle.q+point.reshape(cycle.n,9)*Q_SCALE;v,a,_,_=cycle.derivatives(q)
        if residual is not None:
            report['final']={**summarize(cycle,residual,projection),**contacts(projection)}
            report['native_inverse_contact_phase_data']=projection['contacts']
        previous_q=np.roll(q,1,axis=0);previous_q[0]-=cycle.wrap
        report['implicit_kinematic_residual_max']=float(abs(q-previous_q-cycle.dt*v).max())
        report['phase_positions']=q.tolist();report['phase_velocities']=v.tolist()
        np.savez_compressed(args.artifact,q=np.vstack((q,q[0]+cycle.wrap)),v=np.vstack((v,v[0])),a=a,point=point,
                            u=projection['action'] if projection is not None else cycle.u,
                            projected_force_residual=residual if residual is not None else np.array([]),
                            q_history=np.asarray(q_history),force_residual_history=np.asarray(force_history),u_history=np.asarray(action_history))
        report['artifact']=str(args.artifact);report['artifact_sha256']=hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        report['native_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n');env.close()
        print('native_ms',report['native_ms'],'status',report['status'])


if __name__=='__main__':main()
