"""Release the temporary contact-mode constraint and continue native closure.

Start from the accepted contact-mode endpoint. Only the position gauge and
stride displacement remain fixed; every other pose coordinate is free. Held
motor torques are projected exactly. Small accepted line-search steps increase
LM damping even when their local prediction is accurate. Rejected retries
reuse the same Jacobian and preserve their actual directions for diagnosis.
This is one bounded native physics calculation, not a gait evaluation.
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

from analysis.weight_programming_sol61.native_position_cycle_v1 import BudgetExpired,Q_SCALE
from analysis.weight_programming_sol61.native_position_cycle_v2 import summarize
from analysis.weight_programming_sol61.native_position_cycle_v3 import ContactCycle,contacts,changes


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/native_position_cycle_v4.npz'))
    parser.add_argument('--budget-ms',type=float,default=250.)
    args=parser.parse_args()
    if not 0<args.budget_ms<=250:raise ValueError('Native physics wall budget must be in (0,250]ms')
    root=Path('benchmarks/weight_programming_sol61');source_path=root/'native_contact_mode_probe_v1.npz'
    source=np.load(source_path);previous=json.loads((root/'native_contact_mode_probe_v1.json').read_text())
    if not previous['globally_improved']:raise ValueError('Need a contact-mode endpoint that improved actual native force cost')
    env=gymnasium.make('HalfCheetah-v4');model=env.unwrapped.model
    before=time.perf_counter();cycle=ContactCycle(model,source['q'],np.zeros_like(source['u']),0,before+(args.budget_ms-5)/1000)
    point=np.zeros(cycle.n*9);residual=None;projection=None
    report=dict(protocol='bounded unconstrained-q native force continuation after mode restoration; not a validated gait',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                source_artifact_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                q_priors_or_bounds=False,persistent_contact_gap_constraint=False,
                mean_horizontal_speed=cycle.wrap[0]/(cycle.n*cycle.dt),budget_ms=args.budget_ms,attempts=[],
                lm_policy='Increase tenfold after accepted alpha<.25 or rejected line search; reduce only after accurate full steps.',
                blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    proposals=[];mapped_history=[];proposal_origins=[];residual_origins=[];q_history=[];u_history=[];r_history=[]
    try:
        residual,projection=cycle.projected_residual(point)
        report['initial']={**summarize(cycle,residual,projection),**contacts(projection)}
        q_history.append(cycle.q.copy());u_history.append(projection['action'].copy());r_history.append(residual.copy())
        damping=previous['attempts'][-1]['relative_lm_damping'];accepted_count=0;jacobian=None;mean_jacobian=None
        while accepted_count<6 and len(report['attempts'])<10:
            cycle.check(.03);start=time.perf_counter();reused=jacobian is not None
            if jacobian is None:jacobian,mean_jacobian=cycle.projected_jacobian(point,projection)
            free=np.arange(1,len(point));j=jacobian[:,free]
            norm=np.maximum(np.sqrt(np.asarray(j.power(2).sum(0))).ravel(),1e-6)
            matrix=j@sparse.diags(1/norm);cycle.check(.015);tick=time.perf_counter()
            linear=lsmr(matrix,-residual,damp=np.sqrt(damping),atol=1e-8,btol=1e-8,maxiter=200)
            delta=np.zeros_like(point);delta[free]=linear[0]/norm;mapped=jacobian@delta
            proposals.append(delta.copy());mapped_history.append(mapped.copy());proposal_origins.append(point.copy());residual_origins.append(residual.copy())
            gradient=np.asarray(matrix.T@residual).ravel()
            row=dict(index=len(report['attempts']),accepted_index=accepted_count,jacobian_reused=reused,
                     relative_lm_damping=damping,initial={**summarize(cycle,residual,projection),**contacts(projection)},checks=[],
                     scaled_gradient_norm=float(np.linalg.norm(gradient)),scaled_gradient_max=float(abs(gradient).max()),
                     residual_dot_Jdelta=float(residual@mapped),maximum_physical_delta_q=float(abs(delta.reshape(cycle.n,9)*Q_SCALE).max()),
                     linear_solve=dict(native_ms=(time.perf_counter()-tick)*1000,stop_code=linear[1],iterations=linear[2],
                                       residual_norm=float(linear[3]),normal_residual_norm=float(linear[4]),condition_estimate=float(linear[6])))
            report['attempts'].append(row)
            mean_direction=mean_jacobian@delta;margin=abs(abs(projection['mean_raw_action'])-1)
            epsilon=min(1e-5,1e-7/max(row['maximum_physical_delta_q'],1e-12),
                        .1*float(np.min(margin/np.maximum(abs(mean_direction),1e-12))))
            if epsilon<1e-11:
                report['status']='torque_mean_boundary_requires_directional_model';break
            tiny,tiny_info=cycle.projected_residual(point+epsilon*delta)
            actual=(tiny-residual)/epsilon
            error=float(np.linalg.norm(actual-mapped)/max(np.linalg.norm(actual),1e-12))
            row['directional_check']=dict(step=epsilon,relative_error=error,**changes(projection,tiny_info))
            if error>1e-2:
                report['status']='native_contact_or_torque_local_model_failed_saved_proposal';break
            old=.5*float(residual@residual);dot=float(residual@mapped);accepted=False
            for backtrack in range(25):
                cycle.check(.007);alpha=.5**backtrack
                candidate=point+alpha*delta;following,info=cycle.projected_residual(candidate)
                cost=.5*float(following@following);predicted=-alpha*dot-.5*alpha**2*float(mapped@mapped)
                row['checks'].append(dict(alpha=alpha,cost=cost,predicted_reduction=predicted,actual_reduction=old-cost,
                                          **summarize(cycle,following,info),**contacts(info),**changes(projection,info)))
                if cost<old-1e-12:
                    ratio=(old-cost)/max(predicted,1e-12)
                    point,residual,projection=candidate,following,info;accepted_count+=1;accepted=True
                    row.update(accepted=True,accepted_alpha=alpha,actual_to_predicted_reduction=ratio)
                    damping*=10. if alpha<.25 else (.3 if alpha==1. and ratio>.75 else 1.)
                    row['next_relative_lm_damping']=damping
                    q_history.append(cycle.q+point.reshape(cycle.n,9)*Q_SCALE)
                    u_history.append(projection['action'].copy());r_history.append(residual.copy())
                    jacobian=None
                    break
            row['native_ms']=(time.perf_counter()-start)*1000
            print('attempt',row['index'],'accepted',accepted,'RMS',np.sqrt(np.mean(residual**2)),
                  'alpha',row.get('accepted_alpha'),'LMnext',damping,'ms',row['native_ms'],flush=True)
            if not accepted:
                row['accepted']=False;row['retry']='Same checked Jacobian, LM increased tenfold after saved native failures.'
                damping*=10.
            if np.sqrt(np.mean(residual**2))<1e-8:
                report['status']='force_tolerance_candidate_only';break
        else:report['status']='bounded_six_accepted_step_partial_cycle'
        report['accepted_steps']=accepted_count
    except BudgetExpired:
        report['status']='wall_budget_partial_cycle'
    finally:
        report.setdefault('accepted_steps',max(0,len(q_history)-1))
        q=cycle.q+point.reshape(cycle.n,9)*Q_SCALE;v,a,_,_=cycle.derivatives(q)
        if residual is not None:
            report['final']={**summarize(cycle,residual,projection),**contacts(projection)}
            force=residual.reshape(cycle.n,9)*cycle.scale
            report['final']['root_force_mean']=force[:,:3].mean(0).tolist()
            report['native_inverse_contact_phase_data']=projection['contacts']
        previous_q=np.roll(q,1,axis=0);previous_q[0]-=cycle.wrap
        report['implicit_kinematic_residual_max']=float(abs(q-previous_q-cycle.dt*v).max())
        np.savez_compressed(args.artifact,q=np.vstack((q,q[0]+cycle.wrap)),v=np.vstack((v,v[0])),a=a,point=point,
                            u=projection['action'] if projection is not None else cycle.u,
                            projected_force_residual=residual if residual is not None else np.array([]),
                            attempted_delta=np.asarray(proposals),attempted_Jdelta=np.asarray(mapped_history),
                            attempted_point=np.asarray(proposal_origins),attempted_residual=np.asarray(residual_origins),
                            q_history=np.asarray(q_history),u_history=np.asarray(u_history),force_residual_history=np.asarray(r_history))
        report['artifact']=str(args.artifact);report['artifact_sha256']=hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        report['native_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n');env.close()
        print('native_ms',report['native_ms'],'status',report['status'])


if __name__=='__main__':main()
