"""Probe the phase-zero front-foot contact branch with bounded restoration.

Enter just inside the identified contact along the saved failed proposal.
One local gap inequality keeps that contact geometrically active while all
other positions remain free and held torques are projected exactly. A single
dual multiplier enforces the linearized inequality in the same damped normal
system. Native force cost decides whether the branch improves globally.
This temporary mode hypothesis is neither a global pose prior nor a gait.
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
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import brentq

from analysis.weight_programming_sol61.native_position_cycle_v1 import BudgetExpired,Q_SCALE
from analysis.weight_programming_sol61.native_position_cycle_v3 import ContactCycle,contacts,changes
from analysis.weight_programming_sol61.native_position_cycle_v2 import summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/native_contact_mode_probe_v1.npz'))
    parser.add_argument('--budget-ms',type=float,default=250.)
    args=parser.parse_args()
    if not 0<args.budget_ms<=250:raise ValueError('Native probe budget must be in (0,250]ms')
    root=Path('benchmarks/weight_programming_sol61');source_path=root/'native_position_cycle_v3.npz'
    source=np.load(source_path);previous=json.loads((root/'native_position_cycle_v3.json').read_text())
    if 'failed_newton_direction' not in source:raise ValueError('Need the audited failed proposal, not a new arbitrary entry direction')
    env=gymnasium.make('HalfCheetah-v4');model=env.unwrapped.model
    before=time.perf_counter();cycle=ContactCycle(model,source['q'],np.zeros_like(source['u']),0,before+(args.budget_ms-5)/1000)
    direction=source['failed_newton_direction'];original=np.zeros(cycle.n*9)
    geom=model.geom('ffoot');half=model.geom_size[geom.id,1];radius=model.geom_size[geom.id,0]
    foot=cycle.geometry.compile_geom_points([geom.id,geom.id],[[0.,0.,-half],[0.,0.,half]])

    def gap(point,derivative=False):
        q0=cycle.q[0]+point[:9]*Q_SCALE
        k=foot.evaluate(q0,order=1 if derivative else 0)
        heights=k.position[:,2]-radius;index=int(heights.argmin())
        if not derivative:return float(heights[index])
        a=np.zeros_like(point);a[:9]=k.jacobian[index,2]*Q_SCALE
        return float(heights[index]),a,index

    report=dict(protocol='candidate-specific phase0 ffoot contact-mode native restoration; no gait or benchmark claim',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                input_artifact_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                temporary_mode_hypothesis='Phase0 ffoot minimum capsule gap <= -3e-6m; no other q bounds or priors.',
                global_acceptance='Retain original cycle unless actual projected native force cost decreases.',
                budget_ms=args.budget_ms,attempts=[],
                blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    point=original.copy();residual=None;projection=None;best=original.copy();best_rms=previous['final']['normalized_force_rms']
    all_delta=[];all_mapped=[];all_points=[];all_residuals=[]
    try:
        original_residual,original_info=cycle.projected_residual(original)
        report['original']={**summarize(cycle,original_residual,original_info),**contacts(original_info),'phase0_gap':gap(original)}
        bracket=previous['failed_direction_audit']['probes'][0]['alpha']
        entry_alpha=brentq(lambda alpha:gap(alpha*direction)+1e-5,0.,bracket,xtol=1e-14,rtol=1e-12)
        point=entry_alpha*direction;residual,projection=cycle.projected_residual(point)
        entry_rms=float(np.sqrt(np.mean(residual**2)))
        report['entry']=dict(alpha=entry_alpha,target_gap=-1e-5,actual_gap=gap(point),
                             force_rms_jump=entry_rms-best_rms,**summarize(cycle,residual,projection),**contacts(projection),
                             **changes(original_info,projection),phase0_contacts=projection['contacts'][0])
        damping=previous['steps'][-2]['relative_lm_damping'];accepted_count=0
        while accepted_count<4 and len(report['attempts'])<7:
            cycle.check(.035);tick=time.perf_counter();jacobian,mean_jacobian=cycle.projected_jacobian(point,projection)
            current_gap,a,endpoint=gap(point,True);bound=-3e-6-current_gap
            free=np.arange(1,len(point));j=jacobian[:,free]
            norm=np.maximum(np.sqrt(np.asarray(j.power(2).sum(0))).ravel(),1e-6)
            matrix=j@sparse.diags(1/norm);constraint=a[free]/norm
            hessian=(matrix.T@matrix).toarray();hessian.flat[::len(free)+1]+=damping
            gradient=np.asarray(matrix.T@residual).ravel();cycle.check(.015)
            solution=cho_solve(cho_factor(hessian,lower=True,check_finite=False),np.column_stack((-gradient,constraint)),check_finite=False)
            unconstrained,dual_response=solution[:,0],solution[:,1]
            violation=float(constraint@unconstrained-bound)
            denominator=float(constraint@dual_response)
            multiplier=max(0.,violation/max(denominator,1e-30))
            scaled=unconstrained-multiplier*dual_response
            delta=np.zeros_like(point);delta[free]=scaled/norm;mapped=jacobian@delta
            all_delta.append(delta.copy());all_mapped.append(mapped.copy());all_points.append(point.copy());all_residuals.append(residual.copy())
            row=dict(index=len(report['attempts']),phase0_gap=current_gap,active_capsule_endpoint=endpoint,
                     linear_gap_bound=bound,linear_gap_change=float(a@delta),dual_multiplier=multiplier,
                     relative_lm_damping=damping,checks=[],
                     unconstrained_normal_residual=float(np.linalg.norm(hessian@unconstrained+gradient)),
                     constrained_stationarity_residual=float(np.linalg.norm(hessian@scaled+gradient+multiplier*constraint)),
                     residual_dot_Jdelta=float(residual@mapped),maximum_physical_delta_q=float(abs(delta.reshape(cycle.n,9)*Q_SCALE).max()))
            report['attempts'].append(row)
            epsilon=min(1e-5,1e-7/max(row['maximum_physical_delta_q'],1e-12))
            tiny,tiny_info=cycle.projected_residual(point+epsilon*delta)
            actual=(tiny-residual)/epsilon
            error=float(np.linalg.norm(actual-mapped)/max(np.linalg.norm(actual),1e-12))
            row['directional_check']=dict(step=epsilon,relative_error=error,**changes(projection,tiny_info))
            if error>1e-2:
                report['status']='new_branch_native_local_model_failed';break
            old=.5*float(residual@residual);accepted=False
            for backtrack in range(25):
                cycle.check(.008);alpha=.5**backtrack;candidate=point+alpha*delta
                proposed_gap=gap(candidate)
                if proposed_gap>-3e-6:
                    row['checks'].append(dict(alpha=alpha,phase0_gap=proposed_gap,mode_feasible=False));continue
                following,info=cycle.projected_residual(candidate);cost=.5*float(following@following)
                predicted=-alpha*float(residual@mapped)-.5*alpha**2*float(mapped@mapped)
                row['checks'].append(dict(alpha=alpha,phase0_gap=proposed_gap,mode_feasible=True,cost=cost,
                                          predicted_reduction=predicted,actual_reduction=old-cost,
                                          **summarize(cycle,following,info),**contacts(info),**changes(projection,info)))
                if cost<old-1e-12:
                    point,residual,projection=candidate,following,info;accepted_count+=1;accepted=True
                    row['accepted']=True;row['accepted_alpha']=alpha
                    actual_rms=float(np.sqrt(np.mean(residual**2)))
                    if actual_rms<best_rms:best,best_rms=point.copy(),actual_rms
                    break
            row['native_ms']=(time.perf_counter()-tick)*1000
            print('attempt',row['index'],'accepted',accepted,'branch_RMS',np.sqrt(np.mean(residual**2)),
                  'global_best_RMS',best_rms,'gap',gap(point),'ms',row['native_ms'],flush=True)
            if not accepted:
                # The failed direction, actual residuals, and active sets are
                # persisted before this numerical trust-region retry.
                row['accepted']=False;row['retry_after_diagnostics']='Increase LM tenfold on the same checked branch.'
                damping*=10
        else:report['status']='bounded_branch_restoration_steps'
        report['accepted_branch_steps']=accepted_count
        report['branch_final']={**summarize(cycle,residual,projection),**contacts(projection),'phase0_gap':gap(point)}
    except BudgetExpired:
        report['status']='wall_budget_partial_branch_probe'
    finally:
        report['globally_improved']=best_rms<previous['final']['normalized_force_rms']
        report['globally_retained_force_rms']=best_rms
        report['branch_final_force_rms']=float(np.sqrt(np.mean(residual**2))) if residual is not None else None
        retained_q=cycle.q+best.reshape(cycle.n,9)*Q_SCALE;v,a,_,_=cycle.derivatives(retained_q)
        # Preserve the original artifact; this file records a separate branch
        # candidate and the globally retained candidate explicitly.
        branch_q=cycle.q+point.reshape(cycle.n,9)*Q_SCALE
        np.savez_compressed(args.artifact,q=np.vstack((retained_q,retained_q[0]+cycle.wrap)),v=np.vstack((v,v[0])),a=a,
                            point=best,u=projection['action'] if report['globally_improved'] else source['u'],
                            projected_force_residual=residual if report['globally_improved'] else original_residual,
                            retained_point=best,branch_point=point,branch_q=np.vstack((branch_q,branch_q[0]+cycle.wrap)),
                            branch_u=projection['action'] if projection is not None else cycle.u,
                            branch_force_residual=residual if residual is not None else np.array([]),
                            attempted_delta=np.asarray(all_delta),attempted_Jdelta=np.asarray(all_mapped),
                            attempted_point=np.asarray(all_points),attempted_force_residual=np.asarray(all_residuals))
        report['artifact']=str(args.artifact);report['artifact_sha256']=hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        report['native_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n');env.close()
        print('native_ms',report['native_ms'],'status',report['status'])


if __name__=='__main__':main()
