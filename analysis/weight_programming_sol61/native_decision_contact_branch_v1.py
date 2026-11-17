"""Probe one explicit native front-foot contact branch at a decision node.

Only phase6 root height changes to enter the branch. Four restoration steps
keep a temporary capsule-gap inequality and the true native speed equality.
All other states and bounded torques remain free. The entered branch may cost
more; global retention requires lower actual defect and declared speed accuracy.
This is a candidate-specific physics diagnostic, not a gait or reset result.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np

from analysis.weight_programming_sol61.native_decision_cycle_v1 import DecisionCycle,equality_qp,TARGET_SPEED
from analysis.weight_programming_sol61.native_decision_cycle_v2 import summarize,winding


class FootGap:
    def __init__(self,model,scale):
        self.model,self.data,self.scale=model,mujoco.MjData(model),scale
        self.geom=model.geom('ffoot').id
        self.floor=model.geom('floor').id
        if model.geom_type[self.geom]!=int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            raise ValueError('The targeted foot must be the native capsule')

    def evaluate(self,raw):
        self.data.qpos[:]=np.r_[0.,raw[:8]]
        self.data.qvel[:]=raw[8:]
        mujoco.mj_forward(self.model,self.data)
        normal=self.data.geom_xmat[self.floor].reshape(3,3)[:,2]
        center=self.data.geom_xpos[self.geom]
        axis=self.data.geom_xmat[self.geom].reshape(3,3)[:,2]
        half=self.model.geom_size[self.geom,1]
        radius=self.model.geom_size[self.geom,0]
        ends=center+np.array([-1,1])[:,None]*half*axis
        gaps=(ends-self.data.geom_xpos[self.floor])@normal-radius
        endpoint=int(np.argmin(gaps))
        jac,rot=np.empty((3,9)),np.empty((3,9))
        mujoco.mj_jac(self.model,self.data,jac,rot,ends[endpoint],self.model.geom_bodyid[self.geom])
        gradient=np.zeros(17)
        gradient[:8]=normal@jac[:,1:]*self.scale[:8]
        contacts=[dict(geoms=[int(c.geom1),int(c.geom2)],distance=float(c.dist)) for c in self.data.contact]
        return float(gaps[endpoint]),gradient,dict(endpoint=endpoint,capsule_endpoint_gaps=gaps.tolist(),
            capsule_radius=float(radius),capsule_half_length=float(half),floor_normal=normal.tolist(),contacts=contacts)


def main():
    root=Path('benchmarks/weight_programming_sol61')
    source=root/'native_decision_cycle_v3.npz'
    output=root/'native_decision_contact_branch_v1.json'
    saved=np.load(source)
    originalraw,originaltape,scale=(saved[k].copy() for k in ('raw_nodes','tape','scale'))
    env=gymnasium.make('HalfCheetah-v4')
    before=time.perf_counter()
    cycle=DecisionCycle(env.unwrapped.model,originalraw,originaltape,scale,before+.225)
    gapper=FootGap(cycle.model,scale)
    point=np.zeros(cycle.n*23)
    phase=6
    bound=-3e-6
    gapscale=1e-3
    damping=.01
    report=dict(protocol='Single targeted native contact-branch restoration, not a gait or reset return',
        source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        phase=phase,entered_gap_target=-1e-5,temporary_gap_upper_bound=bound,gap_equation_scale=gapscale,
        fixed_damping=damping,damping_protocol='Single original decision-formulation trust metric; no retries, changes, or FD shrinking',
        native_physical_fd_epsilon=1e-6,target_speed=TARGET_SPEED,pose_priors_or_bounds=False,steps=[],
        global_retention_protocol='Lower decision-defect RMS and abs(normalized speed error)<=max(original absolute speed error,1e-4)',
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    lastmodel={}
    r=c=None
    originalr=originalc=None
    enteredraw=originalraw.copy()
    try:
        originalr,originalc,originalspeed=cycle.evaluate(point)
        report['original']=summarize(cycle,point,originalr,originalc,originalspeed)
        gap,_,info=gapper.evaluate(originalraw[phase])
        report['original_gap']=dict(gap=gap,**info)
        normal_z=info['floor_normal'][2]
        if abs(normal_z)<.5:
            raise ValueError('Targeted root-height entry expects a horizontal native floor')
        enteredraw[phase,0]+=(-1e-5-gap)/normal_z
        cycle.raw=enteredraw.copy()
        enteredgap,_,enteredinfo=gapper.evaluate(enteredraw[phase])
        if abs(enteredgap+1e-5)>1e-10:
            raise ValueError('Root-height entry did not reach actual native capsule gap')
        r,c,speed=cycle.evaluate(point)
        report['entered_branch']=dict(**summarize(cycle,point,r,c,speed),gap=enteredgap,**enteredinfo)
        enteredr,enteredc=r.copy(),c.copy()
        penalty=1.
        for index in range(4):
            cycle.check(.03)
            tick=time.perf_counter()
            j,e,a,b=cycle.derivatives(point)
            raw,tape=cycle.unpack(point)
            gap,gapgradient,gapinfo=gapper.evaluate(raw[phase])
            gaprow=np.zeros_like(point)
            gaprow[phase*17:(phase+1)*17]=gapgradient
            delta,dual,qp=equality_qp(j,r,e,c,tape,damping)
            speedonly_gap=float(gap+gaprow@delta)
            active=speedonly_gap>bound+1e-12
            if active:
                augmented_e=np.vstack((e,gaprow/gapscale))
                augmented_c=np.r_[c,(gap-bound)/gapscale]
                delta,dual,qp=equality_qp(j,r,augmented_e,augmented_c,tape,damping)
                if dual[1]<-1e-10:
                    raise np.linalg.LinAlgError(f'Active gap multiplier has wrong sign: {dual[1]}')
            lastmodel=dict(model_a=a,model_b=b,model_defect=r.reshape(-1,17),model_raw_nodes=raw,
                model_tape=tape,model_point=point.copy(),last_delta=delta,last_jdelta=j@delta,gap_jacobian=gaprow)
            mapped,ec=j@delta,e@delta
            row=dict(index=index,active_gap_constraint=active,speed_only_predicted_gap=speedonly_gap,
                gap=gap,gapinfo=gapinfo,qp=qp,checks=[])
            report['steps'].append(row)
            physical=delta[:cycle.n*17].reshape(cycle.n,17)*scale
            eps=min(1e-5,1e-7/max(float(abs(physical).max()),1e-12))
            rt,ct,_=cycle.evaluate(point+eps*delta)
            row['directional_state_relative_error']=float(np.linalg.norm((rt-r)/eps-mapped)/max(np.linalg.norm(mapped),1e-12))
            row['directional_speed_absolute_error']=float(abs((ct-c)/eps-ec).max())
            if row['directional_state_relative_error']>.01 or row['directional_speed_absolute_error']>1e-4:
                report['status']='native_directional_check_failed_no_retry'
                break
            # The gap remains explicitly feasible; only speed needs a merit penalty.
            penalty=max(penalty,1.5*float(abs(dual[0])))
            cost=.5*float(r@r)
            merit=cost+penalty*float(abs(c).sum())
            slope=float(r@mapped)-penalty*float(abs(c).sum())
            row['speed_exact_penalty'],row['merit_slope']=penalty,slope
            if slope>=0:
                report['status']='non_descent_branch_direction'
                break
            for backtrack in range(25):
                cycle.check(.004)
                alpha=.5**backtrack
                candidate=point+alpha*delta
                candidateraw=cycle.unpack(candidate)[0]
                candidategap,_,_=gapper.evaluate(candidateraw[phase])
                if candidategap>bound+1e-12:
                    row['checks'].append(dict(alpha=alpha,gap=candidategap,gap_feasible=False))
                    continue
                rt,ct,st=cycle.evaluate(candidate)
                newcost=.5*float(rt@rt)
                newmerit=newcost+penalty*float(abs(ct).sum())
                row['checks'].append(dict(alpha=alpha,gap=candidategap,gap_feasible=True,
                    position_cost_reduction=cost-newcost,merit_reduction=merit-newmerit,
                    predicted_cost_reduction=-alpha*float(r@mapped)-.5*alpha**2*float(mapped@mapped),
                    **summarize(cycle,candidate,rt,ct,st)))
                if newmerit<=merit+1e-4*alpha*slope:
                    point,r,c,speed=candidate,rt,ct,st
                    row['accepted_alpha']=alpha
                    break
            else:
                report['status']='no_native_feasible_branch_descent'
                break
            row['native_ms']=(time.perf_counter()-tick)*1000
        else:
            report['status']='four_branch_restoration_steps_complete'
    except TimeoutError:
        report['status']='wall_budget_partial_calculation'
    finally:
        branchraw,branchtape=cycle.unpack(point)
        if r is not None:
            report['restored_branch']=summarize(cycle,point,r,c,speed)
            report['restored_branch']['gap']=gapper.evaluate(branchraw[phase])[0]
        if originalr is not None and r is not None:
            tolerance=max(float(abs(originalc[0])),1e-4)
            retained=bool(np.linalg.norm(r)<np.linalg.norm(originalr) and abs(c[0])<=tolerance)
            report['global_retained']='restored_contact_branch' if retained else 'original_v3_candidate'
            report['global_speed_error_tolerance']=tolerance
            globalraw,globaltape=(branchraw,branchtape) if retained else (originalraw,originaltape)
        else:
            retained=False
            globalraw,globaltape=originalraw,originaltape
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'),raw_nodes=globalraw,tape=globaltape,scale=scale,
            original_raw_nodes=originalraw,original_tape=originaltape,
            entered_raw_nodes=enteredraw,entered_tape=originaltape,
            restored_raw_nodes=branchraw,restored_tape=branchtape,
            original_defect=originalr,restored_defect=r,restored_speed_error=c,point=point,**lastmodel)
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='steps'},indent=2))
        env.close()


if __name__=='__main__':
    main()
