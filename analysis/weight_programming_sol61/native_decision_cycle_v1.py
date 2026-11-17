"""Native multiple shooting at the real five-substep control interval.

Twelve independent 17D raw states and six bounded held torques per interval
close actual native decision transitions. Intermediate states are native,
never independent collocation variables. An exact linearized mean-speed
constraint prevents reducing closure by slowing down. All raw states are free;
there are no pose, height, pitch or velocity priors. Partial closure is not a
forward gait or a reset return.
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
from mujoco.rollout import rollout
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.optimize import lsq_linear


TARGET_SPEED=22.31043855945458
SPEED_SCALE=22.31


def wrapped(values):
    values=values.copy()
    values[...,1]=(values[...,1]+np.pi)%(2*np.pi)-np.pi
    return values


class DecisionCycle:
    def __init__(self,model,raw,tape,scale,deadline):
        self.model,self.data=model,mujoco.MjData(model)
        self.raw,self.tape,self.scale=raw.copy(),tape.copy(),scale.copy()
        self.n=len(raw)
        self.deadline=deadline
        self.dt=5*model.opt.timestep

    def check(self,reserve=0):
        if time.perf_counter()+reserve>=self.deadline:
            raise TimeoutError('bounded_native_budget_exhausted')

    def unpack(self,point):
        split=self.n*17
        return self.raw+point[:split].reshape(self.n,17)*self.scale,self.tape+point[split:].reshape(self.n,6)

    def advance(self,raw,tape):
        state=np.column_stack((np.zeros(len(raw)),raw))
        out,_=rollout(self.model,self.data,np.ascontiguousarray(state),
                      np.ascontiguousarray(np.repeat(tape[:,None],5,axis=1)))
        return out.reshape(len(raw),5,18)[:,-1]

    def evaluate(self,point):
        self.check()
        raw,tape=self.unpack(point)
        out=self.advance(raw,tape)
        r=(wrapped(out[:,1:]-np.roll(raw,-1,axis=0))/self.scale).ravel()
        speed=float(out[:,0].sum()/(self.n*self.dt))
        return r,np.array([(speed-TARGET_SPEED)/SPEED_SCALE]),speed

    def derivatives(self,point):
        self.check(.025)
        raw,tape=self.unpack(point)
        physical=np.column_stack((raw,tape))
        batch=physical[:,None]+1e-6*np.r_[np.eye(23),-np.eye(23)][None]
        batch[:,:,17:]=np.clip(batch[:,:,17:],-1,1)
        denom=(batch[:,:23]-batch[:,23:]).diagonal(axis1=1,axis2=2)
        output=self.advance(batch[:,:,:17].reshape(-1,17),batch[:,:,17:].reshape(-1,6))
        output=output.reshape(self.n,46,18)
        derivative=((output[:,:23]-output[:,23:])/denom[:,:,None]).transpose(0,2,1)
        a=derivative[:,1:,:17]*self.scale[None,None,:]/self.scale[None,:,None]
        b=derivative[:,1:,17:]/self.scale[None,:,None]
        j=np.zeros((self.n*17,len(point)))
        e=np.zeros((1,len(point)))
        for phase in range(self.n):
            rows=slice(phase*17,(phase+1)*17)
            j[rows,phase*17:(phase+1)*17]+=a[phase]
            nextphase=(phase+1)%self.n
            j[rows,nextphase*17:(nextphase+1)*17]-=np.eye(17)
            offset=self.n*17+phase*6
            j[rows,offset:offset+6]=b[phase]
            e[0,phase*17:(phase+1)*17]=derivative[phase,0,:17]*self.scale/(self.n*self.dt*SPEED_SCALE)
            e[0,offset:offset+6]=derivative[phase,0,17:]/(self.n*self.dt*SPEED_SCALE)
        return j,e,a,b


def equality_qp(j,r,e,c,tape,damping):
    # Column equilibration is a trust metric, not a restriction on states.
    norms=np.maximum(np.linalg.norm(j,axis=0),1e-10)
    j,e=j/norms,e/norms
    h,g=j.T@j,j.T@r
    h.flat[::len(h)+1]+=damping
    split=len(r)
    eq,eu=e[:,:split],e[:,split:]
    solved=cho_solve(cho_factor(h[:split,:split],lower=True,check_finite=False),
                    np.column_stack((g[:split],h[:split,split:],eq.T)),check_finite=False)
    neq=e.shape[0]
    ig,ih,ie=solved[:,0],solved[:,1:-neq],solved[:,-neq:]
    w=eq@ie
    c0,d=c-eq@ig,eu-eq@ih
    wi_c,wi_d=np.linalg.solve(w,c0),np.linalg.solve(w,d)
    s=h[split:,split:]-h[split:,:split]@ih+d.T@wi_d
    s=.5*(s+s.T)
    reduced=g[split:]-h[split:,:split]@ig+d.T@wi_c
    factor=np.linalg.cholesky(s)
    target=solve_triangular(factor,-reduced,lower=True,check_finite=False)
    lower,upper=(-1-tape.ravel())*norms[split:],(1-tape.ravel())*norms[split:]
    answer=lsq_linear(factor.T,target,bounds=(lower,upper),method='bvls',tol=1e-11,max_iter=100)
    zu=np.clip(answer.x,lower,upper)
    dual=np.linalg.solve(w,c0+d@zu)
    zq=-ig-ih@zu-ie@dual
    z=np.r_[zq,zu]
    gradient=h@z+g+e.T@dual
    projected=zu-np.clip(zu-gradient[split:],lower,upper)
    kkt=max(float(abs(gradient[:split]).max()),float(abs(projected).max()))/max(1.,float(abs(g).max()),float(abs(e.T@dual).max()))
    eqerror=float(abs(c+e@z).max())
    if not np.isfinite(kkt) or kkt>1e-8 or eqerror>1e-8:
        raise np.linalg.LinAlgError(f'Global bounded equality QP failed KKT={kkt}, equality={eqerror}')
    return z/norms,dual,dict(relative_kkt=kkt,linear_equality_max=eqerror,dual=dual.tolist(),
                            bvls_iterations=answer.nit,bvls_status=answer.status)


def summarize(cycle,point,r,c,speed):
    raw,tape=cycle.unpack(point)
    return dict(native_decision_defect_rms=float(np.sqrt(np.mean(r**2))),
        coordinate_defect_rms=np.sqrt(np.mean(r.reshape(-1,17)**2,axis=0)).tolist(),
        measured_segment_mean_speed=speed,normalized_speed_error=float(c[0]),
        saturation_fraction=float(np.mean(abs(tape)>=1-1e-8)),max_action=float(abs(tape).max()))


def main():
    root=Path('benchmarks/weight_programming_sol61')
    source=root/'native_stance_warp_closure_v3.npz'
    scale_source=root/'orbit_new_branch_entry_v1.json'
    output=root/'native_decision_cycle_v1.json'
    source_data=np.load(source)
    scale=np.asarray(json.loads(scale_source.read_text())['bank']['scale'])
    raw=np.column_stack((source_data['q'][::5,1:],source_data['v'][::5]))[:-1]
    tape=source_data['u']
    if raw.shape!=(12,17) or tape.shape!=(12,6):
        raise ValueError('Expected 12 decision nodes')
    env=gymnasium.make('HalfCheetah-v4')
    before=time.perf_counter()
    cycle=DecisionCycle(env.unwrapped.model,raw,tape,scale,before+.225)
    point=np.zeros(12*23)
    report=dict(protocol='Native decision-node multiple shooting with speed equality; not a forward gait or reset return',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scale_source=str(scale_source),scale_sha256=hashlib.sha256(scale_source.read_bytes()).hexdigest(),
        budget_ms=250,target_speed=TARGET_SPEED,speed_normalization=SPEED_SCALE,decision_nodes=12,
        variables=dict(free_raw_states=204,bounded_held_torques=72),pose_priors_or_bounds=False,
        initial_damping=.01,steps=[],
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    r=c=None
    lastmodel={}
    damping=.01
    penalty=1.
    try:
        r,c,speed=cycle.evaluate(point)
        report['initial']=summarize(cycle,point,r,c,speed)
        for iteration in range(8):
            cycle.check(.03)
            tick=time.perf_counter()
            j,e,a,b=cycle.derivatives(point)
            nominalraw,nominaltape=cycle.unpack(point)
            lastmodel=dict(model_a=a,model_b=b,model_defect=r.reshape(-1,17),
                model_raw_nodes=nominalraw,model_tape=nominaltape,model_point=point.copy(),speed_jacobian=e)
            delta,dual,qp=equality_qp(j,r,e,c,nominaltape,damping)
            mapped,ec=j@delta,e@delta
            row=dict(index=iteration,damping=damping,qp=qp,checks=[])
            report['steps'].append(row)
            lastmodel.update(last_delta=delta,last_jdelta=mapped,last_speed_jdelta=ec)
            physical=delta[:204].reshape(12,17)*scale
            eps=min(1e-5,1e-7/max(float(abs(physical).max()),1e-12))
            rt,ct,_=cycle.evaluate(point+eps*delta)
            row['directional_state_relative_error']=float(np.linalg.norm((rt-r)/eps-mapped)/max(np.linalg.norm(mapped),1e-12))
            row['directional_speed_relative_error']=float(np.linalg.norm((ct-c)/eps-ec)/max(np.linalg.norm(ec),1e-10))
            row['directional_speed_absolute_error']=float(abs((ct-c)/eps-ec).max())
            if row['directional_state_relative_error']>.01 or row['directional_speed_absolute_error']>1e-4:
                report['status']='native_directional_validation_failed'
                break
            penalty=max(penalty,1.5*float(abs(dual).max()))
            oldcost=.5*float(r@r)
            oldmerit=oldcost+penalty*float(abs(c).sum())
            slope=float(r@mapped)-penalty*float(abs(c).sum())
            row['exact_penalty'],row['merit_slope']=penalty,slope
            if slope>=0:
                report['status']='non_descent_equality_direction'
                break
            for backtrack in range(25):
                cycle.check(.004)
                alpha=.5**backtrack
                candidate=point+alpha*delta
                rt,ct,st=cycle.evaluate(candidate)
                newcost=.5*float(rt@rt)
                newmerit=newcost+penalty*float(abs(ct).sum())
                row['checks'].append(dict(alpha=alpha,cost_reduction=oldcost-newcost,merit_reduction=oldmerit-newmerit,
                    predicted_cost_reduction=-alpha*float(r@mapped)-.5*alpha**2*float(mapped@mapped),
                    predicted_speed_error=float((c+alpha*ec)[0]),**summarize(cycle,candidate,rt,ct,st)))
                if newmerit<=oldmerit+1e-4*alpha*slope:
                    point,r,c,speed=candidate,rt,ct,st
                    damping*=10 if alpha<.25 else .3
                    row['accepted_alpha']=alpha
                    break
            else:
                report['status']='no_native_merit_descent'
                break
            row['native_ms']=(time.perf_counter()-tick)*1000
            if np.sqrt(np.mean(r**2))<1e-8 and abs(c[0])<1e-8:
                report['status']='native_decision_cycle_closed'
                break
        else:
            report['status']='eight_bounded_steps_complete'
    except TimeoutError:
        report['status']='wall_budget_partial_calculation'
    finally:
        finalraw,finaltape=cycle.unpack(point)
        if r is not None:
            report['final']=summarize(cycle,point,r,c,speed)
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'),raw_nodes=finalraw,tape=finaltape,scale=scale,
            decision_defect=r.reshape(-1,17) if r is not None else np.empty((0,17)),speed_error=c,point=point,**lastmodel)
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='steps'},indent=2))
        env.close()


if __name__=='__main__':
    main()
