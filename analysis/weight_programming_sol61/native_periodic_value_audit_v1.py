"""Replace a finite-horizon terminal gain with its own periodic affine value.

Native cycle defects enter the periodic value's linear term. A bounded six-
variable QP selects torques during replay. No reference shape outside the
candidate is used, and these restored-state replays are not reset scores.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import gymnasium
import mujoco
import numpy as np
from analysis.weight_programming_sol61.native_ilqr_acquisition_v3 import Planner


def bounded_minimum(hessian, gradient, lower, upper):
    value=np.clip(-np.linalg.solve(hessian,gradient),lower,upper)
    for _ in range(18):
        residual=hessian@value+gradient
        blocked=((value<=lower+1e-10)&(residual>=0))|((value>=upper-1e-10)&(residual<=0))
        free=~blocked
        if not free.any() or abs(residual[free]).max()<1e-9:
            break
        delta=np.zeros(6)
        delta[free]=-np.linalg.solve(hessian[np.ix_(free,free)],residual[free])
        lengths=np.full(6,np.inf)
        plus=delta>1e-12;minus=delta < -1e-12
        lengths[plus]=(upper[plus]-value[plus])/delta[plus]
        lengths[minus]=(lower[minus]-value[minus])/delta[minus]
        fraction=min(1.,max(0.,float(lengths.min())))
        if fraction<1e-12:
            break
        value=np.clip(value+fraction*delta,lower,upper)
    return value


def periodic_value(a,b,defect):
    n,dim=a.shape[:2]
    p=np.eye(dim);linear=np.zeros(dim)
    for iteration in range(300):
        old_p,old_linear=p.copy(),linear.copy()
        rows=[]
        for t in reversed(range(n)):
            h=.7*np.eye(6)+b[t].T@p@b[t]
            g=b[t].T@p@a[t]
            offset=p@defect[t]+linear
            constant=b[t].T@offset
            solved=np.linalg.solve(h,np.column_stack((g,constant)))
            rows.append((h,g,constant,solved[:,:dim]))
            p=np.eye(dim)+a[t].T@p@a[t]-g.T@solved[:,:dim]
            linear=a[t].T@offset-g.T@solved[:,dim]
            p=.5*(p+p.T)
        if max(abs(p-old_p).max(),abs(linear-old_linear).max())<1e-9:
            break
    rows.reverse()
    closed=np.eye(dim)
    for t,(_,_,_,k) in enumerate(rows):
        closed=(a[t]-b[t]@k)@closed
    return rows,float(abs(np.linalg.eigvals(closed)).max()),iteration+1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--plans',default='0,5,11')
    args=parser.parse_args()
    source=json.loads(args.input.read_text())
    env=gymnasium.make('HalfCheetah-v4');model,data=env.unwrapped.model,env.unwrapped.data
    planner=Planner(model)
    period=source['arguments']['period']
    metric=np.r_[1.,.1,.3,np.full(6,.6),3.,2.,6.,np.full(6,15.)]
    ratio=planner.scale[1:]/metric[1:]
    records=[]
    before=time.perf_counter()
    for index in map(int,args.plans.split(',')):
        plan=source['plans'][index]
        path=np.asarray(plan['planned_states'])[-period-1:]
        tape=np.asarray(plan['planned_tape'])[-period:]
        a,b=planner.linearize(path,tape)
        a=a[:,1:,1:]*ratio[None,:,None]/ratio[None,None,:]
        b=b[:,1:]*ratio[None,:,None]
        defect=np.zeros((period,17))
        defect[-1]=(path[-1,1:]-path[0,1:])/metric[1:]
        defect[-1,1]=((path[-1,2]-path[0,2]+np.pi)%(2*np.pi)-np.pi)/metric[2]
        rows,radius,iterations=periodic_value(a,b,defect)
        mujoco.mj_resetData(model,data)
        data.qpos[:],data.qvel[:]=path[-1,:9],path[-1,9:]
        mujoco.mj_forward(model,data)
        rewards,errors,phases,states,actions=[],[],[],[],[]
        for tick in range(period*36):
            phase=tick%period
            current=np.r_[data.qpos,data.qvel]
            e=(current[1:]-path[phase,1:])/metric[1:]
            e[1]=((current[2]-path[phase,2]+np.pi)%(2*np.pi)-np.pi)/metric[2]
            h,g,constant,k=rows[phase]
            command=tape[phase]+bounded_minimum(h,g@e+constant,-1-tape[phase],1-tape[phase])
            data.ctrl[:]=command
            x0=data.qpos[0]
            mujoco.mj_step(model,data,nstep=5)
            rewards.append((data.qpos[0]-x0)/env.unwrapped.dt-.1*np.square(command).sum())
            errors.append(float(np.sqrt(np.square(e).mean())))
            if tick>=period*35:
                states.append(current.tolist());actions.append(command.tolist())
        record=dict(plan=index,linear_floquet_radius=radius,value_iterations=iterations,
                    initial_pace=float(np.mean(rewards[:period*4])),late_pace=float(np.mean(rewards[-period*4:])),
                    final_rms=errors[-1],last_cycle_states=states,last_cycle_actions=actions,
                    cycle_returns=np.asarray(rewards).reshape(-1,period).sum(1).tolist())
        records.append(record)
        print({k:v for k,v in record.items() if not isinstance(v,list)},flush=True)
    report=dict(protocol='periodic value restored-state replay; not ordinary-reset returns',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                native_ms=(time.perf_counter()-before)*1000,records=records)
    args.output.write_text(json.dumps(report,indent=2)+'\n');env.close()
    print('native_ms',report['native_ms'],flush=True)

if __name__=='__main__':main()
