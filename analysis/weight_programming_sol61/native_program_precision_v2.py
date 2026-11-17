"""Native replay checks numerical tolerance of the compiled staged controller.

Restored diagnostic states only. Compare FP64/FP32 policy arithmetic and small
state perturbations before interpreting a full-reset evaluation failure.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import gymnasium
import mujoco
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    args=parser.parse_args();root=Path('benchmarks/weight_programming_sol61')
    entries=json.loads((root/'orbit_new_branch_entry_v1.json').read_text());bank=entries['bank']
    first=json.loads((root/'native_stage_capture_v1.json').read_text());second=json.loads((root/'native_stage_capture_v2.json').read_text())
    stages=first['stages']+second['stages']
    desired=np.concatenate([np.asarray(s['states'])[:-1,1:] for s in stages])
    tape=np.concatenate([s['commands'] for s in stages]);gain=np.concatenate([np.asarray(s['gain'])[:,:,1:] for s in stages])
    env=gymnasium.make('HalfCheetah-v4');model,data=env.unwrapped.model,env.unwrapped.data
    source=np.asarray(stages[0]['states'][0]);records=[];before=time.perf_counter()
    for label,noise,obsdtype,weightdtype,actiondtype in (
        ('full64',0.,np.float64,np.float64,np.float64),
        ('action32',0.,np.float64,np.float64,np.float32),
        ('observation32',0.,np.float32,np.float64,np.float64),
        ('weights32',0.,np.float64,np.float32,np.float64),
        ('noise64_1e-5',1e-5,np.float64,np.float64,np.float64),
        ('noise64_1e-4',1e-4,np.float64,np.float64,np.float64)):
        dtype=np.float64
        path,commands,feedback,scale=[a.astype(weightdtype).astype(dtype) for a in (desired,tape,gain,np.asarray(bank['scale']))]
        last={name:np.asarray(bank[name][-1],dtype=weightdtype).astype(dtype) for name in ('path','tape','gain','transition','gradient')}
        mujoco.mj_resetData(model,data);data.qpos[:],data.qvel[:]=source[:9],source[9:]
        delta=np.random.default_rng(61).normal(size=17)*noise*np.asarray(bank['scale'])
        data.qpos[1:]+=delta[:8];data.qvel[:]+=delta[8:]
        mujoco.mj_forward(model,data);returns=[];late=[];rms=[]
        for tick in range(len(path)+720):
            raw=np.r_[data.qpos[1:],data.qvel].astype(obsdtype).astype(dtype)
            if tick<len(path):
                error=raw-path[tick];error[1]=((error[1]+dtype(np.pi))%dtype(2*np.pi))-dtype(np.pi)
                action=np.clip(commands[tick]+feedback[tick]@(error/scale),-1,1)
            else:
                phase=(tick-len(path)+11)%12
                error=raw-last['path'][phase];error[1]=((error[1]+dtype(np.pi))%dtype(2*np.pi))-dtype(np.pi)
                error=error/scale
                base=last['tape'][phase];change=-last['gain'][phase]@error
                low=np.maximum(-1-base,-.45);high=np.minimum(1-base,.45)
                change=np.clip(change,low,high);gradient=last['gradient'][phase]@error
                for _ in range(5):change=np.clip(last['transition'][phase]@change-gradient,low,high)
                action=base+change
                rms.append(float(np.sqrt(np.square(error).mean())))
            action=action.astype(actiondtype)
            x0=data.qpos[0];data.ctrl[:]=action;mujoco.mj_step(model,data,nstep=5)
            reward=float((data.qpos[0]-x0)/env.unwrapped.dt-.1*np.square(action.astype(np.float64)).sum())
            returns.append(reward)
            if tick>=len(path)+600:late.append(reward)
        record=dict(variant=label,dtype=np.dtype(dtype).name,initial_normalized_noise=noise,late_pace=float(np.mean(late)),
                    program_return=float(sum(returns[:len(path)])),final_rms=rms[-1],maximum_gait_rms=max(rms))
        records.append(record);print(record,flush=True)
    report=dict(protocol='restored-state precision and perturbation diagnostic, not reset returns',
                native_ms=(time.perf_counter()-before)*1000,records=records)
    args.output.write_text(json.dumps(report,indent=2)+'\n');env.close();print('native_ms',report['native_ms'])

if __name__=='__main__':main()
