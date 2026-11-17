"""Native replay of a planner's proposed terminal cycle, without resetting it."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import gymnasium
import mujoco
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    source=json.loads(args.input.read_text())
    env=gymnasium.make('HalfCheetah-v4')
    model,data=env.unwrapped.model,env.unwrapped.data
    scale=np.r_[np.ones(9)*.4,np.ones(9)*12];scale[0]=1
    period=source['arguments']['period']
    results=[]
    before=time.perf_counter()
    for index,plan in enumerate(source['plans']):
        path=np.asarray(plan['planned_states'])[-period-1:]
        tape=np.asarray(plan['planned_tape'])[-period:]
        gain=np.asarray(plan['planned_gain'])[-period:,:,:18]
        mujoco.mj_resetData(model,data)
        data.qpos[:],data.qvel[:]=path[-1,:9],path[-1,9:]
        mujoco.mj_forward(model,data)
        rewards,errors=[],[]
        for tick in range(period*24):
            phase=tick%period
            current=np.r_[data.qpos,data.qvel]
            error=(current-path[phase])/scale
            error[0]=0
            error[2]=(current[2]-path[phase,2]+np.pi)%(2*np.pi)-np.pi
            error[2]/=scale[2]
            command=np.clip(tape[phase]+gain[phase]@error,-1,1)
            data.ctrl[:]=command
            x0=data.qpos[0]
            mujoco.mj_step(model,data,nstep=5)
            rewards.append((data.qpos[0]-x0)/env.unwrapped.dt-.1*np.square(command).sum())
            errors.append(float(np.sqrt(np.square(error[1:]).mean())))
        results.append(dict(plan=index,initial_pace=float(np.mean(rewards[:period*4])),
                            late_pace=float(np.mean(rewards[-period*4:])),
                            final_rms=errors[-1],mean_pace=float(np.mean(rewards))))
    report=dict(protocol='restored terminal-state uninterrupted feedback-cycle audit; not reset return',
                input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                native_ms=(time.perf_counter()-before)*1000,results=results)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    for r in results:print(r)
    print('native_ms',report['native_ms'])
    env.close()

if __name__=='__main__':main()
