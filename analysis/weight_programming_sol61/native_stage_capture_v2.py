"""Join verified speed stages through continuous bounded native transitions.

Replace clocked interpolation with explicit six-decision torque programs. Each
accepted stage must pass uninterrupted native feedback replay from its reached
state. The source supplies only the original naturally captured approach.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import gymnasium
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from analysis.weight_programming_sol61.native_forward_transfer_v3 import TransferPlanner
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_space import core


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--entries',type=Path,default=Path('benchmarks/weight_programming_sol61/orbit_new_branch_entry_v1.json'))
    p.add_argument('--iterations',type=int,default=128)
    p.add_argument('--resume',type=Path)
    args=p.parse_args();core.configure();torch.set_num_threads(1)
    capture=json.loads(args.capture.read_text());entries=json.loads(args.entries.read_text())
    if capture['entries_sha256']!=core.sha256(args.entries):raise ValueError('Capture lineage mismatch')
    bank=entries['bank'];acquisition=capture['chunks'][-1]
    if acquisition['fixed_hold']['late_return_per_step'][0]<8.5:raise ValueError('Need verified low-speed capture')
    current=np.asarray(acquisition['states'][-1]);phase=acquisition['phase'];first_stage=1
    if args.resume:
        earlier=json.loads(args.resume.read_text())
        if earlier['entries_sha256']!=core.sha256(args.entries):raise ValueError('Stage resume lineage mismatch')
        last=earlier['stages'][-1]
        current=np.asarray(last['states'][-1]);phase=last['phase']
        first_stage=last['stage']+int(last['accepted'])
    # State extras only contain simulator caches; every q/qdot below is reached
    # by the concatenated native commands, never copied from an orbit target.
    physical=np.asarray(entries['states'][0]).copy()
    env=gymnasium.make('HalfCheetah-v4');planner=TransferPlanner(env.unwrapped.model,6,args.iterations)
    planner.scale=np.r_[1.,bank['scale']]
    run=core.REPO/'runs'/f'HalfCheetah-v4__weight_programming_sol61_native_stage_capture_v2__1__{int(time.time())}'
    report=dict(protocol='continuous captured-state staged acquisition, not reset return',
                capture_sha256=core.sha256(args.capture),entries_sha256=core.sha256(args.entries),
                resume_sha256=core.sha256(args.resume) if args.resume else None,
                tensorboard_run=str(run),stages=[],completed=False)
    try:
        with SummaryWriter(str(run)) as writer:
            index=0
            for stage in range(first_stage,len(bank['path'])):
                path=np.asarray(bank['path'][stage]);tape=np.asarray(bank['tape'][stage])
                expected=float(path[:,8].mean()-.1*np.square(tape).sum(1).mean())
                program={k:v if k=='scale' else [v[stage],v[stage]] for k,v in bank.items()}
                captured=False
                for correction in range(6):
                    goal_phase=(phase+6)%len(path);planner.goal=np.r_[0.,path[goal_phase]]
                    commands=tape[(phase+np.arange(6))%len(tape)]
                    planner.ledger.clear();before=time.perf_counter()
                    states,commands,gain,old,cost=planner.plan(current,commands)
                    current=states[-1].copy();phase=goal_phase
                    terminal=physical.copy();terminal[1:19]=current
                    hold=branch(program,terminal[None],np.array([phase]),0.,horizon=720)
                    late=float(hold['late_return_per_step'][0])
                    error=(current[1:]-path[phase])/np.asarray(bank['scale'])
                    rms=float(np.sqrt(np.square(error).mean()))
                    captured=late>expected-.25
                    record=dict(stage=stage,correction=correction,phase=phase,rms=rms,late_pace=late,
                                expected_pace=expected,accepted=captured,seconds=time.perf_counter()-before,
                                states=states.tolist(),commands=commands.tolist(),gain=gain.tolist(),
                                iterations=list(planner.ledger),hold=hold)
                    report['stages'].append(record)
                    writer.add_scalar('diagnostics/stage',stage,index)
                    writer.add_scalar('diagnostics/late_pace_1000',late*1000,index)
                    writer.add_scalar('diagnostics/terminal_rms',rms,index);writer.flush();index+=1
                    core.write_json(args.output,report)
                    print('stage',stage,'correction',correction,'rms',rms,'late',late,'accepted',captured,flush=True)
                    if captured:break
                if not captured:break
                if stage==len(bank['path'])-1:
                    report['completed']=True;core.write_json(args.output,report)
    finally:env.close()

if __name__=='__main__':main()
