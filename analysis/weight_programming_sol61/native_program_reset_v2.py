"""Full-reset evaluation of native acquisition and programmed speed transitions.

A frozen PPO actor launches the animal. Observation-triggered native planning
captures an independently stabilized gait; an explicit state-feedback program
then replaces unstable speed interpolation. Planning uses the public native
model and q/qdot observations. This prototype reports its planning cost.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import gymnasium
import numpy as np
import torch
from analysis.weight_programming_sol61.compiled import ConcentrationReference,source_snapshot
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.native_forward_transfer_v3 import TransferPlanner
from analysis.weight_programming_sol61.discrete_inverse_transfer_v1 import source_tape
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference,evaluate
from analysis.weight_space import core


class Program(torch.nn.Module):
    def __init__(self,source,bank,program,n):
        super().__init__();self.source=source
        for name,array in program.items():self.register_buffer(name,torch.tensor(array,device=core.DEVICE,dtype=torch.float32))
        for name,value in [('scale',bank['scale']),('gait_path',bank['path'][-1]),('gait_tape',bank['tape'][-1]),
                           ('gait_gain',bank['gain'][-1]),('gait_matrix',bank['transition'][-1]),('gait_gradient',bank['gradient'][-1])]:
            self.register_buffer(name,torch.tensor(value,device=core.DEVICE,dtype=torch.float32))
        self.register_buffer('age',torch.full((n,),-1,device=core.DEVICE,dtype=torch.long))
        self.register_buffer('entry_length',torch.zeros(n,device=core.DEVICE,dtype=torch.long))
        self.register_buffer('entry_path',torch.zeros(n,36,17,device=core.DEVICE))
        self.register_buffer('entry_tape',torch.zeros(n,36,6,device=core.DEVICE))
        self.register_buffer('entry_gain',torch.zeros(n,36,6,17,device=core.DEVICE))
        self.register_buffer('rows',torch.arange(n,device=core.DEVICE))

    def reset(self):self.age.fill_(-1)

    def error(self,raw,desired):
        difference=raw-desired
        difference=torch.cat((difference[:,:1],((difference[:,1:2]+np.pi)%(2*np.pi)-np.pi),difference[:,2:]),-1)
        return difference/self.scale

    def forward(self,x):
        raw=x[:,17:];age=self.age
        first=age.clamp(0,35);offset=age-self.entry_length
        j=offset.clamp(0,len(self.program_path)-1)
        entry_error=self.error(raw,self.entry_path[self.rows,first])
        entry=(self.entry_tape[self.rows,first]+torch.bmm(self.entry_gain[self.rows,first],entry_error[...,None]).squeeze(-1)).clamp(-1,1)
        programmed_error=self.error(raw,self.program_path[j])
        programmed=(self.program_tape[j]+torch.bmm(self.program_gain[j],programmed_error[...,None]).squeeze(-1)).clamp(-1,1)
        phase=(offset-len(self.program_path)+11)%len(self.gait_path)
        gait_error=self.error(raw,self.gait_path[phase])[...,None]
        tape=self.gait_tape[phase]
        delta=-(self.gait_gain[phase]@gait_error).squeeze(-1)
        low=(-1-tape).clamp_min(-.45);high=(1-tape).clamp_max(.45)
        delta=delta.clamp(low,high)
        gradient=(self.gait_gradient[phase]@gait_error).squeeze(-1)
        for _ in range(5):delta=((self.gait_matrix[phase]@delta[...,None]).squeeze(-1)-gradient).clamp(low,high)
        gait=tape+delta
        control=torch.where((offset<len(self.program_path))[:,None],programmed,gait)
        control=torch.where((age<self.entry_length)[:,None],entry,control)
        control=torch.where((age<0)[:,None],self.source(x)[:,:6],control)
        active=((age>=0)&(offset>=len(self.program_path))).float();entered=(age==0).float()
        rms=torch.sqrt(torch.mean(gait_error.squeeze(-1).square(),1))
        self.age.copy_(torch.where(age>=0,age+1,age))
        return torch.cat((control,active[:,None],entered[:,None],rms[:,None]),-1)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--episodes',type=int,default=8)
    parser.add_argument('--seed',type=int,default=617088)
    args=parser.parse_args();core.configure();torch.set_num_threads(1)
    root=Path('benchmarks/weight_programming_sol61')
    entries=json.loads((root/'orbit_new_branch_entry_v1.json').read_text());bank=entries['bank']
    first=json.loads((root/'native_stage_capture_v1.json').read_text())
    second=json.loads((root/'native_stage_capture_v2.json').read_text())
    if not second['completed'] or second['resume_sha256']!=core.sha256(root/'native_stage_capture_v1.json'):
        raise ValueError('Need complete continuous speed program')
    stages=first['stages']+second['stages']
    for left,right in zip(stages,stages[1:]):
        if not np.allclose(left['states'][-1],right['states'][0],rtol=0,atol=1e-10):raise ValueError('Discontinuous program')
    program={'program_path':np.concatenate([np.asarray(s['states'])[:-1,1:] for s in stages]),
             'program_tape':np.concatenate([s['commands'] for s in stages]),
             'program_gain':np.concatenate([np.asarray(s['gain'])[:,:,1:] for s in stages])}
    if stages[0]['phase']!=5 or stages[-1]['phase']!=11:raise ValueError('Unexpected program phase')
    ckpt=core.load_control();source=ConcentrationReference(core.build_agent(ckpt.model).actor,8)
    reference=Reference(source,core.beta_mean)
    report=dict(seed=args.seed,episodes=args.episodes,code_sha256=core.sha256(__file__),
                source_sha256=ckpt.file_sha256,stage_program_sha256=[core.sha256(root/f'native_stage_capture_v{i}.json') for i in (1,2)],
                lineage='Frozen PPO launch plus native programmed capture and locomotion; no additional neural training',arms={})
    before=time.perf_counter();result=evaluate(reference,ckpt,args.episodes,args.seed)
    entry={k:core.summarize(v) for k,v in result.items() if k in ('return','run','ctrl')}
    entry.update(seconds=time.perf_counter()-before,returns=result['return'].tolist(),fails=int((result['return']<5000).sum()))
    report['arms']['source_c8_mean']={'manifest':{'actor_scalars':13263},'modes':{'mean':entry}}
    core.write_json(args.output,report);log_evaluation(args.output,report,'source_c8_mean','mean',entry)
    actor=Program(reference,bank,program,args.episodes)
    launched=np.zeros(args.episodes,bool);attempts=np.zeros(args.episodes,int);next_attempt=np.zeros(args.episodes,int);launches=[]
    nearest_gate=np.full(args.episodes,np.inf);nearest_tick=np.zeros(args.episodes,int)
    env=gymnasium.make('HalfCheetah-v4');planner=TransferPlanner(env.unwrapped.model,6,96)
    planner.scale=np.r_[1.,bank['scale']]
    initial_template=np.asarray(entries['states'][9])[2:19]
    target_path=np.asarray(bank['path'][0]);target_tape=np.asarray(bank['tape'][0])

    def acquire(tick,envs):
        if not 80<=tick<=500:return
        raw=envs.observations.copy()
        rms=np.sqrt(np.square((raw-initial_template)/np.asarray(bank['scale'])).mean(1))
        improved=rms<nearest_gate
        nearest_gate[improved]=rms[improved];nearest_tick[improved]=tick
        chosen=np.flatnonzero((~launched)&(attempts<2)&(rms<.15)&(raw[:,8]>7.)&(tick>=next_attempt))
        if not len(chosen):return
        physical=core.capture_states(envs,chosen)
        for row,initial in zip(chosen,physical):
            attempts[row]+=1;next_attempt[row]=tick+18;before=time.perf_counter()
            commands,_=source_tape(ckpt,initial,int(row),6)
            current=np.r_[0.,raw[row]]
            paths,tapes,gains=[],[],[]
            phase=None
            for chunk in range(6):
                goal_phase=5 if chunk%2==0 else 11
                planner.goal=np.r_[0.,target_path[goal_phase]]
                if chunk:commands=target_tape[(phase+np.arange(6))%12]
                planner.iterations=128 if chunk==0 else 96
                states,commands,gain,_,_=planner.plan(current,commands)
                current=states[-1];phase=goal_phase
                paths.append(states[:-1,1:]);tapes.append(commands);gains.append(gain[:,:,1:])
                difference=current[1:]-target_path[phase]
                difference[1]=(difference[1]+np.pi)%(2*np.pi)-np.pi
                error=difference/np.asarray(bank['scale'])
                endpoint=float(np.sqrt(np.square(error).mean()))
                if phase==11 and endpoint<1e-4:break
            accepted=phase==11 and endpoint<1e-4
            elapsed=time.perf_counter()-before
            launches.append(dict(row=int(row),tick=tick,accepted=accepted,endpoint_rms=endpoint,seconds=elapsed,
                                 decisions=sum(len(t) for t in tapes),initial_rms=float(rms[row])))
            print('entry',launches[-1],flush=True)
            if accepted:
                path,tape,gain=np.concatenate(paths),np.concatenate(tapes),np.concatenate(gains)
                length=len(tape)
                actor.entry_path[row,:length].copy_(torch.as_tensor(path,device=core.DEVICE,dtype=torch.float32))
                actor.entry_tape[row,:length].copy_(torch.as_tensor(tape,device=core.DEVICE,dtype=torch.float32))
                actor.entry_gain[row,:length].copy_(torch.as_tensor(gain,device=core.DEVICE,dtype=torch.float32))
                actor.entry_length[row]=length;actor.age[row]=0;launched[row]=True

    before=time.perf_counter()
    try:result=evaluate(actor,ckpt,args.episodes,args.seed,on_state=acquire)
    finally:env.close()
    entry={k:core.summarize(v) for k,v in result.items() if k in ('return','run','ctrl')}
    entry.update(seconds=time.perf_counter()-before,returns=result['return'].tolist(),fails=int((result['return']<5000).sum()),
                 final_policy_selection_fraction_by_episode=result['orbit_fraction'].tolist(),planning=launches,
                 entry_gate_min_rms=nearest_gate.tolist(),entry_gate_nearest_tick=nearest_tick.tolist(),
                 planning_seconds_total=sum(x['seconds'] for x in launches),
                 dynamic_entry_buffers_bytes=sum(getattr(actor,k).numel()*getattr(actor,k).element_size()
                                                for k in ('entry_path','entry_tape','entry_gain','entry_length','age')),
                 paired_vs_source=core.paired(result['return'],report['arms']['source_c8_mean']['modes']['mean']['returns']))
    scalars=13263+sum(v.size for v in program.values())+sum(np.asarray(bank[k][-1]).size for k in ('path','tape','gain','transition','gradient'))
    report['arms']['native_program_mpc_entry_v2']={'manifest':{'actor_scalars':scalars},'modes':{'mean':entry}}
    report['sources']=source_snapshot()
    core.write_json(args.output,report);log_evaluation(args.output,report,'native_program_mpc_entry_v2','mean',entry)
    print('full_reset',entry['return'],'paired',entry['paired_vs_source'],'seconds',entry['seconds'],flush=True)

if __name__=='__main__':main()
