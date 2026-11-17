"""Full-reset regression with a native certificate before acquisition handoff.

A frozen PPO actor launches the animal. Short captured-gait intervals interrupt
unstable transients; the full finite-precision hybrid prefix is validated. Observation-triggered native planning
captures an independently stabilized gait; an explicit state-feedback program
then replaces unstable speed interpolation. Every geometrically accepted entry
must also pass a scratch FP32 entry-to-hybrid-to-final-gait certificate before
handoff. Planning and certificate costs are reported separately.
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
from analysis.weight_programming_sol61.native_quantized_planner_v1 import StableQuantizedPlanner
from analysis.weight_programming_sol61.native_entry_certificate_v1 import EntryCertificate
from analysis.weight_programming_sol61.discrete_inverse_transfer_v1 import source_tape
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference,evaluate
from analysis.weight_space import core


class Program(torch.nn.Module):
    def __init__(self,source,bank,program,n,terminal_phase):
        super().__init__();self.source=source;self.terminal_phase=int(terminal_phase)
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
        programmed_base=self.program_tape[j]
        bridge=(programmed_base+torch.bmm(self.program_gain[j],programmed_error[...,None]).squeeze(-1)).clamp(-1,1)
        programmed_delta=-torch.bmm(self.program_gain[j],programmed_error[...,None]).squeeze(-1)
        programmed_low=(-1-programmed_base).clamp_min(-.45)
        programmed_high=(1-programmed_base).clamp_max(.45)
        programmed_delta=programmed_delta.clamp(programmed_low,programmed_high)
        programmed_gradient=torch.bmm(self.program_gradient[j],programmed_error[...,None]).squeeze(-1)
        for _ in range(5):
            programmed_delta=(torch.bmm(self.program_transition[j],programmed_delta[...,None]).squeeze(-1)-programmed_gradient).clamp(programmed_low,programmed_high)
        programmed_gait=programmed_base+programmed_delta
        programmed=torch.where((self.program_opcode[j]==0)[:,None],bridge,programmed_gait)
        phase=(offset-len(self.program_path)+self.terminal_phase)%len(self.gait_path)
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
    parser.add_argument('--seed',type=int,default=617216)
    args=parser.parse_args();core.configure();torch.set_num_threads(1)
    root=Path('benchmarks/weight_programming_sol61')
    entries=json.loads((root/'orbit_new_branch_entry_v1.json').read_text());bank=entries['bank']
    artifact=root/'native_short_dwell_ladder_v1.npz'
    verified=json.loads((root/'native_short_dwell_ladder_v1.json').read_text())
    if not verified['final_saved_program_robust_capture']:
        raise ValueError('Need FP32 whole-prefix robust validation')
    with np.load(artifact) as saved:
        program={name:saved[name].copy() for name in ('program_path','program_tape','program_gain',
                                                      'program_transition','program_gradient','program_opcode')}
        terminal_stage=int(saved['terminal_stage']);terminal_phase=int(saved['terminal_phase'])
    terminal_bank={key:value if key=='scale' else value[:terminal_stage+1] for key,value in bank.items()}
    ckpt=core.load_control();source=ConcentrationReference(core.build_agent(ckpt.model).actor,8)
    reference=Reference(source,core.beta_mean)
    report=dict(seed=args.seed,episodes=args.episodes,code_sha256=core.sha256(__file__),
                source_sha256=ckpt.file_sha256,program_artifact_sha256=core.sha256(artifact),terminal_stage=terminal_stage,terminal_phase=terminal_phase,
                certificate_code_sha256=core.sha256(Path(__file__).with_name('native_entry_certificate_v1.py')),
                certificate_protocol='Newly planned FP32 entry, full102-decision hybrid, then96 final-gait decisions in scratch public physics; each last four cycle paces>12.65 and maximum last48 RMS<.02',
                lineage='Frozen PPO launch plus public-observation native planning, pre-handoff native verification, and programmed locomotion; no additional neural training',arms={})
    before=time.perf_counter();result=evaluate(reference,ckpt,args.episodes,args.seed)
    entry={k:core.summarize(v) for k,v in result.items() if k in ('return','run','ctrl')}
    entry.update(seconds=time.perf_counter()-before,returns=result['return'].tolist(),fails=int((result['return']<5000).sum()))
    report['arms']['source_c8_mean']={'manifest':{'actor_scalars':13263},'modes':{'mean':entry}}
    core.write_json(args.output,report);log_evaluation(args.output,report,'source_c8_mean','mean',entry)
    actor=Program(reference,terminal_bank,program,args.episodes,terminal_phase)
    launched=np.zeros(args.episodes,bool);attempts=np.zeros(args.episodes,int);next_attempt=np.zeros(args.episodes,int);launches=[]
    nearest_gate=np.full(args.episodes,np.inf);nearest_tick=np.zeros(args.episodes,int);previous_attempt_distance=np.full(args.episodes,np.inf)
    env=gymnasium.make('HalfCheetah-v4');planner=StableQuantizedPlanner(env.unwrapped.model,6,96)
    certifier=EntryCertificate(env.unwrapped.model,bank['scale'],program,terminal_bank,terminal_phase)
    planner.scale=np.r_[1.,bank['scale']]
    initial_template=np.asarray(entries['states'][9])[2:19]
    public_initial=core.control.integration_state(env.unwrapped)
    entry_arrays={}
    entry_artifact=args.output.with_name(args.output.stem+'_entries.npz')
    target_path=np.asarray(bank['path'][0]);target_tape=np.asarray(bank['tape'][0])

    def save_planning_progress():
        if entry_arrays:
            np.savez_compressed(entry_artifact,scale=np.asarray(bank['scale'],dtype=np.float32),**entry_arrays)
            report['entry_artifact']=str(entry_artifact)
            report['entry_artifact_sha256']=core.sha256(entry_artifact)
        report['planning_progress']=list(launches)
        report['qp_diagnostics']={key:getattr(planner,key) for key in
                                  ('qp_count','qp_max_raw_residual','qp_max_relative_residual','qp_numerical_rejections')}
        core.write_json(args.output,report)

    def acquire(tick,envs):
        if not 80<=tick<=500:return
        raw=envs.observations.copy()
        rms=np.sqrt(np.square((raw-initial_template)/np.asarray(bank['scale'])).mean(1))
        improved=rms<nearest_gate
        nearest_gate[improved]=rms[improved];nearest_tick[improved]=tick
        chosen=np.flatnonzero((~launched)&(attempts<2)&(rms<.23)&(raw[:,8]>7.)&(tick>=next_attempt)&((attempts==0)|(rms<.85*previous_attempt_distance)))
        if not len(chosen):return
        for row in chosen:
            # Reconstruct only the public q/qdot state in a translation gauge.
            # Never read evaluation-world position, contacts, warmstarts, or time.
            initial=public_initial.copy();initial[1:19]=np.r_[0.,raw[row]]
            attempts[row]+=1;next_attempt[row]=tick+1;previous_attempt_distance[row]=rms[row];before=time.perf_counter()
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
            geometric_accepted=phase==11 and endpoint<1e-4
            planning_seconds=time.perf_counter()-before
            path,tape,gain=(array.astype(np.float32) for array in
                            (np.concatenate(paths),np.concatenate(tapes),np.concatenate(gains)))
            certificate=None;certificate_seconds=0.
            if geometric_accepted:
                verification_start=time.perf_counter()
                certificate=certifier.certify(raw[row],path,tape,gain,hold_steps=96)
                certificate_seconds=time.perf_counter()-verification_start
            accepted=geometric_accepted and certificate['pass']
            rejection_reason=None if accepted else ('planned_endpoint_not_phase11_with_rms_below_1e-4' if not geometric_accepted
                                                    else ';'.join(certificate['rejection_reasons']))
            launches.append(dict(row=int(row),tick=tick,accepted=bool(accepted),geometric_accepted=geometric_accepted,
                                 endpoint_rms=endpoint,seconds=planning_seconds+certificate_seconds,
                                 planning_seconds=planning_seconds,certificate_seconds=certificate_seconds,
                                 certificate=certificate,rejection_reason=rejection_reason,
                                 decisions=sum(len(t) for t in tapes),initial_rms=float(rms[row])))
            # Retain every concrete proposed FP32 entry for audit, including
            # rejected candidates, without feeding any saved program to planning.
            proposed_key=f'attempt_{int(row)}_{int(attempts[row])}'
            entry_arrays[proposed_key+'_start']=raw[row].copy()
            entry_arrays[proposed_key+'_path']=path
            entry_arrays[proposed_key+'_tape']=tape
            entry_arrays[proposed_key+'_gain']=gain
            launches[-1]['planned_artifact_key']=proposed_key
            print('entry',launches[-1],flush=True)
            if accepted:
                length=len(tape)
                actor.entry_path[row,:length].copy_(torch.as_tensor(path,device=core.DEVICE,dtype=torch.float32))
                actor.entry_tape[row,:length].copy_(torch.as_tensor(tape,device=core.DEVICE,dtype=torch.float32))
                actor.entry_gain[row,:length].copy_(torch.as_tensor(gain,device=core.DEVICE,dtype=torch.float32))
                actor.entry_length[row]=length;actor.age[row]=0;launched[row]=True
                key=f'entry_{int(row)}'
                entry_arrays[key+'_start']=raw[row].copy()
                entry_arrays[key+'_path']=path.astype(np.float32)
                entry_arrays[key+'_tape']=tape.astype(np.float32)
                entry_arrays[key+'_gain']=gain.astype(np.float32)
                entry_arrays[key+'_normalizer_row']=np.asarray(int(row)%len(ckpt.obs_means))
                launches[-1]['artifact_key']=key
            save_planning_progress()

    before=time.perf_counter()
    try:result=evaluate(actor,ckpt,args.episodes,args.seed,on_state=acquire)
    finally:env.close()
    entry={k:core.summarize(v) for k,v in result.items() if k in ('return','run','ctrl')}
    if entry_arrays:
        np.savez_compressed(entry_artifact,scale=np.asarray(bank['scale'],dtype=np.float32),**entry_arrays)
        report['entry_artifact']=str(entry_artifact)
        report['entry_artifact_sha256']=core.sha256(entry_artifact)
    entry.update(seconds=time.perf_counter()-before,returns=result['return'].tolist(),fails=int((result['return']<5000).sum()),
                 final_policy_selection_fraction_by_episode=result['orbit_fraction'].tolist(),planning=launches,
                 entry_gate_min_rms=nearest_gate.tolist(),entry_gate_nearest_tick=nearest_tick.tolist(),
                 planning_seconds_total=sum(x['planning_seconds'] for x in launches),
                 certificate_seconds_total=sum(x['certificate_seconds'] for x in launches),
                 planning_and_certificate_seconds_total=sum(x['seconds'] for x in launches),
                 geometrically_accepted_entries=sum(x['geometric_accepted'] for x in launches),
                 certificate_pass_count=sum(x['certificate'] is not None and x['certificate']['pass'] for x in launches),
                 certificate_rejection_count=sum(x['certificate'] is not None and not x['certificate']['pass'] for x in launches),
                 dynamic_entry_buffers_bytes=sum(getattr(actor,k).numel()*getattr(actor,k).element_size()
                                                for k in ('entry_path','entry_tape','entry_gain','entry_length','age')),
                 paired_vs_source=core.paired(result['return'],report['arms']['source_c8_mean']['modes']['mean']['returns']))
    scalars=13263+sum(v.size for v in program.values())+sum(np.asarray(terminal_bank[k][-1]).size for k in ('path','tape','gain','transition','gradient'))
    report['arms']['native_hybrid_program_entry_v6']={'manifest':{'actor_scalars':scalars},'modes':{'mean':entry}}
    report['qp_diagnostics']={key:getattr(planner,key) for key in ('qp_count','qp_max_raw_residual','qp_max_relative_residual','qp_numerical_rejections')}
    report['sources']=source_snapshot()
    core.write_json(args.output,report);log_evaluation(args.output,report,'native_hybrid_program_entry_v6','mean',entry)
    print('full_reset',entry['return'],'paired',entry['paired_vs_source'],'seconds',entry['seconds'],flush=True)

if __name__=='__main__':main()
