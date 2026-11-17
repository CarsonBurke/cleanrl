"""Compile successful native entries into a verified affine controller library.

A frozen launch actor supplies motion until a public-model counterfactual
accepts a nearby library entry. No online weight optimization runs. Entries,
hybrid transitions and terminal control remain bounded FP32 CUDA policies.
Reference and fused steering are measured over actual full-reset episodes.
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
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.native_entry_library_v1 import EntryLibrary
from analysis.weight_programming_sol61.native_hybrid_kernel_v1 import HybridGraph
from analysis.weight_programming_sol61.native_program_reset_v5 import Program
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference,evaluate
from analysis.weight_space import core


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--seed',type=int,default=617088);p.add_argument('--episodes',type=int,default=8)
    args=p.parse_args();core.configure();torch.set_num_threads(1)
    root=Path('benchmarks/weight_programming_sol61')
    entry_file=root/'native_program_reset_v5_entries.npz';hybrid_file=root/'native_short_dwell_ladder_v1.npz'
    entries=json.loads((root/'orbit_new_branch_entry_v1.json').read_text());bank=entries['bank']
    with np.load(hybrid_file) as f:
        program={k:f[k].copy() for k in ('program_path','program_tape','program_gain','program_opcode','program_transition','program_gradient')}
        terminal_stage=int(f['terminal_stage']);terminal_phase=int(f['terminal_phase'])
    terminal_bank={k:v if k=='scale' else v[:terminal_stage+1] for k,v in bank.items()}
    env=gymnasium.make('HalfCheetah-v4');library=EntryLibrary(entry_file,hybrid_file,env.unwrapped.model)
    ckpt=core.load_control();source=ConcentrationReference(core.build_agent(ckpt.model).actor,8)
    reference=Reference(source,core.beta_mean)
    report=dict(seed=args.seed,episodes=args.episodes,code_sha256=core.sha256(__file__),source_sha256=ckpt.file_sha256,
                entry_artifact_sha256=core.sha256(entry_file),hybrid_artifact_sha256=core.sha256(hybrid_file),
                protocol='Actual full1000reset episodes; frozen affine entries selected by public-model certificates, no online optimization.',
                max_queries_per_episode=16,max_candidates_per_event=2,arms={},comparators={})
    cached=json.loads((root/'native_program_reset_v5.json').read_text())
    if cached['seed']==args.seed and cached['episodes']==args.episodes and cached['source_sha256']==ckpt.file_sha256:
        report['comparators']['source_c8_mean']={'from':str(root/'native_program_reset_v5.json'),
                                                'returns':cached['arms']['source_c8_mean']['modes']['mean']['returns']}
        prior=json.loads((root/'native_previous_best_comparison_v5.json').read_text())
        report['comparators']['previous_best']={'from':str(root/'native_previous_best_comparison_v5.json'),
                                               'returns':prior['arms']['previous_best_ladder_landing_v1']['modes']['mean']['returns']}
    else:
        result=evaluate(reference,ckpt,args.episodes,args.seed)
        report['comparators']['source_c8_mean']={'returns':result['return'].tolist()}
    n=args.episodes
    static_scalars=13263+sum(a.size for a in program.values())+sum(sum(entry[k].size for k in ('start','path','tape','gain')) for entry in library.entries)
    static_scalars+=sum(np.asarray(terminal_bank[k][-1]).size for k in ('path','tape','gain','transition','gradient'))
    try:
        for name,capture in [('native_library_reference_v1',CapturedActor),('native_library_fused_v1',HybridGraph)]:
            actor=Program(reference,terminal_bank,program,n,terminal_phase)
            launched=np.zeros(n,bool);queries=np.zeros(n,int);best_distance=np.full(n,np.inf)
            launch_tick=np.full(n,-1,int);launch_length=np.zeros(n,int);query_log=[]
            late_reward=np.zeros(n);late_error=np.zeros(n);late_selected=np.zeros(n,int)
            def acquire(tick,envs):
                if not 80<=tick<=700:return
                raw=envs.observations.copy()
                for row in range(n):
                    if launched[row] or queries[row]>=16 or raw[row,8]<7:continue
                    distance=library.distances(raw[row]);order=np.argsort(distance)
                    nearest=float(distance[order[0]])
                    if nearest>=.9*best_distance[row]:continue
                    best_distance[row]=nearest
                    for index in order[:2]:
                        if queries[row]>=16:break
                        checked=library.certify(raw[row],int(index),hold_steps=96)
                        queries[row]+=1
                        query_log.append(dict(row=row,tick=tick,entry=library.entries[int(index)]['name'],
                                              initial_rms=float(distance[index]),**checked))
                        if not checked['pass']:continue
                        entry=library.entries[int(index)];length=len(entry['tape'])
                        actor.entry_path[row,:length].copy_(torch.as_tensor(entry['path'],device=core.DEVICE,dtype=torch.float32))
                        actor.entry_tape[row,:length].copy_(torch.as_tensor(entry['tape'],device=core.DEVICE,dtype=torch.float32))
                        actor.entry_gain[row,:length].copy_(torch.as_tensor(entry['gain'],device=core.DEVICE,dtype=torch.float32))
                        actor.entry_length[row]=length;actor.age[row]=0;launched[row]=True
                        launch_tick[row]=tick;launch_length[row]=length
                        print(name,'entry',row,tick,entry['name'],'rms',float(distance[index]),
                              'predicted_late',checked['late_pace'],flush=True)
                        break
            def observe(tick,before,action,reward):
                if tick<880:return
                late_reward[:]+=reward
                age=tick-launch_tick
                selected=(launch_tick>=0)&(age>=launch_length+len(program['program_path']))
                if not selected.any():return
                phase=(age-launch_length-len(program['program_path'])+terminal_phase)%12
                goal=np.asarray(terminal_bank['path'][-1])[phase]
                error=before-goal;error[:,1]=(error[:,1]+np.pi)%(2*np.pi)-np.pi
                rms=np.sqrt(np.square(error/np.asarray(bank['scale'])).mean(1))
                late_error[selected]+=rms[selected];late_selected[selected]+=1
            before=time.perf_counter()
            result=evaluate(actor,ckpt,n,args.seed,on_state=acquire,observe=observe,capture_factory=capture)
            seconds=time.perf_counter()-before
            record={k:core.summarize(v) for k,v in result.items() if k in ('return','run','ctrl')}
            record.update(seconds=seconds,returns=result['return'].tolist(),fails=int((result['return']<5000).sum()),
                          final_policy_selection_fraction_by_episode=result['orbit_fraction'].tolist(),
                          launch_tick=launch_tick.tolist(),query_count_by_episode=queries.tolist(),certificates=query_log,
                          model_seconds_total=sum(x['seconds'] for x in query_log),
                          late_120_step_mean_reward=(late_reward/120).tolist(),
                          late_selected_gait_rms=[float(late_error[i]/late_selected[i]) if late_selected[i] else None for i in range(n)])
            for comp,values in report['comparators'].items():record['paired_vs_'+comp]=core.paired(result['return'],values['returns'])
            report['arms'][name]={'manifest':{'actor_scalars':static_scalars},'modes':{'mean':record}}
            core.write_json(args.output,report);log_evaluation(args.output,report,name,'mean',record)
            print(name,'full_reset',record['return'],'seconds',seconds,'model_seconds',record['model_seconds_total'],
                  'queries',queries.tolist(),flush=True)
        report['sources']=source_snapshot();core.write_json(args.output,report)
    finally:env.close()

if __name__=='__main__':main()
