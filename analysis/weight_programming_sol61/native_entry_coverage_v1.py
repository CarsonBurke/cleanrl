"""Separate entry-gate distance and clock sampling on the matched source resets."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference,evaluate
from analysis.weight_space import core


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    args=p.parse_args();core.configure();torch.set_num_threads(1)
    entries=json.loads(Path('benchmarks/weight_programming_sol61/orbit_new_branch_entry_v1.json').read_text())
    template=np.asarray(entries['states'][9])[2:19];scale=np.asarray(entries['bank']['scale'])
    path=np.asarray(entries['bank']['path'][0]);n=8;seed=617088
    best={k:np.full(n,np.inf) for k in ('dense_template','clock_template','any_phase','phase5','phase11')}
    ticks={k:np.zeros(n,int) for k in best};states={k:np.zeros((n,17)) for k in best}
    phases=np.zeros(n,int)
    def observe(tick,envs):
        if not 80<=tick<=500:return
        raw=envs.observations
        eligible=raw[:,8]>7
        distances=np.sqrt(np.square((raw[:,None]-path[None])/scale).mean(-1))
        t=np.sqrt(np.square((raw-template)/scale).mean(-1))
        candidates={'dense_template':t,'clock_template':t if tick%12==0 else np.full(n,np.inf),
                    'any_phase':distances.min(1),'phase5':distances[:,5],'phase11':distances[:,11]}
        for key,value in candidates.items():
            selected=eligible&(value<best[key]);best[key][selected]=value[selected]
            ticks[key][selected]=tick;states[key][selected]=raw[selected]
            if key=='any_phase':phases[selected]=distances[selected].argmin(1)
    ckpt=core.load_control();source=ConcentrationReference(core.build_agent(ckpt.model).actor,8)
    before=time.perf_counter();result=evaluate(Reference(source,core.beta_mean),ckpt,n,seed,on_state=observe)
    run=core.REPO/'runs'/f'HalfCheetah-v4__weight_programming_sol61_native_entry_coverage_v1__1__{int(time.time())}'
    report=dict(protocol='gate diagnosis on previously evaluated exploratory full source episodes',seed=seed,episodes=n,
                source_sha256=ckpt.file_sha256,code_sha256=core.sha256(__file__),seconds=time.perf_counter()-before,
                source_returns=result['return'].tolist(),distances={k:v.tolist() for k,v in best.items()},
                nearest_tick={k:v.tolist() for k,v in ticks.items()},closest_orbit_phase=phases.tolist(),
                nearest_states={k:v.tolist() for k,v in states.items()},tensorboard_run=str(run))
    core.write_json(args.output,report)
    with SummaryWriter(str(run)) as writer:
        writer.add_text('protocol',report['protocol'],0)
        for key,values in best.items():
            for row,value in enumerate(values):writer.add_scalar(f'diagnostics/{key}/nearest_rms',value,row)
    print('returns',result['return'].mean(),flush=True)
    for key,value in best.items():print(key,value.tolist(),'ticks',ticks[key].tolist(),flush=True)

if __name__=='__main__':main()
