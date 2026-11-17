"""Let actual bounded tracking, rather than an RMS cutoff, decide acquisition."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_space import core


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bridge',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--entries',type=Path,default=Path('benchmarks/weight_programming_sol61/orbit_new_branch_entry_v1.json'))
    args=parser.parse_args();core.configure();torch.set_num_threads(1)
    source=json.loads(args.bridge.read_text());entries=json.loads(args.entries.read_text())
    if source['entries_sha256']!=core.sha256(args.entries):raise ValueError('Entry lineage mismatch')
    candidates=[x for x in source['trials'] if x['fraction']==1.]
    if not candidates:raise ValueError('Need an actual full-target acquisition attempt')
    bank=entries['bank'];phase=source['phase'];row=source['row']
    initial=np.asarray(entries['states'][row]);terminal=np.tile(initial,(len(candidates),1))
    for slot,trial in enumerate(candidates):terminal[slot,1:19]=trial['states'][-1]
    fixed={k:v if k=='scale' else [v[0],v[0]] for k,v in bank.items()}
    run=core.REPO/'runs'/f'HalfCheetah-v4__weight_programming_sol61_native_bridge_hold_v1__1__{int(time.time())}'
    report=dict(protocol='captured-state native acquisition hold, not full-reset return',
                bridge_sha256=core.sha256(args.bridge),entries_sha256=core.sha256(args.entries),
                tensorboard_run=str(run),arms={})
    with SummaryWriter(str(run)) as writer:
        for name,program,rate in [('fixed',fixed,0.),('accelerate',bank,.028)]:
            result=branch(program,terminal,np.full(len(candidates),phase),rate,horizon=720)
            report['arms'][name]=result;core.write_json(args.output,report)
            for slot,value in enumerate(result['late_return_per_step']):
                writer.add_scalar(f'diagnostics/{name}/late_pace_1000',value*1000,slot)
            writer.flush();print(name,result['late_return_per_step'],result['stage_at_checkpoints'][-1],flush=True)

if __name__=='__main__':main()
