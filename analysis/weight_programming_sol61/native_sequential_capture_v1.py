"""Complete capture with native short-horizon corrections before local feedback.

A locally stabilizing gait controller need not recover a nearby contact state.
Continue bounded nonlinear planning around the same physical cycle until native
hold replay demonstrates entry. No state teleportation or source fallback.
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
    p.add_argument('bridge',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--entries',type=Path,default=Path('benchmarks/weight_programming_sol61/orbit_new_branch_entry_v1.json'))
    args=p.parse_args();core.configure();torch.set_num_threads(1)
    bridge=json.loads(args.bridge.read_text());entries=json.loads(args.entries.read_text())
    if bridge['entries_sha256']!=core.sha256(args.entries):raise ValueError('Bridge entry mismatch')
    trial=min((t for t in bridge['trials'] if t['fraction']==1),key=lambda t:t['rms'])
    bank=entries['bank'];path=np.asarray(bank['path'][0]);tape=np.asarray(bank['tape'][0])
    current=np.asarray(trial['states'][-1]);phase=bridge['phase'];physical=np.asarray(entries['states'][bridge['row']])
    env=gymnasium.make('HalfCheetah-v4');planner=TransferPlanner(env.unwrapped.model,6,96)
    planner.scale=np.r_[1.,bank['scale']]
    fixed={k:v if k=='scale' else [v[0],v[0]] for k,v in bank.items()}
    run=core.REPO/'runs'/f'HalfCheetah-v4__weight_programming_sol61_native_sequential_capture_v1__1__{int(time.time())}'
    report=dict(protocol='captured-state continuous native acquisition, not reset returns',
                bridge_sha256=core.sha256(args.bridge),entries_sha256=core.sha256(args.entries),
                tensorboard_run=str(run),chunks=[])
    try:
        with SummaryWriter(str(run)) as writer:
            for chunk in range(6):
                target_phase=(phase+6)%len(path)
                planner.goal=np.r_[0.,path[target_phase]]
                commands=tape[(phase+np.arange(6))%len(tape)]
                planner.ledger.clear();before=time.perf_counter()
                states,commands,gain,old,cost=planner.plan(current,commands)
                current=states[-1].copy();phase=target_phase
                error=current[1:]-path[phase];error[1]=(error[1]+np.pi)%(2*np.pi)-np.pi
                rms=float(np.sqrt(np.square(error/np.asarray(bank['scale'])).mean()))
                terminal=physical.copy();terminal[1:19]=current
                hold=branch(fixed,terminal[None],np.array([phase]),0.,horizon=720)
                late=float(hold['late_return_per_step'][0])
                record=dict(chunk=chunk,phase=phase,rms=rms,seconds=time.perf_counter()-before,
                            states=states.tolist(),commands=commands.tolist(),gain=gain.tolist(),
                            iterations=list(planner.ledger),fixed_hold=hold)
                report['chunks'].append(record)
                writer.add_scalar('diagnostics/terminal_rms',rms,chunk)
                writer.add_scalar('diagnostics/fixed_late_pace_1000',late*1000,chunk);writer.flush()
                print('chunk',chunk,'rms',rms,'fixed_late',late,'seconds',record['seconds'],flush=True)
                if late>8.5:
                    record['accelerated_hold']=branch(bank,terminal[None],np.array([phase]),.028,horizon=720)
                    print('accelerated',record['accelerated_hold']['late_return_per_step'],flush=True)
                    core.write_json(args.output,report);break
                core.write_json(args.output,report)
    finally:env.close()

if __name__=='__main__':main()
