"""Refine one native short acquisition without an arbitrary terminal RMS gate.

Each attempt preserves its own convergence records. Full-target attempts are
held under the actual bounded tracker regardless of their coordinate RMS.

This revisits an unresolved bridge with contact-local iLQR, accurate bounded
motor QPs, and terminal continuation. Intermediate poses and rotations are
unrestricted; every accepted trajectory is forward-feasible from one captured
natural approach. It is not ordinary-reset performance evidence.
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
from analysis.weight_programming_sol61.native_ilqr_acquisition_v3 import Planner
from analysis.weight_programming_sol61.native_ilqr_recurrence_v3 import Planner as AccuratePlanner
from analysis.weight_programming_sol61.discrete_inverse_transfer_v1 import source_tape
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_space import core


class TransferPlanner(Planner):
    box_step=staticmethod(AccuratePlanner.box_step)

    def objective(self,states,commands):
        difference=states[-1]-self.goal
        difference[2]=(difference[2]+np.pi)%(2*np.pi)-np.pi
        error=difference/self.scale
        error[0]=0
        return .5*1000*np.square(error).sum()+1e-4*np.square(commands).sum()

    def backward(self,states,commands,a,b):
        before=time.perf_counter()
        difference=states[-1]-self.goal
        difference[2]=(difference[2]+np.pi)%(2*np.pi)-np.pi
        vx=1000*difference/self.scale
        vx[0]=0
        vxx=1000*np.eye(18);vxx[0,0]=0
        feedforward,gain=np.zeros_like(commands),np.zeros((len(commands),6,18))
        for t in reversed(range(len(commands))):
            qx=a[t].T@vx;qu=2e-4*commands[t]+b[t].T@vx
            qxx=a[t].T@vxx@a[t]
            quu=2e-4*np.eye(6)+b[t].T@vxx@b[t]
            qux=b[t].T@vxx@a[t]
            stable=quu+self.regularization*np.eye(6)
            k,free=self.box_step(stable,qu,-1-commands[t],1-commands[t])
            feedback=np.zeros((6,18))
            if free.any():feedback[free]=-np.linalg.solve(stable[np.ix_(free,free)],qux[free])
            feedforward[t],gain[t]=k,feedback
            vx=qx+feedback.T@qu+qux.T@k+feedback.T@quu@k
            vxx=qxx+feedback.T@qux+qux.T@feedback+feedback.T@quu@feedback
            vxx=.5*(vxx+vxx.T)
        self.timing['backward']+=time.perf_counter()-before
        return feedforward,gain


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--steps',type=int,default=6)
    p.add_argument('--initial-bridge',type=Path)
    p.add_argument('--iterations',type=int,default=512)
    p.add_argument('--attempts',type=int,default=1)
    p.add_argument('--initial-fraction',type=float,default=1.)
    p.add_argument('--entries',type=Path,default=Path('benchmarks/weight_programming_sol61/orbit_new_branch_entry_v1.json'))
    args=p.parse_args()
    core.configure();torch.set_num_threads(1)
    entries=json.loads(args.entries.read_text());bank=entries['bank']
    row=int(np.argmin(entries['initial_rms']));physical=np.asarray(entries['states'][row])
    start=physical[1:19].copy();steps=args.steps
    ckpt=core.load_control();commands,original_raw=source_tape(ckpt,physical,row,steps)
    original=np.r_[0.,original_raw]
    path=np.asarray(bank['path'][0]);scale=np.asarray(bank['scale'])
    phase=int(np.square((path-original_raw)/scale).mean(1).argmin())
    target=np.r_[0.,path[phase]]
    if args.initial_bridge:
        earlier=json.loads(args.initial_bridge.read_text())
        if (earlier['entries_sha256']!=core.sha256(args.entries)
                or earlier['phase']!=phase or earlier['row']!=row or earlier['steps']!=steps):
            raise ValueError('Acquisition continuation mismatch')
        prior=min((trial for trial in earlier['trials'] if trial['fraction']==1.),key=lambda trial:trial['rms'])
        commands=np.asarray(prior['commands'])
    env=gymnasium.make('HalfCheetah-v4');planner=TransferPlanner(env.unwrapped.model,steps,args.iterations)
    planner.scale=np.r_[1.,scale]
    fraction,increment=0.,args.initial_fraction
    run=core.REPO/'runs'/f'HalfCheetah-v4__weight_programming_sol61_native_forward_transfer_v3__1__{int(time.time())}'
    report=dict(protocol='captured natural approach acquisition, not full-reset return',row=row,phase=phase,
                entries_sha256=core.sha256(args.entries),code_sha256=core.sha256(__file__),
                source_sha256=ckpt.file_sha256,steps=steps,
                initial_bridge_sha256=core.sha256(args.initial_bridge) if args.initial_bridge else None,
                tensorboard_run=str(run),trials=[])
    try:
        with SummaryWriter(str(run)) as writer:
            for attempt in range(args.attempts):
                proposed_fraction=min(1.,fraction+increment)
                planner.goal=(1-proposed_fraction)*original+proposed_fraction*target
                before=time.perf_counter()
                planner.ledger.clear()
                states,proposed,gain,old,value=planner.plan(start,commands)
                difference=states[-1]-planner.goal
                difference[2]=(difference[2]+np.pi)%(2*np.pi)-np.pi
                error=difference/planner.scale;error[0]=0
                rms=float(np.sqrt(np.square(error[1:]).mean()))
                accepted=rms<.004
                record=dict(fraction=proposed_fraction,rms=rms,accepted=accepted,seconds=time.perf_counter()-before,
                            old_cost=old,cost=value,iterations=list(planner.ledger),states=states.tolist(),commands=proposed.tolist(),gain=gain.tolist())
                report['trials'].append(record);core.write_json(args.output,report)
                writer.add_scalar('diagnostics/terminal_fraction',proposed_fraction,attempt)
                writer.add_scalar('diagnostics/terminal_rms',rms,attempt);writer.flush()
                print('fraction',proposed_fraction,'rms',rms,'accepted',accepted,'seconds',record['seconds'],flush=True)
                if proposed_fraction>=1:
                    terminal=physical.copy();terminal[1:19]=states[-1]
                    fixed={k:v if k=='scale' else [v[0],v[0]] for k,v in bank.items()}
                    record['fixed_hold']=branch(fixed,terminal[None],np.array([phase]),0.,horizon=720)
                    record['branch_hold']=branch(bank,terminal[None],np.array([phase]),.028,horizon=720)
                    core.write_json(args.output,report)
                    print('fixed_hold',record['fixed_hold']['late_return_per_step'],
                          'branch_hold',record['branch_hold']['late_return_per_step'],flush=True)
                if accepted:
                    fraction,commands=proposed_fraction,proposed
                    increment=min(.3,increment*1.6)
                    if fraction>=1:break
                else:
                    increment*=.5
                    if increment<.006:break
    finally:env.close()

if __name__=='__main__':main()
