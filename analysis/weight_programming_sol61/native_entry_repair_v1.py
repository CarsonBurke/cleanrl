"""One bounded public-physics repair of a frozen off-library acquisition.

Select only by normalized observation geometry on a recorded source trace.
Warm-start the nearest entry's nominal torques, with no neural inference or
online template sweep. At most eight native iLQR updates share a250ms budget
with the full scratch certificate. Lower terminal error alone is not capture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import gymnasium
import mujoco
import numpy as np

from analysis.weight_programming_sol61.native_entry_library_v1 import EntryLibrary
from analysis.weight_programming_sol61.native_quantized_planner_v1 import StableQuantizedPlanner
from analysis.weight_programming_sol61.native_settled_transition_v1 import motor32


class BudgetExpired(Exception):
    pass


class BoundedPlanner(StableQuantizedPlanner):
    def __init__(self, model, horizon, deadline, iterations=8):
        super().__init__(model, horizon, iterations)
        self.deadline = deadline
        self.stopped_at = None
        self.completed_iterations = 0

    def check_budget(self, location):
        if time.perf_counter() >= self.deadline:
            self.stopped_at = location
            raise BudgetExpired(location)

    def box_step(self, hessian, gradient, lower, upper):
        self.check_budget('before_individual_motor_QP')
        return super().box_step(hessian, gradient, lower, upper)

    def plan(self, start, commands):
        commands = motor32(commands)
        self.regularization = .1
        self.check_budget('before_initial_open_loop')
        states = self.open_loop(start, commands)
        initial = value = self.objective(states, commands)
        gain = np.zeros((len(commands),6,18))
        try:
            for iteration in range(self.iterations):
                self.check_budget('before_jacobian')
                a,b = self.linearize(states,commands)
                self.check_budget('after_jacobian_before_backward')
                try:
                    feedforward, proposed_gain = self.backward(states,commands,a,b)
                except np.linalg.LinAlgError:
                    self.regularization *= 10
                    self.ledger.append(dict(iteration=iteration,accepted=False,numerical_retry=True,cost=float(value)))
                    self.completed_iterations += 1
                    continue
                accepted = False
                checks = []
                for backtrack in range(24):
                    self.check_budget('before_backtracking_forward')
                    alpha = .5**backtrack
                    path,tape = self.forward(start,states,commands,feedforward,proposed_gain,alpha)
                    cost = self.objective(path,tape)
                    checks.append(dict(alpha=alpha,cost=float(cost)))
                    if np.isfinite(cost) and cost < value-1e-9:
                        states,commands,value,gain = path,tape,cost,proposed_gain
                        self.regularization = max(.01,self.regularization/2)
                        accepted = True
                        break
                self.ledger.append(dict(iteration=iteration,cost=float(value),accepted=accepted,
                                        regularization=self.regularization,backtracks=checks))
                self.completed_iterations += 1
                if not accepted:
                    self.regularization *= 10
                    if self.regularization > 1e6:
                        break
        except BudgetExpired:
            pass
        return states,commands,gain,float(initial),float(value)


class CustomEntryVerifier(EntryLibrary):
    """Reuse the certificate with a separate custom entry and separate scratch.

    The loaded readonly library and its entries are never edited. Only frozen
    common policy tables are shared; this verifier owns all mutable simulator
    state and its own newly allocated entry dict.
    """
    def __init__(self, library, raw, path, tape, gain):
        self.model, self.data = library.model, mujoco.MjData(library.model)
        self.scale, self.program, self.terminal = library.scale,library.program,library.terminal
        self.terminal_stage,self.terminal_phase,self.dt = library.terminal_stage,library.terminal_phase,library.dt
        self.entries = [dict(name='repaired_entry_v1',start=np.asarray(raw).copy(),path=path.copy(),tape=tape.copy(),gain=gain.copy())]
        self.names = ['repaired_entry_v1']
        self.starts = np.asarray(raw)[None].copy()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/native_entry_repair_v1.npz'))
    p.add_argument('--baseline',type=Path,default=Path('benchmarks/weight_programming_sol61/baseline_1_mean.npz'))
    p.add_argument('--entries',type=Path,default=Path('benchmarks/weight_programming_sol61/native_program_reset_v5_entries.npz'))
    p.add_argument('--hybrid',type=Path,default=Path('benchmarks/weight_programming_sol61/native_short_dwell_ladder_v1.npz'))
    p.add_argument('--budget-ms',type=float,default=250.)
    args=p.parse_args()
    if not 0<args.budget_ms<=250:
        raise ValueError('Bounded native repair budget must lie in(0,250]ms')
    before=time.perf_counter();deadline=before+args.budget_ms/1000
    report=dict(protocol='One geometry-selected recorded source state, one frozen-tape warm start, bounded native physics repair and scratch full certificate; no reset/heldout evidence or neural inference',
                code_sha256=sha(__file__),baseline_sha256=sha(args.baseline),entries_sha256=sha(args.entries),hybrid_sha256=sha(args.hybrid),
                selection_rule='row0,ticks80..500 inclusive; global minimum normalized RMS over ALL7 saved entry starts, no rewards inspected',
                budget_ms=args.budget_ms,max_iterations=8,verification_reserve_ms=25.,status='started')
    env=None;archive={}
    try:
        env=gymnasium.make('HalfCheetah-v4')
        library=EntryLibrary(args.entries,args.hybrid,env.unwrapped.model)
        with np.load(args.baseline) as saved:
            recorded=saved['raw_obs'][0,80:501].astype(np.float64)
        distances=library.distances(recorded)
        row,index=np.unravel_index(int(np.argmin(distances)),distances.shape)
        raw=recorded[row].copy();tick=80+row;entry=library.entries[index]
        report['query']=dict(baseline=str(args.baseline),row=0,tick=int(tick),entry_index=int(index),entry_name=entry['name'],
                             nearest_normalized_rms=float(distances[row,index]),all_entry_distances=distances[row].tolist(),raw17=raw.tolist())
        archive.update(input_raw17=raw,input_tick=np.asarray(tick),template_start=entry['start'],template_path=entry['path'],
                       template_tape=entry['tape'],template_gain=entry['gain'],scale=library.scale)
        with np.load(args.hybrid) as saved:
            goal=saved['restored_start'].astype(float)
        start=np.r_[0.,raw]
        report['selection_and_construction_ms']=(time.perf_counter()-before)*1000
        frozen=library.certify(raw,int(index))
        report['frozen_certificate']=frozen
        if frozen['pass']:
            report['status']='closest_recorded_query_already_certified_no_repair_run'
            return
        if deadline-time.perf_counter()<.04:
            report['status']='budget_exhausted_before_repair'
            return
        planner=BoundedPlanner(env.unwrapped.model,len(entry['tape']),deadline-.025,8)
        planner.scale=np.r_[1.,library.scale.astype(float)];planner.goal=goal
        tick=time.perf_counter()
        states,commands,gain,old,cost=planner.plan(start,entry['tape'])
        solve_ms=(time.perf_counter()-tick)*1000
        difference=states[-1]-goal;difference[2]=(difference[2]+np.pi)%(2*np.pi)-np.pi
        rms=float(np.sqrt(np.square(difference[1:]/planner.scale[1:]).mean()))
        path32=states[:-1,1:].astype(np.float32);tape32=commands.astype(np.float32);gain32=gain[:,:,1:].astype(np.float32)
        archive.update(states=states,repaired_path=path32,repaired_tape=tape32,repaired_gain=gain32,target_state=goal)
        report['repair']=dict(solve_ms=solve_ms,old_cost=old,cost=cost,terminal_normalized_rms=rms,
                              completed_iterations=planner.completed_iterations,stopped_at=planner.stopped_at,
                              iterations=planner.ledger,timing=planner.timing,qp_count=planner.qp_count,
                              qp_max_relative_residual=planner.qp_max_relative_residual,
                              qp_numerical_rejections=planner.qp_numerical_rejections)
        remaining=(deadline-time.perf_counter())*1000
        # The observed initial certificate supplies a concrete verification
        # latency estimate. Never spend a larger solve after this single trial.
        required=max(12.,1.5*frozen['seconds']*1000)
        report['remaining_before_repaired_certificate_ms']=remaining
        if remaining<required:
            report['status']='budget_exhausted_before_repaired_certificate'
            return
        verifier=CustomEntryVerifier(library,raw,path32,tape32,gain32)
        report['repaired_certificate']=verifier.certify(raw,0)
        report['status']='repaired_certificate_passed' if report['repaired_certificate']['pass'] else 'repaired_certificate_failed'
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        if archive:
            np.savez_compressed(args.artifact,**archive)
            report['artifact']=str(args.artifact);report['artifact_sha256']=sha(args.artifact)
        report['total_including_artifact_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:env.close()
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
