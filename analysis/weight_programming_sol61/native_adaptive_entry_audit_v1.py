"""Trace scratch native certificates for one actual adaptive-entry failure.

Reuses EntryLibrary's exact FP32 policy and certificate; overrides only trace
hooks. Saved row7 is the negative case and row2 the positive control. No GPU,
neural inference, optimization, held-out queries, or actual-state access occurs.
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


class TracedCertificate(EntryLibrary):
    """One fresh entry, unchanged shared hybrid/gait, and private scratch data."""
    def __init__(self, model, source, hybrid, row):
        if (model.nq,model.nv,model.nu)!=(9,9,6):
            raise ValueError('Expected HalfCheetah9-coordinate6-motor model')
        self.model,self.data=model,mujoco.MjData(model)
        self.scale=source['scale'].astype(np.float32,copy=True)
        if not np.array_equal(self.scale,hybrid['scale'].astype(np.float32)):
            raise ValueError('Entry and hybrid scales differ')
        key=f'entry_{row}'
        self.entries=[dict(name=key,start=source[key+'_start'].astype(np.float64,copy=True),
                           **{name:source[key+'_'+name].astype(np.float32,copy=True) for name in ('path','tape','gain')})]
        self.program={name:hybrid['program_'+name].astype(np.float32,copy=True)
                      for name in ('path','tape','gain','transition','gradient','opcode')}
        self.terminal={name:hybrid['terminal_gait_'+name].astype(np.float32,copy=True)
                       for name in ('path','tape','gain','transition','gradient')}
        self.terminal_stage,self.terminal_phase=int(hybrid['terminal_stage']),int(hybrid['terminal_phase'])
        for table in (self.program,self.terminal):
            table['low']=np.maximum(-1-table['tape'],-.45)
            table['high']=np.minimum(1-table['tape'],.45)
        self.dt=5*float(model.opt.timestep)
        self.stage=hybrid['program_stage'].astype(int)
        self.phase=hybrid['program_phase'].astype(int)
        self.nominal=hybrid['actual_continuous_prefix_states'][:-1,1:].astype(np.float32)
        self.trace=[]
        self.first={name:None for name in ('entry_tracking_rms_over_001','bridge_tracking_rms_over_001',
                                         'hybrid_nominal_trace_rms_over_001','gait_reference_rms_over_002')}
        self.initial_raw=None;self.current_error=None

    def _error(self, desired):
        self.initial_raw=self._raw()
        self.current_error=self._wrapped(self.initial_raw-desired)/self.scale
        if self.current_error.dtype!=np.float32:
            raise RuntimeError('Policy error arithmetic was not FP32')
        return self.current_error

    def _step(self, command):
        if command.dtype!=np.float32:
            raise RuntimeError('Policy motor arithmetic was not FP32')
        tick=len(self.trace);length=len(self.entries[0]['tape']);program_length=len(self.program['path'])
        rms=float(np.sqrt(np.square(self.current_error.astype(float)).mean()))
        record=dict(relative_decision=tick,reference_rms=rms,raw_fp32=self.initial_raw.astype(float).tolist(),
                    action_fp32=command.astype(float).tolist(),normalized_reference_error=self.current_error.astype(float).tolist())
        if tick<length:
            record.update(kind='entry',stage=0,phase=(11+tick)%12,
                          phase_note='Acquisition planning clock; actual source is not assumed to lie on the gait')
            if self.first['entry_tracking_rms_over_001'] is None and rms>.01:
                self.first['entry_tracking_rms_over_001']=record.copy()
        elif tick<length+program_length:
            j=tick-length;kind='bridge' if self.program['opcode'][j]==0 else 'gait'
            reference=self._wrapped(self.initial_raw-self.nominal[j])/self.scale
            nominal_rms=float(np.sqrt(np.square(reference.astype(float)).mean()))
            record.update(kind=kind,stage=int(self.stage[j]),phase=int(self.phase[j]),
                          hybrid_index=j,nominal_hybrid_trace_rms=nominal_rms)
            if nominal_rms>.01 and self.first['hybrid_nominal_trace_rms_over_001'] is None:
                self.first['hybrid_nominal_trace_rms_over_001']=record.copy()
            if kind=='bridge' and rms>.01 and self.first['bridge_tracking_rms_over_001'] is None:
                self.first['bridge_tracking_rms_over_001']=record.copy()
            if kind=='gait' and rms>.02 and self.first['gait_reference_rms_over_002'] is None:
                self.first['gait_reference_rms_over_002']=record.copy()
        else:
            h=tick-length-program_length
            record.update(kind='final_gait',stage=self.terminal_stage,phase=(self.terminal_phase+h)%12)
            if rms>.02 and self.first['gait_reference_rms_over_002'] is None:
                self.first['gait_reference_rms_over_002']=record.copy()
        reward=super()._step(command)
        record['native_reward']=reward
        self.trace.append(record)
        return reward


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--entries',type=Path,default=Path('benchmarks/weight_programming_sol61/native_program_reset_new_v5_entries.npz'))
    p.add_argument('--hybrid',type=Path,default=Path('benchmarks/weight_programming_sol61/native_short_dwell_ladder_v1.npz'))
    p.add_argument('--reset-report',type=Path,default=Path('benchmarks/weight_programming_sol61/native_program_reset_new_v5.json'))
    p.add_argument('--budget-ms',type=float,default=250.)
    args=p.parse_args()
    if not 0<args.budget_ms<=250:
        raise ValueError('Native audit budget must lie in(0,250]ms')
    before=time.perf_counter()
    report=dict(protocol='Saved exploratory adaptive-entry negative row7 and positive row2; private scratch native FP32 replay plus unchanged final96-step certificate, no new reset or heldout evaluation',
                code_sha256=sha(__file__),entries_sha256=sha(args.entries),hybrid_sha256=sha(args.hybrid),
                reset_report_sha256=sha(args.reset_report),budget_ms=args.budget_ms,cases=[],status='started',
                arithmetic='Stored path/tape/gain and observed policy raw are FP32; all control math is NumPy FP32; ctrl stores these exact motor bits as FP64.',
                caveats=['NumPy FP32 reduction order can differ from CUDA; this audit does not claim bit-exact CUDA replay.',
                         'Only public raw17 is restored with rootx=0 and cleared caches; absolute rootx,time,and solver warmstart from actual rollout are unavailable.',
                         'Gait canonical-reference RMS can be large during an otherwise successful transient; bridge/entry tracking and actual nominal-prefix deviation are reported separately.'])
    env=None
    try:
        reset=json.loads(args.reset_report.read_text())
        arm=reset['arms']['native_hybrid_program_entry_v5']['modes']['mean']
        with np.load(args.entries) as saved:
            keys=['scale']+[f'entry_{row}_{name}' for row in (7,2) for name in ('start','path','tape','gain')]
            source={name:saved[name] for name in keys}
        with np.load(args.hybrid) as saved:
            keys=['scale','terminal_stage','terminal_phase','program_stage','program_phase','actual_continuous_prefix_states']
            keys+=['program_'+name for name in ('path','tape','gain','transition','gradient','opcode')]
            keys+=['terminal_gait_'+name for name in ('path','tape','gain','transition','gradient')]
            hybrid={name:saved[name] for name in keys}
        env=gymnasium.make('HalfCheetah-v4')
        slowest=0.
        for row in (7,2):
            remaining=args.budget_ms-(time.perf_counter()-before)*1000
            if remaining<max(15.,1.5*slowest):
                report['status']='bounded_audit_incomplete';break
            verifier=TracedCertificate(env.unwrapped.model,source,hybrid,row)
            launch=next(item for item in arm['planning'] if item['row']==row and item['accepted'])
            certificate=verifier.certify(verifier.entries[0]['start'],0,96)
            slowest=max(slowest,certificate['seconds']*1000)
            case=dict(row=row,role='actual_failure' if row==7 else 'actual_success',
                      observed_full_reset_return=arm['returns'][row],saved_launch=launch,
                      raw17_start=verifier.entries[0]['start'].tolist(),certificate=certificate,
                      first_divergence=verifier.first,trace=verifier.trace)
            report['cases'].append(case)
            print('row',row,'certificate',certificate,'first_divergence',
                  {name:None if value is None else {key:value[key] for key in ('relative_decision','kind','stage','phase','reference_rms')} for name,value in verifier.first.items()},flush=True)
        else:
            report['status']='negative_and_positive_checked'
        report['catches_observed_row7_failure']=next((not item['certificate']['pass'] for item in report['cases'] if item['row']==7),None)
        report['preserves_observed_row2_success']=next((item['certificate']['pass'] for item in report['cases'] if item['row']==2),None)
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:env.close()
        print('status',report['status'],'native_ms',report['native_ms'],flush=True)


if __name__=='__main__':main()
