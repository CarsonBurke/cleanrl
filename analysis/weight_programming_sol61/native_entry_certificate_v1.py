"""Scratch native certificate for a newly planned FP32 acquisition program.

No saved entry library or evaluation state is loaded. Common hybrid/gait
tables are supplied by the caller; each candidate consists only of public
raw17 plus newly computed path/tape/gain. EntryLibrary's unchanged12.65/.02
certificate arithmetic and cache-reset protocol remain authoritative here.
"""
from __future__ import annotations

import time

import mujoco
import numpy as np

from analysis.weight_programming_sol61.native_entry_library_v1 import EntryLibrary


class EntryCertificate(EntryLibrary):
    """Reuse one private MjData for sequential just-planned entry verification."""
    def __init__(self, model, scale, program, terminal_bank, terminal_phase):
        if (model.nq,model.nv,model.nu)!=(9,9,6):
            raise ValueError('Certificate requires the9-coordinate6-motor HalfCheetah model')
        self.model,self.data=model,mujoco.MjData(model)
        self.scale=np.asarray(scale,dtype=np.float32).copy()
        if self.scale.shape!=(17,) or not np.isfinite(self.scale).all() or (self.scale<=0).any():
            raise ValueError('Expected17 finite positive observation scales')
        self.program={name:np.asarray(program['program_'+name],dtype=np.float32).copy()
                      for name in ('path','tape','gain','transition','gradient','opcode')}
        self.terminal={name:np.asarray(terminal_bank[name][-1],dtype=np.float32).copy()
                       for name in ('path','tape','gain','transition','gradient')}
        self.terminal_stage=len(terminal_bank['path'])-1
        self.terminal_phase=int(terminal_phase)
        if len(self.terminal['path'])!=12 or not 0<=self.terminal_phase<12:
            raise ValueError('Expected a valid12-phase terminal gait')
        length=len(self.program['path'])
        program_shapes=dict(path=(length,17),tape=(length,6),gain=(length,6,17),
                            transition=(length,6,6),gradient=(length,6,17),opcode=(length,))
        terminal_shapes={name:(12,*shape[1:]) for name,shape in program_shapes.items() if name!='opcode'}
        for table,shapes in ((self.program,program_shapes),(self.terminal,terminal_shapes)):
            for name,shape in shapes.items():
                if table[name].shape!=shape or not np.isfinite(table[name]).all():
                    raise ValueError('Malformed fixed certificate field '+name)
            table['low']=np.maximum(-1-table['tape'],-.45)
            table['high']=np.minimum(1-table['tape'],.45)
            for array in table.values():array.setflags(write=False)
        if length<1 or not np.isin(self.program['opcode'],(0,1)).all():
            raise ValueError('Invalid hybrid program length/opcodes')
        self.scale.setflags(write=False)
        self.dt=5*float(model.opt.timestep)
        self.entries=[]

    def certify(self, raw17, path, tape, gain, hold_steps=96):
        before=time.perf_counter()
        raw=np.asarray(raw17,dtype=np.float64)
        path,tape,gain=(np.asarray(array,dtype=np.float32).copy() for array in (path,tape,gain))
        length=len(tape)
        if (path.shape!=(length,17) or tape.shape!=(length,6) or gain.shape!=(length,6,17)
                or not 0<length<=36 or not all(np.isfinite(array).all() for array in (path,tape,gain))):
            raise ValueError('Malformed newly planned entry')
        self.entries=[dict(name='public_observation_planned_entry',start=raw,path=path,tape=tape,gain=gain)]
        result=super().certify(raw,0,hold_steps)
        reasons=[]
        if result['min_last_cycle_pace']<=self.pace_margin:
            reasons.append('one_or_more_last_four_cycle_paces_not_above_12.65')
        if result['max_late_gait_rms']>=self.tracking_margin:
            reasons.append('maximum_last48_gait_rms_not_below_0.02')
        if not result['pass'] and not reasons:
            reasons.append('nonfinite_native_prediction')
        result.update(rejection_reasons=reasons,seconds_including_quantization=time.perf_counter()-before,
                      input_state='public raw17 only; rootx=0, scratch caches reset',policy_arithmetic='NumPy FP32 path/tape/gain, observations, and actions')
        return result
