"""Public-model verification of seven frozen affine acquisition programs.

Only scratch MjData is touched. A query replays a frozen FP32 entry, the frozen
hybrid prefix, and a fixed final gait. It never optimizes controls or reads an
evaluation simulator. Certificates are declared native verification margins,
not guarantees that GPU arithmetic yields the same closed-loop trajectory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np


class EntryLibrary:
    """Frozen public-observation entry selection and scratch native certificates.

    entries is a list of dicts(name,start,path,tape,gain). names and scale are
    public. All entries participate regardless of their original normalizer
    row; original row numbers are diagnostic names, never a selection filter.
    Arrays are private copies marked read-only. Copy a selected entry's
    path/tape/gain into the caller's GPU buffers; no GPU model runs here.

    certify is sequential and reuses one scratch MjData. Use a separate library
    instance per concurrent caller. The passed MjModel is read-only throughout.
    """
    cycle_length = 12
    certificate_cycles = 4
    pace_margin = 12.65
    tracking_margin = .02

    def __init__(self, entry_npz, hybrid_npz, model):
        if (model.nq, model.nv, model.nu) != (9, 9, 6):
            raise ValueError('Entry library requires the9-coordinate6-motor HalfCheetah model')
        self.model, self.data = model, mujoco.MjData(model)
        self.entry_path, self.hybrid_path = Path(entry_npz), Path(hybrid_npz)
        with np.load(entry_npz) as saved:
            self.scale = saved['scale'].astype(np.float32, copy=True)
            names = sorted({key[:-6] for key in saved.files if key.startswith('entry_') and key.endswith('_start')},
                           key=lambda name:int(name.split('_')[-1]))
            self.entries = []
            for name in names:
                row = dict(name=name, start=saved[name+'_start'].astype(np.float64, copy=True),
                           **{key:saved[name+'_'+key].astype(np.float32, copy=True) for key in ('path','tape','gain')})
                length = len(row['tape'])
                if (row['start'].shape != (17,) or row['path'].shape != (length,17)
                        or row['tape'].shape != (length,6) or row['gain'].shape != (length,6,17)
                        or not 0 < length <= 36):
                    raise ValueError(f'Malformed frozen entry {name}')
                for value in row.values():
                    if isinstance(value, np.ndarray):
                        if not np.isfinite(value).all():
                            raise ValueError(f'Nonfinite frozen entry {name}')
                        value.setflags(write=False)
                self.entries.append(row)
        if self.scale.shape != (17,) or not np.isfinite(self.scale).all() or (self.scale <= 0).any() or len(self.entries) != 7:
            raise ValueError('Expected seven frozen entries and17 positive normalized coordinate scales')
        self.scale.setflags(write=False)
        self.names = [entry['name'] for entry in self.entries]
        self.starts = np.stack([entry['start'] for entry in self.entries])
        with np.load(hybrid_npz) as saved:
            if not np.array_equal(self.scale, saved['scale'].astype(np.float32)):
                raise ValueError('Entry and hybrid observation normalization scales differ')
            self.program = {name:saved['program_'+name].astype(np.float32, copy=True)
                            for name in ('path','tape','gain','transition','gradient','opcode')}
            self.terminal = {name:saved['terminal_gait_'+name].astype(np.float32, copy=True)
                             for name in ('path','tape','gain','transition','gradient')}
            self.terminal_stage, self.terminal_phase = int(saved['terminal_stage']), int(saved['terminal_phase'])
        length = len(self.program['path'])
        shapes = dict(path=(length,17), tape=(length,6), gain=(length,6,17),
                      transition=(length,6,6), gradient=(length,6,17), opcode=(length,))
        for name, shape in shapes.items():
            if self.program[name].shape != shape or not np.isfinite(self.program[name]).all():
                raise ValueError('Malformed frozen hybrid field '+name)
        if not np.isin(self.program['opcode'], (0,1)).all():
            raise ValueError('Hybrid opcodes must be0(bridge) or1(projected gait)')
        terminal_shapes = dict(path=(12,17), tape=(12,6), gain=(12,6,17), transition=(12,6,6), gradient=(12,6,17))
        for name, shape in terminal_shapes.items():
            if self.terminal[name].shape != shape or not np.isfinite(self.terminal[name]).all():
                raise ValueError('Malformed frozen terminal gait field '+name)
        if not 0 <= self.terminal_phase < self.cycle_length:
            raise ValueError('Invalid final gait phase')
        for table in (self.program, self.terminal):
            table['low'] = np.maximum(-1-table['tape'], -.45)
            table['high'] = np.minimum(1-table['tape'], .45)
            for value in table.values():
                value.setflags(write=False)
        self.dt = 5*float(model.opt.timestep)

    @staticmethod
    def _wrapped(difference):
        difference = difference.copy()
        dtype = difference.dtype.type
        difference[...,1] = (difference[...,1]+dtype(np.pi)) % dtype(2*np.pi)-dtype(np.pi)
        return difference

    def distances(self, raw17):
        """Normalized RMS to ALL seven saved starts, preserving raw batch axes."""
        raw = np.asarray(raw17, dtype=np.float64)
        if raw.ndim < 1 or raw.shape[-1] != 17 or not np.isfinite(raw).all():
            raise ValueError('Observed raw state must be finite and end in17 coordinates')
        difference = self._wrapped(raw[...,None,:]-self.starts)
        return np.sqrt(np.square(difference/self.scale.astype(np.float64)).mean(-1))

    def _raw(self):
        return np.concatenate((self.data.qpos[1:], self.data.qvel)).astype(np.float32)

    def _error(self, desired):
        return self._wrapped(self._raw()-desired)/self.scale

    @staticmethod
    def _project(error, table, tick):
        change = np.clip(-table['gain'][tick]@error, table['low'][tick], table['high'][tick])
        gradient = table['gradient'][tick]@error
        for _ in range(5):
            change = np.clip(table['transition'][tick]@change-gradient, table['low'][tick], table['high'][tick])
        return table['tape'][tick]+change

    def _step(self, command):
        # Every policy operation before this cast is FP32; native motor storage
        # is FP64, so this cast preserves the exact emitted FP32 motor values.
        action = command.astype(np.float64)
        x0 = self.data.qpos[0]
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=5)
        return float((self.data.qpos[0]-x0)/self.dt-.1*np.square(action).sum())

    def certify(self, raw17, index, hold_steps=96):
        """Forward-verify one frozen entry; return JSON-safe metrics, never edits.

        pass requires EACH last-four12-decision cycle pace>12.65 AND maximum
        final48-decision normalized gait RMS<.02. No threshold adapts to data.
        The caller obtains deployable arrays from self.entries[index].
        """
        before = time.perf_counter()
        raw = np.asarray(raw17, dtype=np.float64)
        if raw.shape != (17,) or not np.isfinite(raw).all():
            raise ValueError('Certificate input must be one finite raw17 state')
        if not isinstance(index, (int,np.integer)) or not 0 <= index < len(self.entries):
            raise ValueError('Invalid frozen entry index')
        if not isinstance(hold_steps, (int,np.integer)) or hold_steps < 48 or hold_steps % 12:
            raise ValueError('hold_steps must be a multiple of12 and at least48')
        entry = self.entries[index]
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = 0.
        self.data.qpos[1:], self.data.qvel[:] = raw[:8], raw[8:]
        mujoco.mj_forward(self.model, self.data)
        maximum_entry_error = maximum_hybrid_error = 0.
        for tick, (path,tape,gain) in enumerate(zip(entry['path'],entry['tape'],entry['gain'])):
            error = self._error(path)
            maximum_entry_error = max(maximum_entry_error, float(np.sqrt(np.square(error.astype(float)).mean())))
            self._step(np.clip(tape+gain@error,-1,1))
        for tick, opcode in enumerate(self.program['opcode']):
            error = self._error(self.program['path'][tick])
            maximum_hybrid_error = max(maximum_hybrid_error, float(np.sqrt(np.square(error.astype(float)).mean())))
            if opcode == 0:
                action = np.clip(self.program['tape'][tick]+self.program['gain'][tick]@error,-1,1)
            else:
                action = self._project(error,self.program,tick)
            self._step(action)
        rewards, errors = np.empty(hold_steps), np.empty(hold_steps)
        for tick in range(hold_steps):
            phase = (self.terminal_phase+tick)%12
            error = self._error(self.terminal['path'][phase])
            errors[tick] = np.sqrt(np.square(error.astype(float)).mean())
            rewards[tick] = self._step(self._project(error,self.terminal,phase))
        last_cycle_paces = rewards[-48:].reshape(4,12).mean(1)
        max_late = float(errors[-48:].max())
        passed = bool(np.isfinite(rewards).all() and np.isfinite(errors).all()
                      and np.all(last_cycle_paces>self.pace_margin) and max_late<self.tracking_margin)
        return {'pass':passed, 'index':int(index), 'name':entry['name'], 'late_pace':float(rewards[-48:].mean()),
                'min_last_cycle_pace':float(last_cycle_paces.min()), 'last_four_cycle_paces':last_cycle_paces.tolist(),
                'max_late_gait_rms':max_late, 'final_gait_rms':float(errors[-1]),
                'maximum_entry_tracking_rms':maximum_entry_error,'maximum_hybrid_reference_rms':maximum_hybrid_error,
                'terminal_initial_rms':float(errors[0]), 'seconds':time.perf_counter()-before,
                'entry_length':len(entry['tape']), 'hybrid_length':len(self.program['path']),
                'hold_steps':int(hold_steps), 'native_control_decisions':len(entry['tape'])+len(self.program['path'])+hold_steps,
                'terminal_stage':self.terminal_stage, 'terminal_phase':self.terminal_phase,
                'verification_margin':{'each_last_four_cycle_pace_gt':self.pace_margin,'max_last48_gait_rms_lt':self.tracking_margin},
                'note':'Scratch public-native-model certificate only; NumPy and CUDA arithmetic can yield different trajectories.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--entries',type=Path,default=Path('benchmarks/weight_programming_sol61/native_program_reset_v5_entries.npz'))
    p.add_argument('--hybrid',type=Path,default=Path('benchmarks/weight_programming_sol61/native_short_dwell_ladder_v1.npz'))
    p.add_argument('--budget-ms',type=float,default=250.)
    args=p.parse_args()
    if not 0<args.budget_ms<=250:
        raise ValueError('Preflight native budget must lie in(0,250]ms')
    import gymnasium
    env=gymnasium.make('HalfCheetah-v4')
    before=time.perf_counter()
    report=dict(protocol='Seven saved calibration start certificates under a bounded public-native-model verifier; not reset or heldout evidence',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                entries_sha256=hashlib.sha256(args.entries.read_bytes()).hexdigest(),
                hybrid_sha256=hashlib.sha256(args.hybrid.read_bytes()).hexdigest(),budget_ms=args.budget_ms,
                certificates=[],status='started')
    try:
        library=EntryLibrary(args.entries,args.hybrid,env.unwrapped.model)
        report['construction_ms']=(time.perf_counter()-before)*1000
        report['entry_names']=library.names
        report['start_self_distance_max']=float(np.diag(library.distances(library.starts)).max())
        slowest=0.
        for index,entry in enumerate(library.entries):
            remaining=args.budget_ms-(time.perf_counter()-before)*1000
            if remaining<max(10.,1.5*slowest):
                report['status']='bounded_preflight_incomplete';break
            certificate=library.certify(entry['start'],index)
            slowest=max(slowest,1000*certificate['seconds'])
            report['certificates'].append(certificate)
            print('calibration',certificate,flush=True)
        else:
            report['status']='all_calibration_starts_checked'
        report['passed_count']=sum(item['pass'] for item in report['certificates'])
        report['rejected_names']=[item['name'] for item in report['certificates'] if not item['pass']]
        report['numerical_caution']='These starts came from successful CUDA reset entries; any rejected native certificates are reported without relaxing declared margins.'
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n');env.close()
        print('status',report['status'],'native_ms',report['native_ms'],flush=True)


if __name__=='__main__':
    main()
