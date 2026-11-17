"""Expose frozen acquisition suffixes, hybrid cut-ins, and terminal phases.

Routes are existing state-feedback programs with new permissible start ages,
not fitted controllers. Selection uses public normalized observation geometry
without seed/normalizer-row filters. Certificates execute a chosen route in
scratch native physics with the unchanged12.65/.02 verification margins.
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


class _RouteVerifier(EntryLibrary):
    """A separate scratch verifier; original readonly policy tables are shared."""
    def __init__(self, library, route):
        self.model, self.data = library.model, mujoco.MjData(library.model)
        self.scale, self.terminal = library.scale, library.terminal
        self.terminal_stage, self.terminal_phase = library.terminal_stage, library.terminal_phase
        self.dt = library.dt
        empty = dict(name=route['name'],start=route['anchor'],path=np.empty((0,17),dtype=np.float32),
                     tape=np.empty((0,6),dtype=np.float32),gain=np.empty((0,6,17),dtype=np.float32))
        if route['kind'] == 'entry_suffix':
            self.entries = [dict(name=route['name'],start=route['anchor'],
                                 **{key:route[key] for key in ('path','tape','gain')})]
            self.program = library.program
        elif route['kind'] == 'hybrid':
            self.entries = [empty]
            self.program = {key:value[route['cut_index']:] for key,value in library.program.items()}
        elif route['kind'] == 'terminal':
            self.entries = [empty]
            self.program = {key:value[:0] for key,value in library.program.items()}
            self.terminal_phase = route['terminal_phase']
        else:
            raise ValueError('Unknown route kind')


class RouteLibrary(EntryLibrary):
    """All234 valid start locations of the current frozen library and hybrid.

    routes contains dicts(name,kind,anchor,start_age,entry_length). Entry suffix
    routes additionally expose path/tape/gain views for GPU entry buffers.
    Original entries stay unchanged. Hybrid and terminal routes need no entry
    buffers; set their entry_length=0 and age=start_age in the existing Program.

    Entry suffixes finish their acquisition at stage0 phase11, then execute the
    whole hybrid. Hybrid cut-ins execute the remaining program and finish at
    the saved terminal phase. Direct gait routes begin at the requested phase.
    Certificates reset only newly allocated scratch MjData, never caller state.
    """
    def __init__(self, entry_npz, hybrid_npz, model):
        super().__init__(entry_npz,hybrid_npz,model)
        with np.load(hybrid_npz) as saved:
            physical = saved['actual_continuous_prefix_states'].astype(np.float64,copy=True)
        length = len(self.program['path'])
        if physical.shape != (length+1,18) or not np.isfinite(physical).all():
            raise ValueError('Hybrid cut-ins require the actual continuous nominal trace')
        self.routes = []
        for index,entry in enumerate(self.entries):
            for cut in range(len(entry['path'])):
                anchor = entry['path'][cut].astype(np.float64,copy=True)
                anchor.setflags(write=False)
                self.routes.append(dict(name=f'{entry["name"]}_suffix{cut}',kind='entry_suffix',anchor=anchor,
                                        start_age=0,entry_length=len(entry['path'])-cut,
                                        source_entry_index=index,cut_index=cut,
                                        **{key:entry[key][cut:] for key in ('path','tape','gain')}))
        for cut in range(length):
            anchor = physical[cut,1:].copy();anchor.setflags(write=False)
            self.routes.append(dict(name=f'hybrid_cut{cut}',kind='hybrid',anchor=anchor,
                                    start_age=cut,entry_length=0,cut_index=cut))
        for phase in range(self.cycle_length):
            anchor = self.terminal['path'][phase].astype(np.float64,copy=True);anchor.setflags(write=False)
            self.routes.append(dict(name=f'terminal_phase{phase}',kind='terminal',anchor=anchor,
                                    start_age=length+(phase-self.terminal_phase)%self.cycle_length,
                                    entry_length=0,terminal_phase=phase))
        self.anchors = np.stack([route['anchor'] for route in self.routes])
        self.anchors.setflags(write=False)
        self.names = [route['name'] for route in self.routes]

    def distances(self, raw17):
        raw = np.asarray(raw17,dtype=np.float64)
        if raw.ndim<1 or raw.shape[-1]!=17 or not np.isfinite(raw).all():
            raise ValueError('Observed raw state must be finite and end in17 coordinates')
        difference = self._wrapped(raw[...,None,:]-self.anchors)
        return np.sqrt(np.square(difference/self.scale.astype(np.float64)).mean(-1))

    def certify(self, raw17, route_index, hold_steps=96):
        if not isinstance(route_index,(int,np.integer)) or not 0<=route_index<len(self.routes):
            raise ValueError('Invalid route index')
        before = time.perf_counter()
        route = self.routes[route_index]
        verifier = _RouteVerifier(self,route)
        result = verifier.certify(raw17,0,hold_steps)
        result.update(route_index=int(route_index),route_name=route['name'],kind=route['kind'],
                      start_age=route['start_age'],entry_length=route['entry_length'],
                      seconds_including_scratch_construction=time.perf_counter()-before)
        return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--entries',type=Path,default=Path('benchmarks/weight_programming_sol61/native_program_reset_v5_entries.npz'))
    p.add_argument('--hybrid',type=Path,default=Path('benchmarks/weight_programming_sol61/native_short_dwell_ladder_v1.npz'))
    p.add_argument('--baseline',type=Path,default=Path('benchmarks/weight_programming_sol61/baseline_1_mean.npz'))
    p.add_argument('--budget-ms',type=float,default=250.)
    args=p.parse_args()
    if not 0<args.budget_ms<=250:
        raise ValueError('Bounded native preflight budget must lie in(0,250]ms')
    before=time.perf_counter()
    report=dict(protocol='Geometry-selected route cut-in certificates on one recorded off-library source observation; no optimization, full-reset, or heldout claim',
                code_sha256=sha(__file__),entries_sha256=sha(args.entries),hybrid_sha256=sha(args.hybrid),baseline_sha256=sha(args.baseline),
                budget_ms=args.budget_ms,query=dict(row=0,tick=389),nearest_route_checks=[],positive_controls=[],status='started')
    env=None
    try:
        env=gymnasium.make('HalfCheetah-v4')
        library=RouteLibrary(args.entries,args.hybrid,env.unwrapped.model)
        with np.load(args.baseline) as saved:
            raw=saved['raw_obs'][0,389].astype(float)
        report['query'].update(raw17=raw.tolist(),selection='same fixed geometry-selected row0 tick389 as failed repair; no rewards inspected')
        report['route_count']=len(library.routes)
        report['route_counts_by_kind']={kind:sum(route['kind']==kind for route in library.routes) for kind in ('entry_suffix','hybrid','terminal')}
        report['construction_and_query_ms']=(time.perf_counter()-before)*1000
        start_distances=EntryLibrary.distances(library,raw)
        start_index=int(start_distances.argmin())
        report['best_start']=dict(name=library.entries[start_index]['name'],index=start_index,distance=float(start_distances[start_index]),
                                  certificate=EntryLibrary.certify(library,raw,start_index))
        slowest=report['best_start']['certificate']['seconds']*1000
        distances=library.distances(raw)
        nearest=np.argsort(distances,kind='stable')[:4]
        report['nearest_four']=[dict(index=int(index),name=library.routes[index]['name'],kind=library.routes[index]['kind'],
                                     distance=float(distances[index]),start_age=library.routes[index]['start_age'],
                                     entry_length=library.routes[index]['entry_length']) for index in nearest]

        def available():
            return args.budget_ms-(time.perf_counter()-before)*1000>=max(10.,1.5*slowest)

        for index in nearest:
            if not available():
                report['status']='bounded_preflight_incomplete';break
            certificate=library.certify(raw,int(index))
            slowest=max(slowest,certificate['seconds_including_scratch_construction']*1000)
            report['nearest_route_checks'].append(dict(distance=float(distances[index]),certificate=certificate))
            print('route',library.routes[index]['name'],'distance',distances[index],'certificate',certificate,flush=True)
        else:
            report['status']='nearest_four_checked'
        # Two fixed already verified nominal anchors, not a route search.
        controls=[next(i for i,r in enumerate(library.routes) if r['kind']=='hybrid' and r['cut_index']==0),
                  next(i for i,r in enumerate(library.routes) if r['kind']=='terminal' and r['terminal_phase']==library.terminal_phase)]
        for index in controls:
            if not available():break
            certificate=library.certify(library.routes[index]['anchor'],index)
            slowest=max(slowest,certificate['seconds_including_scratch_construction']*1000)
            report['positive_controls'].append(certificate)
            print('positive_control',certificate,flush=True)
        report['nearest_route_pass_count']=sum(item['certificate']['pass'] for item in report['nearest_route_checks'])
        report['positive_control_pass_count']=sum(item['pass'] for item in report['positive_controls'])
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:env.close()
        print('status',report['status'],'native_ms',report['native_ms'],flush=True)


if __name__=='__main__':main()
