"""Audit one failed native decision-direction derivative, without optimization.

Smaller directional and coordinate secants separate physical branch resolution
from solver or differencing noise. Native five-substep contact/constraint traces
are collected only at the single worst phase and targeted perturbations.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np

from analysis.weight_programming_sol61.native_decision_cycle_v1 import DecisionCycle


def phase_derivative(cycle,raw,tape,epsilon):
    physical=np.r_[raw,tape]
    batch=physical[None]+epsilon*np.r_[np.eye(23),-np.eye(23)]
    batch[:,17:]=np.clip(batch[:,17:],-1,1)
    denom=(batch[:23]-batch[23:]).diagonal()
    output=cycle.advance(batch[:,:17],batch[:,17:])
    return ((output[:23]-output[23:])/denom[:,None]).T


def trace(model,raw,tape):
    data=mujoco.MjData(model)
    mujoco.mj_resetData(model,data)
    data.qpos[:]=np.r_[0.,raw[:8]]
    data.qvel[:]=raw[8:]
    data.ctrl[:]=tape
    data.qacc_warmstart[:]=0
    rows=[]
    for step in range(5):
        pre=np.r_[data.qpos,data.qvel].copy()
        mujoco.mj_step(model,data)
        contacts=[]
        for c in data.contact:
            contacts.append(dict(geoms=[int(c.geom1),int(c.geom2)],
                names=[model.geom(c.geom1).name,model.geom(c.geom2).name],
                distance=float(c.dist),position=c.pos.tolist(),dimension=int(c.dim),efc_address=int(c.efc_address)))
        nefc=data.nefc
        types=data.efc_type[:nefc]
        jointmask=types==int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
        row=dict(substep=step,pre_state=pre.tolist(),contacts=contacts,nefc=int(nefc),
            efc_type=types.tolist(),efc_id=data.efc_id[:nefc].tolist(),
            efc_state=data.efc_state[:nefc].tolist(),efc_pos=data.efc_pos[:nefc].tolist(),
            efc_force=data.efc_force[:nefc].tolist(),joint_limit_ids=data.efc_id[:nefc][jointmask].tolist())
        for field in ('solver_iter','solver_niter','solver_fwdinv'):
            if hasattr(data,field):
                row[field]=np.asarray(getattr(data,field)).tolist()
        rows.append(row)
    return dict(steps=rows,final_state=np.r_[data.qpos,data.qvel].tolist())


def main():
    root=Path('benchmarks/weight_programming_sol61')
    source=root/'native_decision_cycle_v2.npz'
    output=root/'native_decision_direction_audit_v1.json'
    saved=np.load(source)
    raw,tape,scale=(saved[k] for k in ('model_raw_nodes','model_tape','scale'))
    delta=saved['last_delta']
    de,du=delta[:raw.size].reshape(raw.shape),delta[raw.size:].reshape(tape.shape)
    physical=de*scale
    expected=saved['last_jdelta'].reshape(-1,17)
    env=gymnasium.make('HalfCheetah-v4')
    before=time.perf_counter()
    cycle=DecisionCycle(env.unwrapped.model,raw,tape,scale,before+.225)
    point=np.zeros_like(delta)
    r,c,_=cycle.evaluate(point)
    maxposition=float(abs(physical[:,:8]).max())
    maxall=float(abs(physical).max())
    current=min(1e-5,1e-7/max(maxall,1e-12))
    report=dict(protocol='Read-only failed-direction native physics audit; no optimization/controller changes',
        source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        failed_model_point=saved['model_point'].tolist(),accepted_point=saved['point'].tolist(),
        maximum_physical_position_direction=maxposition,maximum_physical_full_state_direction=maxall,
        current_reported_epsilon=current,probes=[],
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    probes=[]
    try:
        amplitudes=[('reported_epsilon',current)]+[(f'position_step_{x:g}',x/max(maxposition,1e-20)) for x in (1e-6,1e-7,1e-8)]
        for name,eps in amplitudes:
            cycle.check(.02)
            rt,ct,_=cycle.evaluate(eps*delta)
            derivative=((rt-r)/eps).reshape(-1,17)
            mismatch=derivative-expected
            row=dict(name=name,epsilon=eps,actual_max_position_step=eps*maxposition,
                directional_relative_error=float(np.linalg.norm(mismatch)/max(np.linalg.norm(expected),1e-12)),
                phase_mismatch_norm=np.linalg.norm(mismatch,axis=1).tolist(),
                feature_mismatch_norm=np.linalg.norm(mismatch,axis=0).tolist(),
                actual_directional_derivative=derivative.tolist(),expected_derivative=expected.tolist(),
                actual_residual=rt.tolist(),speed_constraint=ct.tolist())
            report['probes'].append(row)
            probes.append((derivative,mismatch))
        # Choose the phase of the originally reported failure, not a later probe.
        worst=int(np.argmax(np.linalg.norm(probes[0][1],axis=1)))
        report['worst_phase']=worst
        report['worst_phase_features_by_error']=np.argsort(abs(probes[0][1][worst]))[::-1].tolist()
        direction=np.r_[physical[worst],du[worst]]
        derivatives={}
        report['phase_secants']=[]
        for eps in (1e-6,1e-7,1e-8):
            cycle.check(.012)
            local=phase_derivative(cycle,raw[worst],tape[worst],eps)
            derivatives[eps]=local
            predicted=local[1:]@direction/scale-de[(worst+1)%cycle.n]
            comparisons=[]
            for row,(actual,_) in zip(report['probes'],probes):
                comparisons.append(dict(probe=row['name'],absolute_norm=float(np.linalg.norm(predicted-actual[worst])),
                    relative_error=float(np.linalg.norm(predicted-actual[worst])/max(np.linalg.norm(actual[worst]),1e-12))))
            report['phase_secants'].append(dict(physical_epsilon=eps,jacobian=local.tolist(),
                predicted_directional_derivative=predicted.tolist(),comparisons=comparisons))
        contributions=(derivatives[1e-6][1:]-derivatives[1e-7][1:])*direction[None]/scale[:,None]
        dominant=int(np.argmax(np.linalg.norm(contributions,axis=0)))
        report['dominant_input']=dict(index=dominant,kind='raw_state' if dominant<17 else 'motor',
            coordinate=dominant if dominant<17 else dominant-17,
            weighted_1e6_vs_1e7_difference_norms=np.linalg.norm(contributions,axis=0).tolist(),
            physical_direction_value=float(direction[dominant]))
        report['targeted_native_traces']={}
        scenarios=[('nominal',np.zeros(23))]
        for eps in (1e-6,1e-7):
            for sign in (-1,1):
                shift=np.zeros(23);shift[dominant]=sign*eps
                scenarios.append((f'dominant_{sign:+d}_{eps:g}',shift))
        for target in (1e-7,1e-8):
            scenarios.append((f'direction_position_step_{target:g}',direction*(target/max(maxposition,1e-20))))
        for name,shift in scenarios:
            cycle.check(.005)
            state=np.r_[raw[worst],tape[worst]]+shift
            state[17:]=np.clip(state[17:],-1,1)
            report['targeted_native_traces'][name]=trace(cycle.model,state[:17],state[17:])
        nominal=np.asarray(report['targeted_native_traces']['nominal']['final_state'])
        batch=cycle.advance(raw[worst:worst+1],tape[worst:worst+1])[0]
        report['trace_vs_batch_final_max']=float(abs(nominal-batch).max())
        report['status']='bounded_direction_audit_complete'
    except TimeoutError:
        report['status']='wall_budget_partial_audit'
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('targeted_native_traces','phase_secants','probes','failed_model_point','accepted_point')},indent=2))
        for p in report['probes']:
            print(p['name'],'relativeerror',p['directional_relative_error'])
        env.close()


if __name__=='__main__':
    main()
