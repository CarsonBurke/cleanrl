"""Extract one actual rotating segment from the fixed six-weight trajectory.

No state or torque is edited and no optimization is performed. Actual decision
endpoints near the first forward one/two-turn crossing are ranked by full raw
state recurrence and forward progress. Independent native held-action replay
checks all internal transitions; the cyclic seam remains an explicit defect.
A source-free recorded seed is not a stable orbit or ordinary-reset performer.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from mujoco.rollout import rollout

from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry
from analysis.weight_programming_sol61.native_spoke_replay_v1 import energy


def recurrence(states,start,end,winding,scale,com,comv,works,rewards):
    difference=states[end,1:]-states[start,1:]
    difference[1]-=2*np.pi*winding
    normalized=difference/scale
    duration=(end-start)*.05
    return dict(start=int(start),end=int(end),decisions=int(end-start),winding=int(winding),duration=duration,
        recurrence_rms=float(np.sqrt(np.mean(normalized**2))),position_recurrence_rms=float(np.sqrt(np.mean(normalized[:8]**2))),
        velocity_recurrence_rms=float(np.sqrt(np.mean(normalized[8:]**2))),physical_raw17_seam=difference.tolist(),normalized_raw17_seam=normalized.tolist(),
        start_COMvx=float(comv[start,0]),end_COMvx=float(comv[end,0]),
        observed_pitch_change=float(states[end,2]-states[start,2]),
        root_forward_progress=float(states[end,0]-states[start,0]),mean_root_forward_speed=float((states[end,0]-states[start,0])/duration),
        COM_forward_progress=float(com[end,0]-com[start,0]),mean_COM_forward_speed=float((com[end,0]-com[start,0])/duration),
        actual_mean_reward=float(np.mean(rewards[start:end])),motor_work=float(works[start:end].sum()))


def contacts(model,state,command):
    data=mujoco.MjData(model);data.qpos[:],data.qvel[:],data.ctrl[:]=state[:9],state[9:],command
    data.qacc_warmstart[:]=0;mujoco.mj_forward(model,data)
    force=np.empty(6);rows=[]
    for i,c in enumerate(data.contact):
        mujoco.mj_contactForce(model,data,i,force)
        rows.append(dict(geoms=[int(c.geom1),int(c.geom2)],names=[model.geom(c.geom1).name,model.geom(c.geom2).name],
            gap=float(c.dist),force=force.copy().tolist(),dimension=int(c.dim)))
    indices=np.flatnonzero(data.efc_type[:data.nefc]==int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT))
    limits=[dict(joint_id=int(data.efc_id[i]),distance=float(data.efc_pos[i]),force=float(data.efc_force[i]),state=int(data.efc_state[i])) for i in indices]
    return dict(contacts=rows,joint_limits=limits)


def main():
    root=Path('benchmarks/weight_programming_sol61');source=root/'programmed_active_gyro_v1.npz';scale_source=root/'orbit_new_branch_entry_v1.json'
    output=root/'native_recorded_cycle_seed_v1.json'
    contents=source.read_bytes();saved=np.load(io.BytesIO(contents))
    states=saved['restored_native_states'].copy();actions=saved['restored_actions'].copy()
    works=saved['restored_motor_work'].copy();rewards=saved['restored_rewards'].copy()
    scale=np.asarray(json.loads(scale_source.read_text())['bank']['scale'])
    env=gymnasium.make('HalfCheetah-v4');model,data=env.unwrapped.model,env.unwrapped.data
    before=time.perf_counter();geometry=PlanarGeometry(model)
    body=geometry.total_com(states[:,:9],order=1);com=body.position;comv=np.einsum('tij,tj->ti',body.jacobian,states[:,9:])
    candidates=[]
    for start in np.flatnonzero(comv[:,0]>=15):
        for winding in (1,2):
            crossed=np.flatnonzero(states[start+1:,2]>=states[start,2]+winding*2*np.pi)
            if not len(crossed):continue
            crossing=int(start+1+crossed[0]);choices=[crossing]
            if crossing-1>start:choices.append(crossing-1)
            end=min(choices,key=lambda j:abs(states[j,2]-states[start,2]-winding*2*np.pi))
            candidates.append(recurrence(states,start,end,winding,scale,com,comv,works,rewards))
    if not candidates:raise ValueError('No observed high-speed rotating segment; no cycle manufactured')
    credible=[x for x in candidates if x['end_COMvx']>=15 and x['mean_COM_forward_speed']>=15]
    one=sorted([x for x in credible if x['winding']==1],key=lambda x:x['recurrence_rms'])
    two=sorted([x for x in credible if x['winding']==2],key=lambda x:x['recurrence_rms'])
    if one:
        selected=one[0];reason='Lowest normalized full-state recurrence among actual one-turn segments with both endpoint/meanCOM speed>=15m/s.'
        superior=[x for x in two if x['position_recurrence_rms']<selected['position_recurrence_rms'] and x['velocity_recurrence_rms']<selected['velocity_recurrence_rms'] and x['mean_COM_forward_speed']>=selected['mean_COM_forward_speed']]
        if superior:selected=min(superior,key=lambda x:x['recurrence_rms']);reason='An actual two-turn segment improves both position/velocity recurrence and does not reduce meanCOM speed versus the best one-turn candidate.'
    else:
        selected=min(candidates,key=lambda x:x['recurrence_rms']);reason='No segment preserves15m/s endpoint/mean speed; selected least-bad actual recurrence and explicitly do not call it a high-speed nearcycle.'
    pareto=[]
    for row in candidates:
        dominated=any(other['recurrence_rms']<=row['recurrence_rms'] and other['mean_COM_forward_speed']>=row['mean_COM_forward_speed'] and (other['recurrence_rms']<row['recurrence_rms'] or other['mean_COM_forward_speed']>row['mean_COM_forward_speed']) for other in candidates)
        if not dominated:pareto.append(row)
    start,end=selected['start'],selected['end'];actual=states[start:end+1];tape=actions[start:end]
    replay,_=rollout(model,data,np.ascontiguousarray(actual[:-1]),np.ascontiguousarray(np.repeat(tape[:,None],5,axis=1)))
    native=replay.reshape(len(tape),5,18);achieved=native[:,-1]
    discrepancy=achieved-actual[1:]
    seam=achieved[-1,1:]-actual[0,1:];seam[1]-=selected['winding']*2*np.pi
    internal=discrepancy[:-1,1:]/scale if len(tape)>1 else np.empty((0,17))
    closed=np.vstack((actual[1:-1,1:],actual[0,1:]))
    closed[-1,1]+=selected['winding']*2*np.pi
    decision_defect=(achieved[:,1:]-closed)/scale
    # A second uninterrupted replay validates the source segment, not a cycle.
    uninterrupted,_=rollout(model,data,actual[0],np.repeat(tape,5,axis=0))
    uninterrupted=np.asarray(uninterrupted).reshape(-1,18)[4::5]
    sourcework=np.sum((model.actuator_gear[:,0]*tape)*(actual[1:,3:9]-actual[:-1,3:9]),axis=1)
    data.qpos[:],data.qvel[:]=actual[0,:9],actual[0,9:];initialenergy=energy(model,data)
    data.qpos[:],data.qvel[:]=actual[-1,:9],actual[-1,9:];finalenergy=energy(model,data)
    before_native=np.concatenate((actual[:-1,None],native[:,:-1]),axis=1)
    native_contacts=[dict(decision=i,substep=j,**contacts(model,before_native[i,j],tape[i])) for i in range(len(tape)) for j in range(5)]
    report=dict(protocol='Analysis-only extraction of an unedited actual native segment; no optimization, new policy or reset-performance claim',
        source=str(source),source_sha256=hashlib.sha256(contents).hexdigest(),scale_source=str(scale_source),scale_sha256=hashlib.sha256(scale_source.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        candidate_count=len(candidates),high_speed_endpoint_and_mean_candidate_count=len(credible),selection=reason,selected=selected,
        best_one_turn=one[:5],best_two_turn=two[:5],pareto=sorted(pareto,key=lambda x:x['recurrence_rms'])[:12],
        selection_contract='Crossings from actual starts withCOMvx>=15; choose nearest actual decision endpoint to the first observed2pi/4pi crossing. No period grid or state editing.',
        native_transition_validation=dict(independent_per_interval_max_physical_error=float(abs(discrepancy).max()),
            internal_normalized_rms=float(np.sqrt(np.mean(internal**2))) if internal.size else 0.,
            final_actual_endpoint_error_max=float(abs(discrepancy[-1]).max()),
            uninterrupted_source_segment_max_error=float(abs(uninterrupted-actual[1:]).max()),
            closed_reference_defect_per_interval=np.sqrt(np.mean(decision_defect**2,axis=1)).tolist(),
            seam_normalized_rms=float(np.sqrt(np.mean((seam/scale)**2)))),
        selected_energy=dict(initial_native_energy=initialenergy.tolist(),final_native_energy=finalenergy.tolist(),change=float(finalenergy.sum()-initialenergy.sum()),
            actual_motor_work=float(sourcework.sum()),saved_work_max_reconstruction_error=float(abs(sourcework-works[start:end]).max())),
        contacts_protocol='Contact forces and joint limits independently recomputed on the validated replay native substep pre-states; no claim of saved original solver-cache identity.',
        native_contacts=native_contacts,initial_joint_shape=actual[0,3:9].tolist(),initial_joint_velocity=actual[0,12:].tolist(),
        native_joint_ranges=model.jnt_range[3:].tolist(),
        recurrence_interpretation='This is a transient with a substantial explicit seam, not a verified near-periodic orbit. The recorded ideal-launch start won the unedited ranking; later actual states were eligible and were not constrained to interior shape or zero joint velocity.',
        status='actual_high_speed_transient_saved_without_nearcycle_claim' if credible else 'no_high_speed_nearcycle_preserved_saved_least_bad_segment',
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    report['native_ms']=(time.perf_counter()-before)*1000
    np.savez_compressed(output.with_suffix('.npz'),raw_nodes=actual[:-1,1:],tape=tape,initial_state=actual[0],actual_terminal_state=actual[-1],
        actual_decision_states=actual,native_substep_states=native,scale=scale,winding=np.array(selected['winding']),duration=np.array(selected['duration']),
        native_progress=np.array(selected['root_forward_progress']),closed_decision_defect=decision_defect,seam_defect=seam,
        source_indices=np.array([start,end]),source_policy_velocity_weights=saved['velocity_weights'],source_motor_work=sourcework)
    report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest();report['through_artifact_ms']=(time.perf_counter()-before)*1000
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('native_contacts','best_one_turn','best_two_turn','pareto')},indent=2));env.close()


if __name__=='__main__':main()
