"""Six fixed tanh velocity weights: full reset first, then one restored replay.

The only policy is u=tanh((2*nativeD/gear)*joint_velocity), all FP32. Native
constants are read offline; forward receives only current raw17 and six stored
weights. No body model, shape target, phase clock, optimization or learned
checkpoint exists. One combined250ms calculation prioritizes a genuine full
seed1 episode; restored-state results are separately identified.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np


class FixedVelocityPolicy:
    def __init__(self,weights):
        self.weights=np.asarray(weights,np.float32).copy();self.weights.setflags(write=False)
    def __call__(self,raw17):
        return np.tanh(self.weights*np.asarray(raw17,np.float32)[11:17]).astype(np.float32)


def main():
    prep=time.perf_counter()
    import gymnasium,mujoco
    from analysis.weight_programming_sol61.native_spoke_replay_v1 import energy
    from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry
    root=Path('benchmarks/weight_programming_sol61');source=root/'native_spoke_replay_v2.npz'
    contents=source.read_bytes();saved=np.load(io.BytesIO(contents));restored=saved['initial_state'].copy()
    env=gymnasium.make('HalfCheetah-v4');raw,_=env.reset(seed=1)
    model,data=env.unwrapped.model,env.unwrapped.data
    geometry=PlanarGeometry(model)
    weights=(2*model.dof_damping[3:]/model.actuator_gear[:,0]).astype(np.float32)
    policy=FixedVelocityPolicy(weights);gear=model.actuator_gear[:,0].copy()
    initialenergy=energy(model,data)
    output=root/'programmed_active_gyro_v1.json'
    report=dict(protocol='One fixed6weight ordinary seed1 episode first, plus separate original-restored replay if combined250ms permits',
        seed=1,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source=str(source),
        source_sha256=hashlib.sha256(contents).hexdigest(),budget_ms=250,
        velocity_weights=weights.tolist(),native_damping=model.dof_damping[3:].tolist(),motor_gears=gear.tolist(),
        architecture=dict(deployed_scalar_entries=6,nonzero_entries=int(np.count_nonzero(weights))),
        runtime='FP32 public jointvelocity multiplied by six frozen weights, tanh; no model queries, body/phase/shape feature, online optimization or clock',
        no_parameter_or_gain_search=True,source_neural_policy=False,
        work_protocol='Exact held motor torque dotted with full5native-step joint displacement; no damping-work approximation is labeled exact',
        contact_forensics='First two NEW loaded floor-geom activations observed at decision endpoints, not exact10ms contact onset. Sparse limit samples every24decisions and these contact endpoints.',
        preparation_ms=(time.perf_counter()-prep)*1000,arms={},
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    arrays={}
    combined=time.perf_counter();combinedcpu=time.process_time();deadline=combined+.24
    force=np.empty(6)
    try:
        for name,horizon in (('full_reset',1000),('original_restored',720)):
            if time.perf_counter()>deadline-.001:
                report['arms'][name]=dict(status='combined_budget_before_arm',decisions=0)
                break
            if name=='original_restored':
                raw,_=env.reset(seed=1)
                mujoco.mj_resetData(model,data);data.qpos[:],data.qvel[:]=restored[:9],restored[9:]
                mujoco.mj_forward(model,data);raw=np.r_[data.qpos[1:],data.qvel].copy();initialenergy=energy(model,data)
            armstart=time.perf_counter();armcpu=time.process_time()
            observations=[];states=[];actions=[];rewards=[];run=[];ctrl=[];works=[];timings=[];periodic=[];contacts=[];previous=set()
            arm=dict(requested_decisions=horizon,initial_raw17=raw.tolist(),initial_native_energy=initialenergy.tolist())
            report['arms'][name]=arm
            for tick in range(horizon):
                if time.perf_counter()>deadline:
                    arm['status']='combined_budget_partial_episode' if name=='full_reset' else 'combined_budget_partial_restored_replay'
                    break
                observations.append(raw.copy());state=np.r_[data.qpos,data.qvel].copy();states.append(state)
                t=time.perf_counter_ns();command=policy(raw);timings.append((time.perf_counter_ns()-t)/1000)
                if not np.isfinite(command).all():arm['status']='nonfinite_action';break
                raw,reward,terminated,truncated,info=env.step(command)
                actions.append(command.copy());rewards.append(float(reward));run.append(float(info['reward_run']));ctrl.append(float(info['reward_ctrl']))
                works.append(float((gear*command)@(data.qpos[3:]-state[3:9])))
                sampledlimits=None
                if tick%24==23 or len(contacts)<2:
                    indices=np.flatnonzero(data.efc_type[:data.nefc]==int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT))
                    sampledlimits=[dict(joint_id=int(data.efc_id[i]),force=float(data.efc_force[i]),state=int(data.efc_state[i])) for i in indices]
                if len(contacts)<2:
                    loaded=set()
                    for index,c in enumerate(data.contact):
                        if 0 not in (c.geom1,c.geom2):continue
                        mujoco.mj_contactForce(model,data,index,force)
                        if force[0]<=1e-6:continue
                        pair=(int(c.geom1),int(c.geom2));loaded.add(pair)
                        if pair not in previous and len(contacts)<2:
                            contacts.append(dict(decision=tick+1,geoms=list(pair),distance=float(c.dist),contact_frame_force=force.copy().tolist(),
                                previous_decision_state=state.tolist(),observed_post_state=np.r_[data.qpos,data.qvel].tolist(),
                                joint_velocity_change_over_full_hold=(data.qvel[3:]-state[12:]).tolist(),joint_limits=sampledlimits))
                    previous=loaded
                if tick%24==23:
                    periodic.append(dict(decision=tick+1,native_energy=energy(model,data).tolist(),root_velocity=float(data.qvel[0]),
                        root_omega=float(data.qvel[2]),joint_shape=data.qpos[3:].tolist(),joint_limits=sampledlimits,cumulative_motor_work=float(sum(works))))
                if terminated or (truncated and tick!=horizon-1):arm['status']='early_environment_end';break
            else:
                arm['status']='actual1000_decision_reset_completed' if name=='full_reset' else '720_uninterrupted_restored_decisions_completed'
            finalenergy=energy(model,data)
            arm.update(decisions=len(rewards),final_raw17=raw.tolist(),late_mean_reward=float(np.mean(rewards[-120:])) if rewards else None,
                late_mean_run_reward=float(np.mean(run[-120:])) if rewards else None,total_turns=float((raw[1]-arm['initial_raw17'][1])/(2*np.pi)),
                motor_work=float(sum(works)),native_final_energy=finalenergy.tolist(),energy_change=float(finalenergy.sum()-initialenergy.sum()),
                saturation_fraction=float(np.mean(abs(np.asarray(actions))>=1-1e-7)) if actions else None,
                first_two_observed_contacts=contacts,periodic_energy_shape=periodic,
                wall_ms=(time.perf_counter()-armstart)*1000,cpu_ms=(time.process_time()-armcpu)*1000,
                inference=dict(median_us=float(np.median(timings)) if timings else None,p95_us=float(np.percentile(timings,95)) if timings else None))
            finalcom=geometry.total_com(data.qpos,order=1)
            arm['final_body']=dict(COMheight=float(finalcom.position[2]),COMvelocity=(finalcom.jacobian@data.qvel).tolist(),centroidal_Hy=float(geometry.centroidal_connection(data.qpos)@data.qvel))
            prefix='' if name=='full_reset' else 'restored_'
            arrays.update({prefix+key:value for key,value in dict(public_observations=np.asarray(observations),native_states=np.asarray(states),
                actions=np.asarray(actions),rewards=np.asarray(rewards),run_rewards=np.asarray(run),control_rewards=np.asarray(ctrl),
                motor_work=np.asarray(works),inference_us=np.asarray(timings),final_raw17=raw.copy()).items()})
            if name=='full_reset':
                report['status']=arm['status'];report['final']={k:arm[k] for k in ('decisions','final_raw17','late_mean_reward','late_mean_run_reward','total_turns','saturation_fraction')}
                report['episode_wall_ms']=arm['wall_ms'];report['episode_cpu_ms']=arm['cpu_ms']
                if len(rewards)==1000 and arm['status']=='actual1000_decision_reset_completed':
                    report['episodic_return']=float(sum(rewards));report['episode_run_reward']=float(sum(run));report['episode_control_reward']=float(sum(ctrl))
                else:report['partial_accumulated_reward']=float(sum(rewards))
    finally:
        report['combined_wall_ms']=(time.perf_counter()-combined)*1000;report['combined_cpu_ms']=(time.process_time()-combinedcpu)*1000
        np.savez_compressed(output.with_suffix('.npz'),velocity_weights=weights,original_restored_state=restored,**arrays)
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest();report['combined_through_artifact_ms']=(time.perf_counter()-combined)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='arms'},indent=2))
        print({name:{k:v for k,v in arm.items() if k not in ('periodic_energy_shape','first_two_observed_contacts','initial_raw17','final_raw17')} for name,arm in report['arms'].items()})
        env.close()


if __name__=='__main__':main()
