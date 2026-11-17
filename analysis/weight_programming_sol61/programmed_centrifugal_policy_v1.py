"""Fixed trigonometric current-shape centrifugal compensation, one replay.

The deployable class uses NPZ weights and NumPy only. Root omega is unchanged;
the compiled current-angle inertia gradient replaces fixed nominal A. Native
springs supply restoring stiffness around the original shape, with the same
model-derived observed-velocity damping compensation as replay v2. No geometry
model, lookahead, optimizer, phase program, or neural fit occurs in forward.
"""
from __future__ import annotations

import numpy as np


class ProgrammedCentrifugalPolicy:
    """raw17 -> six bounded FP32 motors from fixed trig features/arithmetic."""
    def __init__(self,artifact):
        with np.load(artifact,allow_pickle=False) as saved:
            if str(saved['format'])!='programmed_centrifugal_policy_v1':
                raise ValueError('Unexpected fixed-policy artifact')
            for name in ('frequencies','inertia_cosine','inertia_sine','spring_bias','damping_over_gear','inverse_gear'):
                setattr(self,name,saved[name].astype(np.float32,copy=True))
        n=len(self.frequencies)
        if (self.frequencies.shape!=(n,6) or self.inertia_cosine.shape!=(n,) or self.inertia_sine.shape!=(n,)
                or any(getattr(self,name).shape!=(6,) for name in ('spring_bias','damping_over_gear','inverse_gear'))):
            raise ValueError('Malformed fixed-policy weight dimensions')

    def inertia_gradient(self,joint_positions):
        q=np.asarray(joint_positions,dtype=np.float32)
        if q.ndim<1 or q.shape[-1]!=6:raise ValueError('Expected six joint positions')
        angles=q@self.frequencies.T
        derivative=-np.sin(angles)*self.inertia_cosine+np.cos(angles)*self.inertia_sine
        return derivative@self.frequencies

    def forward(self,raw17):
        raw=np.asarray(raw17,dtype=np.float32)
        if raw.ndim<1 or raw.shape[-1]!=17:raise ValueError('Expected a public raw17 observation')
        gradient=self.inertia_gradient(raw[...,2:8])
        omega=raw[...,10]
        centrifugal=(np.float32(-.5)*omega*omega)[...,None]*gradient*self.inverse_gear
        command=centrifugal+self.spring_bias+self.damping_over_gear*raw[...,11:17]
        return np.clip(command,np.float32(-1),np.float32(1)).astype(np.float32)

    __call__=forward


def main():
    import hashlib
    import json
    from pathlib import Path
    import time
    import gymnasium
    import mujoco
    from analysis.weight_programming_sol61.native_spoke_replay_v1 import energy

    root=Path('benchmarks/weight_programming_sol61')
    output=root/'programmed_centrifugal_policy_v1.json';artifact=output.with_suffix('.npz')
    source=root/'native_spoke_replay_v2.npz';original=root/'native_spoke_replay_v1.npz'
    compiled=root/'programmed_centroidal_features_v1.npz'
    before=time.perf_counter();deadline=before+.23
    with np.load(source) as saved:
        shape,initial,old_a,old_b=(saved[key].copy() for key in ('qshape','initial_state','motor_A','motor_B'))
    with np.load(original) as saved:
        if not all(np.array_equal(value,saved[key]) for value,key in zip((shape,initial,old_a,old_b),('qshape','initial_state','motor_A','motor_B'))):
            raise ValueError('Must preserve the ORIGINAL spoke shape and initial state')
    baseline=json.loads(source.with_suffix('.json').read_text())
    with np.load(compiled) as saved:
        frequencies=saved['frequencies'];readout=saved['readout']
    env=None;states=[];commands=[];rewards=[];motorworks=[];dampingworks=[];inference=[]
    report=dict(protocol='One original-state720-decision pure fixed-weight current-shape centrifugal counterprobe; not a full-reset or benchmark score',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                compiled_features_sha256=hashlib.sha256(compiled.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),budget_ms=250,status='started',
                qshape=shape.tolist(),initial_state=initial.tolist(),baseline_Dcomp_final=baseline['final'],
                only_architecture_change='Replace fixed A(qshape) by -0.5*compiled_dI/dq(current_joint_angles)/gear; root omega and original spring preload/damping compensation remain unchanged.',
                action_path='Public raw17, fixed21-angle sin/cos layer, fixed linear inertia-gradient readout, products, and clipping. NumPy+NPZ only; no model, geometry, optimizer, lookup, or neural training.')
    weights={}
    try:
        env=gymnasium.make('HalfCheetah-v4');model,data=env.unwrapped.model,env.unwrapped.data
        gears=np.asarray(model.actuator_gear)[:,0].copy();damping=np.asarray(model.dof_damping)[3:].copy()
        stiffness=np.asarray(model.jnt_stiffness)[3:].copy()
        if not np.allclose(np.asarray(model.qpos_spring)[3:],0,atol=1e-14,rtol=0):
            raise ValueError('This declared K*qshape circuit assumes the actual zero spring reference')
        weights=dict(format=np.asarray('programmed_centrifugal_policy_v1'),frequencies=frequencies,
                     inertia_cosine=readout[1::2,0].astype(np.float32),inertia_sine=readout[2::2,0].astype(np.float32),
                     spring_bias=(stiffness*shape/gears).astype(np.float32),damping_over_gear=(damping/gears).astype(np.float32),
                     inverse_gear=(1/gears).astype(np.float32),qshape=shape,initial_state=initial,
                     native_stiffness=stiffness,native_damping=damping,native_gears=gears)
        np.savez_compressed(artifact,**weights)
        policy=ProgrammedCentrifugalPolicy(artifact)
        nominal_a=np.float32(-.5)*policy.inertia_gradient(shape)*policy.inverse_gear
        report['nominal_coefficient_parity']=dict(current_shape_A=nominal_a.tolist(),original_A=old_a.tolist(),
                                                 max_A_error=float(abs(nominal_a-old_a).max()),
                                                 max_B_error=float(abs(policy.spring_bias-old_b).max()))
        report['architecture']=dict(trig_frequencies=len(frequencies),trig_features=2*len(frequencies),
                                    frequency_entries=int(frequencies.size),inertia_readout_weights=int(2*len(frequencies)),
                                    fixed_bias_damping_and_gear_weights=18,learned_parameters=0)
        mujoco.mj_resetData(model,data);data.qpos[:],data.qvel[:]=initial[:9],initial[9:]
        mujoco.mj_forward(model,data);initial_energy=energy(model,data)
        for tick in range(720):
            if time.perf_counter()>deadline:
                report['status']='native_wall_budget_partial_replay';break
            state=np.r_[data.qpos,data.qvel].copy()
            raw=np.r_[data.qpos[1:],data.qvel]
            start=time.perf_counter_ns();command=policy(raw)
            inference.append((time.perf_counter_ns()-start)/1000)
            if not np.isfinite(command).all() or abs(data.qvel).max()>1e4:
                report['status']='nonfinite_or_extreme_velocity_collapse';break
            states.append(state);commands.append(command);data.ctrl[:]=command
            x0=data.qpos[0];work=loss=0.
            for _ in range(5):
                previous=data.qpos[3:].copy();mujoco.mj_step(model,data)
                displacement=data.qpos[3:]-previous
                work+=float((gears*command)@displacement)
                loss+=float((-damping*data.qvel[3:])@displacement)
            motorworks.append(work);dampingworks.append(loss)
            rewards.append(float((data.qpos[0]-x0)/(5*model.opt.timestep)-.1*command@command))
        else:report['status']='720_uninterrupted_native_decisions_completed'
        final=np.r_[data.qpos,data.qvel];final_energy=energy(model,data)
        trajectory=np.asarray(states);motor=np.asarray(commands)
        shape_error=np.sqrt(np.mean((trajectory[:,3:9]-shape)**2,axis=1))
        report['final']=dict(decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])),late_pace=float(np.mean(rewards[-120:])),
                            total_body_turns=float((data.qpos[2]-initial[2])/(2*np.pi)),root_vx=float(data.qvel[0]),root_omega=float(data.qvel[2]),
                            shape_error_rms=float(np.sqrt(np.mean((data.qpos[3:]-shape)**2))),maximum_shape_error=float(shape_error.max()),
                            motor_work=float(sum(motorworks)),implicit_euler_damping_work=float(sum(dampingworks)),
                            saturation_fraction=float(np.mean(abs(motor)>=1-1e-7)),
                            first_root_omega_below_half_initial=next((i for i,s in enumerate(trajectory) if s[11]<initial[11]*.5),None),
                            native_energy=final_energy.tolist(),native_total_energy_change=float(final_energy.sum()-initial_energy.sum()))
        report['inference']=dict(calls=len(inference),wall_us_median=float(np.median(inference)),wall_us_p95=float(np.percentile(inference,95)),
                                  scope='Single-row CPU Python/NumPy fixed-feature forward calls during the one replay; excludes environment, model diagnostics, logging, and IO.')
        report['first_twelve_decisions']=[dict(decision=i,root_omega=float(trajectory[i,11]),root_vx=float(trajectory[i,9]),
                                               shape_error=float(shape_error[i]),command=commands[i].tolist(),reward=rewards[i])
                                           for i in range(min(12,len(states)))]
        report['unmodeled_terms']=['Shape-velocity Coriolis and other velocity-product forces.',
                                   'Changing state during each50ms motor hold and clipped damping compensation.',
                                   'Finite contact impulses and soft joint-limit reactions outside the nominal spring law.']
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        if states:
            np.savez_compressed(artifact,**weights,replay_states=np.asarray(states),replay_commands=np.asarray(commands),rewards=np.asarray(rewards),
                                native_motor_work=np.asarray(motorworks),native_euler_damping_work=np.asarray(dampingworks),
                                inference_wall_us=np.asarray(inference),final_state=np.r_[data.qpos,data.qvel])
            report['artifact_sha256']=hashlib.sha256(artifact.read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:env.close()
        print(json.dumps({key:value for key,value in report.items() if key not in ('baseline_Dcomp_final','first_twelve_decisions')},indent=2),flush=True)


if __name__=='__main__':main()
