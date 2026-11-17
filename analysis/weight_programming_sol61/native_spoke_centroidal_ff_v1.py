"""One tiny frozen centroidal-angular-speed activation counterprobe.

The original spoke replay state/shape/air coefficients and viscous compensation
remain fixed. Six model-derived constants map observed joint velocities into
an effective whole-body rotation speed. No geometry, mass solve, or model
lookahead occurs in the action path. Exact centroidal momentum is diagnostic
only, evaluated after the one720-decision native replay.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
from pathlib import Path
import time

import gymnasium
import mujoco
import numpy as np

from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry
from analysis.weight_programming_sol61.native_spoke_replay_v1 import energy


class CentroidalFeedforward:
    """Twenty-four FP32 scalar weights; public measured velocities only."""
    def __init__(self,a,b,damping_over_gear,momentum_weights):
        self.a,self.b,self.factor,self.weights=(np.asarray(value,dtype=np.float32).copy()
                                                for value in (a,b,damping_over_gear,momentum_weights))
        library=ctypes.CDLL(ctypes.util.find_library('m'))
        self.library=library
        self.fmaf=library.fmaf
        self.fmaf.argtypes=[ctypes.c_float]*3;self.fmaf.restype=ctypes.c_float

    def action(self,velocity):
        measured=np.asarray(velocity,dtype=np.float32)
        effective=measured[2]
        for j in range(6):
            effective=np.float32(self.fmaf(float(self.weights[j]),float(measured[j+3]),float(effective)))
        # Preserve the original v2 motor expression's FP32 operation order;
        # only the angular-speed feature changes. The new dot product is FMA.
        base=self.a*effective*effective+self.b
        compensation=self.factor*measured[3:]
        command=np.clip(base+compensation,np.float32(-1),np.float32(1)).astype(np.float32)
        return command,effective,base


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root=Path('benchmarks/weight_programming_sol61')
    output=root/'native_spoke_centroidal_ff_v1.json'
    source=root/'native_spoke_replay_v2.npz';original=root/'native_spoke_replay_v1.npz'
    before=time.perf_counter();deadline=before+.23
    with np.load(source) as saved:
        shape,a,b,initial=(saved[key].copy() for key in ('qshape','motor_A','motor_B','initial_state'))
    with np.load(original) as saved:
        if not all(np.array_equal(value,saved[key]) for key,value in zip(('qshape','motor_A','motor_B','initial_state'),(shape,a,b,initial))):
            raise ValueError('The replay v2 inputs must exactly match the ORIGINAL replay v1 spoke, not the newer restored shape')
    baseline=json.loads(source.with_suffix('.json').read_text())
    report=dict(protocol='One same-state720-decision native centrifugal feedforward replay with frozen linear centroidal speed feature; no reset or benchmark claim',
                code_sha256=sha(__file__),source_sha256=sha(source),original_replay_sha256=sha(original),baseline_report_sha256=sha(source.with_suffix('.json')),
                budget_ms=250,source_neural_policy=False,qshape=shape.tolist(),initial_state=initial.tolist(),baseline_v2_final=baseline['final'],
                only_feature_change='Omega_eff=root_omega+(c_joint/I0) dot observed_joint_qvel; six precomputed physical constants, no online geometry.',
                fp32_order='New six-term feature uses serial fmaf. Existing v2 action order A*Omega_eff*Omega_eff+B, then D/gear*qdot, then clipping is preserved.',
                status='started')
    env=None;states=[];commands=[];effective=[];rewards=[];motorwork=[];dampingwork=[];inference=[];features=[]
    try:
        env=gymnasium.make('HalfCheetah-v4');model,data=env.unwrapped.model,env.unwrapped.data
        geometry=PlanarGeometry(model)
        connection=geometry.centroidal_connection(np.r_[0.,0.,0.,shape])
        inertia=float(connection[2]);weights=(connection[3:]/inertia).astype(np.float32)
        if inertia<=0 or not np.isfinite(weights).all():raise ValueError('Invalid exact whole-body centroidal inertia')
        damping=np.asarray(model.dof_damping)[3:].copy();gears=np.asarray(model.actuator_gear)[:,0].copy()
        factor=(damping/gears).astype(np.float32)
        policy=CentroidalFeedforward(a,b,factor,weights)
        report.update(frozen_centroidal_connection=connection.tolist(),whole_body_centroidal_inertia=inertia,
                      joint_momentum_to_speed_weights=weights.tolist(),policy_scalar_weights=24,
                      motor_A=a.tolist(),motor_B=b.tolist(),native_damping=damping.tolist(),native_gears=gears.tolist(),
                      linearization='H_exact=I0*Omega_eff only at the frozen shape, up to FP32 rounding; shape drift changes both inertia and connection.',
                      action_path='Nine public velocities, six FP32 FMA features, and six fixed FP32 motor expressions. No geometry or native model call.')
        mujoco.mj_resetData(model,data);data.qpos[:],data.qvel[:]=initial[:9],initial[9:]
        mujoco.mj_forward(model,data);initialenergy=energy(model,data)
        for tick in range(720):
            if time.perf_counter()>deadline:
                report['status']='native_wall_budget_partial_replay';break
            state=np.r_[data.qpos,data.qvel].copy()
            start=time.perf_counter_ns();command,coherent,base=policy.action(data.qvel)
            inference.append((time.perf_counter_ns()-start)/1000)
            if not np.isfinite(command).all() or abs(data.qvel).max()>1e4:
                report['status']='nonfinite_or_extreme_velocity_collapse';break
            states.append(state);commands.append(command);effective.append(coherent)
            data.ctrl[:]=command;x0=data.qpos[0];work=loss=0.
            for substep in range(5):
                previous=data.qpos[3:].copy();mujoco.mj_step(model,data)
                displacement=data.qpos[3:]-previous
                work+=float((gears*command)@displacement)
                loss+=float((-damping*data.qvel[3:])@displacement)
            rewards.append(float((data.qpos[0]-x0)/(5*model.opt.timestep)-.1*command@command))
            motorwork.append(work);dampingwork.append(loss)
        else:report['status']='720_uninterrupted_native_decisions_completed'
        # All model-derived measurements below are diagnostics after replay.
        final=np.r_[data.qpos,data.qvel];finalenergy=energy(model,data)
        trajectory=np.asarray(states);command_array=np.asarray(commands);coherent=np.asarray(effective,dtype=float)
        coefficients=geometry.centroidal_connection(trajectory[:,:9])
        exact_h=np.einsum('ni,ni->n',coefficients,trajectory[:,9:])
        frozen_h=inertia*coherent
        com=geometry.total_com(trajectory[:,:9],order=1)
        com_velocity=np.einsum('nci,ni->nc',com.jacobian,trajectory[:,9:])
        shape_error=np.sqrt(np.mean((trajectory[:,3:9]-shape)**2,axis=1))
        h_final=float(geometry.centroidal_connection(data.qpos)@data.qvel)
        feature_error=coherent-exact_h/inertia
        report['final']=dict(decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])),late_pace=float(np.mean(rewards[-120:])),
                            total_body_turns=float((data.qpos[2]-initial[2])/(2*np.pi)),root_vx=float(data.qvel[0]),root_omega=float(data.qvel[2]),
                            exact_centroidal_H=h_final,effective_omega=float(policy.action(data.qvel)[1]),
                            shape_error_rms=float(np.sqrt(np.mean((data.qpos[3:]-shape)**2))),maximum_shape_error=float(shape_error.max()),
                            motor_work=float(sum(motorwork)),implicit_euler_damping_work=float(sum(dampingwork)),
                            saturation_fraction=float(np.mean(abs(command_array)>=1-1e-7)),
                            first_root_omega_below_half_initial=next((i for i,s in enumerate(trajectory) if s[11]<initial[11]*.5),None),
                            first_effective_omega_below_half_initial=next((i for i,w in enumerate(coherent) if w<initial[11]*.5),None),
                            first_exact_H_below_half_initial=next((i for i,h in enumerate(exact_h) if h<exact_h[0]*.5),None),
                            native_energy=finalenergy.tolist(),native_total_energy_change=float(finalenergy.sum()-initialenergy.sum()))
        report['feature_diagnostics']=dict(exact_H_initial=float(exact_h[0]),frozen_H_initial=float(frozen_h[0]),
                                           omega_eff_vs_H_over_I0_rms=float(np.sqrt(np.mean(feature_error**2))),
                                           omega_eff_vs_H_over_I0_max=float(abs(feature_error).max()),
                                           first48_omega_eff_vs_H_over_I0_rms=float(np.sqrt(np.mean(feature_error[:48]**2))),
                                           root_vs_effective_omega_max=float(abs(trajectory[:,11]-coherent).max()),
                                           exact_inertia_min=float(coefficients[:,2].min()),exact_inertia_max=float(coefficients[:,2].max()))
        report['inference']=dict(calls=len(inference),wall_us_median=float(np.median(inference)),wall_us_p95=float(np.percentile(inference,95)),
                                  scope='Observed single-row CPU Python/NumPy/libm FP32 action calls during the one replay; excludes geometry diagnostics, environment stepping, logging, and file IO.')
        report['first_twelve_features']=[dict(decision=i,root_omega=float(trajectory[i,11]),effective_omega=float(coherent[i]),
                                             exact_H_over_I0=float(exact_h[i]/inertia),shape_error=float(shape_error[i]),command=commands[i].tolist())
                                         for i in range(min(12,len(states)))]
        report['motor_work_protocol']='Exact held gear*u dotted with joint displacement at each native substep.'
        report['damping_work_protocol']='Native implicit Euler right-endpoint -D*qdot_after dotted with the same substep joint displacement.'
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        if states:
            artifact=output.with_suffix('.npz')
            np.savez_compressed(artifact,qshape=shape,motor_A=a,motor_B=b,initial_state=initial,
                                centroidal_inertia=inertia,centroidal_joint_weights=weights,damping_over_gear=factor,
                                replay_states=trajectory,replay_commands=command_array,rewards=np.asarray(rewards),
                                effective_omega=coherent,exact_centroidal_H=exact_h,frozen_linear_H=frozen_h,
                                exact_centroidal_inertia=coefficients[:,2],com_velocities=com_velocity,
                                native_motor_work=np.asarray(motorwork),native_euler_damping_work=np.asarray(dampingwork),
                                inference_wall_us=np.asarray(inference),final_state=final)
            report['artifact_sha256']=sha(artifact)
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:env.close()
        print(json.dumps({key:value for key,value in report.items() if key not in ('baseline_v2_final','first_twelve_features')},indent=2),flush=True)


if __name__=='__main__':main()
