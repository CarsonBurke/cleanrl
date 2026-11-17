"""Compile three fixed action-to-body-momentum contact readouts offline.

Canonical standing and two original-shape incoming rotary contacts are public
mechanical states, not reset seeds. Native held-action secants identify COM
and centroidal momentum response; their disagreement determines ridge noise.
Only fixed6x3 matrices and6biases are intended for later stateless heads.
No runtime simulator, optimizer, dynamics query, or policy rollout is used.
This local authority test does not establish why another controller stalled.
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


def momenta(geometry,states,radius):
    body=geometry.body_coms(states[:,:9],order=1)
    mass=geometry.total_mass
    weights=geometry.mass/mass
    com=np.einsum('b,tbc->tc',weights,body.position)
    jac=np.einsum('b,tbcj->tcj',weights,body.jacobian)
    relative=body.position-com[:,None]
    orbital=relative[...,2,None]*body.jacobian[...,0,:]-relative[...,0,None]*body.jacobian[...,2,:]
    connection=np.einsum('b,bi->i',geometry.inertia_yy,geometry.angular_jacobian)+np.einsum('b,tbi->ti',geometry.mass,orbital)
    velocity=np.einsum('tij,tj->ti',jac,states[:,9:])
    h=np.einsum('ti,ti->t',connection,states[:,9:])
    return np.column_stack((mass*velocity[:,0],mass*velocity[:,2],h/radius))


def advance(model,data,states,commands):
    result,_=rollout(model,data,np.ascontiguousarray(states),np.ascontiguousarray(np.repeat(commands[:,None],5,axis=1)))
    return result.reshape(len(states),5,18)[:,-1]


def contact_geometry(model,data,state):
    data.qpos[:],data.qvel[:]=state[:9],state[9:]
    mujoco.mj_forward(model,data)
    floor=model.geom('floor').id
    normal=data.geom_xmat[floor].reshape(3,3)[:,2]
    origin=data.geom_xpos[floor]
    feet=[]
    for name in ('bfoot','ffoot'):
        geom=model.geom(name).id
        if model.geom_type[geom]!=int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            raise ValueError('Canonical feet must use the native capsule geometry')
        axis=data.geom_xmat[geom].reshape(3,3)[:,2]
        centers=data.geom_xpos[geom]+np.array([-1.,1.])[:,None]*model.geom_size[geom,1]*axis
        gaps=(centers-origin)@normal-model.geom_size[geom,0]
        feet.append(dict(geom=name,endpoint_gaps=gaps.tolist(),minimum=float(gaps.min())))
    return dict(feet=feet,contacts=[dict(geoms=[int(c.geom1),int(c.geom2)],distance=float(c.dist),dimension=int(c.dim)) for c in data.contact])


def main():
    root=Path('benchmarks/weight_programming_sol61')
    sources={name:root/name for name in ('native_centrifugal_spoke_v1.npz','native_centrifugal_spoke_v1.json','native_spoke_replay_v2.npz')}
    snapshots={name:path.read_bytes() for name,path in sources.items()}
    original=np.load(io.BytesIO(snapshots['native_centrifugal_spoke_v1.npz']))
    source_policy=np.load(io.BytesIO(snapshots['native_spoke_replay_v2.npz']))
    events=json.loads(snapshots['native_centrifugal_spoke_v1.json'])
    shape=original['qshape'].copy()
    if not np.array_equal(shape,source_policy['qshape']):
        raise ValueError('Original shape and coefficient lineage must match exactly')
    a,b=source_policy['motor_A'].astype(float),source_policy['motor_B'].astype(float)
    radius=float(original['foot_material_radii'].mean())
    omega=2*np.pi/.3
    speed=22.31043855945458
    output=root/'programmed_contact_decoder_v1.json'
    env=gymnasium.make('HalfCheetah-v4')
    model,data=env.unwrapped.model,env.unwrapped.data
    before=time.perf_counter()
    geometry=PlanarGeometry(model)
    report=dict(protocol='Offline canonical local native actuation-authority/readout compilation; no policy rollout or causal stall claim',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        sources={name:dict(path=str(sources[name]),sha256=hashlib.sha256(contents).hexdigest()) for name,contents in snapshots.items()},
        original_qshape=shape.tolist(),reference_radius=radius,physical_total_mass=geometry.total_mass,
        physical_body_masses=model.body_mass.tolist(),foot_material_radii=original['foot_material_radii'].tolist(),
        native_motor_gears=model.actuator_gear[:,0].tolist(),native_timestep=float(model.opt.timestep),held_native_steps=5,
        measured_output='[delta physical COM Px, delta physical COM Pz, delta centroidal Hy / reference radius]',
        physical_action_epsilons=[.001,.0005],ridge='spectral_norm(D_eps-D_eps_half)^2 + eps64*max(1,spectral_norm(D_eps_half)^2)',
        decoder='K=D_half.T*inverse(D_half*D_half.T+lambda*I); bias=base_u-K*dy_nom',
        decoder_runtime='Fixed6x3 weights+bias applied to desired momentum increment, full motor clip; no runtime model or optimizer',
        caveat='Physical momentum increments are native discrete-step observables, not presumed equal to external impulse because Euler integration can drift.',
        validation_protocol='One small feasible motor perturbation generates a dy goal. Decoder output is physically clipped; actual native dy is compared to its projected local prediction. Goal/projection mismatch is reported.',
        experts=[],blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    canonical=[]
    names=[]
    q=np.asarray(model.qpos0).copy()
    state=np.r_[q,np.zeros(9)]
    initialgap=min(x['minimum'] for x in contact_geometry(model,data,state)['feet'])
    q[1]+=-.003-initialgap
    com=geometry.total_com(q,order=1)
    v=np.zeros(9);v[0]=0;v[1]=-.5
    canonical.append(np.r_[q,v]);names.append('canonical_standing_incoming')
    for leg in ('ffoot','bfoot'):
        event=next(item for item in events['events'] if item['leg']==leg)
        q=np.r_[0.,0.,event['angle'],shape]
        com=geometry.total_com(q,order=1)
        q[0]=-com.position[0]
        q[1]=event['support_com_height']-.003-com.position[2]
        v=np.zeros(9);v[2]=omega
        v[0]=speed-com.jacobian[0,2]*omega
        v[1]=event['incoming_com_vz']-com.jacobian[2,2]*omega
        canonical.append(np.r_[q,v]);names.append(f'original_rotary_{leg}_incoming')
    canonical=np.asarray(canonical)
    nominalu=np.clip(a[None]*canonical[:,11,None]**2+b[None],-1,1)
    beforemom=momenta(geometry,canonical,radius)
    packet=[];packetstates=[]
    for state,u in zip(canonical,nominalu):
        commands=np.vstack((u,u+.001*np.eye(6),u-.001*np.eye(6),u+.0005*np.eye(6),u-.0005*np.eye(6))).clip(-1,1)
        packet.append(commands);packetstates.append(np.repeat(state[None],25,axis=0))
    packet=np.asarray(packet)
    following=advance(model,data,np.vstack(packetstates),packet.reshape(-1,6))
    dy=(momenta(geometry,following,radius)-np.repeat(beforemom,25,axis=0)).reshape(3,25,3)
    decoders=[];biases=[];regularizers=[];derivatives=[];halfderivatives=[];goals=[];validationu=[]
    for index,name in enumerate(names):
        denom=(packet[index,1:7]-packet[index,7:13]).diagonal()
        denomhalf=(packet[index,13:19]-packet[index,19:25]).diagonal()
        full=((dy[index,1:7]-dy[index,7:13])/denom[:,None]).T
        half=((dy[index,13:19]-dy[index,19:25])/denomhalf[:,None]).T
        norm=float(np.linalg.norm(half,2));difference=float(np.linalg.norm(full-half,2))
        noise=np.finfo(float).eps*max(1.,norm**2)
        ridge=difference**2+noise
        gram=half@half.T+ridge*np.eye(3)
        decoder=half.T@np.linalg.solve(gram,np.eye(3))
        bias=nominalu[index]-decoder@dy[index,0]
        kd,bd=decoder.astype(np.float32),bias.astype(np.float32)
        # One declared small feasible input direction, no goal/gain sweep.
        trial=.01*np.sin(np.arange(6)+1)
        trial=np.clip(nominalu[index]+trial,-1,1)-nominalu[index]
        goal=dy[index,0]+half@trial
        command=np.clip(kd@goal.astype(np.float32)+bd,-1,1).astype(np.float32)
        reconstruction=np.clip(kd@dy[index,0].astype(np.float32)+bd,-1,1)
        singular=np.linalg.svd(half,compute_uv=False)
        row=dict(name=name,state=canonical[index].tolist(),native_geometry=contact_geometry(model,data,canonical[index]),
            nominal_command=nominalu[index].tolist(),nominal_momentum_increment=dy[index,0].tolist(),
            finite_D=full.tolist(),half_D=half.tolist(),singular_values=singular.tolist(),numerical_rank=int(np.linalg.matrix_rank(half)),
            condition=float(singular[0]/singular[-1]) if singular[-1]>0 else None,
            action_fd_absolute_spectral_difference=difference,action_fd_relative_difference=difference/max(norm,1e-30),
            lambda_value=ridge,machine_noise_floor=noise,regularized_gram_condition=float(np.linalg.cond(gram)),
            decoder_weights=kd.tolist(),decoder_bias=bd.tolist(),
            nominal_FP32_decoder_command_error=float(abs(reconstruction-nominalu[index]).max()),
            feasible_goal_generator_delta_u=trial.tolist(),desired_validation_dy=goal.tolist(),validation_command=command.tolist(),
            projected_validation_dy=(dy[index,0]+half@(command-nominalu[index])).tolist())
        report['experts'].append(row)
        decoders.append(kd);biases.append(bd);regularizers.append(ridge);derivatives.append(full);halfderivatives.append(half);goals.append(goal);validationu.append(command)
    validationu=np.asarray(validationu)
    result=advance(model,data,canonical,validationu)
    actual=momenta(geometry,result,radius)-beforemom
    for i,row in enumerate(report['experts']):
        expected=np.asarray(row['projected_validation_dy'])
        actualchange=actual[i]-dy[i,0]
        expectedchange=expected-dy[i,0]
        row['validation_actual_dy']=actual[i].tolist()
        row['validation_actual_minus_projected']=(actual[i]-expected).tolist()
        row['validation_relative_prediction_error']=float(np.linalg.norm(actualchange-expectedchange)/max(np.linalg.norm(expectedchange),1e-20))
        row['validation_goal_error']=float(np.linalg.norm(actual[i]-goals[i]))
    report['status']='three_canonical_contact_decoders_compiled_and_native_locally_validated'
    report['native_ms']=(time.perf_counter()-before)*1000
    np.savez_compressed(output.with_suffix('.npz'),decoder_weights=np.asarray(decoders),decoder_bias=np.asarray(biases),
        canonical_states=canonical,nominal_commands=nominalu,nominal_dy=dy[:,0],physical_D=np.asarray(derivatives),
        physical_half_D=np.asarray(halfderivatives),regularization=np.asarray(regularizers),reference_radius=radius,
        original_qshape=shape,original_motor_A=a,original_motor_B=b,desired_validation_dy=np.asarray(goals),
        validation_commands=validationu,validation_actual_dy=actual,physical_body_masses=model.body_mass.copy(),
        foot_material_radii=original['foot_material_radii'].copy(),native_motor_gears=model.actuator_gear[:,0].copy())
    report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
    report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
    output.write_text(json.dumps(report,indent=2)+'\n')
    for row in report['experts']:
        print({k:row[k] for k in ('name','singular_values','numerical_rank','condition','action_fd_relative_difference','lambda_value','nominal_FP32_decoder_command_error','validation_relative_prediction_error','validation_goal_error')})
    print('native_ms',report['native_ms'],'through_artifact_ms',report['wall_through_artifact_ms'])
    env.close()


if __name__=='__main__':
    main()
