"""One closed winding-one seed from the first actual powered full rotation.

A minimum-bending cubic removes value/slope seams before a resolved Fourier
projection. Root advance is independent of the witness: one0.3s somersault at
22.31m/s, not a rigid no-slip wheel. All body contacts are allowed. Geometry,
motor-work, exact native inverse, and independent one-step audits can reject
this particular seed; no nonlinear optimization or gait claim occurs here.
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

from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry


def hermite(phase,values,slopes,query):
    index=np.clip(np.searchsorted(phase,query,side='right')-1,0,len(phase)-2)
    width=phase[index+1]-phase[index]
    s=(query-phase[index])/width
    return ((2*s**3-3*s*s+1)[:,None]*values[index]+(s**3-2*s*s+s)[:,None]*width[:,None]*slopes[index]
            +(-2*s**3+3*s*s)[:,None]*values[index+1]+(s**3-s*s)[:,None]*width[:,None]*slopes[index+1])


def fourier(coefficients,phase,order=0):
    frequencies=np.arange(len(coefficients))
    multiplier=(1j*frequencies)**order
    values=np.exp(1j*phase[:,None]*frequencies[None])*multiplier[None]
    result=2*np.real(values[:,1:]@coefficients[1:])
    if order==0:result+=coefficients[0].real
    return result


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/native_winding_seed_v3.npz'))
    p.add_argument('--witness',type=Path,default=Path('benchmarks/weight_programming_sol61/native_ilqr_short_contact_v3.json'))
    p.add_argument('--cam',type=Path,default=Path('benchmarks/weight_programming_sol61/native_winding_cam_v1.json'))
    p.add_argument('--budget-ms',type=float,default=250.)
    args=p.parse_args()
    if not 0<args.budget_ms<=250:raise ValueError('Native budget must lie in(0,250]ms')
    before=time.perf_counter();deadline=before+args.budget_ms/1000
    report=dict(protocol='One algebraically closed winding1 kinematic seed with independent forward advance; bounded public native audits, no optimization or gait/reset score',
                code_sha256=sha(__file__),witness_sha256=sha(args.witness),cam_sha256=sha(args.cam),
                budget_ms=args.budget_ms,pitch_winding=1,status='started')
    archive={};env=None

    def check():
        if time.perf_counter()>=deadline:raise TimeoutError('native250ms audit budget exhausted')

    try:
        witness=json.loads(args.witness.read_text());cam=json.loads(args.cam.read_text())['cam']
        rows=witness['trace'];raw=np.asarray([row['raw'] for row in rows]);actions=np.asarray([row['action'] for row in rows])
        a,b=cam['start_after_decision'],cam['end_after_decision'];fraction=cam['endpoint_interpolation']
        endpoint=raw[b-1]+fraction*(raw[b]-raw[b-1])
        samples=np.vstack((raw[a:b],endpoint));phase=samples[:,1]-samples[0,1];phase[-1]=2*np.pi
        if (np.diff(phase)<=0).any() or (samples[:,10]<=0).any():
            raise ValueError('The selected powered rotation must have positive monotonic pitch and nonzero phase speed')
        hold_dt=.05
        displacement=np.cumsum([(row['reward']+.1*np.square(row['action']).sum())*hold_dt for row in rows])
        witness_advance=float(displacement[b-1]+fraction*(displacement[b]-displacement[b-1])-displacement[a])
        # Keep only height/joint assets. Longitudinal translation is deliberately
        # free of the source's small2.44m advance or its angular-speed profile.
        values=np.column_stack((samples[:,0],samples[:,2:8]))
        slopes=np.column_stack((samples[:,9],samples[:,11:17]))/samples[:,10,None]
        delta=values[-1]-values[0];delta_slope=slopes[-1]-slopes[0]
        dense_phase=np.arange(256)*2*np.pi/256
        source_values=hermite(phase,values,slopes,dense_phase)
        s=dense_phase/(2*np.pi)
        repaired=source_values-(3*s*s-2*s**3)[:,None]*delta-(s**3-s*s)[:,None]*(2*np.pi)*delta_slope
        env=gymnasium.make('HalfCheetah-v4');model=env.unwrapped.model
        geometry=PlanarGeometry(model);dt=float(model.opt.timestep)
        decisions=6;native_steps=decisions*5;period=native_steps*dt;speed=22.31043855945458;advance=speed*period
        harmonics=min(6,(native_steps-1)//2)
        coefficients=(np.fft.rfft(repaired,axis=0)/len(repaired))[:harmonics+1]
        omega=2*np.pi/period;origin=float(samples[0,1])

        def positions(angles):
            shape=fourier(coefficients,angles)
            return np.column_stack((advance*angles/(2*np.pi),shape[:,0],origin+angles,shape[:,1:]))

        source_q=np.column_stack((np.zeros(256),source_values[:,0],origin+dense_phase,source_values[:,1:]))
        dense_q=positions(dense_phase)
        native_phase=np.arange(native_steps)*2*np.pi/native_steps
        q=positions(native_phase)
        # Exact capsule-plane clearance at both endpoints of every body geom.
        ids=np.flatnonzero(np.asarray(model.geom_bodyid)>0)
        if not np.all(np.asarray(model.geom_type)[ids]==int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            raise ValueError('Body-clearance audit requires the actual all-capsule HalfCheetah geometry')
        owners=np.repeat(ids,2);local=np.zeros((len(owners),3))
        local[:,2]=np.repeat(np.asarray(model.geom_size)[ids,1],2)*np.tile([-1.,1.],len(ids))
        endpoints=geometry.compile_geom_points(owners,local)
        radii=np.asarray(model.geom_size)[ids,0]

        def gaps(poses):
            centers=endpoints.evaluate(poses,order=0).position[...,2].reshape(len(poses),len(ids),2)
            return centers.min(-1)-radii

        source_floor=gaps(source_q).min(0)
        before_gap=gaps(np.vstack((q,dense_q))).min(0)
        lift=float(np.maximum(source_floor-before_gap,0).max())
        q[:,1]+=lift;dense_q[:,1]+=lift
        after_gap=gaps(np.vstack((q,dense_q))).min(0)
        wrap=np.r_[advance,0.,2*np.pi,np.zeros(6)]
        previous=np.roll(q,1,axis=0);previous[0]-=wrap
        following=np.roll(q,-1,axis=0);following[-1]+=wrap
        v=(q-previous)/dt;acceleration=(following-2*q+previous)/dt**2
        mass=geometry.mass_matrix(q)
        corrected=acceleration+np.linalg.solve(mass,dt*np.asarray(model.dof_damping)*acceleration)
        endpoint=q[0]+wrap
        archive.update(q=np.vstack((q,endpoint)),v=np.vstack((v,v[0])),a=acceleration,
                       corrected_inverse_acceleration=corrected,wrap=wrap,
                       fourier_real=coefficients.real,fourier_imag=coefficients.imag,source_phase=phase,
                       source_height_joint_values=values,source_height_joint_slopes=slopes)
        gears=np.asarray(model.actuator_gear)[:,0]
        continuous_velocity=np.zeros((256,9));continuous_velocity[:,0]=speed;continuous_velocity[:,2]=omega
        shape_velocity=fourier(coefficients,dense_phase,1)*omega
        continuous_velocity[:,1]=shape_velocity[:,0];continuous_velocity[:,3:]=shape_velocity[:,1:]
        damping_work=period*float(np.mean(np.sum(np.asarray(model.dof_damping)*continuous_velocity**2,axis=1)))
        decision_q=np.vstack((q,endpoint))[::5]
        held_work_bound=float(np.sum(abs(np.diff(decision_q[:,3:],axis=0))*gears))
        com=geometry.total_com(q,order=2)
        com_acceleration=np.einsum('nci,ni->nc',com.jacobian,corrected)+np.einsum('ncij,ni,nj->nc',com.hessian,v,v)
        normal_required=geometry.total_mass*(com_acceleration[:,2]-model.opt.gravity[2])
        report.update(source_segment=dict(start_post_action_index=int(a),end_post_action_index=int(b),endpoint_fraction=fraction,
                      observed_period=cam['witness_period'],observed_advance=witness_advance,observed_mean_vx=witness_advance/cam['witness_period'],
                      joint_value_seam=delta[1:].tolist(),root_height_seam=float(delta[0])),
                      design=dict(decisions=decisions,native_steps=native_steps,dt=dt,period=period,mean_vx=speed,stride=advance,
                      mean_pitch_speed=omega,period_reason='One0.3s somersault rather than8.68x compression of the source wheel advance;6 held decisions admit resolved6-harmonic shape and reduce omega/inertial demand relative to0.1s. Advance is independently22.31*T, not a fixed rolling radius.',
                      interpretation='Aerial somersault/contact push; rigid no-slip rolling V=R*omega is not imposed.',
                      seam_repair='Unique minimum-integrated-squared-curvature cubic boundary correction, then fixed resolved6-harmonic periodic Fourier projection; all subsequent q remain free to a winding-aware closure solver.',
                      full_turn_rotational_energy_mean=float(np.mean(.5*mass[:,2,2]*omega**2)),harmonics=harmonics),
                      geometry=dict(body_contacts_allowed=True,upright_bounds=False,native_and_dense_samples=native_steps+256,
                      geom_names=[model.geom(int(i)).name for i in ids],source_min_gaps=source_floor.tolist(),before_lift_min_gaps=before_gap.tolist(),
                      global_root_height_lift=lift,after_lift_min_gaps=after_gap.tolist(),minimum_clearance_vs_source=float(np.min(after_gap-source_floor)),
                      note='This preserves each geom sampled worst source penetration, not continuous geometric feasibility or a contact-force schedule.'),
                      motor_work=dict(continuous_viscous_work=damping_work,exact_held_motor_work_upper_bound=held_work_bound,
                      damping_over_held_work_bound=damping_work/max(held_work_bound,1e-12),
                      interpretation='Shape-specific continuous energy screen; native finite-step inverse and one-step audits remain authority because numerical integration can alter the energy balance.'),
                      implied_vertical_force=dict(minimum=float(normal_required.min()),negative_phases=np.flatnonzero(normal_required< -1e-6).tolist(),
                      values=normal_required.tolist(),note='M*(JCOM*corrected_qacc+HCOM[qdot,qdot]−gravity)_z must be nonnegative with only unilateral flat-ground external support. Negative phases are a concrete native-acceleration incompatibility of this seed.'),
                      position_seam_error=float(abs(endpoint-q[0]-wrap).max()),
                      velocity_seam_error=float(abs((endpoint-q[-1])/dt-v[0]).max()),
                      joint_and_height_seam_error=float(abs(endpoint[np.r_[1,np.arange(3,9)]]-q[0,np.r_[1,np.arange(3,9)]]).max()))
        check();inverse=[];world_vertical=[];loaded=[];data=mujoco.MjData(model);force=np.empty(6)
        for i in range(native_steps):
            check();data.qpos[:],data.qvel[:],data.qacc[:]=q[i],v[i],corrected[i]
            mujoco.mj_inverse(model,data);inverse.append(data.qfrc_inverse.copy())
            vertical=0.;names=[]
            for contact_index,contact in enumerate(data.contact):
                if 0 not in (contact.geom1,contact.geom2):continue
                mujoco.mj_contactForce(model,data,contact_index,force)
                vertical+=(1 if contact.geom1==0 else -1)*(contact.frame.reshape(3,3).T@force[:3])[2]
                if force[0]>1e-6:names.append(model.geom(contact.geom2 if contact.geom1==0 else contact.geom1).name)
            world_vertical.append(vertical);loaded.append(names)
        inverse=np.asarray(inverse)
        required_held=(inverse[:,3:]/gears).reshape(decisions,5,6).mean(1)
        held=np.clip(required_held,-1,1)
        residual=inverse-np.column_stack((np.zeros((native_steps,3)),np.repeat(held,5,axis=0)*gears))
        report['inverse']=dict(root_force_rms=np.sqrt(np.mean(inverse[:,:3]**2,axis=0)).tolist(),
                               motor_residual_rms=np.sqrt(np.mean(residual[:,3:]**2,axis=0)).tolist(),
                               maximum_unbounded_required_held_action=float(abs(required_held).max()),
                               held_saturated_fraction=float(np.mean(abs(required_held)>=1)),
                               vertical_balance_error=float(abs(inverse[:,1]+np.asarray(world_vertical)-normal_required).max()),
                               ground_loaded_geoms_by_phase=loaded)
        archive.update(u=held,required_held_actions=required_held,inverse_force=inverse,force_residual=residual,
                       implied_vertical_normal=normal_required)
        data=mujoco.MjData(model);qerrors=[];verrors=[]
        for i in range(native_steps):
            check();mujoco.mj_resetData(model,data)
            data.qpos[:],data.qvel[:]=q[i],v[i];data.ctrl[:]=held[i//5]
            mujoco.mj_step(model,data)
            qerrors.append(np.r_[data.qpos]-following[i])
            expected_v=(following[i]-q[i])/dt
            verrors.append(data.qvel.copy()-expected_v)
        archive.update(one_step_q_error=np.asarray(qerrors),one_step_v_error=np.asarray(verrors))
        report['one_step']=dict(protocol='Independent scratch one-native-step replay from each phase, not a full-cycle rollout',
                                max_q_error=float(abs(np.asarray(qerrors)).max()),max_v_error=float(abs(np.asarray(verrors)).max()),
                                maximum_q_error_by_coordinate=abs(np.asarray(qerrors)).max(0).tolist())
        report['status']='closed_winding_seed_audited_not_a_feasible_gait'
        report['credible_forward_seed']=bool(abs(residual).max()<1e-5 and report['one_step']['max_q_error']<1e-7)
    except TimeoutError:
        report['status']='native_budget_exhausted_partial_seed'
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        if archive:
            np.savez_compressed(args.artifact,**archive)
            report['artifact']=str(args.artifact);report['artifact_sha256']=sha(args.artifact)
        report['including_artifact_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:env.close()
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
