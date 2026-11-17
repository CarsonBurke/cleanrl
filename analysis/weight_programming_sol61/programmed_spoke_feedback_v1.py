"""Program constant transverse feedback for a source-free centrifugal circuit.

Native air derivatives preserve whole-body COM velocity and angular momentum
when perturbing joint shape/velocity. A single physical-energy DARE writes72
feedback weights offline. Runtime is only90 frozen scalars, public observation,
Omega squared, matrix products and clipping. No phase bias, D-compensation
outside the programmed matrix, runtime physics, optimizer or clock exists.
The restored post-contact replay does not establish reset performance.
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
from scipy.linalg import block_diag,solve_discrete_are

from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry
from analysis.weight_programming_sol61.native_spoke_replay_v1 import energy


class FixedFeedback:
    """Deployed policy; construction and evaluation contain no model queries."""
    def __init__(self,a,b,gain,shape):
        self.a,self.b,self.gain,self.shape=(np.asarray(v,np.float32) for v in (a,b,gain,shape))

    def __call__(self,raw):
        raw=np.asarray(raw,np.float32)
        delta=np.concatenate((raw[...,2:8]-self.shape,raw[...,11:17]),axis=-1)
        return np.clip(self.a*raw[...,10,None]**np.float32(2)+self.b+delta@self.gain.T,
                       np.float32(-1),np.float32(1)).astype(np.float32)


def advance(model,data,states,commands):
    out,_=rollout(model,data,np.ascontiguousarray(states),np.ascontiguousarray(np.repeat(commands[:,None],5,axis=1)))
    return out.reshape(len(states),5,18)[:,-1]


def spectrum(matrix):
    eigen=np.linalg.eigvals(matrix)
    return dict(radius=float(abs(eigen).max()),eigenvalues=[[float(v.real),float(v.imag)] for v in eigen])


class AirCoordinates:
    def __init__(self,model,shape,omega,speed):
        self.geometry=PlanarGeometry(model)
        self.shape,self.omega,self.speed=shape,omega,speed
        q=np.r_[0.,0.,0.,shape]
        self.hgoal=float(self.geometry.centroidal_connection(q)[2]*omega)

    def compose(self,coordinates):
        n=len(coordinates)
        q=np.column_stack((np.zeros((n,3)),coordinates[:,:6]))
        com=self.geometry.total_com(q,order=1)
        q[:,0]=-com.position[:,0]
        q[:,1]=10-com.position[:,2]
        connection=self.geometry.centroidal_connection(q)
        v=np.zeros_like(q)
        v[:,3:]=coordinates[:,6:]
        v[:,2]=(self.hgoal-np.einsum('ti,ti->t',connection[:,3:],v[:,3:]))/connection[:,2]
        v[:,0]=self.speed-np.einsum('ti,ti->t',com.jacobian[:,0,2:],v[:,2:])
        v[:,1]=-np.einsum('ti,ti->t',com.jacobian[:,2,2:],v[:,2:])
        return np.column_stack((q,v))


def main():
    root=Path('benchmarks/weight_programming_sol61')
    source=root/'native_spoke_replay_v2.npz'
    output=root/'programmed_spoke_feedback_v1.json'
    contents=source.read_bytes()
    saved=np.load(io.BytesIO(contents))
    shape,a,b,initial=(saved[k].copy() for k in ('qshape','motor_A','motor_B','initial_state'))
    env=gymnasium.make('HalfCheetah-v4')
    model,data=env.unwrapped.model,env.unwrapped.data
    before=time.perf_counter()
    deadline=before+.22
    geometry=PlanarGeometry(model)
    omega=float(initial[11]);speed=22.31043855945458
    air=AirCoordinates(model,shape,omega,speed)
    x0=np.r_[shape,np.zeros(6)]
    nominal=air.compose(x0[None])[0]
    base=a.astype(float)*omega**2+b.astype(float)
    gears=model.actuator_gear[:,0].copy()
    damping=model.dof_damping[3:].copy()
    report=dict(protocol='Offline physical-energy programming of fixed air feedback plus one restored-state native replay; not a reset score',
        source=str(source),source_sha256=hashlib.sha256(contents).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        deployed_policy_scalars=90,policy='clip(A*observed_Omega^2+B+Kq*(qjoint-qshape)+Kv*qdotjoint), FP32',
        runtime='Current raw17 observation and90 frozen scalars only. All physics, COM/H reconstruction and DARE are offline.',
        no_external_damping_compensation=True,no_phase_bias=True,
        air_coordinate_protocol='Perturb joint q/qdot at fixedCOM[0,0,10], COMv[V,0,0] and physical centroidalHy; reconstruct rootOmega from centroidal connection and rootvelocity from COM Jacobian.',
        physical_fd_epsilon=1e-6,initial_state=initial.tolist(),qshape=shape.tolist(),omega=omega,speed=speed,
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    states,commands,rewards,works,dampworks,errors=[],[],[],[],[],[]
    observations=[]
    arrays={}
    try:
        epsilon=1e-6
        perturb=np.r_[np.eye(18),-np.eye(18)]*epsilon
        physical=np.r_[x0,base]+perturb
        physical[:,12:]=physical[:,12:].clip(-1,1)
        denominator=(physical[:18]-physical[18:]).diagonal()
        composed=air.compose(physical[:,:12])
        outcome=advance(model,data,composed,physical[:,12:])
        reduced=np.column_stack((outcome[:,3:9],outcome[:,12:]))
        jac=((reduced[:18]-reduced[18:])/denominator[:,None]).T
        aj,bj=jac[:,:12],jac[:,12:]
        domega=(composed[:18,11]-composed[18:,11])/denominator
        komega=2*omega*a.astype(float)[:,None]*domega[None,:12]
        abase=aj+bj@komega
        dcontrol=np.column_stack((np.zeros((6,6)),np.diag(damping/gears)))
        acomp=abase+bj@dcontrol
        mass=geometry.mass_matrix(nominal[:9])
        reducedmass=mass[3:,3:]-mass[3:,:3]@np.linalg.solve(mass[:3,:3],mass[:3,3:])
        reducedmass=.5*(reducedmass+reducedmass.T)
        q=block_diag(np.diag(model.jnt_stiffness[3:]),reducedmass)
        g=np.diag(gears)
        dt=5*model.opt.timestep
        r=dt**2*g@np.linalg.solve(reducedmass,g)
        r=.5*(r+r.T)
        report['Q_eigenvalues']=np.linalg.eigvalsh(q).tolist()
        report['R_eigenvalues']=np.linalg.eigvalsh(r).tolist()
        if min(np.linalg.eigvalsh(q))<=0 or min(np.linalg.eigvalsh(r))<=0:
            raise ValueError('Physical Q/R is not positive definite; no silent regularization')
        p=solve_discrete_are(abase,bj,q,r)
        h=r+bj.T@p@bj
        gain=-np.linalg.solve(h,bj.T@p@abase)
        riccati=q+abase.T@p@abase-abase.T@p@bj@np.linalg.solve(h,bj.T@p@abase)-p
        report['dare_relative_residual']=float(np.linalg.norm(riccati)/max(1.,np.linalg.norm(p)))
        report['air_open_constant_u']=spectrum(aj)
        report['air_base_feedforward']=spectrum(abase)
        report['air_base_plus_Dcomp']=spectrum(acomp)
        report['air_programmed_feedback']=spectrum(abase+bj@gain)
        report['Q_protocol']='blockdiag(nativejointstiffness, fullroot-Schur jointmass including armature)'
        report['R_protocol']='h^2*diag(gear)*inverse(reducedjointmass)*diag(gear), one fixed physical energy metric'
        circuit=FixedFeedback(a,b,gain,shape)
        # Actual FP32 policy, not the unquantized synthesis model, validates one
        # small physical perturbation on each side without contact.
        direction=np.r_[np.sin(np.arange(6)+1)*1e-4,np.cos(np.arange(6)+1)*1e-3]
        localcoordinates=np.vstack((x0,x0+direction,x0-direction))
        localstates=air.compose(localcoordinates)
        localcommands=circuit(localstates[:,1:])
        nextstates=advance(model,data,localstates,localcommands)
        nextreduced=np.column_stack((nextstates[:,3:9],nextstates[:,12:]))
        actual=.5*(nextreduced[1]-nextreduced[2])
        expected=(abase+bj@gain)@direction
        report['actual_tiny_air_perturbation']=dict(direction=direction.tolist(),actual_change=actual.tolist(),
            linear_change=expected.tolist(),relative_error=float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected),1e-12)),
            nominal_shape_drift=float(abs(nextreduced[0]-x0).max()),commands=localcommands.tolist())
        arrays=dict(air_A=aj,air_B=bj,air_base_A=abase,air_Dcomp_A=acomp,Komega=komega,
            Q=q,R=r,P=p,nominal_air_state=nominal,reduced_joint_mass=reducedmass)
        mujoco.mj_resetData(model,data)
        data.qpos[:],data.qvel[:]=initial[:9],initial[9:]
        mujoco.mj_forward(model,data)
        initialenergy=energy(model,data)
        report['initial_native_energy']=initialenergy.tolist()
        for tick in range(720):
            if time.perf_counter()>deadline:
                report['status']='native_wall_budget_partial_replay'
                break
            state=np.r_[data.qpos,data.qvel].copy()
            command=circuit(state[None,1:])[0]
            if not np.isfinite(command).all() or abs(data.qvel).max()>1e4:
                report['status']='nonfinite_or_extreme_velocity_collapse'
                break
            states.append(state);commands.append(command)
            errors.append(float(np.sqrt(np.mean((data.qpos[3:]-shape)**2))))
            data.ctrl[:]=command
            x0world=data.qpos[0]
            work=loss=0.
            for _ in range(5):
                beforejoint=data.qpos[3:].copy()
                mujoco.mj_step(model,data)
                displacement=data.qpos[3:]-beforejoint
                work+=float((gears*command)@displacement)
                loss+=float((-damping*data.qvel[3:])@displacement)
            works.append(work);dampworks.append(loss)
            rewards.append(float((data.qpos[0]-x0world)/dt-.1*command@command))
            if tick<12 or tick%12==11:
                observations.append(dict(decision=tick+1,state=np.r_[data.qpos,data.qvel].tolist(),command=command.tolist(),
                    native_energy=energy(model,data).tolist(),shape_rms=errors[-1],motor_work=work,damping_work=loss))
        else:
            report['status']='720_uninterrupted_fixed_policy_decisions_complete'
        finalenergy=energy(model,data)
        finalerror=float(np.sqrt(np.mean((data.qpos[3:]-shape)**2)))
        report['final']=dict(decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])) if rewards else None,
            late_pace=float(np.mean(rewards[-120:])) if rewards else None,root_vx=float(data.qvel[0]),root_omega=float(data.qvel[2]),
            total_pitch_turns=float((data.qpos[2]-initial[2])/(2*np.pi)),shape_rms=finalerror,maximum_shape_rms=max(errors+[finalerror]),
            native_energy=finalenergy.tolist(),energy_change=float(finalenergy.sum()-initialenergy.sum()),motor_work=float(sum(works)),
            implicit_euler_damping_work=float(sum(dampworks)),saturation_fraction=float(np.mean(abs(np.asarray(commands))>=1-1e-7)) if commands else None)
        report['observations']=observations
    except (ValueError,np.linalg.LinAlgError) as exception:
        report['status']=str(exception)
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        if 'gain' in locals():
            np.savez_compressed(output.with_suffix('.npz'),motor_A=a.astype(np.float32),motor_B=b.astype(np.float32),
                gain=gain.astype(np.float32),qshape=shape.astype(np.float32),initial_state=initial,
                final_state=np.r_[data.qpos,data.qvel],replay_states=np.asarray(states),replay_commands=np.asarray(commands),
                rewards=np.asarray(rewards),held_interval_motor_work=np.asarray(works),native_euler_damping_work=np.asarray(dampworks),**arrays)
            report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('observations','air_open_constant_u','air_base_feedforward','air_base_plus_Dcomp','air_programmed_feedback','actual_tiny_air_perturbation')},indent=2))
        print({key:report[key]['radius'] for key in ('air_open_constant_u','air_base_feedforward','air_base_plus_Dcomp','air_programmed_feedback') if key in report})
        if 'actual_tiny_air_perturbation' in report:print('actual_tiny_air_relative_error',report['actual_tiny_air_perturbation']['relative_error'])
        env.close()


if __name__=='__main__':
    main()
