"""Native action-response control of centroidal motion and intrinsic shape.

One base-plus-twelve action-secant batch predicts an energy-unit residual.
A six-motor bounded Gauss-Newton step must decrease actual native forecast
cost at one of three fixed fractions. Joint elastic and reduced-inertia terms
penalize flailing; no total-energy reward or sampled work-sign oracle is used.
Declared120-decision restored-state prototype, not reset/deployment performance.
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
from scipy.linalg import solve_triangular
from scipy.optimize import lsq_linear

from analysis.weight_programming_sol61.native_centrifugal_spoke_v1 import Spoke
from analysis.weight_programming_sol61.native_spoke_replay_v1 import energy


HORIZON=120
LATE_WINDOW=60


class CoherentMotion:
    def __init__(self,model,shape,initial,deadline):
        self.model,self.data=model,mujoco.MjData(model)
        spoke=Spoke(model,deadline)
        ref=spoke.air(shape)
        self.geometry=spoke.geometry
        self.shape=shape.copy()
        self.mass=self.geometry.total_mass
        self.gravity=-model.opt.gravity[2]
        self.speed=spoke.speed
        self.omega=float(initial[11])
        self.period=2*np.pi/self.omega
        q=initial[:9]
        self.i0=float(self.geometry.centroidal_connection(q)[2])
        self.hgoal=self.i0*self.omega
        matrix=self.geometry.mass_matrix(q)
        reduced=matrix[3:,3:]-matrix[3:,:3]@np.linalg.solve(matrix[:3,:3],matrix[:3,3:])
        self.joint_mass_factor=np.linalg.cholesky(.5*(reduced+reduced.T)).T
        self.stiffness=np.asarray(model.jnt_stiffness)[3:].copy()
        angles=np.mod(np.arctan2(ref['arms'][:,2],ref['arms'][:,0])+np.pi/2,2*np.pi)
        order=np.argsort(angles)
        angles=angles[order]
        self.origin=float(angles[0])
        self.events=angles-self.origin
        self.heights=ref['radii'][order]
        self.intervals=np.diff(np.r_[angles,angles[0]+2*np.pi])/self.omega
        self.outgoing=(np.roll(self.heights,-1)-self.heights)/self.intervals+.5*self.gravity*self.intervals
        self.bounce=self.gravity*(self.period*.5)**2/8
        self.rotational_connection=np.einsum('b,bi->i',self.geometry.inertia_yy,self.geometry.angular_jacobian)

    def motion(self,states):
        body=self.geometry.body_coms(states[:,:9],order=1)
        weights=self.geometry.mass/self.mass
        com=np.einsum('b,tbc->tc',weights,body.position)
        jac=np.einsum('b,tbcj->tcj',weights,body.jacobian)
        relative=body.position-com[:,None,:]
        orbital=relative[...,2,None]*body.jacobian[...,0,:]-relative[...,0,None]*body.jacobian[...,2,:]
        connection=self.rotational_connection+np.einsum('b,tbi->ti',self.geometry.mass,orbital)
        velocity=np.einsum('tij,tj->ti',jac,states[:,9:])
        momentum=np.einsum('ti,ti->t',connection,states[:,9:])
        return com,velocity,momentum

    def residual(self,states):
        com,velocity,momentum=self.motion(states)
        phase=np.mod(states[:,2]-self.origin,2*np.pi)
        arc=(phase>=self.events[1]).astype(int)
        elapsed=(phase-self.events[arc])/self.omega
        z=self.heights[arc]+self.outgoing[arc]*elapsed-.5*self.gravity*elapsed**2
        vz=self.outgoing[arc]-self.gravity*elapsed
        return np.column_stack((np.sqrt(self.mass)*(velocity[:,0]-self.speed),
            (momentum-self.hgoal)/np.sqrt(self.i0),np.sqrt(self.mass)*(velocity[:,2]-vz),
            np.sqrt(self.mass*self.gravity/self.bounce)*(com[:,2]-z),
            np.sqrt(self.stiffness)*(states[:,3:9]-self.shape),
            states[:,12:]@self.joint_mass_factor.T))

    def forecast(self,state,commands):
        initial=np.repeat(state[None],len(commands),axis=0)
        initial[:,0]=0
        out,_=rollout(self.model,self.data,np.ascontiguousarray(initial),
                      np.ascontiguousarray(np.repeat(commands[:,None],5,axis=1)))
        return out.reshape(len(commands),5,18)[:,-1]


def bounded_step(j,r,base):
    h=j.T@j
    diagonal=np.maximum(np.diag(h),1e-12)
    h.flat[::7]+=.001*diagonal
    g=j.T@r
    inverse_scale=1/np.sqrt(np.diag(h))
    scaled=h*inverse_scale[:,None]*inverse_scale[None,:]
    sg=g*inverse_scale
    factor=np.linalg.cholesky(scaled)
    target=solve_triangular(factor,-sg,lower=True,check_finite=False)
    low,high=(-1-base)/inverse_scale,(1-base)/inverse_scale
    answer=lsq_linear(factor.T,target,bounds=(low,high),method='bvls',tol=1e-12,max_iter=100)
    z=answer.x
    projected=z-np.clip(z-(scaled@z+sg),low,high)
    relative=float(abs(projected).max()/max(1.,abs(z).max()+abs(sg).max()))
    if not np.isfinite(relative) or relative>1e-10:
        raise np.linalg.LinAlgError(f'Motor QP relative KKT {relative}')
    return np.clip(inverse_scale*z,-1-base,1-base),relative,answer.nit


def main():
    root=Path('benchmarks/weight_programming_sol61')
    source=root/'native_spoke_replay_v2.npz'
    output=root/'native_spoke_centroidal_mpc_v1.json'
    contents=source.read_bytes()
    saved=np.load(io.BytesIO(contents))
    shape,a,b,initial=(saved[k].copy() for k in ('qshape','motor_A','motor_B','initial_state'))
    env=gymnasium.make('HalfCheetah-v4')
    model,data=env.unwrapped.model,env.unwrapped.data
    before=time.perf_counter()
    deadline=before+.215
    controller=CoherentMotion(model,shape,initial,deadline)
    damping=model.dof_damping[3:].copy()
    gear=model.actuator_gear[:,0].copy()
    factor=(damping/gear).astype(np.float32)
    mujoco.mj_resetData(model,data)
    data.qpos[:],data.qvel[:]=initial[:9],initial[9:]
    mujoco.mj_forward(model,data)
    initialenergy=energy(model,data)
    report=dict(protocol='One120-decision source-free native centroidal MPC prototype; restored-state only, no gait/reset claim',
        source=str(source),source_sha256=hashlib.sha256(contents).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        declared_horizon=HORIZON,late_window=LATE_WINDOW,physical_action_epsilon=.001,
        numerical_lm_relative_diagonal=.001,actual_cost_candidate_fractions=[1.,.5,.25],
        initial_state=initial.tolist(),qshape=shape.tolist(),initial_native_energy=initialenergy.tolist(),
        physical_targets=dict(COMvx=controller.speed,root_rotation_rate=controller.omega,
            centroidal_inertia=controller.i0,centroidal_Hy=controller.hgoal,
            bounce_height=controller.bounce,joint_stiffness=controller.stiffness.tolist(),
            reduced_joint_mass_factor=controller.joint_mass_factor.tolist(),
            ballistic_event_angles=(controller.events+controller.origin).tolist(),
            ballistic_event_heights=controller.heights.tolist(),ballistic_outgoing_vz=controller.outgoing.tolist()),
        objective='Half squared energy-unit residual: centroidal vx, Hy, ballistic vz/z at observed future body phase, native elastic joint deformation, centroidal-reduced joint kinetic energy (including armature).',
        actor_cost='13 native five-step secant forecasts, 3 actual candidate forecasts, geometric residuals and exact6motorBVLS per decision. Prototype extra cost; not compiled cheap deployment.',
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    states,commands,rewards,works,dampworks,errors,overheads,momenta=[],[],[],[],[],[],[],[]
    diagnostics=[]
    try:
        for tick in range(HORIZON):
            if time.perf_counter()>deadline:
                report['status']='native_wall_budget_partial_replay'
                break
            start=time.perf_counter()
            state=np.r_[data.qpos,data.qvel].copy()
            omega=np.float32(data.qvel[2])
            base=np.clip(a*omega*omega+b+factor*data.qvel[3:].astype(np.float32),-1,1).astype(np.float32)
            packet=np.vstack((base,base[None]+.001*np.eye(6),base[None]-.001*np.eye(6))).clip(-1,1)
            forecast=controller.forecast(state,packet)
            residual=controller.residual(forecast)
            denom=(packet[1:7]-packet[7:]).diagonal()
            j=((residual[1:7]-residual[7:])/denom[:,None]).T
            delta,kkt,iterations=bounded_step(j,residual[0],base.astype(float))
            candidates=np.clip(base[None]+np.array([1.,.5,.25])[:,None]*delta,-1,1).astype(np.float32)
            candidatenext=controller.forecast(state,candidates)
            candidateresidual=controller.residual(candidatenext)
            cost=.5*np.square(residual[0]).sum()
            costs=.5*np.square(candidateresidual).sum(axis=1)
            best=int(np.argmin(costs))
            if costs[best]<cost:
                command=candidates[best]
                selectedforecast=candidatenext[best]
                selectedcost=float(costs[best])
                alpha=float((1.,.5,.25)[best])
            else:
                command=base
                selectedforecast=forecast[0]
                selectedcost=float(cost)
                alpha=0.
            overhead=(time.perf_counter()-start)*1e6
            if not np.isfinite(command).all() or abs(data.qvel).max()>1e4:
                report['status']='nonfinite_or_extreme_velocity_collapse'
                break
            states.append(state);commands.append(command);overheads.append(overhead)
            errors.append(float(np.sqrt(np.mean((data.qpos[3:]-shape)**2))))
            c,cv,h=controller.motion(state[None])
            momenta.append(float(h[0]))
            data.ctrl[:]=command
            x0=data.qpos[0]
            work=loss=0.
            for _ in range(5):
                jointbefore=data.qpos[3:].copy()
                mujoco.mj_step(model,data)
                displacement=data.qpos[3:]-jointbefore
                work+=float((gear*command)@displacement)
                loss+=float((-damping*data.qvel[3:])@displacement)
            works.append(work);dampworks.append(loss)
            rewards.append(float((data.qpos[0]-x0)/(5*model.opt.timestep)-.1*command@command))
            actual=np.r_[data.qpos,data.qvel]
            actualrelative=actual.copy();actualrelative[0]-=state[0]
            actualcost=.5*float(np.square(controller.residual(actual[None])[0]).sum())
            diagnostics.append(dict(decision=tick,base_cost=float(cost),candidate_costs=costs.tolist(),
                chosen_fraction=alpha,selected_true_forecast_cost=selectedcost,actual_next_cost=actualcost,
                forecast_state_max_error=float(abs(actualrelative-selectedforecast).max()),
                motor_qp_relative_kkt=kkt,motor_qp_iterations=iterations,base_command=base.tolist(),command=command.tolist(),
                inference_microseconds=overhead,motor_work=work,implicit_euler_damping_work=loss,
                native_energy=energy(model,data).tolist(),root_vx=float(data.qvel[0]),omega=float(data.qvel[2]),
                centroidal_Hy=float(h[0]),shape_rms=errors[-1],
                state_before=state.tolist() if tick<12 else None,state_after=actual.tolist() if tick<12 else None))
        else:
            report['status']='120_uninterrupted_native_decisions_completed'
        finalenergy=energy(model,data)
        finalstate=np.r_[data.qpos,data.qvel]
        fc,fv,fh=controller.motion(finalstate[None])
        finalerror=float(np.sqrt(np.mean((data.qpos[3:]-shape)**2)))
        report['final']=dict(decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])) if rewards else None,
            late_pace=float(np.mean(rewards[-LATE_WINDOW:])) if rewards else None,root_vx=float(data.qvel[0]),COMvx=float(fv[0,0]),
            root_omega=float(data.qvel[2]),centroidal_Hy=float(fh[0]),total_body_turns=float((data.qpos[2]-initial[2])/(2*np.pi)),
            shape_error_rms=finalerror,maximum_shape_error=max(errors+[finalerror]),native_energy=finalenergy.tolist(),
            energy_change=float(finalenergy.sum()-initialenergy.sum()),motor_work=float(sum(works)),implicit_euler_damping_work=float(sum(dampworks)),
            saturation_fraction=float(np.mean(abs(np.asarray(commands))>=1-1e-7)) if commands else None,
            mean_inference_microseconds=float(np.mean(overheads)) if overheads else None,max_inference_microseconds=max(overheads) if overheads else None,
            maximum_motor_qp_relative_kkt=max(d['motor_qp_relative_kkt'] for d in diagnostics) if diagnostics else None,
            base_retained_fraction=float(np.mean([d['chosen_fraction']==0 for d in diagnostics])) if diagnostics else None)
        report['decision_diagnostics']=diagnostics
    except np.linalg.LinAlgError as exception:
        report['status']=str(exception)
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'),qshape=shape,motor_A=a,motor_B=b,initial_state=initial,
            final_state=np.r_[data.qpos,data.qvel],replay_states=np.asarray(states),replay_commands=np.asarray(commands),
            rewards=np.asarray(rewards),held_interval_motor_work=np.asarray(works),native_euler_damping_work=np.asarray(dampworks),
            centroidal_Hy=np.asarray(momenta),joint_mass_factor=controller.joint_mass_factor)
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='decision_diagnostics'},indent=2))
        env.close()


if __name__=='__main__':
    main()
