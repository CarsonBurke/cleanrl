"""Bounded position-only native force-closure calculation for a P8 seed.

Positions and bounded five-substep-held motor commands are the only unknowns.
Implicit-Euler velocities/accelerations follow exactly from neighboring poses;
there are no pose/height/pitch priors or bounds. Native inverse dynamics with
implicit damping correction decides force feasibility. Position, velocity,
and acceleration cache skips are checked against full inverse calls first.
Partial residual descent is neither an orbit nor benchmark performance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear

from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry


Q_SCALE=np.r_[.1,.1,.3,np.full(6,.5)]


class BudgetExpired(Exception):
    pass


class Cycle:
    def __init__(self,model,position,torque,winding,deadline):
        self.model,self.data=model,mujoco.MjData(model);self.geometry=PlanarGeometry(model)
        self.q=np.asarray(position[:-1]).copy();self.u=np.asarray(torque).clip(-1,1)
        self.n=len(self.q);self.dt=model.opt.timestep;self.deadline=deadline
        self.wrap=np.zeros(9);self.wrap[0]=position[-1,0]-position[0,0];self.wrap[2]=2*np.pi*winding
        self.scale=np.r_[model.body_mass.sum()*9.81*np.array([1.,1.,.5]),model.actuator_gear[:,0]]
        self.gears=model.actuator_gear[:,0];self.damping=model.dof_damping
        self.calls=0;self.skip_errors=[]

    def check(self,reserve=0.):
        if time.perf_counter()+reserve>=self.deadline:raise BudgetExpired

    def unpack(self,point):
        q=self.q+point[:self.n*9].reshape(self.n,9)*Q_SCALE
        u=self.u+point[self.n*9:].reshape(-1,6)
        return q,u

    def derivatives(self,q):
        previous=np.roll(q,1,axis=0);previous[0]-=self.wrap
        following=np.roll(q,-1,axis=0);following[-1]+=self.wrap
        v=(q-previous)/self.dt
        a=(following-2*q+previous)/self.dt**2
        mass=self.geometry.mass_matrix(q)
        correction=np.linalg.solve(mass,self.dt*self.damping*a)
        return v,a,a+correction,mass

    def full_inverse(self,q,v,a):
        self.data.qpos[:],self.data.qvel[:],self.data.qacc[:]=q,v,a
        mujoco.mj_inverse(self.model,self.data)
        return self.data.qfrc_inverse.copy()

    def residual(self,point):
        q,u=self.unpack(point);v,a,corrected,_=self.derivatives(q)
        forces=[]
        for i in range(self.n):
            self.check();forces.append(self.full_inverse(q[i],v[i],corrected[i]))
        self.calls+=1
        expected=np.column_stack((np.zeros((self.n,3)),np.repeat(u,5,axis=0)*self.gears))
        return ((np.asarray(forces)-expected)/self.scale).ravel()

    def jacobian(self,point):
        q,u=self.unpack(point);v,a,corrected,mass=self.derivatives(q)
        epsilon=1e-6
        # Batch all current-q masses. Native inverse still computes its own
        # dynamics; this avoids a second Python/native mass-building pass.
        variation=np.r_[np.eye(9),-np.eye(9)]*epsilon
        varied=q[:,None,:]+variation[None]
        changed_acceleration=a[:,None,:]-2*variation[None]/self.dt**2
        varied_mass=self.geometry.mass_matrix(varied)
        changed_corrected=changed_acceleration+np.linalg.solve(varied_mass,self.dt*self.damping*changed_acceleration)
        operator=np.eye(9)+np.linalg.solve(mass,np.broadcast_to(self.dt*np.diag(self.damping),mass.shape))
        out=np.zeros((self.n*9,len(point)))
        for i in range(self.n):
            self.check()
            nominal=self.full_inverse(q[i],v[i],corrected[i])
            next_block=np.empty((9,9));previous_block=np.empty((9,9));current_block=np.empty((9,9))
            for j in range(9):
                delta=epsilon*operator[i,:,j]/self.dt**2
                self.data.qacc[:]=corrected[i]+delta
                mujoco.mj_inverseSkip(self.model,self.data,mujoco.mjtStage.mjSTAGE_VEL,1)
                plus=self.data.qfrc_inverse.copy()
                self.data.qacc[:]=corrected[i]-delta
                mujoco.mj_inverseSkip(self.model,self.data,mujoco.mjtStage.mjSTAGE_VEL,1)
                next_block[:,j]=(plus-self.data.qfrc_inverse)/(2*epsilon)
            for j in range(9):
                delta=epsilon*operator[i,:,j]/self.dt**2
                self.data.qvel[:]=v[i];self.data.qvel[j]-=epsilon/self.dt;self.data.qacc[:]=corrected[i]+delta
                mujoco.mj_inverseSkip(self.model,self.data,mujoco.mjtStage.mjSTAGE_POS,1)
                plus=self.data.qfrc_inverse.copy()
                self.data.qvel[:]=v[i];self.data.qvel[j]+=epsilon/self.dt;self.data.qacc[:]=corrected[i]-delta
                mujoco.mj_inverseSkip(self.model,self.data,mujoco.mjtStage.mjSTAGE_POS,1)
                previous_block[:,j]=(plus-self.data.qfrc_inverse)/(2*epsilon)
            for j in range(9):
                self.check()
                plus=self.full_inverse(varied[i,j],v[i]+variation[j]/self.dt,changed_corrected[i,j])
                minus=self.full_inverse(varied[i,j+9],v[i]+variation[j+9]/self.dt,changed_corrected[i,j+9])
                current_block[:,j]=(plus-minus)/(2*epsilon)
            rows=np.arange(i*9,(i+1)*9)
            for index,block in (((i-1)%self.n,previous_block),(i,current_block),((i+1)%self.n,next_block)):
                out[np.ix_(rows,np.arange(index*9,(index+1)*9))]=block/self.scale[:,None]*Q_SCALE[None]
            motors=self.n*9+(i//5)*6
            out[np.ix_(rows[3:],np.arange(motors,motors+6))]=-np.eye(6)
        return sparse.csr_matrix(out)

    def verify_skip(self,point):
        q,u=self.unpack(point);v,a,corrected,mass=self.derivatives(q)
        operator=np.eye(9)+np.linalg.solve(mass,np.broadcast_to(self.dt*np.diag(self.damping),mass.shape))
        residual=self.residual(point).reshape(self.n,9)
        phases=(int(np.linalg.norm(residual,axis=1).argmax()),int(np.linalg.norm(residual,axis=1).argmin()))
        for i in phases:
            for skip in ('next','previous'):
                self.full_inverse(q[i],v[i],corrected[i]);velocity=v[i].copy();delta=1e-6*operator[i,:,4]/self.dt**2
                if skip=='previous':velocity[4]-=1e-6/self.dt
                self.data.qvel[:],self.data.qacc[:]=velocity,corrected[i]+delta
                stage=mujoco.mjtStage.mjSTAGE_VEL if skip=='next' else mujoco.mjtStage.mjSTAGE_POS
                mujoco.mj_inverseSkip(self.model,self.data,stage,1);cached=self.data.qfrc_inverse.copy()
                full=self.full_inverse(q[i],velocity,corrected[i]+delta)
                self.skip_errors.append(dict(phase=i,mode=skip,maximum_force_error=float(abs(cached-full).max())))
        return max(row['maximum_force_error'] for row in self.skip_errors)


def summary(cycle,residual,point):
    q,u=cycle.unpack(point);force=residual.reshape(cycle.n,9)*cycle.scale
    return dict(normalized_force_rms=float(np.sqrt(np.mean(residual**2))),
                root_force_rms=np.sqrt(np.mean(force[:,:3]**2,axis=0)).tolist(),
                motor_force_rms=np.sqrt(np.mean(force[:,3:]**2,axis=0)).tolist(),
                maximum_motor_action=float(abs(u).max()),mean_horizontal_speed=cycle.wrap[0]/(cycle.n*cycle.dt))


def positive_control(model,geometry,q,v,tape):
    mass=geometry.mass_matrix(q[:-1]);dt=model.opt.timestep;previous=np.vstack((q[0]-dt*v[0],q[:-2]))
    discrete_v=(q[:-1]-previous)/dt;acceleration=(q[1:]-2*q[:-1]+previous)/dt**2
    corrected=acceleration+np.linalg.solve(mass,dt*model.dof_damping*acceleration)
    data=mujoco.MjData(model);errors=[]
    for i in range(len(q)-1):
        data.qpos[:],data.qvel[:],data.qacc[:]=q[i],discrete_v[i],corrected[i]
        mujoco.mj_inverse(model,data)
        expected=np.r_[np.zeros(3),tape[i//5]*model.actuator_gear[:,0]]
        errors.append(abs(data.qfrc_inverse-expected))
    return dict(noncyclic_maximum_force_error=float(np.max(errors)),
                reconstructed_velocity_max_error=float(abs(discrete_v-v[:-1]).max()),
                source_position_recurrence=(q[-1,1:]-q[0,1:]).tolist(),source_velocity_recurrence=(v[-1]-v[0]).tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/native_position_cycle_v1.npz'))
    parser.add_argument('--budget-ms',type=float,default=250.);parser.add_argument('--pitch-winding',type=int,default=0)
    args=parser.parse_args()
    if not 0<args.budget_ms<=250:raise ValueError('Native budget must be in (0,250]ms')
    root=Path('benchmarks/weight_programming_sol61');seed_path=root/'native_gravity_cadence_v4.npz'
    seed=np.load(seed_path);position=seed['q'];base=json.loads((root/'native_gravity_cadence_v1.json').read_text())['audits'][0]
    tape=np.asarray(json.loads((root/'native_cycle_confirm_accepted_v1.json').read_text())['realized']['tape'])
    env=gymnasium.make('HalfCheetah-v4');model=env.unwrapped.model
    before=time.perf_counter();deadline=before+args.budget_ms/1000
    cycle=Cycle(model,position,np.zeros((len(position[:-1])//5,6)),args.pitch_winding,deadline)
    point=np.zeros(cycle.n*9+cycle.u.size);residual=None
    report=dict(protocol='bounded native position-only force closure, not validated orbit or benchmark performance',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                seed_sha256=hashlib.sha256(seed_path.read_bytes()).hexdigest(),pitch_winding=args.pitch_winding,
                unknowns=len(point)-1,force_residuals=cycle.n*9,root_x_gauge='first root-x coordinate fixed',
                q_priors_or_bounds=False,steps=[],budget_ms=args.budget_ms,
                blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    try:
        report['positive_control']=positive_control(model,cycle.geometry,np.asarray(base['q']),np.asarray(base['v']),tape)
        if report['positive_control']['noncyclic_maximum_force_error']>1e-5:
            report['status']='noncyclic_positive_control_failed';return
        source_cycle=Cycle(model,np.asarray(base['q']),tape,0,deadline)
        source_residual=source_cycle.residual(np.zeros(source_cycle.n*9+tape.size))
        report['positive_control']['wrapped_source_normalized_force_rms']=float(np.sqrt(np.mean(source_residual**2)))
        # Feasible bounded initial torques are native inverse requirements
        # averaged over each held five-substep group, then projected once.
        raw=cycle.residual(point).reshape(cycle.n,9)
        cycle.u=np.clip(raw[:,3:].reshape(-1,5,6).mean(1),-1,1)
        residual=cycle.residual(point);report['initial']=summary(cycle,residual,point)
        report['skip_maximum_force_error']=cycle.verify_skip(point);report['skip_checks']=cycle.skip_errors
        if report['skip_maximum_force_error']>1e-7:
            report['status']='native_inverse_skip_failed';return
        tick=time.perf_counter();jacobian=cycle.jacobian(point)
        report['jacobian_ms']=(time.perf_counter()-tick)*1000
        direction=np.random.default_rng(61).normal(size=len(point));direction[0]=0;direction[cycle.n*9:]=0;direction/=np.linalg.norm(direction)
        checks=[]
        for epsilon in (1e-7,1e-8):
            actual=(cycle.residual(point+epsilon*direction)-cycle.residual(point-epsilon*direction))/(2*epsilon)
            predicted=jacobian@direction
            checks.append(dict(step=epsilon,relative_error=float(np.linalg.norm(actual-predicted)/max(np.linalg.norm(actual),1e-12)),
                               maximum_error=float(abs(actual-predicted).max())))
        report['directional_derivative_checks']=checks
        if max(row['relative_error'] for row in checks)>1e-3:
            report['status']='native_derivative_locality_failed_no_newton_claim';return
        free=np.arange(1,len(point));j=jacobian[:,free]
        column_norm=np.sqrt(np.asarray(j.power(2).sum(0))).ravel()
        ridge=np.maximum(column_norm,1e-6)*np.sqrt(1e-3)
        matrix=sparse.vstack((j,sparse.diags(ridge)),format='csr');target=np.r_[-residual,np.zeros(len(free))]
        lower=np.full(len(point),-np.inf);upper=np.full(len(point),np.inf)
        lower[cycle.n*9:]=(-1-cycle.u).ravel();upper[cycle.n*9:]=(1-cycle.u).ravel()
        cycle.check(.015);tick=time.perf_counter()
        linear=lsq_linear(matrix,target,bounds=(lower[free],upper[free]),method='trf',lsq_solver='lsmr',
                          tol=1e-5,lsmr_tol=1e-5,max_iter=8,lsmr_maxiter=100)
        report['linear_solve']=dict(native_ms=(time.perf_counter()-tick)*1000,status=linear.status,
                                    optimality=float(linear.optimality),cost=float(linear.cost),iterations=linear.nit)
        change=np.zeros_like(point);change[free]=linear.x
        report['D2_conditioning']=dict(nonzero_second_difference_condition=float(1/np.sin(np.pi/cycle.n)**2),
                                      maximum_second_difference_gain=4/cycle.dt**2,
                                      scaled_jacobian_column_norm_min=float(column_norm.min()),
                                      scaled_jacobian_column_norm_max=float(column_norm.max()))
        old=.5*float(residual@residual);alpha=1.
        for _ in range(8):
            cycle.check(.005)
            candidate=point+alpha*change;following=cycle.residual(candidate);cost=.5*float(following@following)
            record=dict(alpha=alpha,cost=cost,**summary(cycle,following,candidate))
            report['steps'].append(record)
            if cost<old:
                point,residual=candidate,following;report['status']='actual_force_residual_descent_partial_cycle';break
            alpha*=.5
        else:report['status']='no_nonlinear_descent'
    except BudgetExpired:
        report['status']='wall_budget_partial_calculation_ready_for_queue'
    finally:
        if residual is not None:report['final']=summary(cycle,residual,point)
        q,u=cycle.unpack(point);v,a,corrected,_=cycle.derivatives(q)
        endpoint=q[0]+cycle.wrap
        np.savez_compressed(args.artifact,q=np.vstack((q,endpoint)),v=np.vstack((v,v[0])),u=u,a=a,point=point,
                            force_residual=residual if residual is not None else np.array([]))
        report['artifact']=str(args.artifact);report['artifact_sha256']=hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        report['native_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n');env.close()
        print(json.dumps(report,indent=2))


if __name__=='__main__':main()
