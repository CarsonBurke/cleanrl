"""Smooth COM-consistent high-cadence kinematic initialization.

Six global periodic Fourier joint curves replace pointwise IK. Floating-root
translations enforce prescribed low-bounce COM x/z exactly. Only native-loaded
foot material points retain their original WORLD positions. Native joint
ranges and capsule clearances select the otherwise free air motion, with
joint damping and curvature costs. These are seed hypotheses, not gait scores.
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
from scipy.optimize import least_squares

from analysis.weight_programming_sol61.native_gravity_cadence_v1 import audit, capsule, geometry, interpolate
from analysis.weight_programming_sol61.native_gravity_cadence_v2 import native_loads, material_point


def fourier(phase,harmonics,order=0):
    phase=np.asarray(phase)
    columns=[np.ones_like(phase) if order==0 else np.zeros_like(phase)]
    for k in range(1,harmonics+1):
        columns.extend((k**order*np.cos(k*phase+order*np.pi/2),k**order*np.sin(k*phase+order*np.pi/2)))
    return np.column_stack(columns)


class Seed:
    def __init__(self,model,q,v,loads,points,decisions,harmonics=6):
        self.model,self.data=model,mujoco.MjData(model)
        self.count=decisions*5;self.decisions=decisions;self.harmonics=harmonics
        self.phase=np.arange(self.count)*2*np.pi/self.count
        self.basis=fourier(self.phase,harmonics);self.width=self.basis.shape[1]
        self.dense_basis=fourier(np.arange(self.count*4)*2*np.pi/(self.count*4),harmonics)
        self.omega=2*np.pi/(self.count*model.opt.timestep)
        self.velocity_basis=fourier(self.phase,harmonics,1)*self.omega
        self.curvature_basis=fourier(self.phase,harmonics,2)
        self.r=(len(q)-1)/self.count;self.displacement=q[-1,0]-q[0,0]
        native=np.asarray([interpolate(q,v,i*self.r,model.opt.timestep) for i in range(self.count)])
        com=[];self.contacts=[];self.loaded=np.zeros((self.count,2),bool);old_gaps=[]
        threshold=1e-6*model.body_mass.sum()*9.81
        for i,old in enumerate(native):
            geometry(model,self.data,old);com.append(self.data.subtree_com[1,[0,2]].copy())
            old_gaps.append([capsule(model,self.data,name)[1][2] for name in ('bfoot','ffoot')])
            a=int(i*self.r);fraction=i*self.r-a;b=(a+1)%(len(q)-1)
            force=(1-fraction)*loads[a]+fraction*loads[b]
            constraints=[]
            for leg in range(2):
                if force[leg]<=threshold:continue
                local=((1-fraction)*loads[a,leg]*points[a,leg]+fraction*loads[b,leg]*points[b,leg])/force[leg]
                position,_=material_point(model,self.data,leg,local)
                constraints.append((leg,position[[0,2]].copy(),local.copy()));self.loaded[i,leg]=True
            self.contacts.append(constraints)
        com=np.asarray(com);translation=com[0,0]+self.displacement*np.arange(self.count)/self.count
        self.com_target=com.copy();self.com_target[:,0]=translation+(com[:,0]-translation)/self.r**2
        self.com_target[:,1]=com[:,1].mean()+(com[:,1]-com[:,1].mean())/self.r**2
        self.pitch=q[:-1,2].mean()+(native[:,2]-q[:-1,2].mean())/self.r**2
        self.initial=np.r_[np.linalg.lstsq(self.basis,native[:,3:],rcond=None)[0].ravel(),0.]
        self.bounds=model.jnt_range[3:]
        self.geom_names=('torso','head','bthigh','bshin','bfoot','fthigh','fshin','ffoot')
        self.foot_index={'bfoot':0,'ffoot':1}
        self.native_max_penetration=np.minimum(np.min(old_gaps,axis=0),0.)
        self.jac=np.zeros((3,model.nv));self.com_jac=np.zeros((3,model.nv))
        self.cached=None;self.calls=0

    def curves(self,point):
        coefficients=point[:-1].reshape(self.width,6)
        joints=self.basis@coefficients
        states=np.column_stack((np.zeros(self.count),np.zeros(self.count),self.pitch,joints))
        for i in range(self.count):
            geometry(self.model,self.data,states[i])
            shift=self.com_target[i]-[0.,point[-1]]-self.data.subtree_com[1,[0,2]]
            states[i,[0,1]]+=shift
        return states,coefficients

    def evaluate(self,point):
        key=point.tobytes()
        if self.cached is not None and self.cached[0]==key:return self.cached[1:]
        states,coefficients=self.curves(point);errors=[];derivatives=[]
        columns=len(point)

        def add(value,joint_derivative,i,height_derivative=0.):
            row=np.zeros(columns)
            row[:-1]=(self.basis[i,:,None]*joint_derivative[None,:]).ravel()
            row[-1]=height_derivative
            errors.append(value);derivatives.append(row)

        for i,q in enumerate(states):
            geometry(self.model,self.data,q)
            mujoco.mj_jacSubtreeCom(self.model,self.data,self.com_jac,1)
            for leg,target,local in self.contacts[i]:
                point_world,body=material_point(self.model,self.data,leg,local)
                mujoco.mj_jac(self.model,self.data,self.jac,None,point_world,body)
                adjusted=self.jac[:,3:]-self.com_jac[:,3:]
                for axis,target_value in zip((0,2),target):
                    add((point_world[axis]-target_value)/.001,adjusted[axis]/.001,i,-1/.001 if axis==2 else 0.)
            for name in self.geom_names:
                geom=self.model.geom(name);index=geom.id
                axis=self.data.geom_xmat[index].reshape(3,3)[:,2]
                radius,half=self.model.geom_size[index,:2]
                leg=self.foot_index.get(name)
                floor=(self.native_max_penetration[leg]-.001 if leg is not None and self.loaded[i,leg]
                       else (.002 if leg is not None else 0.))
                for side in (-1.,1.):
                    center=self.data.geom_xpos[index]+side*half*axis
                    penetration=floor-(center[2]-radius)
                    if penetration>0:
                        mujoco.mj_jac(self.model,self.data,self.jac,None,center,int(self.model.geom_bodyid[index]))
                        add(penetration/.002,-(self.jac[2,3:]-self.com_jac[2,3:])/.002,i,1/.002)
                    else:add(0.,np.zeros(6),i)
        dense=self.dense_basis@coefficients
        for index in range(len(dense)):
            for joint in range(6):
                for sign,bound in ((-1.,self.bounds[joint,0]),(1.,self.bounds[joint,1])):
                    excess=sign*(dense[index,joint]-bound)
                    row=np.zeros(columns)
                    if excess>0:row[np.arange(self.width)*6+joint]=sign*self.dense_basis[index]/.02
                    errors.append(max(excess,0.)/.02);derivatives.append(row)
        velocity=self.velocity_basis@coefficients
        damping_scale=.05*np.sqrt(self.model.dof_damping[3:]/(2600*self.count))
        curvature=self.curvature_basis@coefficients
        for i in range(self.count):
            for joint in range(6):
                row=np.zeros(columns);row[np.arange(self.width)*6+joint]=self.velocity_basis[i]*damping_scale[joint]
                errors.append(velocity[i,joint]*damping_scale[joint]);derivatives.append(row)
                row=np.zeros(columns);row[np.arange(self.width)*6+joint]=self.curvature_basis[i]*.0005/np.sqrt(self.count)
                errors.append(curvature[i,joint]*.0005/np.sqrt(self.count));derivatives.append(row)
        row=np.zeros(columns);row[-1]=.001
        errors.append(.001*point[-1]);derivatives.append(row)
        self.calls+=1;self.cached=(key,np.asarray(errors),np.asarray(derivatives))
        return self.cached[1:]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/native_gravity_cadence_v3.npz'))
    parser.add_argument('--max-nfev',type=int,default=32)
    parser.add_argument('--harmonics',type=int,default=6)
    parser.add_argument('--audit-only',action='store_true',help='Evaluate initial geometry/Jacobian cost without optimization')
    args=parser.parse_args();root=Path('benchmarks/weight_programming_sol61')
    basepath=root/'native_gravity_cadence_v1.json';base=json.loads(basepath.read_text())['audits'][0]
    q,v=np.asarray(base['q']),np.asarray(base['v'])
    sourcepath=root/'native_cycle_confirm_accepted_v1.json';tape=np.asarray(json.loads(sourcepath.read_text())['realized']['tape'])
    env=gymnasium.make('HalfCheetah-v4');model,data=env.unwrapped.model,env.unwrapped.data
    report=dict(protocol='smooth Fourier low-COM-bounce kinematic initialization; not validated gait or benchmark score',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),base_sha256=hashlib.sha256(basepath.read_bytes()).hexdigest(),
                hypotheses=dict(joint_feasibility='Nominal native joint ranges as a seed-selection hypothesis, not hard bounds on later dynamics optimization.',
                                clearance='Unloaded foot capsule gap>=2mm; loaded foot penetration no worse than native cycle maximum plus1mm.',
                                root_translation='Exactly solved from COMx/z; joint Jacobian Jfoot-JCOM.',
                                mean_height='Common COM mean shift free; weak1e-3/m regularization only removes numerical gauge.'),
                harmonics=args.harmonics,max_nfev=args.max_nfev,audits=[],
                blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    artifact={};before=time.perf_counter()
    try:
        positive=audit(model,data,q,v,tape,'native_12decision_positive_control')
        if positive['native_inverse_force_max_error']>1e-5:raise RuntimeError('Native inverse positive control failed')
        report['positive_control']={key:positive[key] for key in ('native_inverse_force_max_error','root_force_rms','com_height_peak_to_peak')}
        loads,points,other=native_loads(model,data,q,v,tape)
        for decisions in (10,8):
            tick=time.perf_counter();seed=Seed(model,q,v,loads,points,decisions,args.harmonics)
            residual,jacobian=seed.evaluate(seed.initial)
            if args.audit_only:
                report['audits'].append(dict(decisions=decisions,initial_evaluation_ms=(time.perf_counter()-tick)*1000,
                                             residuals=len(residual),variables=len(seed.initial),cost=.5*float(residual@residual)))
                continue
            solution=least_squares(lambda x:seed.evaluate(x)[0],seed.initial,jac=lambda x:seed.evaluate(x)[1],
                                   max_nfev=args.max_nfev,ftol=1e-8,xtol=1e-8,gtol=1e-7,x_scale='jac')
            position,coefficients=seed.curves(solution.x)
            endpoint=position[0].copy();endpoint[0]+=seed.displacement;position=np.vstack((position,endpoint))
            previous=position[-2].copy();previous[0]-=seed.displacement
            velocity=np.vstack(((position[0]-previous)/model.opt.timestep,np.diff(position,axis=0)/model.opt.timestep))
            stance_errors=[];air_gaps=[];loaded_gaps=[];body_gaps=[]
            for i,state in enumerate(position[:-1]):
                geometry(model,data,state)
                for leg,target,local in seed.contacts[i]:
                    actual,_=material_point(model,data,leg,local);stance_errors.extend(actual[[0,2]]-target)
                for leg,name in enumerate(('bfoot','ffoot')):
                    (loaded_gaps if seed.loaded[i,leg] else air_gaps).append(float(capsule(model,data,name)[1][2]))
                body_gaps.extend(float(capsule(model,data,name)[1][2]) for name in seed.geom_names if name not in seed.foot_index)
            dense=seed.dense_basis@coefficients
            excess=np.maximum(seed.bounds[:,0]-dense,0)+np.maximum(dense-seed.bounds[:,1],0)
            metadata=dict(coefficients=coefficients.tolist(),common_com_lowering=float(solution.x[-1]),
                          least_squares_cost=float(solution.cost),objective_evaluations=seed.calls,nfev=solution.nfev,status=solution.status,
                          maximum_stance_error=float(abs(np.asarray(stance_errors)).max()),minimum_air_gap=min(air_gaps),
                          minimum_loaded_foot_gap=min(loaded_gaps),minimum_body_gap=min(body_gaps),
                          maximum_nominal_joint_range_excess=float(excess.max()),loaded_mask=seed.loaded.tolist(),
                          geometric_seed_feasible=bool(abs(np.asarray(stance_errors)).max()<.001 and min(air_gaps)>-.001
                                                       and min(body_gaps)>-.001 and excess.max()<.01),
                          solve_ms=(time.perf_counter()-tick)*1000)
            row=audit(model,data,position,velocity,None,f'smooth_low_com_{decisions}decision_seed',metadata)
            report['audits'].append(row)
            artifact.update({f'q_p{decisions}':position,f'v_p{decisions}':velocity,f'coefficients_p{decisions}':coefficients,
                             f'com_target_p{decisions}':seed.com_target,f'loaded_p{decisions}':seed.loaded,
                             f'required_held_actions_p{decisions}':np.asarray(row['required_held_actions'])})
            args.output.write_text(json.dumps(report,indent=2)+'\n')
            print(decisions,metadata,flush=True)
        if artifact:
            np.savez_compressed(args.artifact,**artifact);report['artifact']=str(args.artifact)
            report['artifact_sha256']=hashlib.sha256(args.artifact.read_bytes()).hexdigest()
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n');env.close();print('native_ms',report['native_ms'])


if __name__=='__main__':main()
