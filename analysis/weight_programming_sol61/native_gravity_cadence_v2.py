"""Relax unloaded swing geometry while constructing low-bounce cadence seeds.

Whole-body IK constrains COM height and only native-loaded foot material
points. Root height and all six joints are free; low-bounce pitch is a seed
hypothesis, not an optimizer bound. Air-leg corrections are interpolated by
minimum periodic bending. A single geometry-derived COM mean lowering is
allowed when the original mean cannot coexist with loaded contact geometry.
These force-audited kinematic seeds are not validated locomotion programs.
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

from analysis.weight_programming_sol61.native_gravity_cadence_v1 import audit, capsule, geometry, interpolate


COLUMNS = np.r_[1, np.arange(3,9)]
VARIABLE_SCALE = np.r_[.1,np.full(6,.5)]


def material_point(model, data, leg, local):
    body=model.body(('bfoot','ffoot')[leg]).id
    return data.xpos[body]+data.xmat[body].reshape(3,3)@local,body


def solve_pose(model,data,q,contacts,com_target,max_iterations=20):
    q=q.copy();jac=np.zeros((3,model.nv));iterations=0

    def residual(pose,derivatives):
        geometry(model,data,pose)
        error,rows=[],[]
        if com_target is not None:
            error.append(float(data.subtree_com[1,2]-com_target))
            if derivatives:
                mujoco.mj_jacSubtreeCom(model,data,jac,1)
                rows.append(jac[2,COLUMNS].copy())
        for leg,target,local in contacts:
            point,body=material_point(model,data,leg,local)
            error.extend(point[[0,2]]-target)
            if derivatives:
                mujoco.mj_jac(model,data,jac,None,point,body)
                rows.extend(jac[np.ix_([0,2],COLUMNS)])
        return np.asarray(error),np.asarray(rows)

    for _ in range(max_iterations):
        error,jacobian=residual(q,True);iterations+=1
        if not len(error) or abs(error).max()<1e-8:break
        design=jacobian*VARIABLE_SCALE
        step=-VARIABLE_SCALE*(design.T@np.linalg.solve(design@design.T+1e-10*np.eye(len(error)),error))
        factor=min(1.,float(np.min(np.r_[.04,np.full(6,.2)]/np.maximum(abs(step),1e-12))))
        for _ in range(8):
            proposed=q.copy();proposed[COLUMNS]+=factor*step
            following,_=residual(proposed,False)
            if following@following<error@error:
                q=proposed;break
            factor*=.5
        else:break
    error,_=residual(q,False)
    return q,float(abs(error).max()) if len(error) else 0.,iterations


def smooth_air_offsets(native,solved,loaded):
    count=len(native);out=solved.copy()
    second=np.roll(np.eye(count),1,axis=1)-2*np.eye(count)+np.roll(np.eye(count),-1,axis=1)
    bending=second.T@second+1e-10*np.eye(count)
    for leg in range(2):
        known=np.flatnonzero(loaded[:,leg]);free=np.flatnonzero(~loaded[:,leg]);columns=slice(3+3*leg,6+3*leg)
        if not len(known):out[:,columns]=native[:,columns];continue
        if not len(free):continue
        anchors=solved[known,columns]-native[known,columns]
        extension=np.linalg.solve(bending[np.ix_(free,free)],-bending[np.ix_(free,known)]@anchors)
        out[free,columns]=native[free,columns]+extension
    return out


def native_loads(model,data,q,v,tape):
    force=np.empty(6);normal=np.zeros((len(q)-1,2));points=np.zeros((len(q)-1,2,3))
    other=set()
    for i in range(len(q)-1):
        data.qpos[:],data.qvel[:],data.ctrl[:]=q[i],v[i],tape[i//5]
        mujoco.mj_forward(model,data)
        for index,contact in enumerate(data.contact):
            if 0 not in (contact.geom1,contact.geom2):continue
            geom=contact.geom2 if contact.geom1==0 else contact.geom1
            mujoco.mj_contactForce(model,data,index,force)
            if force[0]<=1e-6:continue
            name=model.geom(geom).name
            if name not in ('bfoot','ffoot'):
                other.add(name);continue
            leg=('bfoot','ffoot').index(name);body=model.geom_bodyid[geom]
            local=data.xmat[body].reshape(3,3).T@(contact.pos-data.xpos[body])
            points[i,leg]+=force[0]*local;normal[i,leg]+=force[0]
    np.divide(points,normal[...,None],out=points,where=normal[...,None]>0)
    return normal,points,sorted(other)


def construct(model,data,q,v,loads,points,decisions):
    count=decisions*5;r=(len(q)-1)/count;phases=np.arange(count)*r
    native=np.asarray([interpolate(q,v,t,model.opt.timestep) for t in phases])
    desired=native.copy();desired[:,2]=q[:-1,2].mean()+(native[:,2]-q[:-1,2].mean())/r**2
    old_com=[];constraints=[];normal=[];old_foot_gaps=[];reach_excess=[];necessary_root_lowering=[]
    threshold=1e-6*model.body_mass.sum()*9.81
    for i,phase in enumerate(phases):
        a=int(phase)%(len(q)-1);fraction=phase-a;b=(a+1)%(len(q)-1)
        force=(1-fraction)*loads[a]+fraction*loads[b]
        geometry(model,data,native[i]);old_com.append(float(data.subtree_com[1,2]))
        old_foot_gaps.append([capsule(model,data,name)[1][2] for name in ('bfoot','ffoot')])
        local=[]
        for leg in range(2):
            if force[leg]<=threshold:continue
            point=((1-fraction)*loads[a,leg]*points[a,leg]+fraction*loads[b,leg]*points[b,leg])/force[leg]
            target,_=material_point(model,data,leg,point)
            local.append((leg,target[[0,2]].copy(),point.copy()))
        constraints.append(local);normal.append(force)
    old_com=np.asarray(old_com);target_com=old_com.mean()+(old_com-old_com.mean())/r**2
    for i in range(count):
        geometry(model,data,desired[i]);desired[i,1]+=target_com[i]-data.subtree_com[1,2]
        geometry(model,data,desired[i]);excess,lower=[],[]
        for leg,target,point in constraints[i]:
            prefix=('b','f')[leg]
            reach=(np.linalg.norm(model.body_pos[model.body(prefix+'shin').id])
                   +np.linalg.norm(model.body_pos[model.body(prefix+'foot').id])+np.linalg.norm(point))
            hip=data.xpos[model.body(prefix+'thigh').id][[0,2]];arm=target-hip
            excess.append(max(0.,float(np.linalg.norm(arm)-reach)))
            lower.append(max(0.,float(hip[1]-target[1]-np.sqrt(max(0.,reach**2-arm[0]**2)))))
        reach_excess.append(max(excess,default=0.));necessary_root_lowering.append(max(lower,default=0.))
    solved=desired.copy();errors=[];evaluations=0;derived_lowering=0.
    for i in range(count):
        solved[i],error,its=solve_pose(model,data,solved[i],constraints[i],target_com[i]);errors.append(error);evaluations+=its
        if error>1e-5 and constraints[i]:
            stance,error_stance,its=solve_pose(model,data,desired[i],constraints[i],None);evaluations+=its
            geometry(model,data,stance)
            if error_stance<1e-5:derived_lowering=max(derived_lowering,float(target_com[i]-data.subtree_com[1,2]))
    initial_max_error=max(errors)
    if derived_lowering>0:
        target_com-=derived_lowering
        for i in range(count):
            geometry(model,data,solved[i]);solved[i,1]+=target_com[i]-data.subtree_com[1,2]
            solved[i],_,its=solve_pose(model,data,solved[i],constraints[i],target_com[i]);evaluations+=its
    loaded=np.asarray(normal)>threshold
    solved=smooth_air_offsets(native,solved,loaded)
    errors=[]
    for i in range(count):
        geometry(model,data,solved[i]);solved[i,1]+=target_com[i]-data.subtree_com[1,2]
        solved[i],error,its=solve_pose(model,data,solved[i],constraints[i],target_com[i]);errors.append(error);evaluations+=its
    endpoint=solved[0].copy();displacement=q[-1,0]-q[0,0];endpoint[0]+=displacement
    solved=np.vstack((solved,endpoint));previous=solved[-2].copy();previous[0]-=displacement
    velocities=np.vstack(((solved[0]-previous)/model.opt.timestep,np.diff(solved,axis=0)/model.opt.timestep))
    unexpected=[];new_foot_gaps=[];actual_com=[];stance_velocity=[];old_stance_velocity=[];stance_rows=[]
    jacobian=np.zeros((3,model.nv))
    for i in range(count):
        geometry(model,data,solved[i]);actual_com.append(float(data.subtree_com[1,2]))
        new_gaps=np.asarray([capsule(model,data,name)[1][2] for name in ('bfoot','ffoot')]);new_foot_gaps.append(new_gaps)
        for leg in range(2):
            if not loaded[i,leg] and old_foot_gaps[i][leg]>=0 and new_gaps[leg]<-1e-5:
                unexpected.append(dict(substep=i,geom=('bfoot','ffoot')[leg],new_gap=float(new_gaps[leg]),old_gap=float(old_foot_gaps[i][leg])))
        for name in ('torso','head','bthigh','bshin','fthigh','fshin'):
            if capsule(model,data,name)[1][2]<-1e-5:
                unexpected.append(dict(substep=i,geom=name,new_gap=float(capsule(model,data,name)[1][2])))
        for leg,target,point in constraints[i]:
            position,body=material_point(model,data,leg,point)
            mujoco.mj_jac(model,data,jacobian,None,position,body)
            stance_velocity.append((jacobian@velocities[i])[[0,2]])
            stance_rows.append(dict(substep=i,leg=leg))
        geometry(model,data,native[i])
        lower=int(phases[i]);fraction=phases[i]-lower
        old_velocity=(1-fraction)*v[lower]+fraction*v[lower+1]
        for leg,target,point in constraints[i]:
            position,body=material_point(model,data,leg,point)
            mujoco.mj_jac(model,data,jacobian,None,position,body)
            old_stance_velocity.append((jacobian@old_velocity)[[0,2]])
    stance_velocity=np.asarray(stance_velocity);old_stance_velocity=np.asarray(old_stance_velocity)
    metadata=dict(speed_factor=r,loaded_samples_per_leg=loaded.sum(0).tolist(),loaded_mask=loaded.tolist(),
                  interpolated_native_normal_force=np.asarray(normal).tolist(),
                  stance_only_fixed_root_reach_excess_max=float(max(reach_excess)),
                  stance_only_fixed_root_necessary_lowering=float(max(necessary_root_lowering)),
                  original_mean_com_ik_max_error=initial_max_error,derived_common_com_lowering=derived_lowering,
                  lowering_method='One failed-phase stance-only minimum-step solution supplies a common COM downward offset; not a minimum-height certificate.',
                  whole_body_ik_max_error=max(errors),ik_geometry_evaluations=evaluations,
                  target_com_z=target_com.tolist(),actual_com_z=actual_com,
                  old_foot_gaps=np.asarray(old_foot_gaps).tolist(),new_foot_gaps=np.asarray(new_foot_gaps).tolist(),
                  unintended_new_penetrations=unexpected,
                  loaded_material_velocity_rows=stance_rows,
                  loaded_material_velocity=stance_velocity.tolist(),native_loaded_material_velocity=old_stance_velocity.tolist(),
                  loaded_material_velocity_rms=np.sqrt(np.mean(stance_velocity**2,axis=0)).tolist(),
                  native_loaded_material_velocity_rms=np.sqrt(np.mean(old_stance_velocity**2,axis=0)).tolist(),
                  contact_landmark='Native positive-normal-force weighted material point in each foot body, transported through native interpolated poses.',
                  swing_initializer='Minimum periodic bending of joint-pose corrections through loaded-phase anchors; unloaded world foot positions unconstrained.',
                  free_coordinates='Root height plus all six joint angles; fixed low-bounce root pitch is initialization only.')
    return solved,velocities,metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--base',type=Path,default=Path('benchmarks/weight_programming_sol61/native_gravity_cadence_v1.json'))
    parser.add_argument('--orbit',type=Path,default=Path('benchmarks/weight_programming_sol61/native_cycle_confirm_accepted_v1.json'))
    args=parser.parse_args();original=json.loads(args.base.read_text())['audits'][0]
    q,v=np.asarray(original['q']),np.asarray(original['v']);tape=np.asarray(json.loads(args.orbit.read_text())['realized']['tape'])
    env=gymnasium.make('HalfCheetah-v4');model,data=env.unwrapped.model,env.unwrapped.data
    report=dict(protocol='stance-only whole-body low-COM-bounce kinematic seeds; not performance evidence',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                base_sha256=hashlib.sha256(args.base.read_bytes()).hexdigest(),audits=[],
                blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    before=time.perf_counter()
    try:
        loads,points,other=native_loads(model,data,q,v,tape)
        report.update(native_loaded_samples_per_leg=(loads>1e-6).sum(0).tolist(),native_nonfoot_loaded_geoms=other,
                      native_foot_normal_force=loads.tolist())
        for decisions in (10,8):
            if (time.perf_counter()-before)>.4:
                report['stopped']='Time budget reached; remaining seed ready for queue';break
            position,velocity,metadata=construct(model,data,q,v,loads,points,decisions)
            row=audit(model,data,position,velocity,None,f'loaded_stance_low_com_{decisions}decision_seed',metadata)
            report['audits'].append(row)
            print(row['label'],'IK',metadata['whole_body_ik_max_error'],'COMlowering',metadata['derived_common_com_lowering'],
                  'newpenetrations',len(metadata['unintended_new_penetrations']),'rootRMS',row['root_force_rms'],flush=True)
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n');env.close();print('native_ms',report['native_ms'])


if __name__=='__main__':main()
