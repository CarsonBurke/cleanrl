"""Bounded native Gauss-Newton steps for the smooth low-bounce P8 seed.

Reuse the independently checked analytic geometry Jacobian. A 79-variable
normal-equation solve replaces generic least-squares/SVD bookkeeping. Relative
LM scaling and nonlinear backtracking accept only actual physical-geometry
cost descent. The wall budget is finite; unfinished output is a partial seed,
never a gait or benchmark result. No model training, GPU, or queue bypass.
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

from analysis.weight_programming_sol61.native_gravity_cadence_v2 import native_loads
from analysis.weight_programming_sol61.native_gravity_cadence_v3 import Seed
from analysis.weight_programming_sol61.native_gravity_cadence_v1 import audit, geometry


def momentum_audit(model,data,q,v):
    """Compare torso rotation with actual planar centroidal momentum/wrench."""
    mass=np.empty((model.nv,model.nv));momentum=[];inertia=[];limb=[];body=[]
    residual=[];contact_moment=[];connection_error=[];joint_connection=[]
    for i in range(len(q)):
        geometry(model,data,q[i]);data.qvel[:]=v[i]
        mujoco.mj_crb(model,data);mujoco.mj_fullM(model,mass,data.qM)
        r=data.subtree_com[1]-data.xpos[1]
        connection=mass[2]-r[2]*mass[0]+r[0]*mass[1]
        momentum.append(float(connection@v[i]));inertia.append(float(connection[2]))
        limb.append(float(connection[3:]@v[i,3:]));body.append(float(connection[2]*v[i,2]))
        joint_connection.append(connection[3:].copy())
        mujoco.mj_comVel(model,data);mujoco.mj_subtreeVel(model,data)
        connection_error.append(float(momentum[-1]-data.subtree_angmom[1,1]))
        if i==len(q)-1:continue
        acceleration=(v[i+1]-v[i])/model.opt.timestep
        data.qacc[:]=acceleration+np.linalg.solve(mass,model.opt.timestep*model.dof_damping*acceleration)
        mujoco.mj_inverse(model,data)
        root=data.qfrc_inverse[:3].copy()
        residual.append(float(root[2]-r[2]*root[0]+r[0]*root[1]))
        torque=0.;force=np.empty(6)
        for index,contact in enumerate(data.contact):
            if 0 not in (contact.geom1,contact.geom2):continue
            mujoco.mj_contactForce(model,data,index,force)
            world=(1 if contact.geom1==0 else -1)*(contact.frame.reshape(3,3).T@force[:3])
            arm=contact.pos-data.subtree_com[1]
            torque+=arm[2]*world[0]-arm[0]*world[2]
        contact_moment.append(float(torque))
    momentum=np.asarray(momentum);inertia=np.asarray(inertia);limb=np.asarray(limb)
    derivative=np.diff(momentum)/model.opt.timestep
    return dict(momentum_connection='H_COM_y=(M[2]-r_z*M[0]+r_x*M[1])@qdot = I_COM*root_omega+A_joint@qdot_joint.',
                connection_vs_native_subtree_angmom_max_error=float(abs(np.asarray(connection_error)).max()),
                total_angular_momentum=momentum.tolist(),root_angular_momentum=body,limb_angular_momentum=limb.tolist(),
                effective_centroidal_inertia=inertia.tolist(),joint_momentum_connection=np.asarray(joint_connection).tolist(),
                root_angular_momentum_rms=float(np.sqrt(np.mean(np.square(body[:-1])))),
                limb_angular_momentum_rms=float(np.sqrt(np.mean(limb[:-1]**2))),
                total_angular_momentum_rms=float(np.sqrt(np.mean(momentum[:-1]**2))),
                required_virtual_centroidal_torque_rms=float(np.sqrt(np.mean(np.square(residual)))),
                required_virtual_centroidal_torque_mean=float(np.mean(residual)),
                required_virtual_centroidal_torque=residual,contact_centroidal_torque=contact_moment,
                finite_difference_momentum_wrench_mismatch_rms=float(np.sqrt(np.mean((derivative-contact_moment)**2))),
                finite_difference_note='Forward momentum differences include native finite-step transport error; virtual wrench is the local inverse-force residual transformed to COM.')


def append_audits(report,model,data,artifact,base):
    before=time.perf_counter();saved=np.load(artifact);q,v=saved['q'],saved['v']
    result=audit(model,data,q,v,None,'bounded_P8_partial_geometry')
    excluded=('q','v','required_generalized_forces','foot_material_velocity','foot_geometric_velocity')
    report['partial_seed_force_audit']={k:value for k,value in result.items() if k not in excluded}
    report['centroidal_momentum_audit']=momentum_audit(model,data,q,v)
    report['native_positive_control_momentum_audit']=momentum_audit(model,data,np.asarray(base['q']),np.asarray(base['v']))
    report['additional_force_momentum_audit_ms']=(time.perf_counter()-before)*1000
    report['audit_code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def summarize(seed,point,residual):
    cursor=0;maximum={};squares={};dominant=None

    def include(family,index,value,physical_scale):
        nonlocal dominant
        magnitude=abs(float(value))
        maximum[family]=max(maximum.get(family,0.),magnitude*physical_scale)
        squares[family]=squares.get(family,0.)+float(value)**2
        if dominant is None or magnitude>dominant['normalized_residual']:
            dominant=dict(family=family,index=index,normalized_residual=magnitude,
                          physical_residual=magnitude*physical_scale)

    for i in range(seed.count):
        for leg,_,_ in seed.contacts[i]:
            for axis in ('x','z'):
                include('loaded_material_position_m',[i,leg,axis],residual[cursor],.001);cursor+=1
        for name in seed.geom_names:
            leg=seed.foot_index.get(name)
            family=('body_clearance_m' if leg is None else
                    ('loaded_foot_penetration_m' if seed.loaded[i,leg] else 'air_foot_clearance_m'))
            for endpoint in (-1,1):
                include(family,[i,name,endpoint],residual[cursor],.002);cursor+=1
    dense_rows=len(seed.dense_basis)*6*2
    joint=residual[cursor:cursor+dense_rows]
    include('nominal_joint_range_excess_rad',int(abs(joint).argmax()),float(abs(joint).max()),.02)
    squares['nominal_joint_range_excess_rad']=float(joint@joint)
    cursor+=dense_rows
    coefficients=point[:-1].reshape(seed.width,6)
    velocity=seed.velocity_basis@coefficients
    return dict(maximum_constraint_errors=maximum,dominant_constraint=dominant,
                constraint_squared_residual=squares,common_com_lowering=float(point[-1]),
                maximum_joint_speed=abs(velocity).max(0).tolist(),
                mean_joint_damping_power=float(np.mean((seed.model.dof_damping[3:]*velocity**2).sum(1))),
                damping_and_curvature_squared_residual=float(residual[cursor:]@residual[cursor:]),
                geometric_feasible=bool(maximum.get('loaded_material_position_m',0.)<.001
                                        and maximum.get('air_foot_clearance_m',0.)<.001
                                        and maximum.get('body_clearance_m',0.)<.001
                                        and maximum.get('loaded_foot_penetration_m',0.)<.001
                                        and maximum.get('nominal_joint_range_excess_rad',0.)<.01))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/native_gravity_cadence_v4.npz'))
    parser.add_argument('--budget-ms',type=float,default=250.)
    parser.add_argument('--audit-existing',action='store_true',help='Audit saved partial seed without repeating geometry optimization')
    args=parser.parse_args()
    if args.budget_ms>250 or args.budget_ms<=0:raise ValueError('Native wall budget must be in (0,250] milliseconds')
    root=Path('benchmarks/weight_programming_sol61')
    base_path=root/'native_gravity_cadence_v1.json';base=json.loads(base_path.read_text())['audits'][0]
    q,v=np.asarray(base['q']),np.asarray(base['v'])
    orbit_path=root/'native_cycle_confirm_accepted_v1.json';tape=np.asarray(json.loads(orbit_path.read_text())['realized']['tape'])
    env=gymnasium.make('HalfCheetah-v4');model,data=env.unwrapped.model,env.unwrapped.data
    if args.audit_existing:
        report=json.loads(args.output.read_text())
        try:append_audits(report,model,data,args.artifact,base)
        finally:
            args.output.write_text(json.dumps(report,indent=2)+'\n');env.close()
        print('additional_force_momentum_audit_ms',report['additional_force_momentum_audit_ms'])
        return
    report=dict(protocol='bounded native P8 geometry Gauss-Newton calculation; unfinished kinematic seed, not performance evidence',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                geometry_source_sha256=hashlib.sha256(Path('analysis/weight_programming_sol61/native_gravity_cadence_v3.py').read_bytes()).hexdigest(),
                base_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),budget_ms=args.budget_ms,
                decisions=8,steps=[],status='started',
                blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    before=time.perf_counter();deadline=before+args.budget_ms/1000
    seed=None;point=None;residual=None
    try:
        loads,points,_=native_loads(model,data,q,v,tape)
        seed=Seed(model,q,v,loads,points,8,6);point=seed.initial.copy()
        tick=time.perf_counter();residual,jacobian=seed.evaluate(point)
        evaluation_ms=(time.perf_counter()-tick)*1000
        value=.5*float(residual@residual)
        report['initial']=dict(cost=value,**summarize(seed,point,residual))
        report['initialization_ms']=(time.perf_counter()-before)*1000
        damping=1e-3;attempt=0
        while attempt<12 and len(report['steps'])<8:
            # Reserve a full geometry evaluation plus reporting. Never begin
            # another nonlinear evaluation near the wall deadline.
            if (deadline-time.perf_counter())*1000<max(25.,3*evaluation_ms):
                report['status']='wall_budget_partial_seed';break
            attempt+=1;tick=time.perf_counter()
            hessian=jacobian.T@jacobian;gradient=jacobian.T@residual
            diagonal=np.maximum(np.diag(hessian),max(float(np.diag(hessian).max())*1e-10,1e-12))
            try:change=np.linalg.solve(hessian+damping*np.diag(diagonal),-gradient)
            except np.linalg.LinAlgError:
                damping*=10;continue
            # Units-aware local model radius, not bounds on the final seed.
            joint_change=seed.basis@change[:-1].reshape(seed.width,6)
            alpha=min(1.,.3/max(float(abs(joint_change).max()),1e-12),.05/max(abs(float(change[-1])),1e-12))
            accepted=False;checks=[]
            for _ in range(6):
                if (deadline-time.perf_counter())*1000<max(15.,2*evaluation_ms):break
                candidate=point+alpha*change;now=time.perf_counter()
                proposed,proposed_jacobian=seed.evaluate(candidate)
                elapsed=(time.perf_counter()-now)*1000;evaluation_ms=max(evaluation_ms,elapsed)
                cost=.5*float(proposed@proposed)
                predicted=-alpha*float(gradient@change)-.5*alpha*alpha*float(change@hessian@change)
                checks.append(dict(alpha=alpha,cost=cost,predicted_reduction=predicted,native_ms=elapsed))
                if np.isfinite(cost) and cost<value-1e-9:
                    ratio=(value-cost)/max(predicted,1e-12)
                    point,residual,jacobian,value=candidate,proposed,proposed_jacobian,cost
                    row=dict(attempt=attempt,cost=value,actual_to_predicted_reduction=ratio,
                             relative_lm_damping=damping,checks=checks,**summarize(seed,point,residual))
                    row['step_native_ms']=(time.perf_counter()-tick)*1000
                    report['steps'].append(row)
                    damping*=.3 if ratio>.75 else (3. if ratio<.1 else 1.)
                    accepted=True
                    print('step',len(report['steps']),'cost',value,'constraints',row['maximum_constraint_errors'],
                          'COMlowering',row['common_com_lowering'],'ms',row['step_native_ms'],flush=True)
                    break
                alpha*=.5
            if not accepted:
                damping*=10
                report.setdefault('rejected_attempts',[]).append(dict(attempt=attempt,checks=checks,relative_lm_damping=damping))
                if not checks:report['status']='wall_budget_partial_seed';break
            if report['steps'] and report['steps'][-1]['geometric_feasible']:
                report['status']='geometric_seed_feasible';break
        else:report['status']='bounded_step_limit_partial_seed'
        report['final']=dict(cost=value,**summarize(seed,point,residual))
        report['objective_evaluations']=seed.calls
        report['native_compute_ms']=(time.perf_counter()-before)*1000
        # Reconstruct output once. All translations still enforce COM exactly.
        position,coefficients=seed.curves(point)
        endpoint=position[0].copy();endpoint[0]+=seed.displacement;position=np.vstack((position,endpoint))
        previous=position[-2].copy();previous[0]-=seed.displacement
        velocity=np.vstack(((position[0]-previous)/model.opt.timestep,np.diff(position,axis=0)/model.opt.timestep))
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(args.artifact,coefficients=coefficients,point=point,q=position,v=velocity,
                            com_target=seed.com_target,loaded=seed.loaded)
        report['artifact']=str(args.artifact);report['artifact_sha256']=hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        if (deadline-time.perf_counter())*1000>30:
            append_audits(report,model,data,args.artifact,base)
    finally:
        report.setdefault('native_ms',(time.perf_counter()-before)*1000)
        args.output.write_text(json.dumps(report,indent=2)+'\n');env.close()
        print('native_ms',report['native_ms'],'status',report['status'])


if __name__=='__main__':main()
