"""Source-free constant-shape centrifugal spoke hypothesis at one0.3s period.

Only six body-frame joint angles are solved. Air shape maintenance is tested
with exact COM freefall and native inverse dynamics. Torque is penalized only
outside motor bounds; no preference for zero torque or source shape is used.
Even a feasible air shape delivers ZERO motor work: ground losses and impact
joint kicks still require a later small contact stroke. This is not a gait.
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


class Deadline(Exception):pass


class Spoke:
    def __init__(self,model,deadline):
        self.model,self.data=model,mujoco.MjData(model)
        self.geometry=PlanarGeometry(model)
        self.deadline=deadline;self.period=.3;self.omega=2*np.pi/self.period;self.speed=22.31043855945458
        self.target_radius=self.speed/self.omega
        self.gears=np.asarray(model.actuator_gear)[:,0].copy()
        self.geom_ids=np.array([model.geom(name).id for name in ('bfoot','ffoot')])
        geoms=np.repeat(self.geom_ids,2);local=np.zeros((4,3))
        local[:,2]=np.repeat(np.asarray(model.geom_size)[self.geom_ids,1],2)*np.tile([-1.,1.],2)
        self.centers=self.geometry.compile_geom_points(geoms,local)
        self.radius=np.asarray(model.geom_size)[self.geom_ids,0].copy()
        self.calls=0

    def check(self,reserve=0.):
        if time.perf_counter()+reserve>=self.deadline:raise Deadline

    def air(self,shape,angle=0.):
        self.check()
        q=np.r_[0.,10.,angle,shape]
        com=self.geometry.total_com(q,order=2)
        velocity=np.zeros(9);velocity[2]=self.omega
        velocity[0]=self.speed-com.jacobian[0,2]*self.omega
        velocity[1]=-com.jacobian[2,2]*self.omega
        acceleration=np.zeros(9)
        acceleration[0]=-com.hessian[0,2,2]*self.omega**2
        acceleration[1]=self.model.opt.gravity[2]-com.hessian[2,2,2]*self.omega**2
        self.data.qpos[:],self.data.qvel[:],self.data.qacc[:]=q,velocity,acceleration
        mujoco.mj_inverse(self.model,self.data)
        force=self.data.qfrc_inverse.copy();u=force[3:]/self.gears
        centers=self.centers.evaluate(q,order=0).position.reshape(2,2,3)
        arms=centers-com.position
        lengths=np.linalg.norm(arms[...,[0,2]],axis=-1)
        chosen=lengths.argmax(1)
        far=arms[np.arange(2),chosen]
        radii=lengths[np.arange(2),chosen]+self.radius
        excess=u-np.clip(u,-1,1)
        residual=np.r_[(radii-self.target_radius)/self.target_radius,excess]
        self.calls+=1
        return dict(q=q,v=velocity,a=acceleration,force=force,u=u,radii=radii,
                    arms=far,endpoints=chosen,residual=residual,com=com.position,
                    body_local_centers=self.centers.local_points.reshape(2,2,3)[np.arange(2),chosen])


def summarize(state,spoke):
    u=state['u']
    return dict(shape=state['q'][3:].tolist(),foot_material_radii=state['radii'].tolist(),
                radius_errors=(state['radii']-spoke.target_radius).tolist(),required_air_u=u.tolist(),
                motor_bound_excess=(u-np.clip(u,-1,1)).tolist(),root_force=state['force'][:3].tolist(),
                foot_far_endpoint_sign=(2*state['endpoints']-1).tolist(),cost=.5*float(state['residual']@state['residual']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/native_centrifugal_spoke_v1.npz'))
    p.add_argument('--budget-ms',type=float,default=250.)
    p.add_argument('--audit-saved-feasible',action='store_true',help='No new optimization: audit the best motor-feasible iterate from the existing bounded solve')
    args=p.parse_args()
    if not 0<args.budget_ms<=250:raise ValueError('Native budget must lie in(0,250]ms')
    before=time.perf_counter();env=None;archive={};previous_native_ms=0.;previous_inverse_calls=0
    previous_including_artifact_ms=0.;saved_choice=None
    report=dict(protocol='One bounded source-free six-angle centrifugal-shape solve and optional ballistic geometry audit; no full-cycle dynamics or gait claim',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=args.budget_ms,
                initial_shape=[.8,0.,0.,-.8,0.,0.],source_or_neural_inputs=False,steps=[],status='started',
                objective='Two true-COM far-cap material-radius errors normalized by V/Omega, plus six signed motor excesses outside[-1,1]; zero residual inside torque bounds, no u=0 target.',
                material_point='For each foot choose the capsule endpoint center farthest from true whole-body COM, then extend radially by its sphere radius.')
    if args.audit_saved_feasible:
        report=json.loads(args.output.read_text());previous_native_ms=report['native_ms']
        previous_inverse_calls=report.get('native_inverse_calls',0)
        previous_including_artifact_ms=report.get('including_artifact_ms',previous_native_ms)
        candidates=[('initial',report['initial'])]+[(f'iteration_{step["iteration"]}',step) for step in report['steps']]
        feasible=[item for item in candidates if max(abs(np.asarray(item[1]['required_air_u'])))<=1+1e-6]
        if not feasible:raise ValueError('The saved solve has no motor-feasible shape to audit')
        name,choice=min(feasible,key=lambda item:item[1]['cost']);saved_choice=np.asarray(choice['shape'])
        report['optimizer_final']=report['final']
        report['post_audit']=dict(selected_existing_iterate=name,new_optimization_iterations=0,
                                   original_solve_native_ms=previous_native_ms,
                                   original_report_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                   reason='Exact-radius fitting can cross a motor bound; retain the best already-observed motor-feasible shape and permit distinct support radii.')
    try:
        env=gymnasium.make('HalfCheetah-v4');model=env.unwrapped.model
        spoke=Spoke(model,before+(args.budget_ms-previous_native_ms)/1000)
        shape=np.asarray(report['initial_shape']) if saved_choice is None else saved_choice
        state=spoke.air(shape)
        report['design']=dict(period=spoke.period,omega=spoke.omega,mean_vx=spoke.speed,target_material_radius=spoke.target_radius,
                              zero_joint_viscous_work=0.,zero_joint_motor_work=0.,
                              warning='Nonzero static motor torques maintain shape but do no work at qdot_joint=0; any dissipative contacts need an added small stroke.')
        if saved_choice is None:report['initial']=summarize(state,spoke)
        damping=1e-3
        for iteration in range(12 if saved_choice is None else 0):
            spoke.check(.05)
            jacobian=np.empty((8,6));epsilon=1e-6
            for j in range(6):
                spoke.check(.04)
                direction=np.eye(6)[j]*epsilon
                plus=spoke.air(shape+direction)['residual'];minus=spoke.air(shape-direction)['residual']
                jacobian[:,j]=(plus-minus)/(2*epsilon)
            hessian=jacobian.T@jacobian;gradient=jacobian.T@state['residual']
            diagonal=np.maximum(np.diag(hessian),1e-8)
            change=-np.linalg.solve(hessian+damping*np.diag(diagonal),gradient)
            old=.5*float(state['residual']@state['residual']);accepted=False;checks=[]
            for backtrack in range(10):
                spoke.check(.035)
                alpha=.5**backtrack;candidate=spoke.air(shape+alpha*change)
                value=.5*float(candidate['residual']@candidate['residual'])
                checks.append(dict(alpha=alpha,cost=value))
                if value<old-1e-14:
                    shape,state=shape+alpha*change,candidate;accepted=True
                    damping=max(damping*.3,1e-10);break
            report['steps'].append(dict(iteration=iteration,accepted=accepted,relative_lm_damping=damping,checks=checks,
                                        **summarize(state,spoke)))
            if not accepted:damping*=10
            if abs(state['residual']).max()<1e-6:
                break
        report['final']=summarize(state,spoke)
        report['motor_feasible']=bool(abs(state['u']).max()<=1+1e-6)
        report['radius_match_within_one_percent']=bool(abs(state['radii']/spoke.target_radius-1).max()<=.01)
        report['native_joint_range_excess']=(np.maximum(np.asarray(model.jnt_range)[3:,0]-shape,0)+np.maximum(shape-np.asarray(model.jnt_range)[3:,1],0)).tolist()
        archive.update(qshape=shape,u_air=state['u'],air_q=state['q'],air_v=state['v'],air_a=state['a'],
                       foot_material_radii=state['radii'],foot_endpoint_sign=2*state['endpoints']-1)
        invariant=[]
        for angle in (0.,np.pi/2,np.pi,3*np.pi/2):
            value=spoke.air(shape,angle)
            invariant.append(dict(angle=angle,root_force=value['force'][:3].tolist(),required_motor_u=value['u'].tolist(),
                                  u_difference_from_angle0=float(abs(value['u']-state['u']).max())))
        report['air_rotation_invariance']=invariant
        report['maximum_air_root_force']=float(max(max(abs(np.asarray(row['root_force']))) for row in invariant))
        report['maximum_air_rotation_u_difference']=max(row['u_difference_from_angle0'] for row in invariant)
        if not report['motor_feasible']:
            report['status']='fixed_period_air_shape_still_motor_infeasible'
            return
        # Contact events are the actual selected material-cap low points. Their
        # heights may differ; periodic ballistic velocities determine whether
        # both required vertical impulses are positive without choosing them.
        angles=np.mod(np.arctan2(state['arms'][:,2],state['arms'][:,0])+np.pi/2,2*np.pi)
        order=np.argsort(angles);angles=angles[order];heights=state['radii'][order]
        intervals=np.diff(np.r_[angles,angles[0]+2*np.pi])/spoke.omega
        next_height=np.roll(heights,-1)
        outgoing=(next_height-heights)/intervals+.5*(-model.opt.gravity[2])*intervals
        incoming=np.roll((next_height-heights)/intervals-.5*(-model.opt.gravity[2])*intervals,1)
        impulses=spoke.geometry.total_mass*(outgoing-incoming)
        events=[]
        for event,leg in enumerate(order):
            angle=float(angles[event]);value=spoke.air(shape,angle)
            q=value['q'];com=spoke.geometry.total_com(q,order=1).position
            center=spoke.centers.evaluate(q,order=0).position.reshape(2,2,3)[leg,state['endpoints'][leg]]
            world_point=center-np.array([0.,0.,spoke.radius[leg]])
            data=spoke.data
            owner=int(model.geom_bodyid[spoke.geom_ids[leg]])
            body_local=data.xmat[owner].reshape(3,3).T@(world_point-data.xpos[owner])
            point=spoke.geometry.compile_points(owner,body_local).evaluate(q,order=1)
            jac=point.jacobian[0][[0,2]]
            mass=spoke.geometry.mass_matrix(q);mobility=jac@np.linalg.solve(mass,jac.T)
            tangential=spoke.speed-spoke.omega*state['radii'][leg]
            normal_impulse=float(impulses[event])
            tangential_impulse=float(-(tangential+mobility[0,1]*normal_impulse)/mobility[0,0])
            friction=float(model.geom_friction[spoke.geom_ids[leg],0])
            kick=np.linalg.solve(mass,jac.T@np.array([tangential_impulse,normal_impulse]))
            events.append(dict(leg=('bfoot','ffoot')[leg],angle=angle,support_com_height=float(heights[event]),
                               next_event_seconds=float(intervals[event]),outgoing_com_vz=float(outgoing[event]),incoming_com_vz=float(incoming[event]),
                               required_vertical_impulse=normal_impulse,contact_material_vx=float(tangential),
                               tangential_impulse_to_cancel_material_vx=tangential_impulse,
                               friction_impulse_margin=float(friction*normal_impulse-abs(tangential_impulse)),
                               impact_joint_velocity_kick=kick[3:].tolist(),impact_root_angular_velocity_kick=float(kick[2])))
        report['events']=events
        report['positive_ground_impulses']=bool((impulses>0).all())
        report['impulse_weight_balance_error']=float(abs(impulses.sum()+spoke.geometry.total_mass*model.opt.gravity[2]*spoke.period))
        phase_origin=angles[0];event_times=np.r_[0.,intervals[0]]

        def ballistic(times):
            angle=phase_origin+spoke.omega*times
            poses=np.column_stack((np.zeros(len(times)),np.zeros(len(times)),angle,np.broadcast_to(shape,(len(times),6))))
            offset=spoke.geometry.total_com(poses,order=0).position
            arc=(times>=event_times[1]).astype(int)
            elapsed=times-event_times[arc]
            com_z=heights[arc]+outgoing[arc]*elapsed+.5*model.opt.gravity[2]*elapsed**2
            poses[:,0]=spoke.speed*times-offset[:,0]
            poses[:,1]=com_z-offset[:,2]
            return poses

        native_steps=30;times=np.arange(native_steps)*model.opt.timestep;q=ballistic(times)
        wrap=np.r_[spoke.speed*spoke.period,0.,2*np.pi,np.zeros(6)]
        previous=np.roll(q,1,axis=0);previous[0]-=wrap
        following=np.roll(q,-1,axis=0);following[-1]+=wrap
        v=(q-previous)/model.opt.timestep;acceleration=(following-2*q+previous)/model.opt.timestep**2
        endpoint=q[0]+wrap
        ids=np.flatnonzero(np.asarray(model.geom_bodyid)>0);owners=np.repeat(ids,2);local=np.zeros((len(owners),3))
        local[:,2]=np.repeat(np.asarray(model.geom_size)[ids,1],2)*np.tile([-1.,1.],len(ids))
        points=spoke.geometry.compile_geom_points(owners,local)
        dense_times=np.sort(np.r_[np.arange(120)*spoke.period/120,event_times])
        dense_q=ballistic(dense_times)
        endpoints=points.evaluate(dense_q,order=0).position[...,2].reshape(len(dense_q),len(ids),2)
        gaps=endpoints.min(-1)-np.asarray(model.geom_size)[ids,0]
        minimum=gaps.min(0)
        report['ballistic_geometry']=dict(geom_names=[model.geom(int(i)).name for i in ids],minimum_capsule_gaps=minimum.tolist(),
                                          negative_below_one_mm_geoms=[model.geom(int(ids[i])).name for i in np.flatnonzero(minimum<-.001)],
                                          samples=len(dense_q),constant_joint_work=0.,
                                          nominal_contact_grid_clearance_estimate=float(spoke.target_radius*(1-np.cos(spoke.omega*model.opt.timestep/2))),
                                          note='Ideal brief support events; impulse kicks violate constant shape. Extra intersecting capsules require new contact events rather than hidden acceptance.')
        report['status']='air_shape_and_ballistic_spoke_events_audited_not_a_gait'
        archive.update(q=np.vstack((q,endpoint)),v=np.vstack((v,v[0])),a=acceleration,
                       u=np.broadcast_to(np.clip(state['u'],-1,1),(6,6)).copy(),wrap=wrap,
                       event_angles=angles,event_impulses=impulses,event_intervals=intervals,
                       dense_capsule_gaps=gaps)
    except Deadline:
        report['status']='bounded_shape_calculation_partial'
    finally:
        elapsed_ms=(time.perf_counter()-before)*1000
        report['native_ms']=previous_native_ms+elapsed_ms
        if args.audit_saved_feasible:report['post_audit']['native_ms']=elapsed_ms
        if 'spoke' in locals():
            report['native_inverse_calls']=previous_inverse_calls+spoke.calls
            if args.audit_saved_feasible:report['post_audit']['native_inverse_calls']=spoke.calls
        if 'state' in locals():
            report.setdefault('final',summarize(state,spoke))
            archive.update(qshape=shape,u_air=state['u'],air_q=state['q'],air_v=state['v'],air_a=state['a'],
                           foot_material_radii=state['radii'],foot_endpoint_sign=2*state['endpoints']-1)
        if archive:
            np.savez_compressed(args.artifact,**archive)
            report['artifact']=str(args.artifact);report['artifact_sha256']=hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        report['including_artifact_ms']=previous_including_artifact_ms+(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        if env is not None:env.close()
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
