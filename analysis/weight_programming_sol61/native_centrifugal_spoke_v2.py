"""Restore hard motor feasibility, then derive an exact angular-speed interval.

At most four min-norm active-constraint steps restore the already-computed final
shape; radii are not re-optimized. Native inverse at Omega0 and
one reference speed identifies u=A*Omega²+B; one intermediate identity check
tests that premise. All six motor inequalities, opposite foot-slip signs, and
positive two-event ballistic impulses are then intersected analytically.
No operating speed or periodic controller is selected by this audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import gymnasium
import numpy as np

from analysis.weight_programming_sol61.native_centrifugal_spoke_v1 import Spoke, Deadline


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--artifact',type=Path,default=Path('benchmarks/weight_programming_sol61/native_centrifugal_spoke_v2.npz'))
    p.add_argument('--shape',type=Path,default=Path('benchmarks/weight_programming_sol61/native_centrifugal_spoke_v1.npz'))
    p.add_argument('--shape-report',type=Path,default=Path('benchmarks/weight_programming_sol61/native_centrifugal_spoke_v1.json'))
    p.add_argument('--budget-ms',type=float,default=250.)
    args=p.parse_args()
    if not 0<args.budget_ms<=250:raise ValueError('Native budget must lie in(0,250]ms')
    before=time.perf_counter();env=None;archive={}
    report=dict(protocol='At most four min-norm motor-feasibility corrections of one already-solved shape, followed by three-speed quadratic identity and analytic interval intersection; no radius re-optimization, speed grid, controller, or gait claim',
                code_sha256=sha(__file__),shape_sha256=sha(args.shape),shape_report_sha256=sha(args.shape_report),
                budget_ms=args.budget_ms,status='started',restoration=[])
    if args.output.exists():
        previous=json.loads(args.output.read_text())
        report['earlier_feasible_reference']=previous.get('earlier_feasible_reference',previous)
    try:
        shape_report=json.loads(args.shape_report.read_text())
        shape=np.asarray(shape_report.get('optimizer_final',shape_report['final'])['shape'])
        env=gymnasium.make('HalfCheetah-v4');spoke=Spoke(env.unwrapped.model,before+args.budget_ms/1000)
        reference=2*np.pi/.3
        spoke.omega=reference
        initial=spoke.air(shape)
        margin=1e-6
        report['restoration_initial']=dict(shape=shape.tolist(),required_motor_u=initial['u'].tolist(),radii=initial['radii'].tolist())
        for iteration in range(4):
            state=spoke.air(shape)
            violation=state['u']-np.clip(state['u'],-1+margin,1-margin)
            active=np.flatnonzero(abs(violation)>1e-10)
            if not len(active):break
            jacobian=np.empty((6,6));epsilon=1e-6
            for j in range(6):
                spoke.check(.015)
                delta=np.eye(6)[j]*epsilon
                jacobian[:,j]=(spoke.air(shape+delta)['u']-spoke.air(shape-delta)['u'])/(2*epsilon)
            # Exact minimum-Euclidean-norm correction of the linearized active
            # motor constraints. There is deliberately no radius objective.
            change=np.linalg.lstsq(jacobian[active],-violation[active],rcond=None)[0]
            proposed=spoke.air(shape+change)
            report['restoration'].append(dict(iteration=iteration,active_motors=active.tolist(),delta_shape=change.tolist(),
                                             before_u=state['u'].tolist(),after_u=proposed['u'].tolist(),
                                             after_radii=proposed['radii'].tolist(),
                                             active_linear_residual=float(abs(jacobian[active]@change+violation[active]).max())))
            shape=shape+change
        restored=spoke.air(shape)
        report['restoration_margin']=margin
        report['restored_at_reference_omega']=bool(abs(restored['u']).max()<=1-margin+1e-10)
        report['native_joint_ranges']=np.asarray(spoke.model.jnt_range)[3:].tolist()
        report['native_joint_range_excess']=(np.maximum(np.asarray(spoke.model.jnt_range)[3:,0]-shape,0)
                                              +np.maximum(shape-np.asarray(spoke.model.jnt_range)[3:,1],0)).tolist()
        spoke.omega=0.;zero=spoke.air(shape)
        spoke.omega=reference;full=spoke.air(shape)
        slope=(full['u']-zero['u'])/reference**2;offset=zero['u']
        # This midpoint in Omega² is exclusively an identity check, not a
        # selected controller speed or a search over angular speeds.
        check_speed=reference/np.sqrt(2)
        spoke.omega=check_speed;check=spoke.air(shape)
        identity=float(abs(check['u']-(slope*check_speed**2+offset)).max())
        names=[spoke.model.joint(i).name for i in range(3,9)]
        per_motor=[];lower=np.zeros(6);upper=np.full(6,np.inf)
        for i,(a,b) in enumerate(zip(slope,offset)):
            if abs(a)<1e-14:
                if abs(b)>1:lower[i],upper[i]=np.inf,-np.inf
            else:
                bounds=sorted(((-1-b)/a,(1-b)/a))
                lower[i],upper[i]=max(0.,bounds[0]),bounds[1]
            per_motor.append(dict(joint=names[i],A=float(a),B=float(b),omega_squared_lower=float(lower[i]),omega_squared_upper=float(upper[i])))
        lo,hi=float(lower.max()),float(upper.min())
        feasible_squared=hi>=lo and hi>=0
        motor_interval=[float(np.sqrt(max(lo,0))),float(np.sqrt(max(hi,0)))] if feasible_squared else None
        radii=full['radii'];slip_interval=[float(spoke.speed/radii.max()),float(spoke.speed/radii.min())]
        angles=np.mod(np.arctan2(full['arms'][:,2],full['arms'][:,0])+np.pi/2,2*np.pi)
        order=np.argsort(angles);angles=angles[order];heights=radii[order]
        angular_intervals=np.diff(np.r_[angles,angles[0]+2*np.pi])
        height_change=np.roll(heights,-1)-heights
        impulse_linear=height_change/angular_intervals-np.roll(height_change/angular_intervals,1)
        gravity=-spoke.model.opt.gravity[2]
        positive_limit=min([np.sqrt(-np.pi*gravity/value) for value in impulse_linear if value<0] or [np.inf])
        compatible=None
        if motor_interval is not None:
            l=max(motor_interval[0],slip_interval[0]);h=min(motor_interval[1],slip_interval[1],positive_limit)
            if h>l:compatible=[float(l),float(h)]
        endpoints=[]
        for omega in compatible or []:
            impulse=spoke.geometry.total_mass*(impulse_linear*omega+np.pi*gravity/omega)
            endpoints.append(dict(omega=omega,period=2*np.pi/omega,motor_u=(slope*omega**2+offset).tolist(),
                                  foot_material_vx=(spoke.speed-omega*radii).tolist(),
                                  positive_ballistic_impulses=impulse.tolist(),event_order=[('bfoot','ffoot')[i] for i in order],
                                  event_intervals_seconds=(angular_intervals/omega).tolist()))
        report.update(shape=shape.tolist(),A=slope.tolist(),B=offset.tolist(),
                      quadratic_identity=dict(reference_omega=reference,check_omega=check_speed,maximum_u_error=identity,
                                              maximum_root_force=float(max(abs(value['force'][:3]).max() for value in (zero,full,check))),
                                              native_evaluations=3,passed=identity<1e-9),
                      per_motor=per_motor,air_motor_omega_interval=motor_interval,
                      limiting_lower_motor=names[int(lower.argmax())],limiting_upper_motor=names[int(upper.argmin())],
                      foot_material_radii=radii.tolist(),opposite_slip_omega_interval=slip_interval,
                      ballistic_impulse_formula='J_i(omega)=mass*(c_i*omega+pi*g/omega), for the two existing geometric event angles and support heights.',
                      ballistic_event_order=[('bfoot','ffoot')[i] for i in order],ballistic_impulse_linear_coefficients=impulse_linear.tolist(),
                      positive_impulse_omega_upper=float(positive_limit),compatible_omega_interval=compatible,
                      compatible_interval_endpoints=endpoints,operating_omega_selected=False,
                      constraints_not_certified=['Ground-force time profile and finite contact duration.',
                                                 'Zero net horizontal and centroidal angular impulse across a full period.',
                                                 'Restoration of the impact joint-velocity kicks to the constant air shape.',
                                                 'Motor work to replenish contact losses; the fixed shape itself delivers zero work.'],
                      status='analytic_compatibility_interval_found' if compatible and identity<1e-9 else 'no_validated_analytic_intersection')
        report['native_inverse_calls']=spoke.calls
        archive.update(qshape=shape,motor_A=slope,motor_B=offset,foot_material_radii=radii,
                       air_motor_omega_squared_bounds=np.array([lo,hi]),slip_omega_bounds=np.asarray(slip_interval),
                       compatible_omega_bounds=np.asarray(compatible or []),event_angles=angles,
                       ballistic_impulse_linear_coefficients=impulse_linear)
    except Deadline:report['status']='bounded_native_audit_incomplete'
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
