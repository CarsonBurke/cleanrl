"""Offline ground-wrench reconstruction at recorded pure-policy intervals.

Each scratch interval restores public q/z/angles/velocity with rootx gauge0,
refreshes caches, and holds the EXACT recorded motor command for five steps.
Post-mj_step contacts, frames, positions, COM and constraint forces all refer
to the same preintegration native state. No actor or evaluation is modified.
Reconstruction parity is checked before interpreting forces as trajectory data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np


def requested_wrench(raw17, weights, pressure):
    """FP32 instantaneous fixed-head request; not predicted realized force."""
    raw = np.asarray(raw17, dtype=np.float32)
    angles = weights['incidence'] @ raw[1:8]
    feature = np.concatenate((np.cos(angles), np.sin(angles)))
    position = (weights['position_weights'] @ feature).reshape(5, 2)+weights['point_origins']
    position[:, 1] += raw[0]
    jac = (weights['jacobian_weights'] @ feature).reshape(5, 2, 7)
    velocity = jac @ raw[10:17]+raw[8:10]
    select = np.asarray([0 if position[0, 1] <= position[1, 1] else 1,
                         2 if position[2, 1] <= position[3, 1] else 3])
    foot = position[select].copy(); foot[:, 1] -= weights['radii']
    relative = foot-position[4]
    phases = weights['frequencies'] @ raw[2:8]
    hfeature = np.empty(43, dtype=np.float32); hfeature[0] = 1
    hfeature[1::2], hfeature[2::2] = np.cos(phases), np.sin(phases)
    connection = hfeature @ weights['momentum_readout']
    momentum = connection @ raw[10:17]
    mass, gravity, target_v, target_h, period, swing_time, target_z, mu, lookahead = weights['constants']
    normal = mass*np.maximum(np.float32(0), gravity+np.float32(2)*
                             (target_z-position[4, 1]-velocity[4, 1]*swing_time)/(swing_time*swing_time))*np.float32(pressure)
    horizontal = np.minimum(np.maximum(mass*(target_v-velocity[4, 0])/period*np.float32(pressure), -mu*normal), mu*normal)
    tau = (target_h-momentum)/period*np.float32(pressure)
    band = weights['radii']+np.maximum(np.float32(0), -velocity[select, 1])*lookahead
    beta = np.minimum(np.maximum((band-foot[:, 1])/band, np.float32(0)), np.float32(1))
    rho = horizontal/normal if normal > 0 else np.float32(0)
    lever = rho*relative[:, 1]-relative[:, 0]
    denominator = lever[0]-lever[1]
    rear = ((tau/normal-lever[1])/denominator
            if normal > 0 and abs(denominator) > np.float32(1e-6) else np.float32(.5))
    rear = np.minimum(np.maximum(rear, np.float32(0)), np.float32(1))
    fraction = np.asarray([rear, np.float32(1)-rear], dtype=np.float32)
    if pressure <= 0:
        fraction[:] = 0
    normals = normal*fraction*beta
    forces = np.stack((rho*normals, normals), axis=1)
    return dict(head_active=bool(pressure > 0), pressure=float(pressure), H=float(momentum),
                COM_xz=position[4].tolist(), COM_velocity_xz=velocity[4].tolist(),
                selected_foot_material_xz=foot.tolist(), beta=beta.tolist(), fraction=fraction.tolist(),
                desired_force_xz=[float(horizontal), float(normal)], desired_tau_y=float(tau),
                allocated_foot_forces_xz=forces.tolist(), allocated_force_xz=forces.sum(axis=0).tolist(),
                allocated_tau_y=float(lever @ normals),
                interpretation='Instantaneous compiled-head request at the recorded observation. Motors are held; this is not a guaranteed applied contact force. Pressure0 bypasses this head.')


def physical_features(geometry, raw17s):
    raw = np.asarray(raw17s, dtype=np.float64)
    q = np.column_stack((np.zeros(len(raw)), raw[:, :8]))
    v = raw[:, 8:]
    com = geometry.total_com(q, order=1)
    com_v = np.einsum('nci,ni->nc', com.jacobian, v)
    momentum = np.sum(geometry.centroidal_connection(q)*v, axis=1)
    return momentum, com_v


def reconstruct(model, data, geometry, case, index, deadline, native):
    raw, command = case['observations'][index], case['actions'][index]
    next_raw = (case['observations'][index+1] if index+1 < len(case['observations']) else case['final_raw'])
    pressure = float(case['pressure'][index])
    requested = requested_wrench(raw, case['weights'], pressure)
    native.mj_resetData(model, data)
    data.qpos[:] = np.r_[0., raw[:8]]
    data.qvel[:] = raw[8:]
    data.ctrl[:] = command
    data.qacc_warmstart[:] = 0
    native.mj_forward(model, data)
    dt = float(model.opt.timestep)
    body_geom_ids = np.flatnonzero(np.asarray(model.geom_bodyid) > 0)
    by_geom = {model.geom(int(gid)).name: dict(force_impulse=np.zeros(3), torque_impulse_y=0., normal_impulse=0., contact_samples=0)
               for gid in body_geom_ids}
    world_planes = set(np.flatnonzero((np.asarray(model.geom_bodyid) == 0) &
                                     (np.asarray(model.geom_type) == int(native.mjtGeom.mjGEOM_PLANE))).tolist())
    impulse = np.zeros(3); angular_impulse = 0.; limit_impulse = np.zeros(9)
    phases = []
    force_local = np.zeros(6); point_j = np.zeros((3, 9)); limit_vector = np.zeros(9)
    force_check = torque_check = 0.
    for phase in range(5):
        if time.perf_counter() >= deadline:
            raise TimeoutError('Budget exhausted between native substeps; incomplete interval not counted')
        pre_q, pre_v = data.qpos.copy(), data.qvel.copy()
        native.mj_step(model, data)
        # Every cached quantity below belongs to mj_step's preintegration
        # state. Do not mix contact.pos with advanced data.qpos COM geometry.
        cached_com = data.subtree_com[1].copy()
        cached_root = data.xpos[1].copy()
        phase_force = np.zeros(3); phase_tau = 0.; contacts = []
        nonground_contacts = 0
        for contact_id, contact in enumerate(data.contact):
            pair = (int(contact.geom1), int(contact.geom2))
            if pair[0] in world_planes and int(model.geom_bodyid[pair[1]]) > 0:
                body_geom, sign = pair[1], 1.
            elif pair[1] in world_planes and int(model.geom_bodyid[pair[0]]) > 0:
                body_geom, sign = pair[0], -1.
            else:
                nonground_contacts += 1
                continue
            native.mj_contactForce(model, data, contact_id, force_local)
            frame = contact.frame.reshape(3, 3)
            world_force = sign*(frame.T @ force_local[:3])
            world_couple = sign*(frame.T @ force_local[3:])
            relative = contact.pos-cached_com
            tau_y = float(relative[2]*world_force[0]-relative[0]*world_force[2]+world_couple[1])
            name = model.geom(body_geom).name
            native.mj_jac(model, data, point_j, None, contact.pos, int(model.geom_bodyid[body_geom]))
            material_v = point_j @ pre_v
            contacts.append(dict(geom=name, geom_id=body_geom, body=model.body(int(model.geom_bodyid[body_geom])).name,
                                 geom_pair=list(pair), position_cached=contact.pos.tolist(), signed_gap=float(contact.dist),
                                 force_world_on_body=world_force.tolist(), couple_world_on_body=world_couple.tolist(),
                                 torque_y_about_cached_COM=tau_y, normal_force=float(force_local[0]),
                                 contact_dimension=int(contact.dim), material_velocity_cached=material_v.tolist()))
            phase_force += world_force; phase_tau += tau_y
            by_geom[name]['force_impulse'] += world_force*dt
            by_geom[name]['torque_impulse_y'] += tau_y*dt
            by_geom[name]['normal_impulse'] += float(force_local[0])*dt
            by_geom[name]['contact_samples'] += 1
        # Root slide generalized forces correspond to world x/z, not x/y.
        force_check = max(force_check, float(abs(phase_force[[0, 2]]-data.qfrc_constraint[:2]).max()))
        from_root = (float(data.qfrc_constraint[2]) -
                     (cached_com[2]-cached_root[2])*phase_force[0] +
                     (cached_com[0]-cached_root[0])*phase_force[2])
        torque_check = max(torque_check, abs(phase_tau-from_root))
        limit_rows = np.flatnonzero(data.efc_type[:data.nefc] == int(native.mjtConstraint.mjCNSTR_LIMIT_JOINT))
        limits = []
        for row in limit_rows:
            joint = int(data.efc_id[row])
            limits.append(dict(joint_id=joint, joint_name=model.joint(joint).name,
                               cached_qpos=float(pre_q[int(model.jnt_qposadr[joint])]),
                               native_range=model.jnt_range[joint].tolist(), multiplier=float(data.efc_force[row]),
                               constraint_state=int(data.efc_state[row]), signed_constraint_position=float(data.efc_pos[row])))
        limit_vector[:] = 0
        if len(limit_rows):
            efc = np.zeros(int(data.nefc)); efc[limit_rows] = data.efc_force[limit_rows]
            native.mj_mulJacTVec(model, data, limit_vector, efc)
        limit_impulse += limit_vector*dt
        impulse += phase_force*dt; angular_impulse += phase_tau*dt
        phases.append(dict(native_phase=phase, cached_COM=cached_com.tolist(), cached_root_origin=cached_root.tolist(),
                           total_force_world=phase_force.tolist(), total_tau_y_about_COM=phase_tau,
                           contacts=contacts, nonground_contact_count=nonground_contacts,
                           joint_limits=limits, joint_limit_generalized_force=limit_vector.tolist()))
    predicted = np.r_[data.qpos[1:], data.qvel].copy()
    residual = predicted-next_raw
    parity = bool(abs(residual[:8]).max() <= 1e-8 and abs(residual[8:]).max() <= 1e-6)
    h, com_v = physical_features(geometry, np.stack((raw, predicted)))
    gravity_impulse = geometry.total_mass*np.asarray(model.opt.gravity)*(.05)
    foot_names = {'bfoot', 'ffoot'}
    foot_normal = sum(value['normal_impulse'] for name, value in by_geom.items() if name in foot_names)
    nonfoot_normal = sum(value['normal_impulse'] for name, value in by_geom.items() if name not in foot_names)
    nonfoot_tau = sum(value['torque_impulse_y'] for name, value in by_geom.items() if name not in foot_names)
    for value in by_geom.values():
        value['force_impulse'] = value['force_impulse'].tolist()
    return dict(policy=case['name'], decision=index, selection='first12' if index < 12 else 'late_time_representative',
                phase='stance' if pressure > 0 else 'air', pressure=pressure, input_raw17=raw.tolist(), recorded_command=command.tolist(),
                recorded_next_raw17=next_raw.tolist(), reconstructed_next_raw17=predicted.tolist(),
                next_state_residual=residual.tolist(), max_q_abs_error=float(abs(residual[:8]).max()),
                max_v_abs_error=float(abs(residual[8:]).max()), raw17_residual_rms=float(np.sqrt(np.mean(residual**2))),
                reconstruction_parity=parity,
                force_status='native reconstruction matches recorded next state at declared tolerance' if parity else 'model diagnostic only: reconstructed next-state parity failed',
                requested=requested, actual_ground_impulse_world=impulse.tolist(), actual_ground_mean_force_world=(impulse/.05).tolist(),
                actual_ground_angular_impulse_y=float(angular_impulse), actual_ground_mean_tau_y=float(angular_impulse/.05),
                actual_head_goal_tau_opposed=bool(abs(requested['desired_tau_y']) > 1e-6 and angular_impulse*requested['desired_tau_y'] < 0),
                actual_allocated_tau_opposed=bool(abs(requested['allocated_tau_y']) > 1e-6 and angular_impulse*requested['allocated_tau_y'] < 0),
                nonfoot_normal_impulse_fraction=float(nonfoot_normal/max(foot_normal+nonfoot_normal, 1e-30)),
                nonfoot_ground_angular_impulse_y=float(nonfoot_tau), by_geom=by_geom,
                joint_limit_generalized_impulse=limit_impulse.tolist(), H_start=float(h[0]), H_reconstructed_end=float(h[1]),
                H_change_minus_contact_angular_impulse=float(h[1]-h[0]-angular_impulse),
                COM_momentum_change_minus_ground_and_gravity_impulse=(geometry.total_mass*(com_v[1]-com_v[0])-impulse-gravity_impulse).tolist(),
                contact_force_vs_root_constraint_max_abs=float(force_check), contact_tau_vs_root_constraint_max_abs=float(torque_check), native_phases=phases)


def summarize(rows):
    if not rows:
        return dict(completed_intervals=0)
    by_geom = {}
    for row in rows:
        for name, value in row['by_geom'].items():
            item = by_geom.setdefault(name, dict(normal_impulse=0., force_impulse=np.zeros(3), torque_impulse_y=0., contact_samples=0))
            item['normal_impulse'] += value['normal_impulse']; item['force_impulse'] += value['force_impulse']
            item['torque_impulse_y'] += value['torque_impulse_y']; item['contact_samples'] += value['contact_samples']
    for item in by_geom.values():
        item['force_impulse'] = item['force_impulse'].tolist()
    active = [row for row in rows if row['requested']['head_active']]
    return dict(completed_intervals=len(rows), parity_intervals=sum(row['reconstruction_parity'] for row in rows),
                max_q_abs_error=max(row['max_q_abs_error'] for row in rows), max_v_abs_error=max(row['max_v_abs_error'] for row in rows),
                active_head_intervals=len(active), active_head_tau_opposed_count=sum(row['actual_head_goal_tau_opposed'] for row in active),
                active_allocated_tau_opposed_count=sum(row['actual_allocated_tau_opposed'] for row in active),
                mean_nonfoot_normal_impulse_fraction=float(np.mean([row['nonfoot_normal_impulse_fraction'] for row in rows])),
                by_geom=by_geom, interpretation='Only the selected intervals; impulse totals are not whole-episode measurements. Non-parity intervals remain model diagnostics.')


def main():
    preparation_start = time.perf_counter()
    import gymnasium
    import mujoco
    from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry

    root = Path('benchmarks/weight_programming_sol61')
    output = root/'programmed_contact_wrench_audit_v1.json'
    stems = ('programmed_rotary_stance_v2_warm_endpoint_v1', 'programmed_rotary_stance_v3', 'programmed_rotary_stance_v4')
    weight_names = ('incidence', 'position_weights', 'jacobian_weights', 'point_origins', 'radii', 'frequencies', 'momentum_readout', 'constants')
    cases = []
    for name in stems:
        path = root/(name+'.npz')
        with np.load(path, allow_pickle=False) as saved:
            case = dict(name=name, observations=saved['public_observations'].copy(), actions=saved['actions'].copy(), final_raw=saved['final_raw17'].copy(),
                        weights={key:saved[key].astype(np.float32) for key in weight_names}, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            count = len(case['observations'])
            case['pressure'] = saved['pressure'].copy() if 'pressure' in saved.files else np.ones(count)
        if count < 12 or len(case['actions']) != count:
            raise ValueError('Source must retain aligned real observed-state/action arrays')
        case['selected'] = list(range(12))+[count//2, 2*count//3, 5*count//6, count-1]
        cases.append(case)
    env = gymnasium.make('HalfCheetah-v4'); model = env.unwrapped.model
    if (model.nq, model.nv, model.nu, model.na) != (9, 9, 6, 0) or env.unwrapped.frame_skip != 5 or abs(model.opt.timestep-.01) > 1e-14:
        raise ValueError('Unsupported public model/control interval')
    if int(model.opt.integrator) != int(mujoco.mjtIntegrator.mjINT_EULER):
        raise ValueError('Cached start-of-step contact/material-velocity audit requires native Euler')
    world_geoms = np.flatnonzero(np.asarray(model.geom_bodyid) == 0)
    if not np.all(np.asarray(model.geom_type)[world_geoms] == int(mujoco.mjtGeom.mjGEOM_PLANE)):
        raise ValueError('Root-x gauge requires translation-invariant world plane collisions')
    geometry = PlanarGeometry(model); data = mujoco.MjData(model)
    if not np.allclose(geometry.geom_rotation[world_geoms, :, 2], [0., 0., 1.], atol=1e-12, rtol=0):
        raise ValueError('Root-x gauge and vertical ground-force interpretation require horizontal world planes')
    report = dict(protocol='Offline public-state reconstruction of first12 and four time-selected late intervals from three saved pure policies. No policy rollout, reward test, model/weight modification or runtime actor query.',
                  budget_ms=250, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  sources={case['name']:dict(sha256=case['sha256'], recorded_decisions=len(case['observations']), selected_indices=case['selected']) for case in cases},
                  selection='First12 decisions plus floor(N/2),floor(2N/3),floor(5N/6),N-1, independent of reward; interleaved across policies and early/late intervals for bounded balanced coverage.',
                  reconstruction='Fresh scratch reset at each public raw17, rootx0 gauge; qpos[1:]=raw[:8],qvel=raw[8:], exact recorded FP32 command, zero warmstart, mj_forward then five native steps. No cached actual-evaluation state reused.',
                  parity_tolerance=dict(max_q_abs=1e-8, max_v_abs=1e-6),
                  force_convention='mj_contactForce contact-frame force acts on geom2; transform by frame.T, negate when body is geom1. Include every ground-contact body geom and contact couple; tau_y=(z-COMz)Fx-(x-COMx)Fz+couple_y.',
                  cache_convention='After each mj_step, contact/frame/position, native COM, root xpos and constraint forces all use the same preintegration cache. Advanced data.qpos is used only as the interval endpoint.',
                  model=dict(timestep=float(model.opt.timestep), integrator=int(model.opt.integrator), solver=int(model.opt.solver),
                             iterations=int(model.opt.iterations), tolerance=float(model.opt.tolerance), total_mass=geometry.total_mass,
                             geom_names=[model.geom(i).name for i in range(model.ngeom)], geom_friction=np.asarray(model.geom_friction).tolist(),
                             joint_names=[model.joint(i).name for i in range(model.njnt)], joint_limited=np.asarray(model.jnt_limited).tolist(), joint_ranges=np.asarray(model.jnt_range).tolist()),
                  preparation_after_top_level_imports_ms=(time.perf_counter()-preparation_start)*1000,
                  status='started', intervals=[])
    started = time.perf_counter(); deadline = started+.235
    try:
        for slot in (0, 12, 1, 13, 2, 14, 3, 15, 4, 5, 6, 7, 8, 9, 10, 11):
            for case in cases:
                if time.perf_counter() >= deadline:
                    raise TimeoutError('Finite diagnostic wall budget reached')
                report['intervals'].append(reconstruct(model, data, geometry, case, case['selected'][slot], deadline, mujoco))
        report['status'] = '48_reconstructed_intervals_complete'
    except TimeoutError as error:
        report['status'] = 'wall_budget_partial_audit'; report['stop_reason'] = str(error)
    finally:
        report['summary'] = {case['name']:summarize([row for row in report['intervals'] if row['policy']==case['name']]) for case in cases}
        report['calculation_ms'] = (time.perf_counter()-started)*1000
        report['within_250ms'] = bool(report['calculation_ms'] <= 250)
        report['limits'] = ['A finite-tolerance warmstart-free reconstruction can differ from the recorded continuation; failed parity forces are model diagnostics.',
                            'Even at next-state parity, a different solver force allocation in redundant contacts is not excluded by endpoint parity alone.',
                            'Euler integration can make discrete H/COM-momentum changes differ from summed cached contact impulses; those residuals are reported.',
                            'Requested foot forces are a motor-head design target, not independently applied external forces.',
                            'Joint-limit multipliers and J.T multipliers are reconstructed native constraints, not observed instrumentation.']
        output.write_text(json.dumps(report,indent=2)+'\n')
        env.close()
        print(json.dumps({key:value for key,value in report.items() if key not in ('intervals','model')},indent=2),flush=True)


if __name__ == '__main__':
    main()
