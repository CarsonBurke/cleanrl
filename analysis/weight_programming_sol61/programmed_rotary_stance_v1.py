"""A programmed trig/FK/contact-reflex policy; no runtime physics model.

Offline public constants compile seven orientation features into four capsule
endpoint centers/Jacobians and COM, plus exact joint-angle centroidal features.
The fixed head requests translation/spin wrench, allocates foot normals, and
uses Jacobian-transpose stance/swing forces plus the original air motor bias.
This is one mechanically specified architecture, without fitted parameters.
"""
from __future__ import annotations

import numpy as np


class ProgrammedRotaryStancePolicy:
    """Single public raw17 observation -> six physical FP32 motor commands.

    Import, load, and forward need NumPy and the NPZ only. Root x is a free
    gauge; no clock, simulator, geometry object, or mutable state is used.
    """
    array_names = ('incidence', 'position_weights', 'jacobian_weights',
                   'point_origins', 'foot_incidence', 'radii', 'frequencies',
                   'momentum_readout', 'inverse_gear', 'motor_A', 'motor_B',
                   'swing_acceleration_mass', 'constants')

    def __init__(self, artifact):
        with np.load(artifact, allow_pickle=False) as saved:
            if str(saved['format']) != 'programmed_rotary_stance_v1':
                raise ValueError('Unexpected programmed policy artifact')
            for name in self.array_names:
                value = saved[name].astype(np.float32, copy=True)
                value.setflags(write=False)
                setattr(self, name, value)
        expected = {'incidence': (7, 7), 'position_weights': (10, 14),
                    'jacobian_weights': (70, 14), 'point_origins': (5, 2),
                    'foot_incidence': (2, 7), 'radii': (2,),
                    'frequencies': (21, 6), 'momentum_readout': (43, 7),
                    'inverse_gear': (6,), 'motor_A': (6,), 'motor_B': (6,),
                    'swing_acceleration_mass': (2,), 'constants': (9,)}
        if any(getattr(self, key).shape != shape for key, shape in expected.items()):
            raise ValueError('Malformed fixed policy dimensions')

    def kinematics(self, raw17):
        """FP32 endpoint centers/COM and angular J; root x is zero gauge."""
        raw = np.asarray(raw17, dtype=np.float32)
        if raw.shape != (17,):
            raise ValueError('Expected one public raw17 observation')
        angles = self.incidence @ raw[1:8]
        feature = np.concatenate((np.cos(angles), np.sin(angles)))
        points = (self.position_weights @ feature).reshape(5, 2) + self.point_origins
        points[:, 1] += raw[0]
        jacobian = (self.jacobian_weights @ feature).reshape(5, 2, 7)
        velocity = jacobian @ raw[10:17] + raw[8:10]
        return points, jacobian, velocity

    def forward(self, raw17):
        raw = np.asarray(raw17, dtype=np.float32)
        points, center_j, center_v = self.kinematics(raw)
        # Lowest endpoint of each foot capsule. A fixed world-bottom radius
        # offset defines the gap, while material tangential velocity includes
        # omega x offset. Both endpoints use the same foot orientation.
        select = np.asarray([0 if points[0, 1] <= points[1, 1] else 1,
                             2 if points[2, 1] <= points[3, 1] else 3])
        foot = points[select].copy()
        foot[:, 1] -= self.radii
        material_j = center_j[select].copy()
        material_j[:, 0, :] -= self.radii[:, None] * self.foot_incidence
        foot_v = material_j @ raw[10:17] + raw[8:10]
        relative = foot - points[4]
        phases = self.frequencies @ raw[2:8]
        feature = np.empty(43, dtype=np.float32)
        feature[0] = 1
        feature[1::2], feature[2::2] = np.cos(phases), np.sin(phases)
        connection = feature @ self.momentum_readout
        momentum = connection @ raw[10:17]
        mass, gravity, target_v, target_h, period, swing_time, target_z, mu, lookahead = self.constants
        normal = mass * np.maximum(np.float32(0), gravity + np.float32(2) *
                                   (target_z - points[4, 1] - center_v[4, 1] * swing_time) / (swing_time * swing_time))
        horizontal = np.minimum(np.maximum(mass * (target_v - center_v[4, 0]) / period,
                                           -mu * normal), mu * normal)
        rho = horizontal / normal if normal > 0 else np.float32(0)
        target_tau = (target_h - momentum) / period
        levers = rho * relative[:, 1] - relative[:, 0]
        denominator = levers[0] - levers[1]
        # A nearly identical pair has no allocation authority. This fixed
        # arithmetic tolerance prevents division blowup without fabricating it.
        rear_fraction = ((target_tau / normal - levers[1]) / denominator
                         if normal > 0 and abs(denominator) > np.float32(1e-6)
                         else np.float32(.5))
        rear_fraction = np.minimum(np.maximum(rear_fraction, np.float32(0)), np.float32(1))
        band = self.radii + np.maximum(np.float32(0), -center_v[select, 1]) * lookahead
        beta = np.minimum(np.maximum((band - foot[:, 1]) / band, np.float32(0)), np.float32(1))
        fraction = np.asarray([rear_fraction, np.float32(1) - rear_fraction], dtype=np.float32)
        eligible = (fraction > 0).astype(np.float32)
        # Availability scales the realizable wrench; it is not renormalized
        # away. A zero-fraction near-ground leg still receives a lift command.
        normals = normal * fraction * beta
        ground_force = np.stack((rho * normals, normals), axis=1)
        target_x = -rho * target_z - target_tau / np.maximum(normal, mass * gravity)
        swing_height = (np.float32(1) - eligible) * np.float32(2) * self.radii
        target = np.stack((np.full(2, target_x, dtype=np.float32), swing_height), axis=1)
        swing_position = np.stack((relative[:, 0], foot[:, 1]), axis=1)
        swing_velocity = foot_v.copy()
        swing_velocity[:, 0] -= center_v[4, 0]
        swing_force = self.swing_acceleration_mass[:, None] * (target - swing_position - swing_velocity * swing_time)
        # Free-floating COM coordinates: ground generalized shape force uses
        # the relative-COM J, while maintaining shape during body angular
        # acceleration needs c_joint/I times the ACTUAL allocated torque.
        relative_j = material_j[:, :, 1:] - center_j[4, :, 1:]
        ground_torque = levers @ normals
        swing_weight = np.float32(1) - beta * eligible
        virtual_force = -ground_force + swing_weight[:, None] * swing_force
        joint_torque = relative_j.reshape(4, 6).T @ virtual_force.reshape(4)
        joint_torque += connection[1:] / connection[0] * ground_torque
        air_bias = self.motor_A * (raw[10] * raw[10]) + self.motor_B
        command = joint_torque * self.inverse_gear + air_bias
        return np.minimum(np.maximum(command, np.float32(-1)), np.float32(1))

    __call__ = forward


def compile_weights(model, geometry, source, centroidal):
    """Algebraic public-model compilation, never called by forward."""
    incidence = geometry.angular_jacobian[1:, 2:]
    foot_geoms = np.asarray([geometry.geom_names['bfoot'], geometry.geom_names['ffoot']])
    if not np.all(np.asarray(model.geom_type)[foot_geoms] == 3):
        raise ValueError('Expected native foot capsule geoms')
    geom_ids = np.repeat(foot_geoms, 2)
    local = np.zeros((4, 3))
    local[:, 2] = np.tile([-1., 1.], 2) * np.repeat(np.asarray(model.geom_size)[foot_geoms, 1], 2)
    endpoints = geometry.compile_geom_points(geom_ids, local)

    def offsets(points):
        result = np.zeros((len(points.offset), 7, 2))
        for row in range(len(result)):
            for term in range(points.offset.shape[1]):
                offset = points.offset[row, term]
                if not np.any(offset):
                    continue
                matches = np.flatnonzero(np.all(incidence == points.angle[row, term, 2:], axis=1))
                if len(matches) != 1:
                    raise ValueError('Unrecognized orientation prefix')
                c, s = np.cos(points.bias[row, term]), np.sin(points.bias[row, term])
                result[row, matches[0]] += [c * offset[0] + s * offset[2], -s * offset[0] + c * offset[2]]
        return result

    body_offsets = offsets(geometry._com_points)
    com_offsets = np.einsum('b,blc->lc', geometry.mass / geometry.total_mass, body_offsets)
    offset = np.concatenate((offsets(endpoints), com_offsets[None]))
    position = np.zeros((5, 2, 14))
    position[:, 0, :7], position[:, 0, 7:] = offset[:, :, 0], offset[:, :, 1]
    position[:, 1, :7], position[:, 1, 7:] = offset[:, :, 1], -offset[:, :, 0]
    jacobian = np.zeros((5, 2, 7, 14))
    jacobian[:, 0, :, :7] = np.einsum('pl,lj->pjl', offset[:, :, 1], incidence)
    jacobian[:, 0, :, 7:] = -np.einsum('pl,lj->pjl', offset[:, :, 0], incidence)
    jacobian[:, 1, :, :7] = -np.einsum('pl,lj->pjl', offset[:, :, 0], incidence)
    jacobian[:, 1, :, 7:] = -np.einsum('pl,lj->pjl', offset[:, :, 1], incidence)
    com_origin = np.einsum('b,bc->c', geometry.mass / geometry.total_mass, geometry._com_points.constant)
    origins = np.concatenate((endpoints.constant[:, [0, 2]], com_origin[None, [0, 2]]))
    with np.load(source, allow_pickle=False) as saved:
        shape, motor_a, motor_b = (saved[key].copy() for key in ('qshape', 'motor_A', 'motor_B'))
    with np.load(centroidal, allow_pickle=False) as saved:
        frequencies, readout = saved['frequencies'].copy(), saved['readout'].copy()
    q = np.r_[0., 0., 0., shape]
    center = geometry.total_com(q, order=0).position
    radii = np.linalg.norm(endpoints.evaluate(q, order=0).position[:, [0, 2]] - center[[0, 2]], axis=1).reshape(2, 2).max(axis=1)
    target_omega = 2 * np.pi / .3
    target_h = geometry.centroidal_connection(q)[2] * target_omega
    mu, period = .4, .3
    target_z = radii.mean() * (1 - mu * mu) / (1 + mu * mu)
    leg_mass = np.asarray([geometry.mass[2:5].sum(), geometry.mass[5:8].sum()])
    result = dict(format=np.asarray('programmed_rotary_stance_v1'), incidence=incidence,
                  position_weights=position.reshape(10, 14), jacobian_weights=jacobian.reshape(70, 14),
                  point_origins=origins, foot_incidence=geometry.angular_jacobian[[4, 7], 2:],
                  radii=np.asarray(model.geom_size)[foot_geoms, 0], frequencies=frequencies,
                  momentum_readout=readout, inverse_gear=1 / np.asarray(model.actuator_gear)[:, 0],
                  motor_A=motor_a, motor_B=motor_b, swing_acceleration_mass=2 * leg_mass / (.5 * period)**2,
                  constants=np.asarray([geometry.total_mass, -model.opt.gravity[2], 22.31043855945458, target_h,
                                        period, .5 * period, target_z, mu, .05]),
                  qshape=shape, spoke_radii=radii, leg_mass=leg_mass, target_omega=np.asarray(target_omega),
                  endpoint_geom_ids=geom_ids, endpoint_geom_local=local)
    return result, endpoints


def main():
    import hashlib
    import json
    from pathlib import Path
    import time
    import gymnasium
    import mujoco
    from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry

    root = Path('benchmarks/weight_programming_sol61')
    output = root / 'programmed_rotary_stance_v1.json'
    artifact = output.with_suffix('.npz')
    source = root / 'native_spoke_replay_v2.npz'
    centroidal = root / 'programmed_centroidal_features_v1.npz'
    report = dict(protocol='One actual HalfCheetah-v4 reset seed1, complete1000-decision horizon if the250ms budget permits; exploratory only.',
                  budget_ms=250, seed=1, status='started', learned_parameters=0,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  centroidal_sha256=hashlib.sha256(centroidal.read_bytes()).hexdigest(),
                  prediction='The fixed wrench head may launch from reset; contact allocation and motor saturation can prevent sustained translation/spin. No performance success is assumed.',
                  conventions=dict(height='Lowest endpoint center z minus capsule radius, relative to native ground plane.',
                                   proximity_J='Center Jz is the geometric gap derivative.',
                                   force_and_tangential_velocity_J='World-bottom material point: Jx=centerJx-radius*foot angular incidence; Jz=centerJz.',
                                   wrench_lever='World-bottom material point relative to trueCOM; positive+y torque=rz*Fx-rx*Fz.',
                                   actuator_torque='Global six-joint COM-relative J: -sum(Jfoot-Jcom).T Fground+(c_joint/I)*actual_ground_torque; swing separately uses +(Jfoot-Jcom).T Fvirtual. Total Nm divided by physical gear.',
                                   ground_normal='Fn_i=Fz*f_i*beta_i; fractions sum1, no availability renormalization and no second beta multiplication.',
                                   swing='Eligibility=f_i>0; height target0 if eligible and2radius otherwise, swing weight1-beta_i*eligibility. x target=-rho*target_z-tau_target/max(Fz,m*g).'),
                  runtime='Public raw17 plus fixedNPZ/NumPy trig, matrix multiplication, arithmetic, piecewise activations, and physical motor clips only; no model, optimizer, lookahead simulation, neural asset, or clock.')
    states, actions, rewards, run_rewards, control_rewards, timings = [], [], [], [], [], []
    env = None
    before = time.perf_counter()
    deadline = before + .245
    try:
        env = gymnasium.make('HalfCheetah-v4')
        model = env.unwrapped.model
        geometry = PlanarGeometry(model)
        weights, endpoints = compile_weights(model, geometry, source, centroidal)
        np.savez_compressed(artifact, **weights)
        policy = ProgrammedRotaryStancePolicy(artifact)
        scratch = mujoco.MjData(model)
        validation = dict(center_position=0., angular_jacobian=0., com_position=0., com_jacobian=0., momentum=0., material_jacobian=0.)
        for q in (np.zeros(9), np.r_[0., .1, .4, weights['qshape']], np.r_[0., -.1, -.7, weights['qshape'] + [.1, -.03, .02, -.05, .04, -.01]]):
            scratch.qpos[:] = q
            scratch.qvel[:] = np.linspace(-1., 2., 9)
            mujoco.mj_forward(model, scratch)
            raw = np.r_[q[1:], scratch.qvel]
            points, jac, _ = policy.kinematics(raw)
            for index, (gid, local) in enumerate(zip(weights['endpoint_geom_ids'], weights['endpoint_geom_local'])):
                native = scratch.geom_xpos[gid] + scratch.geom_xmat[gid].reshape(3, 3) @ local
                native_j = np.zeros((3, 9))
                mujoco.mj_jac(model, scratch, native_j, None, native, int(model.geom_bodyid[gid]))
                validation['center_position'] = max(validation['center_position'], float(abs(points[index] - native[[0, 2]]).max()))
                validation['angular_jacobian'] = max(validation['angular_jacobian'], float(abs(jac[index] - native_j[[0, 2], 2:]).max()))
                bottom = native.copy(); bottom[2] -= policy.radii[index // 2]
                mujoco.mj_jac(model, scratch, native_j, None, bottom, int(model.geom_bodyid[gid]))
                compiled_j = jac[index].copy()
                compiled_j[0] -= policy.radii[index // 2] * policy.foot_incidence[index // 2]
                validation['material_jacobian'] = max(validation['material_jacobian'], float(abs(compiled_j - native_j[[0, 2], 2:]).max()))
            com_j = np.zeros((3, 9))
            for body in range(1, model.nbody):
                body_j = np.zeros((3, 9))
                mujoco.mj_jacBodyCom(model, scratch, body_j, None, body)
                com_j += model.body_mass[body] / geometry.total_mass * body_j
            validation['com_position'] = max(validation['com_position'], float(abs(points[4] - scratch.subtree_com[1, [0, 2]]).max()))
            validation['com_jacobian'] = max(validation['com_jacobian'], float(abs(jac[4] - com_j[[0, 2], 2:]).max()))
            phases = policy.frequencies @ raw[2:8].astype(np.float32)
            features = np.empty(43, dtype=np.float32); features[0] = 1
            features[1::2], features[2::2] = np.cos(phases), np.sin(phases)
            h = (features @ policy.momentum_readout) @ raw[10:17].astype(np.float32)
            expected_h = geometry.centroidal_connection(q) @ scratch.qvel
            validation['momentum'] = max(validation['momentum'], float(abs(h - expected_h)))
        report['compiled_FP32_native_max_errors'] = validation
        if max(validation.values()) > 2e-5:
            raise ValueError('Fixed geometry failed the predeclared2e-5 native parity check')
        report['architecture'] = dict(orientation_frequencies=7, joint_relative_frequencies=21,
                                    deployed_scalar_entries=sum(getattr(policy, name).size for name in policy.array_names),
                                    fixed_weight_nonzero_entries=sum(np.count_nonzero(getattr(policy, name)) for name in policy.array_names),
                                    qshape=weights['qshape'].tolist(), spoke_radii=weights['spoke_radii'].tolist(),
                                    target_z=float(policy.constants[6]), target_H=float(policy.constants[3]),
                                    target_omega=float(weights['target_omega']), leg_mass=weights['leg_mass'].tolist())
        raw, _ = env.reset(seed=1)
        report['initial_raw17'] = raw.tolist()
        rollout_start = time.perf_counter()
        for tick in range(1000):
            if time.perf_counter() >= deadline:
                report['status'] = 'wall_budget_partial_episode'
                break
            states.append(raw.copy())
            start = time.perf_counter_ns()
            action = policy(raw)
            timings.append((time.perf_counter_ns() - start) / 1000)
            if not np.isfinite(action).all():
                report['status'] = 'nonfinite_action'
                states.pop()
                break
            raw, reward, terminated, truncated, info = env.step(action)
            actions.append(action); rewards.append(float(reward))
            run_rewards.append(float(info['reward_run'])); control_rewards.append(float(info['reward_ctrl']))
            if terminated or (truncated and tick != 999):
                report['status'] = 'early_environment_end'
                break
        else:
            report['status'] = 'actual1000_decision_reset_completed'
        report['rollout_ms'] = (time.perf_counter() - rollout_start) * 1000
        report['final'] = dict(decisions=len(rewards), final_raw17=raw.tolist(),
                               late_mean_reward=float(np.mean(rewards[-120:])) if rewards else None,
                               late_mean_run_reward=float(np.mean(run_rewards[-120:])) if rewards else None,
                               total_turns=float((raw[1] - report['initial_raw17'][1]) / (2 * np.pi)),
                               motor_saturation_fraction=float(np.mean(abs(np.asarray(actions)) >= 1 - 1e-7)) if actions else None)
        if len(rewards) == 1000 and report['status'] == 'actual1000_decision_reset_completed':
            report['episodic_return'] = float(sum(rewards))
            report['episode_run_reward'] = float(sum(run_rewards))
            report['episode_control_reward'] = float(sum(control_rewards))
        else:
            report['partial_accumulated_reward'] = float(sum(rewards))
        report['inference'] = dict(calls=len(timings), median_us=float(np.median(timings)) if timings else None,
                                   p95_us=float(np.percentile(timings, 95)) if timings else None,
                                   scope='CPU fixed NumPy policy only; no native model, environment step, artifact IO, or offline compilation.')
        report['final_raw17'] = raw.tolist()
    finally:
        report['calculation_and_rollout_ms'] = (time.perf_counter() - before) * 1000
        if 'weights' in locals():
            np.savez_compressed(artifact, **weights, public_observations=np.asarray(states), actions=np.asarray(actions),
                                rewards=np.asarray(rewards), run_rewards=np.asarray(run_rewards),
                                control_rewards=np.asarray(control_rewards), inference_us=np.asarray(timings),
                                final_raw17=np.asarray(raw) if 'raw' in locals() else np.empty(0))
            report['artifact_sha256'] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        report['wall_through_artifact_ms'] = (time.perf_counter() - before) * 1000
        output.write_text(json.dumps(report, indent=2) + '\n')
        if env is not None:
            env.close()
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
