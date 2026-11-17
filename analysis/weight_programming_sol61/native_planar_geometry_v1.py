"""Exact batched HalfCheetah planar geometry from public MuJoCo constants.

Positions are sums of rotated rigid offsets, so first/second derivatives are
analytic. No simulator, contact solve, learned model, or optimization occurs in
the geometry API. Unsupported joint/anchor/frame structures raise explicitly.
The optional CLI performs a bounded fixed-state native validation only.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np


@dataclass(frozen=True)
class Kinematics:
    position: np.ndarray
    jacobian: np.ndarray | None
    hessian: np.ndarray | None


@dataclass(frozen=True)
class PointVelocity:
    velocity: np.ndarray
    configuration_jacobian: np.ndarray
    velocity_jacobian: np.ndarray


def quaternion_matrix(quaternion):
    """MuJoCo wxyz quaternion to local-to-parent rotation, without simulation."""
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape[-1] != 4 or not np.allclose(np.square(quaternion).sum(-1), 1., atol=1e-12, rtol=0):
        raise ValueError('Expected normalized wxyz quaternions')
    w, x, y, z = np.moveaxis(quaternion, -1, 0)
    rows = ((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)),
            (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)),
            (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))
    return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)


class PlanarPoints:
    """Precompiled body-local material points, with all q batch axes preserved.

    evaluate(q) returns shapes (..., points, xyz), (..., points, xyz, 9),
    and (..., points, xyz, 9, 9). order0/1 skip unnecessary derivatives.
    velocity(q,v) returns Jv, d(Jv)/dq, and d(Jv)/dv=J in the same point order.
    """
    def __init__(self, geometry, bodies, local_points):
        self.geometry = geometry
        self.body_ids = bodies.copy()
        self.local_points = local_points.copy()
        count = len(bodies)
        terms = max(len(geometry.chains[body]) for body in bodies)
        self.offset = np.zeros((count, terms, 3))
        self.angle = np.zeros((count, terms, 9))
        self.bias = np.zeros((count, terms))
        self.constant = np.zeros((count, 3))
        self.translation = np.zeros((count, 3, 9))
        for row, (body, local) in enumerate(zip(bodies, local_points)):
            if body == 0:
                self.constant[row] = local
                continue
            self.constant[row] = geometry.root_offset
            self.translation[row, 0, 0] = 1.
            self.translation[row, 2, 1] = 1.
            cursor = 0
            for child in geometry.chains[body][1:]:
                parent = geometry.parents[child]
                self.offset[row, cursor] = geometry.body_pos[child]
                self.angle[row, cursor] = geometry.angular_jacobian[parent]
                self.bias[row, cursor] = geometry.angle_bias[parent]
                cursor += 1
            self.offset[row, cursor] = local
            self.angle[row, cursor] = geometry.angular_jacobian[body]
            self.bias[row, cursor] = geometry.angle_bias[body]
        self.angle_outer = self.angle[..., :, None] * self.angle[..., None, :]

    def evaluate(self, q, order=2):
        q = self.geometry.configuration(q)
        if order not in (0, 1, 2):
            raise ValueError('Derivative order must be0,1,or2')
        angles = np.einsum('...d,ktd->...kt', q, self.angle) + self.bias
        sine, cosine = np.sin(angles), np.cos(angles)
        x = cosine*self.offset[..., 0] + sine*self.offset[..., 2]
        z = -sine*self.offset[..., 0] + cosine*self.offset[..., 2]
        y = np.broadcast_to(self.offset[..., 1], x.shape)
        rotated = np.stack((x, y, z), axis=-1)
        position = self.constant + np.einsum('...d,kcd->...kc', q, self.translation) + rotated.sum(-2)
        jacobian = hessian = None
        if order:
            first = np.stack((z, np.zeros_like(y), -x), axis=-1)
            jacobian = self.translation + np.einsum('...ktc,ktd->...kcd', first, self.angle)
        if order == 2:
            second = np.stack((-x, np.zeros_like(y), -z), axis=-1)
            hessian = np.einsum('...ktc,ktij->...kcij', second, self.angle_outer)
        return Kinematics(position, jacobian, hessian)

    def velocity(self, q, v):
        q = self.geometry.configuration(q)
        v = np.asarray(v, dtype=np.float64)
        if v.shape != q.shape:
            raise ValueError('q and v must have identical batch shapes ending in9')
        point = self.evaluate(q, order=2)
        return PointVelocity(np.einsum('...kci,...i->...kc', point.jacobian, v),
                             np.einsum('...kcij,...j->...kci', point.hessian, v), point.jacobian)


class PlanarGeometry:
    """Exact9-coordinate HalfCheetah FK, derivatives, mass, and COM momentum.

    q/v order: rootx,rootz,rootpitch,bthigh,bshin,bfoot,fthigh,fshin,ffoot.
    Outputs use world xyz, so their y derivatives vanish. Body arrays include
    world at index0, matching model/data body indexing. Positive pitch follows
    MuJoCo's right-handed+y rotation: (x,z)->(cos*x+sin*z,-sin*x+cos*z).
    """
    def __init__(self, model):
        def require(condition, message):
            if not condition:
                raise ValueError('Unsupported HalfCheetah structure: ' + message)

        require((model.nq, model.nv, model.njnt, model.nbody) == (9, 9, 9, 8), 'expected9 scalar joints and8 bodies')
        self.parents = np.asarray(model.body_parentid).copy()
        require(np.array_equal(self.parents, [0, 0, 1, 2, 3, 1, 5, 6]), 'expected torso and two serial3-joint legs')
        require(np.array_equal(model.jnt_type, [2, 2, 3, 3, 3, 3, 3, 3, 3]), 'expected x/z slides followed by+y hinges')
        require(np.array_equal(model.jnt_bodyid, [1, 1, 1, 2, 3, 4, 5, 6, 7]), 'unexpected joint/body assignment')
        require(np.array_equal(model.jnt_qposadr, np.arange(9)) and np.array_equal(model.jnt_dofadr, np.arange(9)), 'qpos/qvel must share scalar joint order')
        expected_axes = np.zeros((9, 3)); expected_axes[0, 0] = expected_axes[1, 2] = 1.; expected_axes[2:, 1] = 1.
        require(np.allclose(model.jnt_axis, expected_axes, atol=1e-12, rtol=0), 'axes must be+x,+z,then+y')
        require(np.allclose(model.jnt_pos, 0., atol=1e-12, rtol=0), 'nonzero hinge anchors are not implemented')
        self.body_pos = np.asarray(model.body_pos).copy()
        require(np.allclose(self.body_pos[:, 1], 0., atol=1e-12, rtol=0), 'body offsets must lie in the xz plane')
        require(np.allclose(self.body_pos[0], 0., atol=1e-12, rtol=0), 'world origin must be zero')
        rotations = quaternion_matrix(model.body_quat)
        require(np.allclose(rotations[:2], np.eye(3), atol=1e-12, rtol=0), 'world/torso fixed orientations must be identity so root slides remain world x/z')
        require(np.allclose(rotations[:, :, 1], [0., 1., 0.], atol=1e-12, rtol=0), 'fixed body rotations must preserve+y')
        require(np.allclose(model.body_ipos[:, 1], 0., atol=1e-12, rtol=0), 'body COM offsets must lie in the xz plane')
        require(np.all(np.isfinite(model.qpos0)), 'nonfinite joint reference positions')
        self.qpos0 = np.asarray(model.qpos0).copy()
        self.mass = np.asarray(model.body_mass).copy()
        require(self.mass[0] == 0 and np.all(self.mass[1:] > 0), 'world must be massless and physical bodies must have positive mass')
        self.total_mass = float(self.mass.sum())
        self.armature = np.asarray(model.dof_armature).copy()
        require(np.all(np.isfinite(self.armature)) and np.all(self.armature >= 0), 'invalid scalar armatures')
        # Principal inertias can have an arbitrary body_iquat. Only the actual
        # body-frame y/y component enters a planar angular-velocity energy.
        inertial_rotation = quaternion_matrix(model.body_iquat)
        self.inertia_yy = np.einsum('bi,bi->b', inertial_rotation[:, 1, :]**2, np.asarray(model.body_inertia))
        fixed_angle = np.arctan2(rotations[:, 0, 2], rotations[:, 0, 0])
        self.angular_jacobian = np.zeros((8, 9))
        self.angle_bias = np.zeros(8)
        self.chains = [()] * 8
        for body in range(1, 8):
            parent = self.parents[body]
            self.chains[body] = self.chains[parent] + (body,)
            self.angular_jacobian[body] = self.angular_jacobian[parent]
            self.angle_bias[body] = self.angle_bias[parent] + fixed_angle[body]
            joint = 2 if body == 1 else int(model.body_jntadr[body])
            self.angular_jacobian[body, joint] += 1.
            self.angle_bias[body] -= self.qpos0[joint]
        self.root_offset = self.body_pos[1].copy() - np.array([self.qpos0[0], 0., self.qpos0[1]])
        self.body_names = {model.body(i).name: i for i in range(8)}
        self.geom_names = {model.geom(i).name: i for i in range(model.ngeom)}
        self.geom_body = np.asarray(model.geom_bodyid).copy()
        self.geom_pos = np.asarray(model.geom_pos).copy()
        self.geom_rotation = quaternion_matrix(model.geom_quat)
        self._com_points = self.compile_points(np.arange(8), model.body_ipos)
        self._rotational_mass = np.einsum('b,bi,bj->ij', self.inertia_yy, self.angular_jacobian, self.angular_jacobian)
        self.assumptions = [
            'Exactly9 scalar qpos/qvel coordinates; root world+x/world+z slides, followed by+y hinges.',
            'Exact torso/two serial3-link-leg tree; no free/ball joints or additional articulated bodies.',
            'Zero joint anchors; nonzero anchors raise rather than being approximated.',
            'Identity fixed world/torso orientations; remaining fixed body orientations preserve+y.',
            'Body origin and COM offsets lie in xz; arbitrary body-local material-point y is supported.',
            'Actual model masses, inertial-frame rotations, principal inertias, qpos0, and scalar armatures are retained.',
            'mass_matrix includes model.dof_armature by default; centroidal_connection is physical body momentum, excluding armature.',
        ]

    @staticmethod
    def configuration(q):
        q = np.asarray(q, dtype=np.float64)
        if q.ndim < 1 or q.shape[-1] != 9:
            raise ValueError('q must have a final coordinate axis of length9')
        return q

    @staticmethod
    def _indices(values, names, upper):
        values = np.atleast_1d(values)
        result = np.asarray([names[value] if isinstance(value, (str, np.str_)) else int(value) for value in values], dtype=int)
        if not len(result) or np.any(result < 0) or np.any(result >= upper):
            raise ValueError('Invalid or empty point owner indices')
        return result

    @staticmethod
    def _points(indices, local_points):
        local = np.asarray(local_points, dtype=np.float64)
        if local.ndim == 1 and local.shape == (3,):
            local = np.broadcast_to(local, (len(indices), 3)).copy()
        if local.ndim != 2 or local.shape[1] != 3:
            raise ValueError('Local points must have shape(points,3)')
        if len(indices) == 1 and len(local) > 1:
            indices = np.repeat(indices, len(local))
        if len(indices) != len(local) or not np.isfinite(local).all():
            raise ValueError('Point owner/local-coordinate counts differ or coordinates are nonfinite')
        return indices, local

    def compile_points(self, body_ids, local_points):
        bodies = self._indices(body_ids, self.body_names, 8)
        bodies, local = self._points(bodies, local_points)
        return PlanarPoints(self, bodies, local)

    def compile_geom_points(self, geom_ids, geom_local_points):
        geoms = self._indices(geom_ids, self.geom_names, len(self.geom_body))
        geoms, local = self._points(geoms, geom_local_points)
        body_local = self.geom_pos[geoms] + np.einsum('kij,kj->ki', self.geom_rotation[geoms], local)
        return self.compile_points(self.geom_body[geoms], body_local)

    def material_points(self, q, body_ids, local_points, order=2):
        return self.compile_points(body_ids, local_points).evaluate(q, order)

    def body_coms(self, q, order=2):
        return self._com_points.evaluate(q, order)

    def total_com(self, q, order=2):
        body = self.body_coms(q, order)
        weights = self.mass / self.total_mass
        return Kinematics(np.einsum('b,...bc->...c', weights, body.position),
                          None if body.jacobian is None else np.einsum('b,...bci->...ci', weights, body.jacobian),
                          None if body.hessian is None else np.einsum('b,...bcij->...cij', weights, body.hessian))

    def mass_matrix(self, q, include_armature=True):
        jac = self.body_coms(q, order=1).jacobian
        mass = np.einsum('b,...bci,...bcj->...ij', self.mass, jac, jac) + self._rotational_mass
        if include_armature:
            mass = mass + np.diag(self.armature)
        return mass

    def centroidal_connection(self, q):
        body = self.body_coms(q, order=1)
        com = np.einsum('b,...bc->...c', self.mass/self.total_mass, body.position)
        relative = body.position - com[..., None, :]
        orbital = relative[..., 2, None]*body.jacobian[..., 0, :] - relative[..., 0, None]*body.jacobian[..., 2, :]
        return np.einsum('b,bi->i', self.inertia_yy, self.angular_jacobian) + np.einsum('b,...bi->...i', self.mass, orbital)


def validate(output, budget_ms=250.):
    """Five fixed cycle states plus one deterministic perturbation; no rollout."""
    import gymnasium
    import mujoco

    if not 0 < budget_ms <= 250:
        raise ValueError('Native validation budget must lie in(0,250]ms')
    root = Path('benchmarks/weight_programming_sol61')
    source = root/'native_gravity_cadence_v1.json'
    cycle = json.loads(source.read_text())['audits'][0]
    q, v = np.asarray(cycle['q']), np.asarray(cycle['v'])
    indices = np.unique(np.linspace(0, len(q)-2, 5, dtype=int))
    configurations, velocities = q[indices], v[indices]
    perturbation = np.array([.013, -.007, .021, -.017, .009, .012, -.015, .008, -.011])
    configurations = np.vstack((configurations, configurations[0]+perturbation))
    velocities = np.vstack((velocities, velocities[0]+np.array([.2, -.1, .05, .1, -.2, .15, -.05, .12, -.08])))
    env = gymnasium.make('HalfCheetah-v4'); model, data = env.unwrapped.model, env.unwrapped.data
    before = time.perf_counter()
    report = dict(protocol='bounded deterministic native geometry validation on existing cycle states and one fixed perturbation; no benchmark or heldout evidence',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  cycle_label=cycle.get('label'), source_cycle_indices=indices.tolist(), states=len(configurations),
                  budget_ms=budget_ms, status='started', errors={})
    try:
        geometry = PlanarGeometry(model)
        report['validated_assumptions'] = geometry.assumptions
        report['inertia_yy_body_frame'] = geometry.inertia_yy.tolist()
        report['mass_matrix_armature_diagonal'] = geometry.armature.tolist()
        # Material capsule endpoints from public geom coordinates plus a
        # torso-local point with nonzero y to check that its derivatives vanish.
        geoms = [model.geom(name).id for name in ('bfoot', 'ffoot')]
        geom_points = geometry.compile_geom_points(geoms, np.array([[0., 0., model.geom_size[i, 1]] for i in geoms]))
        bodies = np.r_[geom_points.body_ids, 1]
        locals_ = np.vstack((geom_points.local_points, [.11, .023, -.071]))
        points = geometry.compile_points(bodies, locals_)
        tick = time.perf_counter()
        body = geometry.body_coms(configurations, order=2)
        com = geometry.total_com(configurations, order=2)
        material = points.evaluate(configurations, order=2)
        point_velocity = points.velocity(configurations, velocities)
        mass = geometry.mass_matrix(configurations)
        connection = geometry.centroidal_connection(configurations)
        report['batched_algebra_ms'] = (time.perf_counter()-tick)*1000
        errors = {name:0. for name in ('body_com_position','body_com_jacobian','total_com_position','total_com_jacobian',
                                      'material_position','material_jacobian','mass_matrix','centroidal_angular_momentum',
                                      'centroidal_connection_from_root_mass_rows','material_velocity',
                                      'material_hessian_directional','body_com_hessian_directional','total_com_hessian_directional',
                                      'material_velocity_configuration_derivative_directional')}
        direction = np.array([.17, -.11, .23, -.19, .13, .29, -.07, .31, -.37])
        direction /= np.linalg.norm(direction); epsilon = 1e-6
        jac = np.empty((3, 9)); angular = np.empty((3, 9)); dense = np.empty((9, 9))

        def native(qrow, vrow):
            data.qpos[:], data.qvel[:] = qrow, vrow
            mujoco.mj_forward(model, data)
            mujoco.mj_subtreeVel(model, data)
            body_jac = np.zeros((8, 3, 9))
            for owner in range(1, 8):
                mujoco.mj_jac(model, data, jac, angular, data.xipos[owner], owner)
                body_jac[owner] = jac
            point_position, point_jac = [], []
            for owner, local in zip(bodies, locals_):
                position = data.xpos[owner] + data.xmat[owner].reshape(3, 3)@local
                mujoco.mj_jac(model, data, jac, None, position, int(owner))
                point_position.append(position); point_jac.append(jac.copy())
            mujoco.mj_jacSubtreeCom(model, data, jac, 1)
            return data.xipos.copy(), body_jac, data.subtree_com[1].copy(), jac.copy(), np.asarray(point_position), np.asarray(point_jac)

        def include(name, difference):
            errors[name] = max(errors[name], float(np.max(np.abs(difference))))

        checked = 0
        for index, (qrow, vrow) in enumerate(zip(configurations, velocities)):
            if (time.perf_counter()-before)*1000 > budget_ms:
                report['status'] = 'native_budget_exhausted'; break
            bp, bj, cp, cj, pp, pj = native(qrow, vrow)
            include('body_com_position', body.position[index]-bp)
            include('body_com_jacobian', body.jacobian[index]-bj)
            include('total_com_position', com.position[index]-cp)
            include('total_com_jacobian', com.jacobian[index]-cj)
            include('material_position', material.position[index]-pp)
            include('material_jacobian', material.jacobian[index]-pj)
            include('material_velocity', point_velocity.velocity[index]-np.einsum('kci,i->kc', pj, vrow))
            mujoco.mj_fullM(model, dense, data.qM)
            include('mass_matrix', mass[index]-dense)
            include('centroidal_angular_momentum', connection[index]@vrow-data.subtree_angmom[1, 1])
            offset = data.subtree_com[1]-data.xpos[1]
            include('centroidal_connection_from_root_mass_rows', connection[index]-(dense[2]-offset[2]*dense[0]+offset[0]*dense[1]))
            plus = native(qrow+epsilon*direction, vrow)
            minus = native(qrow-epsilon*direction, vrow)
            include('material_hessian_directional', np.einsum('kcij,j->kci', material.hessian[index], direction)-(plus[5]-minus[5])/(2*epsilon))
            include('body_com_hessian_directional', np.einsum('bcij,j->bci', body.hessian[index], direction)-(plus[1]-minus[1])/(2*epsilon))
            include('total_com_hessian_directional', np.einsum('cij,j->ci', com.hessian[index], direction)-(plus[3]-minus[3])/(2*epsilon))
            include('material_velocity_configuration_derivative_directional',
                    np.einsum('kci,i->kc', point_velocity.configuration_jacobian[index], direction)-np.einsum('kci,i->kc', (plus[5]-minus[5])/(2*epsilon), vrow))
            checked += 1
        else:
            report['status'] = 'validated'
        report.update(errors=errors, states_checked=checked, finite_difference_epsilon=epsilon,
                      configuration_shape=list(configurations.shape), material_points=len(bodies),
                      native_ms=(time.perf_counter()-before)*1000)
        report['passed'] = report['status']=='validated' and all(value < (2e-6 if 'directional' in name else 1e-9) for name, value in errors.items())
    finally:
        report['native_ms'] = (time.perf_counter()-before)*1000
        Path(output).write_text(json.dumps(report, indent=2)+'\n'); env.close()
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--budget-ms', type=float, default=250.)
    arguments = parser.parse_args()
    validate(arguments.output, arguments.budget_ms)
