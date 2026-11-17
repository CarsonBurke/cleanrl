"""Programmed stance-aligned positive-work activation; private C99 kernel.

The corrected v2 wrench/swing/air head is unchanged. A rank-one D-metric
activation adds only internal motor torque along the actuated stance direction.
Its requested instantaneous power is positive; clipped held-interval work is
measured independently. No optimizer, model, clock, or observer is in forward.
"""
from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path

import numpy as np


WEIGHT_NAMES = ('incidence', 'position_weights', 'jacobian_weights',
                'point_origins', 'foot_incidence', 'radii', 'frequencies',
                'momentum_readout', 'inverse_gear', 'motor_A', 'motor_B',
                'swing_acceleration_mass', 'constants', 'native_damping', 'pump_constants')
WEIGHT_SHAPES = ((7, 7), (10, 14), (70, 14), (5, 2), (2, 7), (2,),
                 (21, 6), (43, 7), (6,), (6,), (6,), (2,), (9,), (6,), (2,))

DIAGNOSTIC_NAMES = ('requested_pump_power', 'useful_energy', 'gamma', 'H', 'I',
                    'Vcom_x', 'Vcom_z', 'Zcom', 'rear_fraction', 'front_fraction',
                    'rear_beta', 'front_beta', 'rear_pump_power', 'front_pump_power',
                    *(f'pump_torque_{i}' for i in range(6)),
                    *(f'clipped_baseline_motor_u_{i}' for i in range(6)),
                    'rear_rank_denominator', 'front_rank_denominator',
                    'rear_rank_valid', 'front_rank_valid', 'rear_b_dot_v', 'front_b_dot_v',
                    'projected_damping_power', 'available_halfwave_power', 'native_damping_power')


def load_weights(artifact):
    with np.load(artifact, allow_pickle=False) as saved:
        if str(saved['format']) != 'programmed_rotary_stance_v3':
            raise ValueError('Unexpected programmed policy artifact')
        weights = {name: np.ascontiguousarray(saved[name], dtype=np.float32)
                   for name in WEIGHT_NAMES}
    for name, shape in zip(WEIGHT_NAMES, WEIGHT_SHAPES):
        if weights[name].shape != shape or not np.isfinite(weights[name]).all():
            raise ValueError('Malformed fixed weight: ' + name)
    if np.any(weights['native_damping'] <= 0) or weights['pump_constants'][0] <= 0:
        raise ValueError('Positive native damping and energy goal are required')
    return weights


def weight_digest(weights):
    digest = hashlib.sha256()
    for name in WEIGHT_NAMES:
        digest.update(name.encode('ascii'))
        digest.update(np.ascontiguousarray(weights[name], dtype='<f4').tobytes())
    return digest.hexdigest()


class NumPyRotaryStancePolicy:
    """Independent fixed-weight FP32 NumPy reference for the compiled graph."""
    def __init__(self, artifact):
        for name, value in load_weights(artifact).items():
            setattr(self, name, value)
        self.diagnostics = np.empty(len(DIAGNOSTIC_NAMES), dtype=np.float32)

    def forward(self, raw17):
        raw = np.asarray(raw17, dtype=np.float32)
        if raw.shape != (17,):
            raise ValueError('Expected one public raw17 observation')
        angles = self.incidence @ raw[1:8]
        feature = np.concatenate((np.cos(angles), np.sin(angles)))
        position = (self.position_weights @ feature).reshape(5, 2) + self.point_origins
        position[:, 1] += raw[0]
        jacobian = (self.jacobian_weights @ feature).reshape(5, 2, 7)
        velocity = jacobian @ raw[10:17] + raw[8:10]
        select = np.asarray([0 if position[0, 1] <= position[1, 1] else 1,
                             2 if position[2, 1] <= position[3, 1] else 3])
        foot = position[select].copy(); foot[:, 1] -= self.radii
        material_j = jacobian[select].copy()
        material_j[:, 0, :] -= self.radii[:, None] * self.foot_incidence
        foot_v = material_j @ raw[10:17] + raw[8:10]
        relative = foot - position[4]
        phases = self.frequencies @ raw[2:8]
        hfeature = np.empty(43, dtype=np.float32); hfeature[0] = 1
        hfeature[1::2], hfeature[2::2] = np.cos(phases), np.sin(phases)
        connection = hfeature @ self.momentum_readout
        momentum = connection @ raw[10:17]
        mass, gravity, target_v, target_h, period, swing_time, target_z, mu, lookahead = self.constants
        normal = mass * np.maximum(np.float32(0), gravity + np.float32(2) *
                                   (target_z-position[4, 1]-velocity[4, 1]*swing_time)/(swing_time*swing_time))
        horizontal = np.minimum(np.maximum(mass*(target_v-velocity[4, 0])/period, -mu*normal), mu*normal)
        rho = horizontal/normal if normal > 0 else np.float32(0)
        target_tau = (target_h-momentum)/period
        lever = rho*relative[:, 1]-relative[:, 0]
        denominator = lever[0]-lever[1]
        rear = ((target_tau/normal-lever[1])/denominator
                if normal > 0 and abs(denominator) > np.float32(1e-6) else np.float32(.5))
        rear = np.minimum(np.maximum(rear, np.float32(0)), np.float32(1))
        band = self.radii + np.maximum(np.float32(0), -velocity[select, 1])*lookahead
        beta = np.minimum(np.maximum((band-foot[:, 1])/band, np.float32(0)), np.float32(1))
        fraction = np.asarray([rear, np.float32(1)-rear], dtype=np.float32)
        eligible = (fraction > 0).astype(np.float32)
        normals = normal*fraction*beta
        ground_force = np.stack((rho*normals, normals), axis=1)
        target_x = -rho*target_z-target_tau/np.maximum(normal, mass*gravity)
        target_height = (np.float32(1)-eligible)*np.float32(2)*self.radii
        target = np.stack((np.full(2, target_x, dtype=np.float32), target_height), axis=1)
        swing_position = np.stack((relative[:, 0], foot[:, 1]), axis=1)
        swing_velocity = foot_v.copy(); swing_velocity[:, 0] -= velocity[4, 0]
        swing_force = self.swing_acceleration_mass[:, None]*(target-swing_position-swing_velocity*swing_time)
        relative_j = material_j[:, :, 1:]-jacobian[4, :, 1:]
        ground_torque = lever @ normals
        virtual_force = -ground_force+(np.float32(1)-beta*eligible)[:, None]*swing_force
        joint_torque = relative_j.reshape(4, 6).T @ virtual_force.reshape(4)
        joint_torque += connection[1:]/connection[0]*ground_torque
        air = self.motor_A*(raw[10]*raw[10])+self.motor_B
        baseline = joint_torque*self.inverse_gear+air
        positive_vx, positive_h = np.maximum(velocity[4, 0], np.float32(0)), np.maximum(momentum, np.float32(0))
        useful = (np.float32(.5)*mass*positive_vx*positive_vx +
                  np.float32(.5)*positive_h*positive_h/connection[0]+mass*gravity*position[4, 1])
        energy_goal, rank_rtol = self.pump_constants
        gamma = np.float32(1)+np.minimum(np.maximum((energy_goal-useful)/energy_goal, np.float32(0)), np.float32(1))
        translation = relative_j[:, 0, :]*rho+relative_j[:, 1, :]
        rotation = lever[:, None]*(connection[1:]/connection[0])
        a = translation-rotation
        norm2 = np.sum(a*a/self.native_damping, axis=1)
        reference_norm = np.sum((translation*translation+rotation*rotation)/self.native_damping, axis=1)
        rank_valid = (norm2 > rank_rtol*rank_rtol*reference_norm) & (norm2 > 0)
        b = np.zeros_like(a)
        b[rank_valid] = a[rank_valid]/np.sqrt(norm2[rank_valid, None])
        bv = b @ raw[11:17]
        gate = beta*fraction
        negative_bv = np.maximum(-bv, np.float32(0))
        halfwave = gate*negative_bv*negative_bv
        power = gamma*halfwave
        pump = np.sum((-gamma*gate)[:, None]*b*negative_bv[:, None], axis=0)
        d = self.diagnostics
        d[:8] = [power.sum(), useful, gamma, momentum, connection[0], velocity[4, 0], velocity[4, 1], position[4, 1]]
        d[8:10], d[10:12], d[12:14] = fraction, beta, power
        d[14:20] = pump
        d[20:26] = np.minimum(np.maximum(baseline, np.float32(-1)), np.float32(1))
        d[26:28], d[28:30], d[30:32] = norm2, rank_valid, bv
        d[32], d[33], d[34] = np.sum(gate*bv*bv), np.sum(halfwave), np.sum(self.native_damping*raw[11:17]*raw[11:17])
        return np.minimum(np.maximum(baseline+pump*self.inverse_gear, np.float32(-1)), np.float32(1))

    __call__ = forward


C_GRAPH = r'''
static float dot(const float *a, const float *b, int count) {
    float result = 0.0f;
    for (int i = 0; i < count; ++i) result += a[i] * b[i];
    return result;
}

/* Immutable weights; caller owns input17/output6, permitting permanent buffers.
   All dynamics, contacts, observations and clocks remain outside this graph. */
void rotary_stance_action(const float *raw, float *output, float *diagnostic) {
    float fk_feature[14], position[10], jacobian[70], velocity[10];
    for (int l = 0; l < 7; ++l) {
        float angle = dot(w_incidence + 7*l, raw + 1, 7);
        fk_feature[l] = cosf(angle);
        fk_feature[l+7] = sinf(angle);
    }
    for (int row = 0; row < 10; ++row) {
        position[row] = dot(w_position_weights + 14*row, fk_feature, 14) + w_point_origins[row];
        if (row % 2) position[row] += raw[0];
    }
    for (int row = 0; row < 70; ++row)
        jacobian[row] = dot(w_jacobian_weights + 14*row, fk_feature, 14);
    for (int row = 0; row < 10; ++row)
        velocity[row] = dot(jacobian + 7*row, raw + 10, 7) + raw[8 + row%2];
    int select[2] = {position[1] <= position[3] ? 0 : 1,
                     position[5] <= position[7] ? 2 : 3};
    float foot[4], material_j[28], foot_v[4], relative[4];
    for (int f = 0; f < 2; ++f) {
        for (int a = 0; a < 2; ++a) {
            foot[2*f+a] = position[2*select[f]+a] - (a == 1 ? w_radii[f] : 0.0f);
            relative[2*f+a] = foot[2*f+a] - position[8+a];
            for (int j = 0; j < 7; ++j) {
                material_j[(2*f+a)*7+j] = jacobian[(2*select[f]+a)*7+j];
                if (a == 0) material_j[(2*f+a)*7+j] -= w_radii[f] * w_foot_incidence[7*f+j];
            }
            foot_v[2*f+a] = dot(material_j + (2*f+a)*7, raw + 10, 7) + raw[8+a];
        }
    }
    float h_feature[43], connection[7];
    h_feature[0] = 1.0f;
    for (int k = 0; k < 21; ++k) {
        float angle = dot(w_frequencies + 6*k, raw + 2, 6);
        h_feature[2*k+1] = cosf(angle);
        h_feature[2*k+2] = sinf(angle);
    }
    for (int j = 0; j < 7; ++j) {
        connection[j] = 0.0f;
        for (int k = 0; k < 43; ++k) connection[j] += h_feature[k] * w_momentum_readout[7*k+j];
    }
    float momentum = dot(connection, raw + 10, 7);
    float mass = w_constants[0], gravity = w_constants[1], target_v = w_constants[2];
    float target_h = w_constants[3], period = w_constants[4], swing_time = w_constants[5];
    float target_z = w_constants[6], mu = w_constants[7], lookahead = w_constants[8];
    float normal = mass * fmaxf(0.0f, gravity + 2.0f *
        (target_z - position[9] - velocity[9] * swing_time) / (swing_time * swing_time));
    float horizontal = fminf(fmaxf(mass * (target_v - velocity[8]) / period, -mu*normal), mu*normal);
    float rho = normal > 0.0f ? horizontal / normal : 0.0f;
    float target_tau = (target_h - momentum) / period;
    float lever[2] = {rho*relative[1] - relative[0], rho*relative[3] - relative[2]};
    float denominator = lever[0] - lever[1];
    float rear = (normal > 0.0f && fabsf(denominator) > 1.0e-6f)
        ? (target_tau / normal - lever[1]) / denominator : 0.5f;
    rear = fminf(fmaxf(rear, 0.0f), 1.0f);
    float fraction[2] = {rear, 1.0f-rear}, normal_i[2], virtual_force[4];
    float target_x = -rho * target_z - target_tau / fmaxf(normal, mass*gravity);
    for (int f = 0; f < 2; ++f) {
        float band = w_radii[f] + fmaxf(0.0f, -velocity[2*select[f]+1]) * lookahead;
        float beta = fminf(fmaxf((band-foot[2*f+1]) / band, 0.0f), 1.0f);
        float eligible = fraction[f] > 0.0f ? 1.0f : 0.0f;
        normal_i[f] = normal * fraction[f] * beta;
        float swing_height = (1.0f-eligible) * 2.0f * w_radii[f];
        float swing_x = w_swing_acceleration_mass[f] *
            (target_x - relative[2*f] - (foot_v[2*f]-velocity[8]) * swing_time);
        float swing_z = w_swing_acceleration_mass[f] *
            (swing_height - foot[2*f+1] - foot_v[2*f+1] * swing_time);
        float swing_weight = 1.0f-beta*eligible;
        virtual_force[2*f] = -rho*normal_i[f] + swing_weight*swing_x;
        virtual_force[2*f+1] = -normal_i[f] + swing_weight*swing_z;
    }
    float ground_torque = lever[0]*normal_i[0] + lever[1]*normal_i[1];
    float positive_vx = fmaxf(velocity[8], 0.0f), positive_h = fmaxf(momentum, 0.0f);
    float useful_energy = 0.5f*mass*positive_vx*positive_vx +
        0.5f*positive_h*positive_h/connection[0] + mass*gravity*position[9];
    float energy_goal = w_pump_constants[0], rank_rtol = w_pump_constants[1];
    float gamma = 1.0f + fminf(fmaxf((energy_goal-useful_energy)/energy_goal, 0.0f), 1.0f);
    float pump[6] = {0}, projected_power = 0.0f, halfwave_power = 0.0f;
    diagnostic[0] = 0.0f; diagnostic[1] = useful_energy; diagnostic[2] = gamma;
    diagnostic[3] = momentum; diagnostic[4] = connection[0];
    diagnostic[5] = velocity[8]; diagnostic[6] = velocity[9]; diagnostic[7] = position[9];
    for (int f = 0; f < 2; ++f) {
        float band = w_radii[f] + fmaxf(0.0f, -velocity[2*select[f]+1])*lookahead;
        float beta = fminf(fmaxf((band-foot[2*f+1])/band, 0.0f), 1.0f);
        float a[6], denominator_a = 0.0f, reference_norm = 0.0f;
        for (int j = 0; j < 6; ++j) {
            float relative_x = material_j[(2*f)*7+j+1] - jacobian[8*7+j+1];
            float relative_z = material_j[(2*f+1)*7+j+1] - jacobian[9*7+j+1];
            float translation_term = relative_x*rho + relative_z;
            float rotation_term = lever[f]*(connection[j+1]/connection[0]);
            a[j] = translation_term - rotation_term;
            denominator_a += a[j]*a[j]/w_native_damping[j];
            reference_norm += (translation_term*translation_term + rotation_term*rotation_term)/w_native_damping[j];
        }
        int rank_valid = denominator_a > rank_rtol*rank_rtol*reference_norm && denominator_a > 0.0f;
        float b[6] = {0}, bv = 0.0f;
        if (rank_valid) {
            float norm = sqrtf(denominator_a);
            for (int j = 0; j < 6; ++j) b[j] = a[j]/norm;
            bv = dot(b, raw+11, 6);
        }
        float gate = beta*fraction[f], negative_bv = fmaxf(-bv, 0.0f);
        float halfwave = gate*negative_bv*negative_bv;
        float power = gamma*halfwave;
        for (int j = 0; j < 6; ++j) pump[j] += -gamma*gate*b[j]*negative_bv;
        projected_power += gate*bv*bv;
        halfwave_power += halfwave;
        diagnostic[0] += power;
        diagnostic[8+f] = fraction[f]; diagnostic[10+f] = beta;
        diagnostic[12+f] = power; diagnostic[26+f] = denominator_a;
        diagnostic[28+f] = (float)rank_valid; diagnostic[30+f] = bv;
    }
    diagnostic[32] = projected_power; diagnostic[33] = halfwave_power;
    diagnostic[34] = 0.0f;
    for (int j = 0; j < 6; ++j) diagnostic[34] += w_native_damping[j]*raw[j+11]*raw[j+11];
    for (int j = 0; j < 6; ++j) {
        float torque = 0.0f;
        for (int f = 0; f < 2; ++f)
            for (int a = 0; a < 2; ++a)
                torque += (material_j[(2*f+a)*7+j+1] - jacobian[(8+a)*7+j+1]) * virtual_force[2*f+a];
        torque += connection[j+1] / connection[0] * ground_torque;
        float air = w_motor_A[j] * (raw[10]*raw[10]) + w_motor_B[j];
        diagnostic[14+j] = pump[j];
        float baseline_command = torque*w_inverse_gear[j] + air;
        diagnostic[20+j] = fminf(fmaxf(baseline_command, -1.0f), 1.0f);
        /* Pump is internal actuation. It does not change the desired ground
           wrench, its allocation, or the constant-shape contact correction. */
        float command = baseline_command + pump[j]*w_inverse_gear[j];
        output[j] = fminf(fmaxf(command, -1.0f), 1.0f);
    }
}
'''


def emit_c(weights):
    """Exact FP32 hexadecimal literals; no fitted/compressed approximation."""
    chunks = ['/* Generated fixed rotary-stance v3 graph; no fast-math. */\n#include <math.h>\n']
    for name in WEIGHT_NAMES:
        values = weights[name].reshape(-1)
        lines = [', '.join(float(value).hex() + 'f' for value in values[start:start+8])
                 for start in range(0, len(values), 8)]
        chunks.append('static const float w_' + name + '[' + str(len(values)) + '] = {\n    '
                      + ',\n    '.join(lines) + '\n};\n')
    chunks.append('const char *rotary_stance_weights_sha256(void) { return "' + weight_digest(weights) + '"; }\n')
    chunks.append(C_GRAPH)
    return ''.join(chunks)


def build_kernel(artifact, source_path=None, cache_root=None):
    """Offline compiler only; returns a hash-keyed library and build metadata."""
    import subprocess
    import time

    started = time.perf_counter()
    weights = load_weights(artifact)
    source = emit_c(weights)
    source_path = Path(source_path) if source_path is not None else Path(__file__).with_suffix('.c')
    source_path.write_text(source)
    compiler = subprocess.run(['cc', '--version'], check=True, text=True, capture_output=True).stdout.splitlines()[0]
    flags = ['-O3', '-std=c99', '-shared', '-fPIC']
    key = hashlib.sha256((source + compiler + repr(flags) + '-lm').encode()).hexdigest()
    cache_root = Path(cache_root) if cache_root is not None else Path('.cache/weight_programming_sol61/programmed_rotary_stance_v3')
    directory = cache_root / key
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / 'kernel.so'
    command = ['cc', *flags, str(source_path.resolve()), '-o', str(library.resolve()), '-lm']
    cached = library.exists()
    compile_started = time.perf_counter()
    if not cached:
        subprocess.run(command, check=True, capture_output=True, text=True)
    return library, dict(compiler=compiler, command=command, cached=cached, cache_key=key,
                         compiler_ms=(time.perf_counter()-compile_started)*1000,
                         tooling_ms=(time.perf_counter()-started)*1000,
                         source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                         library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                         weights_sha256=weight_digest(weights), fast_math=False)


class CompiledRotaryStancePolicy:
    """NPZ/compiled immutable C weights -> public raw17 -> permanent FP32 out6.

    Each instance owns its input and output buffers. The returned output is
    overwritten on the next call; copy it when retaining actions. No allocation
    or physics model is needed inside the C activation graph.
    """
    def __init__(self, artifact, library):
        expected = weight_digest(load_weights(artifact))
        self._library = ctypes.CDLL(str(Path(library).resolve()))
        identity = self._library.rotary_stance_weights_sha256
        identity.argtypes = []
        identity.restype = ctypes.c_char_p
        if identity().decode('ascii') != expected:
            raise ValueError('C kernel and NPZ weights differ')
        self._action = self._library.rotary_stance_action
        pointer = ctypes.POINTER(ctypes.c_float)
        self._action.argtypes = [pointer, pointer, pointer]
        self._action.restype = None
        self._input = np.empty(17, dtype=np.float32)
        self.output = np.empty(6, dtype=np.float32)
        self.diagnostics = np.empty(len(DIAGNOSTIC_NAMES), dtype=np.float32)
        self._input_pointer = self._input.ctypes.data_as(pointer)
        self._output_pointer = self.output.ctypes.data_as(pointer)
        self._diagnostic_pointer = self.diagnostics.ctypes.data_as(pointer)

    def forward(self, raw17):
        raw = np.asarray(raw17)
        if raw.shape != (17,):
            raise ValueError('Expected one public raw17 observation')
        np.copyto(self._input, raw, casting='unsafe')
        self._action(self._input_pointer, self._output_pointer, self._diagnostic_pointer)
        return self.output

    __call__ = forward


def main():
    import json
    import time
    invocation_start = time.perf_counter()
    import gymnasium

    root = Path('benchmarks/weight_programming_sol61')
    source = root/'programmed_rotary_stance_v2_warm_endpoint_v1.npz'
    artifact = root/'programmed_rotary_stance_v3.npz'
    output = artifact.with_suffix('.json')
    keep = (*WEIGHT_NAMES[:-2], 'qshape', 'spoke_radii', 'spoke_center_radii',
            'leg_mass', 'target_omega', 'endpoint_geom_ids', 'endpoint_geom_local')
    with np.load(source, allow_pickle=False) as saved:
        weights = {key: saved[key].copy() for key in keep}
        recorded = saved['public_observations'].copy()
    env = gymnasium.make('HalfCheetah-v4')
    model = env.unwrapped.model
    weights['native_damping'] = np.asarray(model.dof_damping)[3:].copy()
    i0 = weights['constants'][3]/float(weights['target_omega'])
    mass, gravity, target_v, target_h, _, _, target_z, _, _ = weights['constants']
    energy_goal = .5*mass*target_v**2+.5*target_h**2/i0+mass*gravity*target_z
    rank_rtol = 6*np.finfo(np.float32).eps
    weights['pump_constants'] = np.asarray([energy_goal, rank_rtol])
    weights['format'] = np.asarray('programmed_rotary_stance_v3')
    weights['nominal_inertia'] = np.asarray(i0)
    np.savez_compressed(artifact, **weights)
    actual_weights = load_weights(artifact)
    with np.load(source, allow_pickle=False) as saved:
        if any(not np.array_equal(actual_weights[name], saved[name].astype(np.float32)) for name in WEIGHT_NAMES[:-2]):
            raise ValueError('Existing v2 head weights must be unchanged')
    reference = NumPyRotaryStancePolicy(artifact)
    library, build = build_kernel(artifact)
    actor = CompiledRotaryStancePolicy(artifact, library)
    raw, _ = env.reset(seed=1)
    initial = raw.copy()
    gears = np.asarray(model.actuator_gear)[:, 0].copy()
    if not np.allclose(1/weights['inverse_gear'], gears, atol=1e-12, rtol=0):
        raise ValueError('Public actuator gears differ from the fixed compiled head')
    report = dict(protocol='One actual1000-decision seed1 reset counterprobe after128 saved-observation FP32 parity calls,250ms after reported preparation; exploratory, no training/heldout/GPU/source rerun.',
                  status='prepared', seed=1, budget_ms=250,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_v2_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), build=build,
                  preparation_imports_build_binding_and_model_ms=(time.perf_counter()-invocation_start)*1000,
                  architecture=dict(deployed_scalar_entries=sum(value.size for value in actual_weights.values()),
                                    nonzero_entries=sum(np.count_nonzero(value) for value in actual_weights.values()), learned_parameters=0),
                  fixed_head='All v2 FP32 weights and contact/wrench/swing/eligibility/air formulas preserved. Only additional internal torque is the declared stance-projected one-sided positive-work activation.',
                  pump=dict(equations='a=(Jmaterial-Jcom).T*[rho,1]-(rho*rz-rx)*(c_joint/I); b=a/sqrt(sum(a*a/D)); tau=-gamma*beta*f*b*ReLU(-b dot jointv).',
                            energy_goal=float(actual_weights['pump_constants'][0]), physical_I0=float(i0), native_damping=weights['native_damping'].tolist(),
                            gamma='1+clip((Egoal-Euseful)/Egoal,0,1), with positive-Vx translation, positive-H rotation, and COM potential energy.',
                            rank_test='D-whitened norm(a)>rtol*sqrt(sum((translation_term^2+rotation_term^2)/D)); rtol=6*FP32epsilon. This machine-precision relative test rejects a numerically absent projected direction.',
                            rank_rtol=float(actual_weights['pump_constants'][1]),
                            instantaneous_power='gamma*sum(beta*f*ReLU(-b dot jointv)^2)>=0 before motor clipping.',
                            PSD_bound='sum(beta*f*b*b.T)<=D because b.T*inverse(D)*b=1 and sum(beta*f)<=1; hence projected full-wave power<=jointv.T*D*jointv.',
                            held_work='Signed requested-pump Nm dot actual joint displacement is logged separately from actual total motor work and clipped-applied pump delta work.'),
                  numerical_limits='No fast math. Serial C versus NumPy dot/trig reductions can differ; finite-observation parity is measured. A50ms hold and motor clipping can make realized pump work negative.',
                  action_path='raw17 plus immutable trig/FK/centroidal weight arrays, products, ReLU/clips, square root, and D-metric normalization only; no clock, model, simulator, optimizer, or energy observer inside actor.',
                  prediction='Directed one-sided excitation may escape the v2 static load equilibrium. Neither its half-wave duty nor positive held-interval work is assumed.',
                  initial_raw17=initial.tolist())
    observations, actions, rewards, run_rewards, control_rewards, diagnostics, timings = [], [], [], [], [], [], []
    motor_work, requested_pump_work, applied_pump_delta_work, applied_pump_delta_power = [], [], [], []
    parity_indices = np.linspace(0, len(recorded)-1, 128, dtype=int)
    reference_actions, compiled_actions, reference_diagnostics, compiled_diagnostics = [], [], [], []
    evaluation_start = time.perf_counter(); deadline = evaluation_start+.245
    try:
        for index in parity_indices:
            reference_actions.append(reference(recorded[index]).copy())
            reference_diagnostics.append(reference.diagnostics.copy())
            compiled_actions.append(actor(recorded[index]).copy())
            compiled_diagnostics.append(actor.diagnostics.copy())
            if time.perf_counter() >= deadline:
                raise TimeoutError('Evaluation budget exhausted during parity')
        error = np.asarray(compiled_actions)-np.asarray(reference_actions)
        diagnostic_error = np.asarray(compiled_diagnostics)-np.asarray(reference_diagnostics)
        worst = np.unravel_index(abs(error).argmax(), error.shape)
        rank_equal = np.array_equal(np.asarray(compiled_diagnostics)[:, 28:30], np.asarray(reference_diagnostics)[:, 28:30])
        report['parity'] = dict(states=128, selection='128 uniformly spaced saved v2 episode observations, independent of reward.',
                                max_action_abs=float(abs(error).max()), action_rms=float(np.sqrt(np.mean(error**2))),
                                diagnostic_max_abs_by_name=dict(zip(DIAGNOSTIC_NAMES, abs(diagnostic_error).max(axis=0).tolist())),
                                rank_decisions_exact=bool(rank_equal), worst_saved_index=int(parity_indices[worst[0]]), worst_motor=int(worst[1]),
                                bit_exact=bool(np.array_equal(compiled_actions, reference_actions)),
                                ms=(time.perf_counter()-evaluation_start)*1000)
        if abs(error).max() > 1e-4 or not rank_equal:
            report['status'] = 'parity_requires_review_no_episode'
            return
        rollout_start = time.perf_counter()
        for tick in range(1000):
            if time.perf_counter() >= deadline:
                report['status'] = 'wall_budget_partial_episode'; break
            observations.append(raw.copy())
            started = time.perf_counter_ns(); action = actor(raw)
            timings.append((time.perf_counter_ns()-started)/1000)
            d = actor.diagnostics.copy()
            if not np.isfinite(action).all() or not np.isfinite(d).all():
                observations.pop(); report['status'] = 'nonfinite_action_or_features'; break
            previous_joints = raw[2:8].copy()
            raw, reward, terminated, truncated, info = env.step(action)
            displacement = raw[2:8]-previous_joints
            actual_torque = gears*action
            applied_delta_torque = actual_torque-gears*d[20:26]
            applied_pump_delta_power.append(float(applied_delta_torque @ observations[-1][11:17]))
            motor_work.append(float(actual_torque @ displacement))
            requested_pump_work.append(float(d[14:20] @ displacement))
            applied_pump_delta_work.append(float(applied_delta_torque @ displacement))
            actions.append(action.copy()); diagnostics.append(d); rewards.append(float(reward))
            run_rewards.append(float(info['reward_run'])); control_rewards.append(float(info['reward_ctrl']))
            if terminated or (truncated and tick != 999):
                report['status'] = 'early_environment_end'; break
        else:
            report['status'] = 'actual1000_decision_reset_completed'
        report['episode_wall_ms'] = (time.perf_counter()-rollout_start)*1000
        report['parity_plus_episode_within_250ms'] = bool(time.perf_counter()-evaluation_start <= .250)
        if report['status'] == 'actual1000_decision_reset_completed' and not report['parity_plus_episode_within_250ms']:
            report['status'] = 'actual1000_decision_reset_completed_budget_exceeded'
        trajectory = np.asarray(observations)
        diag = np.asarray(diagnostics)
        report['final'] = dict(decisions=len(rewards), final_raw17=raw.tolist(),
                               first48_mean_reward=float(np.mean(rewards[:48])) if rewards else None,
                               late120_mean_reward=float(np.mean(rewards[-120:])) if rewards else None,
                               late120_mean_run_reward=float(np.mean(run_rewards[-120:])) if rewards else None,
                               forward_displacement=float(sum(run_rewards)*.05), total_turns=float((raw[1]-initial[1])/(2*np.pi)),
                               saturation_fraction=float(np.mean(abs(np.asarray(actions))>=1-1e-7)) if actions else None,
                               environment_terminated=bool(terminated) if rewards else None, environment_truncated=bool(truncated) if rewards else None)
        if len(rewards) == 1000 and report['status'].startswith('actual1000_decision_reset_completed'):
            report['episodic_return'] = float(sum(rewards)); report['episode_run_reward'] = float(sum(run_rewards))
            report['episode_control_reward'] = float(sum(control_rewards))
        else:
            report['partial_accumulated_reward'] = float(sum(rewards))
        if rewards:
            dot_power = np.sum(diag[:, 14:20]*trajectory[:, 11:17], axis=1)
            report['work'] = dict(actual_motor_work=float(sum(motor_work)),
                                  held_requested_pump_work=float(sum(requested_pump_work)),
                                  held_applied_pump_delta_work=float(sum(applied_pump_delta_work)),
                                  minimum_postclip_marginal_instant_power=float(min(applied_pump_delta_power)),
                                  negative_postclip_marginal_instant_power_fraction=float(np.mean(np.asarray(applied_pump_delta_power)<0)),
                                  actual_motor_positive_net_interval_work=float(np.maximum(motor_work, 0).sum()),
                                  actual_motor_negative_net_interval_work=float(np.minimum(motor_work, 0).sum()),
                                  negative_requested_pump_interval_fraction=float(np.mean(np.asarray(requested_pump_work)<0)),
                                  negative_applied_pump_delta_interval_fraction=float(np.mean(np.asarray(applied_pump_delta_work)<0)),
                                  requested_instant_power_max=float(diag[:, 0].max()), requested_instant_power_mean=float(diag[:, 0].mean()),
                                  requested_power_identity_max_error=float(abs(dot_power-diag[:, 0]).max()),
                                  minimum_requested_instant_dot_power=float(dot_power.min()),
                                  projected_damping_power_sum=float(diag[:, 32].sum()), available_halfwave_power_sum=float(diag[:, 33].sum()),
                                  halfwave_to_projected_power_ratio=float(diag[:, 33].sum()/diag[:, 32].sum()) if diag[:, 32].sum()>0 else None,
                                  PSD_power_bound_max_excess=float((diag[:, 32]-diag[:, 34]).max()),
                                  gate_fraction_mean=(diag[:, 8:10]*diag[:, 10:12]).mean(axis=0).tolist(),
                                  mode_rank_valid_fraction=diag[:, 28:30].mean(axis=0).tolist(),
                                  requested_power_not_realized_work='Instantaneous requested power samples are not integrated work. All interval work uses actual observed joint displacement under the one held action.',
                                  applied_delta_definition='Actual clipped motor Nm minus the clipped v2 base head Nm at the same observation, dotted into the actual joint displacement. Algebraic decomposition on this trajectory, not a separately simulated counterfactual.')
            report['features'] = dict(useful_energy_first=float(diag[0, 1]), useful_energy_final_preaction=float(diag[-1, 1]),
                                      gamma_min=float(diag[:, 2].min()), gamma_max=float(diag[:, 2].max()),
                                      H_range=[float(diag[:, 3].min()), float(diag[:, 3].max())],
                                      Vcom_x_range=[float(diag[:, 5].min()), float(diag[:, 5].max())])
        report['inference'] = dict(calls=len(timings), median_us=float(np.median(timings)) if timings else None,
                                   p95_us=float(np.percentile(timings,95)) if timings else None, total_ms=float(sum(timings)/1000),
                                   scope='Actual single-row CPU ctypes/C actor plus fixed diagnostic outputs; input copy included, native physics excluded. No matched GPU speed claim.')
    except TimeoutError as exc:
        report['status'] = 'wall_budget_before_episode'; report['error'] = str(exc)
    finally:
        report['parity_and_native_calculation_ms'] = (time.perf_counter()-evaluation_start)*1000
        report['budget_scope'] = '250ms after imports, immutable weights compilation, C build/binding, model construction and seed1 reset are ready. Includes128 parity calls and the single native episode. Final artifact IO is separate.'
        np.savez_compressed(artifact, **weights, public_observations=np.asarray(observations), actions=np.asarray(actions),
                            rewards=np.asarray(rewards), run_rewards=np.asarray(run_rewards), control_rewards=np.asarray(control_rewards),
                            diagnostic_names=np.asarray(DIAGNOSTIC_NAMES), diagnostics=np.asarray(diagnostics), inference_us=np.asarray(timings),
                            motor_work=np.asarray(motor_work), requested_pump_held_work=np.asarray(requested_pump_work),
                            applied_pump_delta_held_work=np.asarray(applied_pump_delta_work), final_raw17=raw,
                            applied_pump_delta_instant_power=np.asarray(applied_pump_delta_power),
                            parity_saved_indices=parity_indices, parity_reference_actions=np.asarray(reference_actions),
                            parity_compiled_actions=np.asarray(compiled_actions), parity_reference_diagnostics=np.asarray(reference_diagnostics),
                            parity_compiled_diagnostics=np.asarray(compiled_diagnostics))
        report['artifact_sha256'] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        report['invocation_through_artifact_ms'] = (time.perf_counter()-invocation_start)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        env.close()
        print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()

