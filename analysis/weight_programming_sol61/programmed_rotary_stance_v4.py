"""Programmed recurrent pressure/air coordination; pure private C99 policy.

Three fixed one-hot neurons rotate by an immutable permutation. Readout3,0,0
gives one stance pulse and two air-recovery actions. Stance is corrected v2
with the desired wrench scaled by pressure; air is the existing fixed90-scalar
feedback circuit. This actor is recurrent, with explicit private hidden state.
No optimizer, external clock, geometry/model query, or event reset is present.
"""
from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path

import numpy as np


WEIGHT_NAMES = ('incidence', 'position_weights', 'jacobian_weights',
                'point_origins', 'foot_incidence', 'radii', 'frequencies',
                'momentum_readout', 'inverse_gear', 'motor_A', 'motor_B',
                'swing_acceleration_mass', 'constants', 'air_gain', 'air_shape',
                'hidden_permutation', 'pressure_readout', 'hidden_reset')
WEIGHT_SHAPES = ((7, 7), (10, 14), (70, 14), (5, 2), (2, 7), (2,),
                 (21, 6), (43, 7), (6,), (6,), (6,), (2,), (9,), (6, 12), (6,),
                 (3, 3), (3,), (3,))

DIAGNOSTIC_NAMES = ('pressure', 'hidden_before_0', 'hidden_before_1', 'hidden_before_2',
                    'hidden_after_0', 'hidden_after_1', 'hidden_after_2',
                    'rear_fraction', 'front_fraction', 'rear_beta', 'front_beta',
                    'desired_Fz', 'desired_tau', 'desired_Fx', 'allocated_ground_tau')


def load_weights(artifact):
    with np.load(artifact, allow_pickle=False) as saved:
        if str(saved['format']) != 'programmed_rotary_stance_v4':
            raise ValueError('Unexpected programmed policy artifact')
        weights = {name: np.ascontiguousarray(saved[name], dtype=np.float32)
                   for name in WEIGHT_NAMES}
    for name, shape in zip(WEIGHT_NAMES, WEIGHT_SHAPES):
        if weights[name].shape != shape or not np.isfinite(weights[name]).all():
            raise ValueError('Malformed fixed weight: ' + name)
    return weights


def weight_digest(weights):
    digest = hashlib.sha256()
    for name in WEIGHT_NAMES:
        digest.update(name.encode('ascii'))
        digest.update(np.ascontiguousarray(weights[name], dtype='<f4').tobytes())
    return digest.hexdigest()


class NumPyRotaryStancePolicy:
    """FP32 NumPy reference with the same explicit three-neuron recurrence."""
    def __init__(self, artifact):
        for name, value in load_weights(artifact).items():
            setattr(self, name, value)
        self.hidden = np.empty(3, dtype=np.float32)
        self.diagnostics = np.empty(len(DIAGNOSTIC_NAMES), dtype=np.float32)
        self.reset()

    def reset(self):
        self.hidden[:] = self.hidden_reset

    def forward(self, raw17):
        raw = np.asarray(raw17, dtype=np.float32)
        if raw.shape != (17,):
            raise ValueError('Expected one public raw17 observation')
        pressure = self.pressure_readout @ self.hidden
        self.diagnostics.fill(0)
        self.diagnostics[0] = pressure
        self.diagnostics[1:4] = self.hidden
        self.hidden[:] = self.hidden_permutation @ self.hidden
        self.diagnostics[4:7] = self.hidden
        if pressure > 0:
            return self._stance(raw, pressure)
        delta = np.concatenate((raw[2:8]-self.air_shape, raw[11:17]))
        command = self.motor_A*(raw[10]*raw[10])+self.motor_B+self.air_gain @ delta
        return np.minimum(np.maximum(command, np.float32(-1)), np.float32(1))

    __call__ = forward

    def _stance(self, raw17, pressure):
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
                                   (target_z-position[4, 1]-velocity[4, 1]*swing_time)/(swing_time*swing_time))*pressure
        horizontal = np.minimum(np.maximum(mass*(target_v-velocity[4, 0])/period*pressure, -mu*normal), mu*normal)
        rho = horizontal/normal if normal > 0 else np.float32(0)
        target_tau = (target_h-momentum)/period*pressure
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
        self.diagnostics[7:9] = fraction
        self.diagnostics[9:11] = beta
        self.diagnostics[11:15] = [normal, target_tau, horizontal, ground_torque]
        return np.minimum(np.maximum(baseline, np.float32(-1)), np.float32(1))


C_GRAPH = r'''
static float dot(const float *a, const float *b, int count) {
    float result = 0.0f;
    for (int i = 0; i < count; ++i) result += a[i] * b[i];
    return result;
}

void rotary_stance_reset(float *hidden) {
    for (int i = 0; i < 3; ++i) hidden[i] = w_hidden_reset[i];
}

/* Hidden neurons are PRIVATE CALLER BUFFERS, never global mutable C state.
   Pressure reads the old hidden state; the fixed permutation advances once.
   No environment query, elapsed-time input, model or planner is in this graph. */
void rotary_stance_action(const float *raw, float *output, float *hidden, float *diagnostic) {
    for (int i = 0; i < 15; ++i) diagnostic[i] = 0.0f;
    float pressure = dot(w_pressure_readout, hidden, 3), next_hidden[3];
    diagnostic[0] = pressure;
    for (int i = 0; i < 3; ++i) {
        diagnostic[1+i] = hidden[i];
        next_hidden[i] = dot(w_hidden_permutation+3*i, hidden, 3);
    }
    for (int i = 0; i < 3; ++i) {
        hidden[i] = next_hidden[i]; diagnostic[4+i] = next_hidden[i];
    }
    if (pressure <= 0.0f) {
        float delta[12];
        for (int j = 0; j < 6; ++j) {
            delta[j] = raw[j+2]-w_air_shape[j]; delta[j+6] = raw[j+11];
        }
        for (int j = 0; j < 6; ++j) {
            float air = w_motor_A[j]*(raw[10]*raw[10]) + w_motor_B[j];
            float command = air + dot(w_air_gain+12*j, delta, 12);
            output[j] = fminf(fmaxf(command, -1.0f), 1.0f);
        }
        return;
    }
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
        (target_z - position[9] - velocity[9] * swing_time) / (swing_time * swing_time))*pressure;
    float horizontal = fminf(fmaxf(mass * (target_v - velocity[8]) / period*pressure, -mu*normal), mu*normal);
    float rho = normal > 0.0f ? horizontal / normal : 0.0f;
    float target_tau = (target_h - momentum) / period*pressure;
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
        diagnostic[7+f] = fraction[f]; diagnostic[9+f] = beta;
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
    diagnostic[11] = normal; diagnostic[12] = target_tau;
    diagnostic[13] = horizontal; diagnostic[14] = ground_torque;
    for (int j = 0; j < 6; ++j) {
        float torque = 0.0f;
        for (int f = 0; f < 2; ++f)
            for (int a = 0; a < 2; ++a)
                torque += (material_j[(2*f+a)*7+j+1] - jacobian[(8+a)*7+j+1]) * virtual_force[2*f+a];
        torque += connection[j+1] / connection[0] * ground_torque;
        float air = w_motor_A[j] * (raw[10]*raw[10]) + w_motor_B[j];
        float command = torque * w_inverse_gear[j] + air;
        output[j] = fminf(fmaxf(command, -1.0f), 1.0f);
    }
}
'''


def emit_c(weights):
    """Exact FP32 hexadecimal literals; no fitted/compressed approximation."""
    chunks = ['/* Generated fixed recurrent rotary-stance v4 graph; no fast-math. */\n#include <math.h>\n']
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
    cache_root = Path(cache_root) if cache_root is not None else Path('.cache/weight_programming_sol61/programmed_rotary_stance_v4')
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
    """Fixed recurrent NPZ/C weights + private hidden3 -> raw17 -> out6.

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
        self._action.argtypes = [pointer, pointer, pointer, pointer]
        self._action.restype = None
        self._input = np.empty(17, dtype=np.float32)
        self.output = np.empty(6, dtype=np.float32)
        self.hidden = np.empty(3, dtype=np.float32)
        self.diagnostics = np.empty(len(DIAGNOSTIC_NAMES), dtype=np.float32)
        self._input_pointer = self._input.ctypes.data_as(pointer)
        self._output_pointer = self.output.ctypes.data_as(pointer)
        self._hidden_pointer = self.hidden.ctypes.data_as(pointer)
        self._diagnostic_pointer = self.diagnostics.ctypes.data_as(pointer)
        self._reset = self._library.rotary_stance_reset
        self._reset.argtypes = [pointer]
        self._reset.restype = None
        self.reset()

    def reset(self):
        """Call only at episode initialization, not on contact events."""
        self._reset(self._hidden_pointer)

    def forward(self, raw17):
        raw = np.asarray(raw17)
        if raw.shape != (17,):
            raise ValueError('Expected one public raw17 observation')
        np.copyto(self._input, raw, casting='unsafe')
        self._action(self._input_pointer, self._output_pointer, self._hidden_pointer, self._diagnostic_pointer)
        return self.output

    __call__ = forward


def coherent_diagnostics(observations, weights):
    """Post-run fixed-array diagnostics, not calls on the recurrent actor."""
    raw = np.asarray(observations, dtype=np.float64)
    angles = raw[:, 1:8] @ weights['incidence'].T
    feature = np.concatenate((np.cos(angles), np.sin(angles)), axis=1)
    com = feature @ weights['position_weights'][8:10].T + weights['point_origins'][4]
    com[:, 1] += raw[:, 0]
    com_j = (feature @ weights['jacobian_weights'][56:70].T).reshape(-1, 2, 7)
    com_v = np.einsum('nai,ni->na', com_j, raw[:, 10:17]) + raw[:, 8:10]
    phases = raw[:, 2:8] @ weights['frequencies'].T
    h_feature = np.empty((len(raw), 43)); h_feature[:, 0] = 1
    h_feature[:, 1::2], h_feature[:, 2::2] = np.cos(phases), np.sin(phases)
    connection = h_feature @ weights['momentum_readout']
    momentum = np.sum(connection*raw[:, 10:17], axis=1)
    mass, gravity = weights['constants'][:2]
    useful = .5*mass*np.maximum(com_v[:, 0], 0)**2+.5*np.maximum(momentum, 0)**2/connection[:, 0]+mass*gravity*com[:, 1]
    return np.column_stack((momentum, connection[:, 0], com_v, com[:, 1], useful))


def main():
    import json
    import time
    preparation_start = time.perf_counter()
    import gymnasium

    root = Path('benchmarks/weight_programming_sol61')
    source = root/'programmed_rotary_stance_v2_warm_endpoint_v1.npz'
    air_source = root/'programmed_spoke_feedback_v1.npz'
    artifact = root/'programmed_rotary_stance_v4.npz'
    output = artifact.with_suffix('.json')
    keep = (*WEIGHT_NAMES[:-5], 'qshape', 'spoke_radii', 'spoke_center_radii',
            'leg_mass', 'target_omega', 'endpoint_geom_ids', 'endpoint_geom_local')
    with np.load(source, allow_pickle=False) as saved:
        weights = {key: saved[key].copy() for key in keep}
        recorded = saved['public_observations'].copy()
    with np.load(air_source, allow_pickle=False) as saved:
        weights['air_gain'], weights['air_shape'] = saved['gain'].copy(), saved['qshape'].copy()
        for key in ('motor_A', 'motor_B'):
            if not np.array_equal(weights[key].astype(np.float32), saved[key].astype(np.float32)):
                raise ValueError('The90-scalar air feedback must share ORIGINAL A/B')
    if not np.array_equal(weights['qshape'].astype(np.float32), weights['air_shape']):
        raise ValueError('Original air and geometric spoke shapes must agree')
    weights['hidden_permutation'] = np.asarray([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]], dtype=np.float32)
    weights['pressure_readout'] = np.asarray([3., 0., 0.], dtype=np.float32)
    weights['hidden_reset'] = np.asarray([1., 0., 0.], dtype=np.float32)
    weights['format'] = np.asarray('programmed_rotary_stance_v4')
    np.savez_compressed(artifact, **weights)
    actual_weights = load_weights(artifact)
    with np.load(source, allow_pickle=False) as saved:
        if any(not np.array_equal(actual_weights[name], saved[name].astype(np.float32)) for name in WEIGHT_NAMES[:-5]):
            raise ValueError('Corrected v2 geometry/wrench/air coefficients must be preserved')
    reference = NumPyRotaryStancePolicy(artifact)
    library, build = build_kernel(artifact)
    actor = CompiledRotaryStancePolicy(artifact, library)
    env = gymnasium.make('HalfCheetah-v4')
    raw, _ = env.reset(seed=1)
    initial = raw.copy()
    model, data = env.unwrapped.model, env.unwrapped.data
    gears = np.asarray(model.actuator_gear)[:, 0].copy()
    report = dict(protocol='One actual1000-decision seed1 reset after128 sequential recurrent NumPy/C parity calls;250ms after reported preparation. Exploratory only, no training/heldout/baseline rerun/GPU.',
                  status='prepared', seed=1, budget_ms=250,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_v2_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  air90_source_sha256=hashlib.sha256(air_source.read_bytes()).hexdigest(), build=build,
                  preparation_after_top_level_imports_ms=(time.perf_counter()-preparation_start)*1000,
                  architecture=dict(deployed_scalar_entries=sum(value.size for value in actual_weights.values()),
                                    nonzero_entries=sum(np.count_nonzero(value) for value in actual_weights.values()),
                                    hidden_neurons=3, permutation_nonzero_weights=3, air_feedback_logical_scalars=90, learned_parameters=0),
                  recurrence=dict(P=weights['hidden_permutation'].tolist(), readout=weights['pressure_readout'].tolist(), reset=weights['hidden_reset'].tolist(),
                                  rule='p=readout dot h; action uses p and the current observation; h_next=P h exactly once per forward.',
                                  derivation='Desired0.3s rotation has0.15s half period; three50ms decisions give one pressure3 stance pulse and two pressure0 recovery actions, mean pressure1 per complete3-step cycle.',
                                  reset_protocol='Both NumPy and C hidden buffers reset before128-sequence parity and again after parity before the first true episode action. No event resets, external clock or warmup forward.',
                                  instance_ownership='Immutable C weights; input/output/hidden/diagnostic buffers belong to each Python actor instance, no global mutable hidden state.'),
                  head=dict(stance='Corrected v2 head: desired Fx,Fz,tau scaled by pressure before allocation; rho and torque/normal lever ratio preserved analytically. Beta and remaining swing/global COM-relative formulas unchanged.',
                            air='When pressure0, bypass FK/wrench/swing and apply exactly shared A*Omega^2+B+air_gain*[jointq-air_shape,jointv], motor clipped. No extra D compensation or v3 pump.'),
                  runtime='Explicitly recurrent pure frozen NPZ/C activation graph; raw17 and private3-neuron state only. No model, planner, optimizer, energy observer, external clock or environment query inside actor.',
                  numerical_limits='No fast math; C serial reductions/libm trig can differ from NumPy. Phase/hidden equality is required exact; action tolerance1e-4 is checked before episode.',
                  prediction='Periodic commanded unloading/recovery may avoid the quiet static v2 equilibrium; actual stance/flight and coherent acceleration are measured, not assumed.',
                  initial_raw17=initial.tolist())
    observations, actions, rewards, run_rewards, control_rewards, diagnostics, timings = [], [], [], [], [], [], []
    contact_counts, motor_work = [], []
    parity_indices = np.linspace(0, len(recorded)-1, 128, dtype=int)
    reference_actions, compiled_actions, reference_diagnostics, compiled_diagnostics = [], [], [], []
    reference.reset(); actor.reset()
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
        state_exact = np.array_equal(np.asarray(compiled_diagnostics)[:, :7], np.asarray(reference_diagnostics)[:, :7])
        worst = np.unravel_index(abs(error).argmax(), error.shape)
        report['parity'] = dict(sequential_forwards=128, selection='128 uniformly spaced recorded v2 observations; hidden advances across the entire sequence, no independent per-row reset.',
                                max_action_abs=float(abs(error).max()), action_rms=float(np.sqrt(np.mean(error**2))),
                                pressure_and_hidden_exact=bool(state_exact), bit_exact_actions=bool(np.array_equal(compiled_actions, reference_actions)),
                                worst_saved_index=int(parity_indices[worst[0]]), worst_motor=int(worst[1]),
                                diagnostic_max_abs_by_name=dict(zip(DIAGNOSTIC_NAMES, abs(diagnostic_error).max(axis=0).tolist())),
                                hidden_after128=actor.hidden.tolist(), ms=(time.perf_counter()-evaluation_start)*1000)
        if abs(error).max() > 1e-4 or not state_exact:
            report['status'] = 'parity_requires_review_no_episode'; return
        #128mod3=2: this reset is essential; no actor call is allowed before
        #the real first observation after resetting the private neurons.
        reference.reset(); actor.reset()
        if not np.array_equal(actor.hidden, actual_weights['hidden_reset']) or not np.array_equal(reference.hidden, actor.hidden):
            raise AssertionError('Both recurrent hidden states must reset to h0')
        report['episode_hidden_initial'] = actor.hidden.tolist()
        rollout_start = time.perf_counter()
        for tick in range(1000):
            if time.perf_counter() >= deadline:
                report['status'] = 'wall_budget_partial_episode'; break
            observations.append(raw.copy())
            started = time.perf_counter_ns(); action = actor(raw)
            timings.append((time.perf_counter_ns()-started)/1000)
            d = actor.diagnostics.copy()
            if not np.isfinite(action).all() or not np.isfinite(d).all():
                observations.pop(); report['status'] = 'nonfinite_action_or_neurons'; break
            previous_joints = raw[2:8].copy()
            raw, reward, terminated, truncated, info = env.step(action)
            motor_work.append(float((gears*action) @ (raw[2:8]-previous_joints)))
            contact_counts.append(int(data.ncon))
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
        diag = np.asarray(diagnostics)
        if rewards:
            features = coherent_diagnostics(np.vstack((observations, raw)), actual_weights)
            expected_pressure = np.resize(np.asarray([3., 0., 0.], dtype=np.float32), len(rewards))
            pressure_exact = np.array_equal(diag[:, 0], expected_pressure)
            if not pressure_exact:
                raise AssertionError('Episode pressure recurrence does not start3,0,0')
            stance, air = diag[:, 0] > 0, diag[:, 0] == 0
            report['first12_recurrent_steps'] = [dict(decision=i, pressure=float(d[0]), hidden_before=d[1:4].tolist(), hidden_after=d[4:7].tolist()) for i, d in enumerate(diag[:12])]
            report['recurrent_sequence'] = dict(pressure_exact_expected_pattern=bool(pressure_exact), pressure_mean=float(diag[:, 0].mean()),
                                               stance_decisions=int(stance.sum()), air_decisions=int(air.sum()), final_hidden=actor.hidden.tolist())
            report['physical_diagnostics'] = dict(actual_motor_work=float(sum(motor_work)),
                                                  H_range=[float(features[:, 0].min()), float(features[:, 0].max())],
                                                  Vcom_x_range=[float(features[:, 2].min()), float(features[:, 2].max())],
                                                  useful_energy_initial=float(features[0, 5]), useful_energy_final=float(features[-1, 5]),
                                                  last_native_phase_contact_free_fraction=float(np.mean(np.asarray(contact_counts)==0)),
                                                  air_last_native_phase_contact_free_fraction=float(np.mean(np.asarray(contact_counts)[air]==0)) if air.any() else None,
                                                  stance_last_native_phase_contact_free_fraction=float(np.mean(np.asarray(contact_counts)[stance]==0)) if stance.any() else None,
                                                  contact_scope='data.ncon outside actor after env.step: contacts used by the last native substep, not proof of contact absence throughout the50ms hold.',
                                                  energy_scope='Useful coherent energy feature from public observations and fixed compiled COM/H weights, not total native energy or integrated losses. Post-run batch FP64 arithmetic with the deployed FP32 constants.')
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
        report['inference'] = dict(calls=len(timings), median_us=float(np.median(timings)) if timings else None,
                                   p95_us=float(np.percentile(timings,95)) if timings else None, total_ms=float(sum(timings)/1000),
                                   scope='Observed single-row CPU recurrent ctypes/C actor including FP32 input copy and hidden update; physics excluded. No matched GPU speed claim.')
    except TimeoutError as exc:
        report['status'] = 'wall_budget_before_episode'; report['error'] = str(exc)
    finally:
        report['parity_and_native_calculation_ms'] = (time.perf_counter()-evaluation_start)*1000
        report['all_calculation_within_250ms'] = bool(report['parity_and_native_calculation_ms'] <= 250)
        if report['status'].startswith('actual1000_decision_reset_completed') and not report['all_calculation_within_250ms']:
            report['status'] = 'actual1000_decision_reset_completed_budget_exceeded'
        report['budget_scope'] = '250ms after imports/build/binding/model construction and seed1 reset. Includes128 sequence parity calls, explicit hidden resets, one actual episode and diagnostic summaries; final artifact IO separate.'
        np.savez_compressed(artifact, **weights, public_observations=np.asarray(observations), actions=np.asarray(actions),
                            rewards=np.asarray(rewards), run_rewards=np.asarray(run_rewards), control_rewards=np.asarray(control_rewards),
                            diagnostic_names=np.asarray(DIAGNOSTIC_NAMES), diagnostics=np.asarray(diagnostics), inference_us=np.asarray(timings),
                            hidden_before=np.asarray(diagnostics)[:, 1:4] if diagnostics else np.empty((0, 3)),
                            hidden_after=np.asarray(diagnostics)[:, 4:7] if diagnostics else np.empty((0, 3)),
                            pressure=np.asarray(diagnostics)[:, 0] if diagnostics else np.empty(0),
                            last_native_phase_contact_counts=np.asarray(contact_counts), held_interval_motor_work=np.asarray(motor_work),
                            coherent_feature_names=np.asarray(['H', 'I', 'Vcom_x', 'Vcom_z', 'Zcom', 'useful_energy']),
                            coherent_features=features if 'features' in locals() else np.empty((0, 6)), final_raw17=raw,
                            parity_saved_indices=parity_indices, parity_reference_actions=np.asarray(reference_actions),
                            parity_compiled_actions=np.asarray(compiled_actions), parity_reference_diagnostics=np.asarray(reference_diagnostics),
                            parity_compiled_diagnostics=np.asarray(compiled_diagnostics))
        report['artifact_sha256'] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        report['main_through_artifact_ms'] = (time.perf_counter()-preparation_start)*1000
        report['timing_scope_note'] = 'Main elapsed begins after top-level NumPy/ctypes imports; no whole-process end-to-end speed claim.'
        output.write_text(json.dumps(report,indent=2)+'\n')
        env.close()
        print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()

