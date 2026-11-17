"""Fixed rotary-stance activation graph, compiled to a private C99 kernel.

V2 changes only the physical target-height bug: material spoke radius includes
capsule radius. C arrays are generated algebraically from the saved FP32 NPZ;
the actor has no simulator, geometry model, optimizer, clock, or learned asset.
The optional main checks128 recorded observations, then attempts one complete
seed1 reset within a250ms calculation cap. Build time is reported separately.
"""
from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path

import numpy as np


WEIGHT_NAMES = ('incidence', 'position_weights', 'jacobian_weights',
                'point_origins', 'foot_incidence', 'radii', 'frequencies',
                'momentum_readout', 'inverse_gear', 'motor_A', 'motor_B',
                'swing_acceleration_mass', 'constants')
WEIGHT_SHAPES = ((7, 7), (10, 14), (70, 14), (5, 2), (2, 7), (2,),
                 (21, 6), (43, 7), (6,), (6,), (6,), (2,), (9,))


def load_weights(artifact):
    with np.load(artifact, allow_pickle=False) as saved:
        if str(saved['format']) != 'programmed_rotary_stance_v2':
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


C_GRAPH = r'''
static float dot(const float *a, const float *b, int count) {
    float result = 0.0f;
    for (int i = 0; i < count; ++i) result += a[i] * b[i];
    return result;
}

/* Immutable weights; caller owns input17/output6, permitting permanent buffers.
   All dynamics, contacts, observations and clocks remain outside this graph. */
void rotary_stance_action(const float *raw, float *output) {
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
    chunks = ['/* Generated fixed rotary-stance v2 graph; no fast-math. */\n#include <math.h>\n']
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
    cache_root = Path(cache_root) if cache_root is not None else Path('.cache/weight_programming_sol61/programmed_rotary_stance_v2')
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
        self._action.argtypes = [pointer, pointer]
        self._action.restype = None
        self._input = np.empty(17, dtype=np.float32)
        self.output = np.empty(6, dtype=np.float32)
        self._input_pointer = self._input.ctypes.data_as(pointer)
        self._output_pointer = self.output.ctypes.data_as(pointer)

    def forward(self, raw17):
        raw = np.asarray(raw17)
        if raw.shape != (17,):
            raise ValueError('Expected one public raw17 observation')
        np.copyto(self._input, raw, casting='unsafe')
        self._action(self._input_pointer, self._output_pointer)
        return self.output

    __call__ = forward


def main():
    import json
    import time
    import gymnasium
    from analysis.weight_programming_sol61.programmed_rotary_stance_v1 import ProgrammedRotaryStancePolicy

    directory = Path('benchmarks/weight_programming_sol61')
    old = directory / 'programmed_rotary_stance_v1.npz'
    artifact = directory / 'programmed_rotary_stance_v2.npz'
    output = artifact.with_suffix('.json')
    preparation_start = time.perf_counter()
    keep = (*WEIGHT_NAMES, 'qshape', 'spoke_radii', 'leg_mass', 'target_omega',
            'endpoint_geom_ids', 'endpoint_geom_local')
    with np.load(old, allow_pickle=False) as saved:
        weights = {name: saved[name].copy() for name in keep}
        recorded_states = saved['public_observations'].copy()
    old_z = float(weights['constants'][6])
    weights['spoke_center_radii'] = weights['spoke_radii'].copy()
    weights['spoke_radii'] += weights['radii']
    mu = weights['constants'][7]
    weights['constants'][6] = weights['spoke_radii'].mean() * (1-mu*mu) / (1+mu*mu)
    weights['format'] = np.asarray('programmed_rotary_stance_v2')
    np.savez_compressed(artifact, **weights)
    compiled_weights = load_weights(artifact)
    reference = ProgrammedRotaryStancePolicy(old)
    changes = []
    for name in WEIGHT_NAMES:
        before = getattr(reference, name)
        after = compiled_weights[name]
        indices = np.argwhere(before != after)
        changes.extend(dict(array=name, index=index.tolist(), before=float(before[tuple(index)]),
                            after=float(after[tuple(index)])) for index in indices)
        after.setflags(write=False)
        setattr(reference, name, after)
    if len(changes) != 1 or changes[0]['array'] != 'constants' or changes[0]['index'] != [6]:
        raise ValueError('V2 must change ONLY target height versus the executed v1 FP32 graph')
    library, build = build_kernel(artifact)
    actor = CompiledRotaryStancePolicy(artifact, library)
    report = dict(protocol='One actual seed1 HalfCheetah-v4 reset,1000 decisions if the250ms parity/evaluation cap permits; exploratory, no heldout or GPU comparison.',
                  budget_ms=250, seed=1, status='prepared', learned_parameters=0,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_v1_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
                  algorithm_changes=changes, spoke_center_radii=weights['spoke_center_radii'].tolist(),
                  spoke_material_radii=weights['spoke_radii'].tolist(),
                  old_target_z=old_z, new_target_z=float(compiled_weights['constants'][6]),
                  build=build, preparation_and_build_ms=(time.perf_counter()-preparation_start)*1000,
                  fixed_graph='Exactly the v1 head, including global COM-relative contact force/c_joint/I correction, allocation/eligibility and swing rules; sole algorithm change is material-radius target height.',
                  runtime='Immutable C99 float arrays and trig/dot/arithmetic/minmax only; private ctypes input/output buffers. No MuJoCo, geometry, optimizer, clock, learned neural asset, or online planning inside actor.',
                  numerical_limits='Serial C dot accumulation and libm sinf/cosf can differ from NumPy dot/vector trig; fast math disabled. fminf/fmaxf NaN behavior differs, so parity applies to finite observations.',
                  prediction='Compiling dispatch should permit completion cheaply; it does not imply the fixed contact reflex can launch or sustain the desired running/rotation.')
    observations, actions, rewards, run_rewards, control_rewards, timings = [], [], [], [], [], []
    parity_indices = np.linspace(0, len(recorded_states)-1, 128, dtype=int)
    parity_reference, parity_compiled = [], []
    env = None
    evaluation_start = time.perf_counter()
    deadline = evaluation_start + .245
    try:
        for index in parity_indices:
            raw = recorded_states[index]
            parity_reference.append(reference(raw).copy())
            parity_compiled.append(actor(raw).copy())
            if time.perf_counter() >= deadline:
                raise TimeoutError('Budget exhausted during pre-episode parity')
        difference = np.asarray(parity_compiled) - np.asarray(parity_reference)
        worst = np.unravel_index(np.abs(difference).argmax(), difference.shape)
        report['parity'] = dict(states=128, selection='128 uniformly spaced indices of saved v1 public observations, independent of reward.',
                                max_action_abs=float(abs(difference).max()), action_rms=float(np.sqrt(np.mean(difference**2))),
                                worst_saved_index=int(parity_indices[worst[0]]), worst_motor=int(worst[1]),
                                worst_reference=parity_reference[worst[0]].tolist(), worst_compiled=parity_compiled[worst[0]].tolist(),
                                bit_exact=bool(np.array_equal(parity_reference, parity_compiled)),
                                ms=(time.perf_counter()-evaluation_start)*1000)
        if abs(difference).max() > 1e-4:
            report['status'] = 'parity_requires_review_no_episode'
            return
        env = gymnasium.make('HalfCheetah-v4')
        raw, _ = env.reset(seed=1)
        report['initial_raw17'] = raw.tolist()
        rollout_start = time.perf_counter()
        for tick in range(1000):
            if time.perf_counter() >= deadline:
                report['status'] = 'wall_budget_partial_episode'
                break
            observations.append(raw.copy())
            start = time.perf_counter_ns()
            action = actor(raw)
            timings.append((time.perf_counter_ns()-start)/1000)
            if not np.isfinite(action).all():
                report['status'] = 'nonfinite_action'
                observations.pop()
                break
            raw, reward, terminated, truncated, info = env.step(action)
            actions.append(action.copy()); rewards.append(float(reward))
            run_rewards.append(float(info['reward_run'])); control_rewards.append(float(info['reward_ctrl']))
            if terminated or (truncated and tick != 999):
                report['status'] = 'early_environment_end'
                break
        else:
            report['status'] = 'actual1000_decision_reset_completed'
        report['rollout_ms'] = (time.perf_counter()-rollout_start)*1000
        report['final'] = dict(decisions=len(rewards), final_raw17=raw.tolist(),
                               late_mean_reward=float(np.mean(rewards[-120:])) if rewards else None,
                               late_mean_run_reward=float(np.mean(run_rewards[-120:])) if rewards else None,
                               total_turns=float((raw[1]-report['initial_raw17'][1])/(2*np.pi)),
                               saturation_fraction=float(np.mean(abs(np.asarray(actions)) >= 1-1e-7)) if actions else None)
        if len(rewards) == 1000 and report['status'] == 'actual1000_decision_reset_completed':
            report['episodic_return'] = float(sum(rewards))
            report['episode_run_reward'] = float(sum(run_rewards))
            report['episode_control_reward'] = float(sum(control_rewards))
        else:
            report['partial_accumulated_reward'] = float(sum(rewards))
        report['inference'] = dict(calls=len(timings), median_us=float(np.median(timings)) if timings else None,
                                   p95_us=float(np.percentile(timings,95)) if timings else None,
                                   total_ms=float(sum(timings)/1000),
                                   scope='Observed single-row ctypes/C fixed actor including FP64→FP32 input copy; excludes physics and offline compilation. No matched GPU speed claim.')
        report['architecture'] = dict(deployed_scalar_entries=sum(value.size for value in compiled_weights.values()),
                                      nonzero_entries=sum(np.count_nonzero(value) for value in compiled_weights.values()),
                                      trig_orientation_frequencies=7, trig_relative_frequencies=21,
                                      permanent_input_shape=[17], permanent_output_shape=[6])
    except TimeoutError as exc:
        report['status'] = 'wall_budget_before_episode'
        report['error'] = str(exc)
    finally:
        report['parity_and_evaluation_ms'] = (time.perf_counter()-evaluation_start)*1000
        report['budget_scope'] = '250ms evaluation cap covers128 NumPy/C parity calls, environment construction/reset, and one native episode. NPZ preparation/C compilation and final artifact IO measured separately.'
        np.savez_compressed(artifact, **weights, public_observations=np.asarray(observations), actions=np.asarray(actions),
                            rewards=np.asarray(rewards), run_rewards=np.asarray(run_rewards), control_rewards=np.asarray(control_rewards),
                            inference_us=np.asarray(timings), parity_saved_indices=parity_indices,
                            parity_reference_actions=np.asarray(parity_reference), parity_compiled_actions=np.asarray(parity_compiled),
                            final_raw17=np.asarray(raw) if 'raw' in locals() else np.empty(0))
        report['artifact_sha256'] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        report['evaluation_and_final_artifact_ms'] = (time.perf_counter()-evaluation_start)*1000
        output.write_text(json.dumps(report, indent=2)+'\n')
        if env is not None:
            env.close()
        print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
