"""Test joint-motion phase progress when a powered rolling cam stalls.

The v1 plant, repaired shape, torque cam, and feedback gains are unchanged.
During low body angular speed, forward joint-shape projection supplies phase
progress and a one-segment geometric lookahead supplies the next shape target.
Body angle anchors phase during rotation. No wall-clock oscillator is used.
The large witness closure seam is a separate limitation of both controllers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import numpy as np

from analysis.weight_programming_sol61.native_winding_cam_v1 import Cam, trial


class EventCam(Cam):
    def reset(self):
        self.virtual_phase = None
        self.lookup_angle = None
        self.events = []

    def target(self, angle):
        return super().target(angle if self.lookup_angle is None else self.lookup_angle)

    def action(self, state, feedback=True):
        body_phase = state[2] - self.origin
        if self.virtual_phase is None:
            self.virtual_phase = body_phase
        segment = float(np.median(np.diff(self.phase)))
        rotating = state[11] >= .5 * self.omega
        projection, projected_velocity = 0., 0.
        if rotating:
            self.virtual_phase = body_phase
        else:
            self.virtual_phase = max(self.virtual_phase, body_phase)
            current_shape = super().target(self.origin + self.virtual_phase)[1]
            next_shape = super().target(self.origin + self.virtual_phase + segment)[1]
            # Equal normalized motor correction defines joint-shape distance.
            weights = np.square(self.kp / self.gears)
            tangent = next_shape - current_shape
            length = float((weights * tangent) @ tangent)
            if length > 1e-12:
                projection = float((weights * tangent) @ (state[3:9] - current_shape) / length)
                projected_velocity = float((weights * tangent) @ state[12:18] / length)
                if projected_velocity > 0:
                    self.virtual_phase += np.clip(projection, 0., 1.) * segment
        stall = np.clip(1 - state[11] / (.5 * self.omega), 0., 1.)
        self.lookup_angle = self.origin + self.virtual_phase + stall * segment
        self.events.append(dict(body_phase=float(body_phase), virtual_phase=float(self.virtual_phase),
                                lookup_phase=float(self.lookup_angle-self.origin), rotating=bool(rotating),
                                joint_projection=projection, joint_phase_velocity=projected_velocity))
        return super().action(state, feedback)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--witness', type=Path, default=Path('benchmarks/weight_programming_sol61/native_ilqr_short_contact_v3.json'))
    args = parser.parse_args()
    witness = json.loads(args.witness.read_text())
    if witness['arguments']['start'] != 'reset':
        raise ValueError('Need the source-free ordinary-reset rolling witness')
    env = gymnasium.make('HalfCheetah-v4')
    model, data = env.unwrapped.model, env.unwrapped.data
    before = time.perf_counter()
    cam = EventCam(witness, model)
    cam.reset()
    report = dict(protocol='state-event winding cam restored-state diagnostic; reset result only if measured',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  base_controller_sha256=hashlib.sha256(Path('analysis/weight_programming_sol61/native_winding_cam_v1.py').read_bytes()).hexdigest(),
                  witness_sha256=hashlib.sha256(args.witness.read_bytes()).hexdigest(),
                  source_free=True, cam=cam.metadata,
                  phase_progress='Forward actual joint-shape projection with positive measured tangent velocity; body-angle anchor at omega>=half witness mean.',
                  phase_lookahead='One median observed phase segment, activated by body angular-speed deficit.',
                  blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    try:
        result = trial(model, data, cam, cam.initial, True, 240)
        report['restored'] = result
        report['restored_phase_events'] = cam.events
        report['restored_virtual_turns'] = (cam.events[-1]['virtual_phase'] - cam.events[0]['virtual_phase']) / (2*np.pi)
        print('restored', {k:v for k,v in result.items() if not isinstance(v,list)}, flush=True)
        credible = result['maximum_forward_turns'] >= 2 and result['late_pace'] > 2
        if credible and (time.perf_counter()-before) < .25:
            seed = 617152
            env.reset(seed=seed)
            initial = np.r_[data.qpos, data.qvel]
            cam.reset()
            result = trial(model, data, cam, initial, True, 1000)
            report['ordinary_reset'] = dict(seed=seed, **result)
            report['ordinary_reset_phase_events'] = cam.events
            print('ordinary_reset', {k:v for k,v in result.items() if not isinstance(v,list)}, flush=True)
        else:
            report['ordinary_reset_not_run'] = 'Repeated positive winding was not established; no full-reset benchmark justified.'
    finally:
        report['native_ms'] = (time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        env.close()
        print('native_ms', report['native_ms'])


if __name__ == '__main__':
    main()
