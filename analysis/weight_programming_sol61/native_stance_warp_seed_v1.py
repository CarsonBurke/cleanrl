"""Keep stride period while accelerating only contact-phase shape motion.

A uniform speed lift made every loaded foot slide forward and brake. Here
source phase runs speed_ratio times faster at observed loaded phases and
slower in flight, with the original period retained. At loaded phases this
preserves the sign of world foot velocity under the matching forward-speed
lift. All poses and torques are subsequently free in the closure solver.
This is a mechanics-informed seed, not a feasible controller.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq

from analysis.weight_programming_sol61.native_stance_slip_audit_v1 import audit


def main():
    root = Path('benchmarks/weight_programming_sol61')
    source_path = root/'native_gravity_cadence_v1.json'
    tape_path = root/'native_cycle_confirm_accepted_v1.json'
    contact_path = root/'native_stance_slip_audit_v1.json'
    source = json.loads(source_path.read_text())['audits'][0]
    source_q = np.asarray(source['q'])
    source_tape = np.asarray(json.loads(tape_path.read_text())['realized']['tape'])
    loaded = np.array([bool(r['contacts']) for r in json.loads(contact_path.read_text())['arms']['source']['rows']])
    env = gymnasium.make('HalfCheetah-v4')
    before = time.perf_counter()
    dt = env.unwrapped.model.opt.timestep
    n = len(source_q)-1
    period = n*dt
    old_speed = (source_q[-1, 0]-source_q[0, 0])/period
    ratio = 1.5
    target_speed = ratio*old_speed
    # Smooth shoulders around each observed contact; keep the loaded phases
    # themselves at ratio. This changes timing, not loaded pose geometry.
    weight = loaded.astype(float)
    for offset in range(1, 4):
        shoulder = .5*(1+np.cos(np.pi*offset/4))
        weight = np.maximum(weight, shoulder*np.roll(loaded, offset))
        weight = np.maximum(weight, shoulder*np.roll(loaded, -offset))
    slow = brentq(lambda c: np.sum(1/(c+(ratio-c)*weight))-n, .001, ratio,
                  xtol=1e-14, rtol=1e-14)
    phase_rate = slow+(ratio-slow)*weight
    source_times = np.arange(n+1)*dt
    physical_times = np.r_[0., np.cumsum(dt/phase_rate)]
    physical_times[-1] = period
    phase = PchipInterpolator(physical_times, source_times)(source_times)
    shape = source_q.copy()
    shape[:, 0] -= old_speed*source_times
    original_seam = shape[-1]-shape[0]
    shape[-1] = shape[0]
    q = CubicSpline(source_times, shape, bc_type='periodic')(phase)
    q[:, 0] += target_speed*source_times
    q[-1] = q[0]
    q[-1, 0] += target_speed*period
    previous = np.roll(q[:-1], 1, axis=0)
    previous[0, 0] -= target_speed*period
    v = (q[:-1]-previous)/dt
    action_phase = np.minimum((phase[:-1:5]/(5*dt)).astype(int), len(source_tape)-1)
    u = source_tape[action_phase]
    artifact = root/'native_stance_warp_seed_v1.npz'
    np.savez_compressed(artifact, q=q, v=np.vstack((v, v[0])), u=u,
                        source_phase=phase, source_phase_rate=phase_rate, source_loaded=loaded)
    report = dict(protocol='Contact-timed high-speed seed, not dynamically feasible gait or return',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  inputs_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (source_path, tape_path, contact_path)},
                  speed_ratio=ratio, target_speed=target_speed, period_seconds=period,
                  source_contact_fraction=float(loaded.mean()), flight_phase_rate=slow,
                  original_seam=original_seam.tolist(),
                  forward_contact_audit=audit(env.unwrapped.model, q, v, u, before+.2),
                  artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                  native_ms=(time.perf_counter()-before)*1000,
                  blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    (root/'native_stance_warp_seed_v1.json').write_text(json.dumps(report, indent=2)+'\n')
    env.close()
    print(json.dumps({k:v for k,v in report.items() if k!='forward_contact_audit'}, indent=2))
    print('contact', {k:v for k,v in report['forward_contact_audit'].items() if k!='rows'})


if __name__ == '__main__':
    main()
