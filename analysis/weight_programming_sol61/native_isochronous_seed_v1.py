"""Reconstruct the recorded fixed-period velocity-lift seed, without optimizing.

The original construction command preceded this standalone reconstruction.
Only floating x translation changes; all shape coordinates and the torque
seed remain assets for subsequent unrestricted native closure. No gait score.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


def construct(root):
    source = json.loads((root/'native_gravity_cadence_v1.json').read_text())['audits'][0]
    tape = json.loads((root/'native_cycle_confirm_accepted_v1.json').read_text())['realized']['tape']
    q, v, u = np.asarray(source['q']), np.asarray(source['v']), np.asarray(tape)
    # Pinned native model timestep, recorded in the source audit's provenance.
    dt = .01
    target = 22.31043855945458
    old = (q[-1, 0]-q[0, 0])/((len(q)-1)*dt)
    q[:, 0] += (target-old)*np.arange(len(q))*dt
    seam = q[-1, 1:]-q[0, 1:]
    q[-1, 1:] = q[0, 1:]
    v[:, 0] += target-old
    return dict(q=q, v=v, u=u), seam


def main():
    root = Path('benchmarks/weight_programming_sol61')
    arrays, seam = construct(root)
    # Verify the existing artifact without rewriting its container or hash.
    path = root/'native_isochronous_seed_v1.npz'
    with np.load(path) as existing:
        errors = {k:float(abs(value-existing[k]).max()) for k,value in arrays.items()}
    if any(errors.values()):
        raise ValueError(f'Reconstruction differs from recorded seed: {errors}')
    report = dict(protocol='Array-exact reconstruction check; no dynamics or performance evaluation',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  existing_artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  maximum_array_errors=errors, original_non_x_position_seam=seam.tolist())
    (root/'native_isochronous_seed_v1_reconstruction.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
