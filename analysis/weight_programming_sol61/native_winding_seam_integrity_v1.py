"""Check winding-aware native closure against cyclic relabeling and 2pi symmetry.

These identities check the seam bookkeeping without claiming that the supplied
seed is feasible. Shift by a whole held-control interval; all native phase
defects must undergo the same permutation. A global 2pi torso shift is another
physical identity. Noninteger winding is explicitly rejected.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import gymnasium
import numpy as np

from analysis.weight_programming_sol61.native_forward_closure_v3 import ForwardCycle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    saved = np.load(args.source)
    q, u = saved['q'], saved['u']
    env = gymnasium.make('HalfCheetah-v4')
    before = time.perf_counter()
    deadline = before+.2
    cycle = ForwardCycle(env.unwrapped.model, q, u, deadline)
    zero = np.zeros(cycle.n*9+u.size)
    residual = cycle.residual(zero).reshape(-1, 9)
    k = 5
    shifted = np.vstack((q[k:-1], q[:k]+cycle.wrap, q[k]+cycle.wrap))
    second = ForwardCycle(env.unwrapped.model, shifted, np.roll(u, -1, axis=0), deadline)
    relabeled = second.residual(zero).reshape(-1, 9)
    rotated_q = q.copy()
    rotated_q[:, 2] += 2*np.pi
    third = ForwardCycle(env.unwrapped.model, rotated_q, u, deadline)
    rotated = third.residual(zero).reshape(-1, 9)
    invalid = q.copy()
    invalid[-1, 2] += .001
    try:
        ForwardCycle(env.unwrapped.model, invalid, u, deadline)
        rejects_fractional = False
    except ValueError:
        rejects_fractional = True
    cyclic_error = float(abs(relabeled-np.roll(residual, -k, axis=0)).max())
    periodic_error = float(abs(rotated-residual).max())
    report = dict(protocol='Native seam/symmetry integrity, not gait feasibility or reset performance',
                  source=str(args.source), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  winding_cycle_code_sha256=hashlib.sha256(Path(__file__).with_name('native_forward_closure_v3.py').read_bytes()).hexdigest(),
                  pitch_winding=cycle.winding, cyclic_relabel_error_max=cyclic_error,
                  global_2pi_error_max=periodic_error, rejects_noninteger_winding=rejects_fractional,
                  native_ms=(time.perf_counter()-before)*1000,
                  passed=cyclic_error<1e-8 and periodic_error<1e-8 and rejects_fractional)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    env.close()
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
