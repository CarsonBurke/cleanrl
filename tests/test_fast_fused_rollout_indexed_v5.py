"""fast_fused_rollout_indexed_v5 at actor width 256: the default is bitwise v2; mean_action acts at the Beta mean."""
import functools

import numpy as np

from cleanrl.shared.fast_fused_rollout_indexed_v2 import FusedCheetahRolloutIndexed as V2
from cleanrl.shared.fast_fused_rollout_indexed_v5 import FusedCheetahRolloutIndexed as V5
from test_fast_fused_rollout_indexed import T, _bits, _engine, _state, _transfer_arrays
from test_fast_fused_rollout_indexed_v2 import _actor


def test_default_is_bitwise_v2():
    actor, encoder = _actor("mode_softplus", 256)
    a, b = (_engine(cls, actor, encoder, "mode_softplus", z_seed=99) for cls in (V2, V5))
    try:
        for _ in range(2):
            ra, rb = a.engine.run(T), b.engine.run(T)
            assert ra[0] == rb[0] > 0
            for arrays in (_transfer_arrays, lambda s: s.transfer and _state(s)):
                x, y = arrays(a.transfer if arrays is _transfer_arrays else a), arrays(b.transfer if arrays is _transfer_arrays else b)
                assert all(np.array_equal(_bits(x[name]), _bits(y[name])) for name in x)
    finally:
        a.engine.close(), b.engine.close()


def test_mean_action_is_the_beta_mean():
    actor, encoder = _actor("mode_softplus", 256)
    s = _engine(functools.partial(V5, mean_action=True), actor, encoder, "mode_softplus", z_seed=99)
    try:
        assert s.engine.run(T)[0] > 0
        tr = _transfer_arrays(s.transfer)
        alpha, beta = tr["behavior_alpha"].astype(np.float64), tr["behavior_beta"].astype(np.float64)
        assert np.abs(tr["native_actions"] - alpha / (alpha + beta)).max() < 1e-6
    finally:
        s.engine.close()
