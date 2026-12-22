"""fast_fused_rollout_indexed_v2: the indexed C rollout at actor width 64 and 256.

1. Width 64: bitwise identical to the v1 engine (same streams, transfer and normalizer state).
2. Widths 64 and 256, non-zero index head: the behavior Beta concentrations the engine acted with match the
   torch IndexedZsActor in fp64 at the recorded observations and per-step z (max rel err < 1e-4); v1
   rejects width 256 at create.
"""

import numpy as np
import pytest
import torch

import test_fast_fused_rollout_indexed as v1t
from test_fast_fused_rollout_indexed import T, _bits, _engine, _rel_err, _state, _torch_concentrations, _transfer_arrays


def _actor(beta_head, width, seed=3, index_scale=0.1):
    import types

    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import Encoder
    from cleanrl.ppo_continuous_action_qsd_opt_v3 import IndexedZsActor

    torch.manual_seed(seed)
    args = types.SimpleNamespace(actor_width=width, zs_dim=256, beta_head=beta_head, actor_arch="tanh",
                                 actor_blocks=3, ensemble_heads=v1t.K, index_width=v1t.IW)
    actor = IndexedZsActor(17, 6, args)
    encoder = Encoder(17, 6, 256, 256)
    with torch.no_grad():
        actor.head.weight.normal_(0.0, 0.1)
        actor.head.bias.normal_(0.0, 0.1)
        for p in (actor.index.x.weight, actor.index.x.bias, actor.index.z.weight, actor.index.out.weight):
            p.normal_(0.0, index_scale)
    assert actor.stem[0].weight.shape[0] == width
    return actor, encoder


def test_width64_bitwise_v1():
    from cleanrl.shared.fast_fused_rollout_indexed import FusedCheetahRolloutIndexed as V1
    from cleanrl.shared.fast_fused_rollout_indexed_v2 import FusedCheetahRolloutIndexed as V2

    actor, encoder = _actor("mode_softplus", 64)
    a = _engine(V1, actor, encoder, "mode_softplus", z_seed=99)
    b = _engine(V2, actor, encoder, "mode_softplus", z_seed=99)
    try:
        for rollout in range(2):
            ra, rb = a.engine.run(T), b.engine.run(T)
            assert ra[0] == rb[0] > 0
            for x, y in zip(ra[1:], rb[1:]):
                assert np.array_equal(_bits(x), _bits(y))
            for name, x in _transfer_arrays(a.transfer).items():
                assert np.array_equal(_bits(x), _bits(_transfer_arrays(b.transfer)[name])), (rollout, name)
            for name, x in _state(a).items():
                assert np.array_equal(_bits(x), _bits(_state(b)[name])), (rollout, name)
            assert np.array_equal(a.engine.step_z, b.engine.step_z)
    finally:
        a.engine.close(), b.engine.close()


@pytest.mark.parametrize("beta_head", ["softplus", "mode_softplus"])
@pytest.mark.parametrize("width", [64, 256])
def test_actions_match_torch_actor(width, beta_head):
    from cleanrl.shared.fast_fused_rollout_indexed_v2 import FusedCheetahRolloutIndexed as V2

    actor, encoder = _actor(beta_head, width)
    s = _engine(V2, actor, encoder, beta_head, z_seed=99)
    errs = []
    try:
        for _ in range(2):
            n_eps = s.engine.run(T)[0]
            assert n_eps > 0  # resets happened, so z was redrawn mid-rollout
            tr = _transfer_arrays(s.transfer)
            alpha, beta = _torch_concentrations(actor, encoder, tr["observations"], s.engine.step_z)
            errs.append(max(_rel_err(tr["behavior_alpha"], alpha), _rel_err(tr["behavior_beta"], beta)))
            base_alpha, _ = _torch_concentrations(actor, encoder, tr["observations"], None)
            assert np.median(np.abs(base_alpha - alpha) / base_alpha) > 1e-2, "index head must move the policy"
            native = tr["native_actions"]
            assert np.isfinite(native).all() and (native > 0).all() and (native < 1).all()
    finally:
        s.engine.close()
    print(f"\n[w={width} {beta_head}] max rel err vs torch fp64: {max(errs):.2e}")
    assert max(errs) < 1e-4


def test_v1_rejects_width_256():
    from cleanrl.shared.fast_fused_rollout_indexed import FusedCheetahRolloutIndexed as V1

    actor, encoder = _actor("mode_softplus", 256)
    with pytest.raises(RuntimeError, match="unsupported dimensions"):
        _engine(V1, actor, encoder, "mode_softplus", z_seed=99)
