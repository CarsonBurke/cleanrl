from contextlib import closing

import hashlib
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_fast_rollouts import FastRollouts
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation
from cleanrl.weight_belief.evolved_writer_hc_v31 import mirrored
from cleanrl.weight_belief.evolved_writer_hc_v32 import FusedPopulation


@torch.no_grad()
def test_exact_writer():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    ref, fast = SquaredPopulation(274), FusedPopulation(274)
    center = torch.randn(ref.genes, device="cuda")
    center[:ref.writable] *= .15
    center[ref.writable:ref.split] *= ref.features ** -.5
    center[ref.split:] *= 32 ** -.5
    bank = mirrored(center, torch.randn(64, ref.genes, device="cuda"), .06)
    # The compiler can select a different reduction layout inside pytest.
    # Pin the production trainer's actual 1,370 float64 returns (job 1212).
    with closing(FastRollouts(fast, 128, 9, 1)) as fused:
        scores = fused.run(bank, center)
        assert hashlib.sha256(scores.tobytes()).hexdigest() == (
            "9824612079bc337221c46374d046130ea02bea18306caf64aa10b7e00c2af377"
        )
    batch = torch.cat((bank, bank, center.expand(18, -1)))
    ref.reset(batch)
    fast.reset(batch)
    for _ in range(10):
        x = torch.randn(274, 18, device="cuda")
        inputs = torch.cat((x[:, :17] * ref.units, ref.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
        feat = torch.cat((inputs, ref.w.flatten(1)), 1)
        expected_delta = ((feat[:, None] @ ref.encoder).relu().square() @ ref.readout).view_as(ref.w)
        ref.step(x)
        fast.step(x)
        torch.testing.assert_close(fast.delta, expected_delta, rtol=0, atol=0)
        torch.testing.assert_close(fast.previous, ref.previous, rtol=0, atol=0)
        torch.testing.assert_close(fast.w, ref.w, rtol=1e-6, atol=1e-7)
        ref.w.copy_(fast.w)  # Match the next actor input despite reduction order.
