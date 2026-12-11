"""The fused SepClip host forward must preserve every FP32 bit, including after refresh."""

import numpy as np
import pytest
import torch

from cleanrl.awr.ppo_continuous_action_ppo_sepclip_control_v1 import (
    ResidualHostMirror as ControlMirror,
)
from cleanrl.awr.ppo_continuous_action_ppo_sepclip_control_v1 import ResidualMLP
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sepclip_host_v1 import ResidualHostMirror

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


@pytest.mark.parametrize("rows,inputs,outputs", [(1, 17, 12), (16, 17, 12), (7, 11, 6)])
def test_sepclip_host_control_parity(rows, inputs, outputs):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    actor = ResidualMLP(inputs, outputs, 0.01).cuda()
    reference = ControlMirror(actor, rows)
    fused = ResidualHostMirror(actor, rows)
    x = np.empty((rows, inputs), dtype=np.float32)
    result = None
    for scale in (0, 1e-8, 1, 10, 0.25, 3):
        x[:] = rng.standard_normal(x.shape) * scale
        observed = fused(x)
        assert result is None or result is observed
        result = observed
        np.testing.assert_array_equal(
            observed.view(np.uint32), reference(x).view(np.uint32)
        )
        with torch.no_grad():
            for parameter in actor.parameters():
                parameter.add_(torch.randn_like(parameter) * 0.01)
        np.testing.assert_array_equal(
            fused(x).view(np.uint32), reference(x).view(np.uint32)
        )
        fused.refresh()
        reference.refresh()
        np.testing.assert_array_equal(
            fused(x).view(np.uint32), reference(x).view(np.uint32)
        )

    for bad in (x[:, :-1], x.astype(np.float64), x[:, ::-1]):
        with pytest.raises(ValueError):
            fused(bad)
