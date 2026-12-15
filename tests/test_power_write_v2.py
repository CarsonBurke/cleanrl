"""Check the fused transform at v11's actual noncontiguous rollout layout."""

import numpy as np
import torch

from cleanrl.shared import power_write, power_write_v2
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime


def test_fused_replay_matches_eager_draws_and_rng_progress():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    n = 272
    output = torch.randn(n, 51, 25, device="cuda")
    mu = output[:, 1:].flatten(1)
    mu[0].zero_()
    kappa = output[:, 0, 12:13]
    kappa.copy_(torch.tensor([0., 1., 1e6, 1e12], device="cuda").repeat(n // 4).view(n, 1))
    alpha, beta = (output[:, 0, :12].abs() + 1).chunk(2, 1)

    def sample(module):
        return {"action": module.sample_beta(alpha, beta), "direction": module.power_direction(mu, kappa)}

    graph = RolloutStepGraph(lambda _: sample(power_write_v2), 2, n, (18,), "cuda")
    start = torch.cuda.get_rng_state()
    actions = [graph.step(np.zeros((n, 18), dtype=np.float32)).copy() for _ in range(2)]
    end = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(start)
    for action, direction in zip(actions, graph.outputs["direction"]):
        reference = sample(power_write)
        np.testing.assert_array_equal(action, reference["action"].cpu().numpy())
        torch.testing.assert_close(direction, reference["direction"], rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(direction.norm(dim=1), direction.new_ones(n), rtol=0, atol=2e-6)
    assert torch.equal(torch.cuda.get_rng_state(), end)
