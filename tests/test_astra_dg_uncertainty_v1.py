import pytest
import torch

from cleanrl.ppo_continuous_action_sepclip_dg_epinet_v1 import ResidualHead as Epinet, td_spread
from cleanrl.ppo_continuous_action_sepclip_dg_hetero_v1 import ResidualHead as Hetero
from cleanrl.shared.runtime import configure_runtime


@pytest.mark.parametrize("head_type", [Hetero, Epinet])
def test_residual_power_and_bootstrap(head_type):
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    head = head_type(1, "cuda", 1)
    obs = torch.tensor([[-1.], [-1.], [1.], [1.]], device="cuda").repeat(512, 1)
    delta = torch.tensor([-1., 1., -3., 3.], device="cuda").repeat(512)
    features, old = head(obs)
    assert head.fit(features, delta, delta) == 0
    pred = head(obs[:4])[1]
    assert old.count_nonzero() == 0
    torch.testing.assert_close(1 + pred[:, 0], delta[:4].square() / 5, atol=0.02, rtol=0)
    if head_type is Epinet:
        assert pred[:, 1:].norm() > 0
        assert head.fit(features, delta, torch.zeros_like(delta)) == 0
        assert head(obs[:4])[1][:, 1:].count_nonzero() == 0


def test_shared_index_cancels_and_respects_boundaries():
    u = torch.tensor([[1.], [2.], [1.], [4.]], device="cuda")
    boundary = torch.tensor([[7.], [6.], [5.]], device="cuda")
    slots = torch.tensor([1], device="cuda")
    terms = torch.tensor([[False, False], [True, False]], device="cuda")
    spread = td_spread(u, boundary, slots, terms, 1.)
    torch.testing.assert_close(spread, torch.tensor([0., 3., 1., 2.], device="cuda"))
