import pytest
import torch
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_tilt_v2 import Args, action_tilt, projected_loss
from cleanrl.shared.runtime import configure_runtime


@pytest.mark.parametrize("k", [2, 10, 16])
def test_empirical_budget(k):
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    q = torch.linspace(-1, 1, k, device="cuda")[:, None].expand(k, 4).clone()
    q[:, 0] = 5
    q[1:, 1] = 1
    q[:-1, 2] = -1
    p, inv, _ = action_tilt(q, 0.05)
    kl = (p * (k * p).log()).sum(0)
    torch.testing.assert_close(kl[1:], torch.full_like(kl[1:], 0.05), atol=4e-5, rtol=0)
    assert inv[0] == 0
    torch.testing.assert_close(p[:, 0], torch.full_like(p[:, 0], 1 / k))
    shifted, scaled, _ = action_tilt(4 * q + 3, 0.05)
    torch.testing.assert_close(p, shifted, atol=4e-5, rtol=0)
    torch.testing.assert_close(inv, 4 * scaled, atol=1e-4, rtol=0)


@pytest.mark.parametrize("estimator", ["tilt_pathwise", "tilt_score"])
def test_frozen_temperature_gradient(estimator):
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    args = Args(estimator=estimator)
    a, b = [torch.full((12, 6), v, device="cuda", requires_grad=True) for v in (2., 3.)]
    dist = Beta(a, b)
    draws = dist.rsample((10,))
    q = draws.sin().sum(-1)
    loss, stats = projected_loss(a, b, draws, q, args)
    assert not stats.requires_grad
    _, inv, _ = action_tilt(q, args.tilt_kl)
    if estimator == "tilt_pathwise":
        ref = -(q * inv).logsumexp(0).mean()
    else:
        p = (q.detach() * inv).softmax(0)
        scores = dist.log_prob(draws.detach()).sum(-1)
        ref = -(p * (scores - scores.mean(0))).sum(0).mean()
    actual = torch.autograd.grad(loss, (a, b), retain_graph=True)
    expected = torch.autograd.grad(ref, (a, b))
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)
