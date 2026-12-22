import pytest
import torch
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_delight_v1 import Args, beta_tail_surprisal, score_cotangent
from cleanrl.shared.runtime import configure_runtime


@pytest.mark.parametrize("mode,scope", [("score_fisher", "all"), ("delight_fisher", "mean"), ("delight_fisher", "all")])
def test_score_matches_autograd(mode, scope):
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    args = Args(estimator=mode, gate_scope=scope)
    rng = torch.Generator(device="cuda").manual_seed(1)

    def draw(*shape):
        return torch.rand(*shape, generator=rng, device="cuda", dtype=torch.float64)

    a, b = [(1 + 5 * draw(13, 6)).requires_grad_() for _ in range(2)]
    x, twins = draw(5, 13, 6), draw(5, 13, 2)
    da, db, metrics = score_cotangent(a, b, x, twins, args)
    q = twins.mean(-1)
    u = torch.stack([row - torch.cat((q[:i], q[i + 1:])).mean(0) for i, row in enumerate(q)])
    logp = Beta(a, b).log_prob(x).sum(-1)
    if mode == "delight_fisher":
        surprise = beta_tail_surprisal(a, b, x, 12.)
        weight = 2 * torch.sigmoid(u * surprise / q.var(0).mean().sqrt())
        if scope == "mean":
            kappa = (a + b).detach()
            mean = a / (a + b)
            loc = Beta(kappa * mean, kappa * (1 - mean)).log_prob(x).sum(-1)
            logp = logp + (weight - 1) * loc
        else:
            logp = logp * weight
    ref = torch.autograd.grad((u * logp).mean(0).sum(), (a, b))
    torch.testing.assert_close((da, db), ref, rtol=1e-9, atol=1e-10)
    assert metrics.isfinite().all() and not metrics.requires_grad
    shifted = score_cotangent(a, b, x, twins + draw(1, 13, 1), args)
    torch.testing.assert_close(shifted, (da, db, metrics))
