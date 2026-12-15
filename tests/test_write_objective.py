"""Enumerate a tiny writable critic to separate forecast manipulation from payoff."""
import pytest
import torch


@pytest.mark.parametrize("inflation", [-50., 0., 50.])
def test_verified_score_identity(inflation):
    # Three stochastic internal choices. The first stores knowledge, the
    # second inflates a forecast, the third permits successful use.
    logits = torch.tensor([.2, -.4, .7], device="cuda", dtype=torch.float64, requires_grad=True)
    p = logits.sigmoid()
    bits = torch.arange(8, device=p.device)[:, None] >> torch.arange(3, device=p.device)
    choices = (bits % 2).to(p.dtype)
    write, bluff, read = choices.T
    probability = torch.where(choices.bool(), p, 1 - p).prod(1)
    verified = write * read
    objective = probability @ verified
    exact, = torch.autograd.grad(objective, logits)
    with torch.no_grad():
        # Only information already available before a choice enters its baseline.
        forecasts = torch.stack((.1 * torch.ones_like(write), .3 * write,
                                 .3 * write + inflation * bluff, verified), 1)
        scores = (choices - p).diag_embed()
        differences = forecasts.diff(dim=1)
        trace = scores.cumsum(1)
        estimate = (trace * differences[..., None]).sum(1)
        direct = (scores * (verified[:, None] - forecasts[:, :-1])[..., None]).sum(1)
        torch.testing.assert_close(estimate, direct)
        torch.testing.assert_close(probability @ estimate, exact)
        assert exact[0] > 0 and exact[2] > 0
        assert abs(exact[1]) < 1e-12
        # Cutting credit at the next forecast would pay for manipulating it.
        local = probability @ (scores * differences[..., None]).sum(1)
        torch.testing.assert_close(local[1], inflation * p[1] * (1 - p[1]))
