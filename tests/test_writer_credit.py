"""Check the local score estimator against exact terminal reward derivatives."""
import torch

from scripts.benchmark_writer_credit import episode, success


@torch.no_grad()
def test_terminal_credit():
    torch.manual_seed(1)
    p = torch.tensor([[.25, .8], [.75, .95]], device="cuda")
    for decay in (1., .95, 0.):
        for h in (0, 1, 8):
            reward, scores = episode(p, h, 262144, decay)
            expected = success(p, h)
            torch.testing.assert_close(reward.mean(0), expected, atol=.005, rtol=0.)
            # Each retention event has equal causal influence. Geometric traces
            # weight its contribution by elapsed decisions through the read.
            d = expected - .5
            jacobian = torch.stack((d * (1 - p[:, 0]) * decay**h,
                                    d * (1 - p[:, 1]) * sum(decay**i for i in range(h))), -1)
            estimate = (scores * (reward - expected).unsqueeze(-1)).mean(0)
            torch.testing.assert_close(estimate, jacobian, atol=.005, rtol=0.)


def test_memory_survival():
    # Writing true evidence is useless if the next distractor erases it.
    p = torch.tensor([[0., 1.], [1., 0.], [1., 1.]], device="cuda")
    expected = torch.tensor([.5, .5, 1.], device="cuda")
    torch.testing.assert_close(success(p, 1024), expected)
