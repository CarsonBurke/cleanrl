"""Check score credit against the finite-horizon expected reward."""
import torch

from scripts.benchmark_persistent_writer import evaluate, rollouts


def test_credit():
    torch.manual_seed(1)
    desired = torch.tensor([[True, False], [False, True]], device="cuda")
    logits = torch.tensor([[.2, 1., -1.], [.4, -2., 2.]], device="cuda", requires_grad=True)
    for blocks in (1, 4):
        expected = evaluate(logits.sigmoid(), desired, blocks, .1)[1]
        grad, = torch.autograd.grad(expected.sum(), logits)
        reward, scores = rollouts(logits.sigmoid(), desired, blocks, .1, True, 262144)
        estimate = ((reward - reward.mean(0)).unsqueeze(-1) * scores).mean(0)
        torch.testing.assert_close(reward.mean(0), expected, atol=.005, rtol=0)
        torch.testing.assert_close(grad, estimate, atol=.005, rtol=0)


def test_write_gradient_reverses():
    logits = torch.zeros(1, 2, device="cuda", dtype=torch.float64, requires_grad=True)
    desired = torch.ones(1, 1, dtype=torch.bool, device="cuda")
    for blocks, sign in ((512, -1), (1, 1)):
        value = evaluate(logits.sigmoid(), desired, blocks, .1)[1]
        grad, = torch.autograd.grad(value.sum(), logits)
        assert grad[0, 0].sign().item() == sign
