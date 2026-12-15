import pytest
import torch

from scripts.benchmark_marginal_memory_v2 import FEE, RATIO, best_time, gain, likelihood_ratio

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
OPTIONS = dict(dtype=torch.float64, device="cuda")


def test_exact_marginal_and_mirror_directions():
    tau = torch.tensor([4, 64, 1024], **OPTIONS)
    short = torch.tensor(8, **OPTIONS)
    logits = torch.tensor([-1., .1, .5], requires_grad=True, **OPTIONS)
    pi = logits.softmax(-1)
    rewards = gain(tau, short, .8)
    exact, = torch.autograd.grad(pi @ rewards, logits)
    estimated = torch.zeros_like(pi)
    mirror = torch.zeros_like(pi)
    for length, rho in [(short, .8), (short*RATIO, -.8)]:
        # Evolve the binary Markov chain without the closed-form shortcut.
        stay = (1 + (-1/tau).exp()) / 2
        prob = torch.ones_like(stay)
        for _ in range(int(length)):
            prob = prob * stay + (1-prob) * (1-stay)
        corr = (-length/tau).exp()
        for aligned in (True, False):
            ratio = likelihood_ratio(pi, corr, torch.tensor(aligned, device="cuda"))
            joint = pi * (prob if aligned else 1-prob)
            torch.testing.assert_close(pi * ratio, joint / joint.sum())
            reward = (rho/2 if aligned else -rho/2) - FEE
            estimated += .5 * joint.sum() * reward * pi * (ratio - 1)
            mirror += .5 * joint.sum() * reward * (ratio - 1)
    torch.testing.assert_close(estimated, exact)
    torch.testing.assert_close(mirror, rewards - pi @ rewards)


def test_interior_optimum_and_reversed_control():
    short = torch.tensor([8, 512, 8192], **OPTIONS)
    tau = best_time(short).requires_grad_()
    optimum = gain(tau, short, .8)
    slope, = torch.autograd.grad(optimum.sum(), tau)
    torch.testing.assert_close(slope, torch.zeros_like(slope))
    assert (optimum > 0).all()
    candidates = torch.logspace(-2, 8, 1000, **OPTIONS)[:, None]
    assert (gain(candidates, short, .8) < optimum).all()
    assert (gain(candidates, short, -.8) < 0).all()
