import time

import pytest
import torch

from cleanrl.ppo_continuous_action_direct_bellman_v1 import (
    Args,
    bellman,
    beta_system,
    improve,
    joint_kl,
)
from cleanrl.shared.sampling import mode_beta_concentrations

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_projected_solution_and_reward_shift():
    torch.manual_seed(1)
    x = torch.randn(16384, 266, device="cuda")
    nxt = 0.5 * x + torch.randn_like(x)
    r = torch.randn_like(x[:, 0])
    y, yn, info = bellman(x, nxt, r, 0.99, 0.001)
    assert info == 0
    ones = torch.ones_like(r[:, None])
    z, zn = (torch.cat((a, ones), 1).double() for a in (x, nxt))
    matrix = z.T @ (z - 0.99 * zn) / len(z)
    matrix.diagonal()[:-1].add_(0.001)
    w = torch.linalg.solve(matrix, z.T @ r.double() / len(z))
    for value, state in ((y, z), (yn, zn)):
        torch.testing.assert_close(value, (state @ w).float(), atol=1e-4, rtol=1e-4)
    shifted = bellman(x, nxt, r + 10, 0.99, 0.001)[0]
    torch.testing.assert_close(shifted, y + 1000, atol=3e-4, rtol=0)


def test_scores_and_fisher_against_autograd():
    torch.manual_seed(1)
    h = torch.randn(512, 8, device="cuda")
    w = torch.randn(3, 2, 8, device="cuda") * 0.5
    u = torch.rand(512, 3, device="cuda").clamp(0.001, 0.999)
    adv = torch.randn_like(u[:, 0])

    def logits(weight):
        return h @ weight.transpose(0, 1).reshape(6, 8).T

    def dist(weight):
        return torch.distributions.Beta(
            *mode_beta_concentrations(logits(weight), "softplus"), validate_args=False
        )

    old = dist(w)
    g, f = beta_system(h, logits(w), u, adv)
    grad = torch.func.grad(lambda p: (dist(p).log_prob(u).sum(1) * adv).mean())(w)
    torch.testing.assert_close(g, grad.flatten(1), atol=2e-6, rtol=1e-4)
    v = torch.randn_like(w)
    kl = lambda p: joint_kl(logits(w), logits(p))
    _, fp = torch.autograd.functional.hvp(kl, w, v)
    torch.testing.assert_close(
        (f @ v.flatten(1).unsqueeze(-1)).squeeze(-1),
        fp.flatten(1),
        atol=2e-5,
        rtol=1e-4,
    )
    torch.testing.assert_close(
        kl(w + 0.1 * v).float(),
        torch.distributions.kl_divergence(old, dist(w + 0.1 * v)).sum(1).mean(),
        atol=1e-6,
        rtol=1e-4,
    )


def test_full_shape_update_budget():
    torch.manual_seed(1)
    args = Args()
    n = args.num_envs * args.num_steps
    h = torch.randn(n, args.width, device="cuda").tanh()
    head = torch.nn.Linear(args.width, 12, device="cuda")
    x = torch.randn(n, 266, device="cuda")
    nxt = torch.randn_like(x)
    r = torch.randn_like(x[:, 0])
    phases = []
    with torch.no_grad():
        for _ in range(24):
            old = head(h)
            u = torch.distributions.Beta(
                *mode_beta_concentrations(old, "softplus"), validate_args=False
            ).sample()
            torch.cuda.synchronize()
            start = time.perf_counter()
            y, yn, info = bellman(x, nxt, r, args.gamma, args.ridge)
            torch.cuda.synchronize()
            mid = time.perf_counter()
            kl, code, scale = improve(head, h, old, u, r + args.gamma * yn - y, args)
            torch.cuda.synchronize()
            phases.append((mid - start, time.perf_counter() - mid))
            assert not (code or info)
            assert 0 < scale and 0 < kl <= args.kl
            torch.testing.assert_close(joint_kl(old, head(h)), kl, atol=2e-6, rtol=1e-4)
    print(
        "median critic/actor ms",
        (1000 * torch.tensor(phases[4:]).median(0).values).tolist(),
    )


def test_adaptive_step_matches_measured_kl_and_learns_features():
    from cleanrl.ppo_continuous_action_direct_bellman_adaptive_v2 import Args, improve

    args = Args()
    torch.manual_seed(1)
    actor = torch.nn.Sequential(
        torch.nn.Linear(17, 96), torch.nn.Tanh(), torch.nn.Linear(96, 12)
    ).cuda()
    obs = torch.randn(args.num_steps * args.num_envs, 17, device="cuda")
    with torch.no_grad():
        actor[2].weight.zero_()
        actor[2].bias.zero_()
        stem = actor[0].weight.clone()
        for _ in range(8):
            old = actor(obs)
            u = torch.distributions.Beta(
                *mode_beta_concentrations(old, "softplus"), validate_args=False
            ).sample()
            adv = (obs[:, :6] * u).sum(1)
            kl, code, step = improve(actor, obs, actor[:2](obs), old, u, adv, args)
            assert not code and step > 0 and 0 < kl <= args.kl
            torch.testing.assert_close(
                kl, joint_kl(old, actor(obs)), atol=1e-6, rtol=1e-4
            )
        assert not torch.equal(stem, actor[0].weight)
        old = actor(obs)
        kl, code, step = improve(
            actor, obs, actor[:2](obs), old, u, torch.ones_like(adv), args
        )
        assert not code and step == 0 and kl == 0
        torch.testing.assert_close(actor(obs), old)
