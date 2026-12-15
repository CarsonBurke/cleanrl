import numpy as np
import pytest
import torch

from cleanrl.ppo_continuous_action_direct_bellman_joint_v4 import (
    Prior,
    action_basis,
    moments,
    pooled_snapshot,
    solve_q,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("prior", [0.0, 1.5])
def test_expected_sarsa_full_equation(prior):
    torch.manual_seed(1)
    n = 2048
    x, y, d = torch.randn(3, n, 8, device="cuda", dtype=torch.double)
    x = x + 1
    d = d - 0.5
    r, p = torch.randn(2, n, device="cuda", dtype=x.dtype)
    v, vn, w, a, code = solve_q(
        x, y, d, r, 0.99, 0.001, 0.05, prior, p if prior else None
    )
    assert not code
    one = torch.ones_like(x[:, :1])
    phi = torch.cat((one, x, d), 1)
    target = torch.cat((one, y, torch.zeros_like(d)), 1)
    matrix = phi.T @ (phi - 0.99 * target) / n
    rhs = phi.T @ r / n
    matrix.diagonal()[1:9].add_(0.001)
    matrix.diagonal()[9:].add_(0.05)
    centered = d - d.mean(0)
    matrix[9:, 9:] += prior * centered.T @ centered / n
    rhs[9:] += prior * centered.T @ p / n
    ref = torch.linalg.solve(matrix, rhs)
    torch.testing.assert_close(v + a, phi @ ref)
    torch.testing.assert_close(vn, target @ ref)
    torch.testing.assert_close(w, ref[9:])


def test_prior_reexpresses_old_action_contrasts():
    torch.manual_seed(1)
    mean = np.zeros((16, 17), np.float32)
    scale = np.ones_like(mean)
    old = pooled_snapshot(mean, scale, "cuda")
    new = pooled_snapshot(mean + 0.2, scale * 1.1, "cuda")
    actor = torch.nn.Sequential(
        torch.nn.Linear(17, 32), torch.nn.Tanh(), torch.nn.Linear(32, 12)
    ).cuda()
    obs = torch.randn(512, 17, device="cuda")
    raw = obs * 1.1 + 0.2
    coeff = torch.randn(12, 34, device="cuda")
    previous = Prior(old, tuple(actor.parameters()), coeff)
    mu, std = moments(actor(raw))
    current = moments(torch.randn(512, 12, device="cuda"))
    weights = action_basis(raw, actor[:2](raw)) @ coeff.T

    def difference(u):
        z = (u - current[0]) / current[1]
        pred = previous.predict(obs, new, current, torch.cat((z, z.square() - 1), 1))
        original = (u - mu) / std
        return pred - (weights * torch.cat((original, original.square() - 1), 1)).sum(1)

    torch.testing.assert_close(
        difference(torch.rand_like(mu)),
        difference(torch.rand_like(mu)),
        atol=1e-4,
        rtol=1e-4,
    )


def test_consequence_tangent_matches_action_derivative():
    from cleanrl.ppo_continuous_action_direct_bellman_consequence_v5 import (
        fit_dynamics,
        tangent,
    )

    torch.manual_seed(1)
    x = torch.randn(1024, 23, device="cuda", dtype=torch.double)
    basis = x[:, :4]
    z = torch.randn_like(x[:, :3])
    directions = torch.randn(3, 4, 10, device="cuda", dtype=x.dtype)
    successor = x[:, :10] + torch.einsum("ba,bi,aij->bj", z, basis, directions)
    model, info = fit_dynamics(x, basis, z, successor, 1e-8)
    assert not info
    weight = torch.randn(16, 10, device="cuda", dtype=x.dtype)
    bias = torch.randn_like(weight[:, 0])
    jac = tangent(x, basis, model, weight, bias)

    def actual(action):
        y = x[:, :10] + torch.einsum("ba,bi,aij->bj", action, basis, directions)
        return (y @ weight.T + bias).tanh()

    _, derivative = torch.autograd.functional.jvp(actual, torch.zeros_like(z), z)
    torch.testing.assert_close(
        (jac * z[:, :, None]).sum(1), derivative, atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("variant", ["joint", "consequence"])
def test_saved_critic_reconstructs_advantages(variant):
    from cleanrl import (
        ppo_continuous_action_direct_bellman_consequence_v5 as consequence,
    )
    from cleanrl import ppo_continuous_action_direct_bellman_joint_v4 as joint

    module = joint if variant == "joint" else consequence
    torch.manual_seed(1)
    args = module.Args(prior=2)
    actor = torch.nn.Sequential(
        torch.nn.Linear(17, 96), torch.nn.Tanh(), torch.nn.Linear(96, 12)
    ).cuda()
    n = args.num_steps * args.num_envs
    obs = torch.randn(n, 17, device="cuda")
    norm = torch.stack((torch.zeros_like(obs[0]), torch.ones_like(obs[0])))
    pairs = torch.triu_indices(17, 17, device="cuda")
    prior = None
    with torch.no_grad():
        for _ in range(2):
            h = actor[:2](obs)
            logits = actor[2](h)
            actions = torch.rand(n, 6, device="cuda")
            current = moments(logits)
            z = (actions - current[0]) / current[1]
            terms = torch.cat((z, z.square() - 1), 1)
            v, vn, gradient, fit, code, prior = module.evaluate(
                actor,
                obs,
                0.8 * obs + 0.1 * torch.randn_like(obs),
                h,
                logits,
                actions,
                obs[:, 0],
                pairs,
                args,
                prior,
                norm,
            )
            assert not code and torch.isfinite(gradient).all()
            assert torch.isfinite(v).all() and torch.isfinite(vn).all()
            torch.testing.assert_close(
                prior.predict(obs, norm, current, terms), fit, atol=2e-5, rtol=2e-4
            )
            actor[2].bias.add_(0.1)
