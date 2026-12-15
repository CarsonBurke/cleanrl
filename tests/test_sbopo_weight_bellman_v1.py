"""GPU contracts for the conditional Gaussian readout posterior."""
import pytest
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_weight_bellman_v1 as wb
from cleanrl.shared.runtime import configure_runtime


@pytest.mark.parametrize("sample", [False, True])
@torch.no_grad()
def test_draw_consistent_normal_equations(sample):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    k, n, sigma = 4, 357, 0.4
    agent = wb.Agent(17, 6, wb.Args(draws=k, hidden_dim=32, zs_dim=32)).cuda()
    prior = torch.randn_like(agent.weights) * agent.tau
    if sample:
        agent.install(prior)
    def rand(*dims):
        return torch.randn(*dims, device="cuda")

    data = dict(obs=rand(n, 17), next_obs=rand(n, 17), reward=rand(n), action=rand(n, 6).tanh(),
                noise=rand(n, k, 2), discount=0.99 * (rand(n) > -1))
    fit, stats = wb.fit_weights(agent, data, prior, sigma, 103, sample)
    assert stats.max_residual <= 1e-10
    phi = agent.phi(data["obs"], data["action"]).double()
    lam = (sigma / agent.tau) ** 2
    for j in range(k):
        nxt = data["next_obs"]
        action = agent.actor(nxt, agent.codes[j].expand(n, -1))
        successor = agent.phi(nxt, action).double()
        for branch in range(2):
            d = phi[:, branch] - data["discount"][:, None] * successor[:, branch]
            y = data["reward"].double()
            if sample:
                y += sigma * data["noise"][:, j, branch].double()
            rhs = d.T @ y + (lam * prior[j, branch].double() if sample else 0)
            gram = d.T @ d + lam * torch.eye(d.shape[1], dtype=d.dtype, device=d.device)
            torch.testing.assert_close(fit[j, branch], torch.linalg.solve(gram, rhs), atol=2e-5, rtol=2e-5)
    pointers = agent.weights.data_ptr(), agent.codes.data_ptr()
    agent.install(fit)
    assert pointers == (agent.weights.data_ptr(), agent.codes.data_ptr())
    diag = wb.disagreement(agent, data["obs"])
    if sample:
        assert diag["belief/action_disagreement"] > 0
    else:
        assert diag["belief/action_disagreement"] < 1e-6
        assert diag["belief/q_disagreement"] < 1e-6


def test_actor_uses_fitted_weights_and_gradients():
    torch.manual_seed(1)
    agent = wb.Agent(17, 6, wb.Args(draws=4)).cuda()
    agent.install(torch.randn_like(agent.weights) * agent.tau)
    obs = torch.randn(256, 17, device="cuda")
    draw = torch.arange(len(obs), device="cuda") % 4
    action = agent.actor(obs, agent.codes[draw])
    features = agent.phi(obs, action)
    scores = torch.einsum("btd,ktd->bkt", features, agent.weights)
    expected = -scores[torch.arange(len(obs), device="cuda"), draw].amin(-1).mean()
    actual = wb.actor_loss(agent, obs, draw)
    params = list(agent.actor.parameters())
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, params), torch.autograd.grad(expected, params))


def test_relative_twin_bias_changes_code_but_common_shift_cancels():
    agent = wb.Agent(17, 6, wb.Args(draws=4)).cuda()
    weights = torch.zeros_like(agent.weights)
    weights[0, :, -1] = 2
    weights[1, 0, -1] = 2
    agent.install(weights)
    torch.testing.assert_close(agent.codes[0], agent.codes[2])
    assert not torch.equal(agent.codes[0], agent.codes[1])


@torch.no_grad()
def test_exact_conditional_covariance_including_null_direction():
    # The randomized fit is affine in its independent standard normals.
    # Propagate each coordinate vector, then form the covariance exactly.
    # All actors receive the same zero code to hold the design fixed.
    torch.manual_seed(1)
    n, width = 5, 8
    k = n + width
    agent = wb.Agent(3, 2, wb.Args(draws=k, hidden_dim=width - 1, zs_dim=8)).cuda()
    sigma = 0.3
    basis = torch.eye(k, dtype=torch.float64, device="cuda")
    prior = agent.tau * basis[:, None, :width].expand(-1, 2, -1)
    noise = basis[:, width:].T.unsqueeze(-1).expand(-1, -1, 2)
    data = dict(obs=torch.randn(n, 3, device="cuda"), next_obs=torch.randn(n, 3, device="cuda"),
                action=torch.randn(n, 2, device="cuda").tanh(), reward=torch.zeros(n, device="cuda"),
                discount=torch.full((n,), 0.99, device="cuda"), noise=noise)
    fit, _ = wb.fit_weights(agent, data, prior, sigma, n, True)
    action = agent.actor(data["next_obs"], agent.codes[:n])
    d = wb.design(agent.phi(data["obs"], data["action"]),
                  agent.phi(data["next_obs"], action)[None], data["discount"])[0, :, 0]
    cov = fit[:, 0].T @ fit[:, 0]
    identity = torch.eye(width, dtype=d.dtype, device=d.device)
    expected = torch.linalg.inv(identity / agent.tau**2 + d.T @ d / sigma**2)
    torch.testing.assert_close(cov, expected, atol=1e-6, rtol=1e-5)
    eig = torch.linalg.eigvalsh(cov)
    assert 0 < eig[0] < agent.tau**2
    torch.testing.assert_close(eig[-(width - n):], torch.full_like(eig[-(width - n):], agent.tau**2))


@torch.no_grad()
def test_terminal_reward_propagates_along_the_draws_policy():
    # A goes to B with zero reward. The two actions at B terminate with
    # rewards +2 and -1. Neither terminal successor can contribute value.
    class Chain:
        tau = 1.0
        codes = torch.tensor([[1.0], [-1.0]], device="cuda")

        @staticmethod
        def actor(obs, code):
            return code

        @staticmethod
        def phi(obs, action):
            index = torch.where(obs[:, 0] == 0, 0, 1 + (action[:, 0] < 0).long())
            return torch.eye(3, device="cuda")[index, None].expand(-1, 2, -1)

    data = dict(obs=torch.tensor([[0.], [1.], [1.]], device="cuda"),
                action=torch.tensor([[0.], [1.], [-1.]], device="cuda"),
                next_obs=torch.ones(3, 1, device="cuda"),
                reward=torch.tensor([0., 2., -1.], device="cuda"),
                discount=torch.tensor([0.9, 0., 0.], device="cuda"),
                noise=torch.zeros(3, 2, 2, device="cuda"))
    fit, _ = wb.fit_weights(Chain(), data, torch.zeros(2, 2, 3, device="cuda"), 1e-5, 2, True)
    expected = fit.new_tensor([[1.8, 2., -1.], [-0.9, 2., -1.]])
    torch.testing.assert_close(fit, expected[:, None].expand_as(fit))


@torch.no_grad()
def test_rollout_and_graph_replay_see_installed_weights():
    torch.manual_seed(1)
    agent = wb.Agent(17, 6, wb.Args()).cuda()
    obs = torch.randn(16, 17, device="cuda")
    draw = torch.arange(16, device="cuda") % 8
    mirror = wb.make_host_mirror(agent.actor.net, len(obs))
    mirror.refresh()
    result = torch.zeros((), device="cuda")

    def step():
        result.copy_(wb.actor_loss(agent, obs, draw))

    graph, = wb.capture_steps([step], optimizers=[], state_tensors=[result])
    window = wb.ReplayWindow()
    for _ in range(4):
        agent.install(agent.tau * torch.randn_like(agent.weights))
        window.replay(graph)
        torch.testing.assert_close(result, wb.actor_loss(agent, obs, draw))
        inputs = torch.cat((obs, agent.codes[draw]), 1)
        host = torch.from_numpy(mirror(inputs.cpu().numpy())).tanh()
        torch.testing.assert_close(host, agent.actor(obs, agent.codes[draw]).cpu(), atol=1e-6, rtol=1e-5)
