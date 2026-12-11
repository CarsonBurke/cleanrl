"""CUDA contracts for SBOPO-RLSVI v2 (exact linear-Gaussian RLSVI samples); run through mlq."""
import math

import pytest
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_rlsvi_v2 as rl
from cleanrl.shared.runtime import configure_runtime

OBS, ACT, K = 5, 2, 6


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "Run CUDA contracts through mlq"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(**overrides):
    args = rl.Args(actor_hidden=64, hidden_dim=64, zs_dim=32, halfspace_features=128, code_dim=8, **overrides)
    agent = rl.Agent(OBS, ACT, args).cuda()
    agent.halfspaces.start(torch.randn(8192, OBS, device="cuda"), torch.zeros(8192, ACT, device="cuda"))
    return agent, args


def chunk_inputs(agent, args, rows, generator, terminal=False):
    obs = torch.randn(rows, OBS, device="cuda", generator=generator)
    action = torch.rand(rows, ACT, device="cuda", generator=generator) * 0.2  # a narrow on-data action band
    next_obs = obs + 0.1 * torch.randn(rows, OBS, device="cuda", generator=generator)
    reward = obs[:, 0] + action[:, 0]
    discount = torch.zeros(rows, device="cuda") if terminal else torch.full((rows,), 0.99, device="cuda")
    noise = torch.randn(rows, K, device="cuda", generator=generator)
    codes = torch.randn(K, args.code_dim, device="cuda", generator=generator)
    return obs, obs, action, next_obs, next_obs, reward, discount, noise, codes


def test_solve_matches_closed_form_and_samples_have_the_posterior_covariance():
    g = torch.Generator(device="cuda").manual_seed(2)
    d, n, draws = 8, 60, 40_000
    design = torch.randn(n, d, device="cuda", generator=g)
    y0 = torch.randn(n, device="cuda", generator=g)
    sigma, beta = 0.5, 3.0
    lam = sigma ** 2 / beta ** 2
    gram = design.T @ design
    # closed form for one draw
    c, w0 = torch.randn(n, device="cuda", generator=g), beta * torch.randn(d, device="cuda", generator=g)
    moment = design.T @ (y0 + sigma * c)
    w, kept = rl.solve_samples(gram[None], moment[None], w0[None], torch.tensor(lam, device="cuda"), 1e-6)
    expected = torch.linalg.solve(gram + lam * torch.eye(d, device="cuda"), moment + lam * w0)
    torch.testing.assert_close(w[0], expected, rtol=1e-4, atol=1e-4)
    assert kept.item() == d
    # perturbed-target draws: Cov(w) = sigma^2 (G + l I)^-1, mean = (G + l I)^-1 D^T y0
    c = torch.randn(draws, n, device="cuda", generator=g)
    w0 = beta * torch.randn(draws, d, device="cuda", generator=g)
    w, _ = rl.solve_samples(gram.expand(draws, d, d), (y0 + sigma * c) @ design, w0,
                            torch.tensor(lam, device="cuda"), 1e-6)
    posterior = sigma ** 2 * torch.linalg.inv(gram + lam * torch.eye(d, device="cuda"))
    empirical = torch.cov(w.T)
    assert (empirical - posterior).norm() < 0.05 * posterior.norm()
    torch.testing.assert_close(w.mean(0), torch.linalg.solve(gram + lam * torch.eye(d, device="cuda"), design.T @ y0),
                               rtol=0.05, atol=0.02)


def test_null_directions_keep_the_prior_draw_exactly():
    d = 6
    design = torch.zeros(40, d, device="cuda")
    design[:, :3] = torch.randn(40, 3, device="cuda")  # data only ever touches the first 3 directions
    gram = design.T @ design
    moment = design.T @ torch.randn(40, device="cuda")
    moment[3:] = 1e-3  # rounding noise in the null space must not be amplified by 1 / lambda
    w0 = 100.0 * torch.randn(1, d, device="cuda")
    w, kept = rl.solve_samples(gram[None], moment[None], w0, torch.tensor(1e-8, device="cuda"), 1e-6)
    torch.testing.assert_close(w[0, 3:], w0[0, 3:], rtol=1e-3, atol=1e-2)
    assert kept.item() == 3


def fit(agent, args, inputs, beta, sigma, chunk=1024):
    rows = inputs[0].shape[0]
    d = args.hidden_dim + args.halfspace_features
    gram, moment = torch.zeros(K, d, d, device="cuda"), torch.zeros(K, d, device="cuda")
    with torch.no_grad():
        for start in range(0, rows, chunk):
            part = [x[start:start + chunk] for x in inputs[:-1]] + [inputs[-1]]
            g, m, _ = rl.posterior_chunk(agent, *part, torch.tensor(sigma, device="cuda"))
            gram += g
            moment += m
        prior = beta * torch.randn(K, d, device="cuda")
        return rl.solve_samples(gram, moment, prior, torch.tensor(sigma ** 2 / beta ** 2, device="cuda"), 1e-6)


def test_off_data_variance_stays_near_the_prior_while_on_data_shrinks():
    """The guarantee: half-spaces the data never enters are exact null directions, so the sample spread
    off-data is set by the prior, not by how a network happens to generalize."""
    global K
    agent, args = make_agent()
    g = torch.Generator(device="cuda").manual_seed(3)
    old, K = K, 64
    try:
        inputs = chunk_inputs(agent, args, 8192, g, terminal=True)
        beta, sigma = 50.0, 0.1
        w, kept = fit(agent, args, inputs, beta, sigma)
        obs, _, action = inputs[:3]
        with torch.no_grad():
            on = (agent.evaluate(obs, obs, action)[1] @ w.T).std(1).mean()
            flipped = -0.5 - 0.5 * torch.rand_like(action)
            off = (agent.evaluate(obs, obs, flipped)[1] @ w.T).std(1).mean()
    finally:
        K = old
    assert kept.mean() < w.shape[1]  # some directions are genuinely unconstrained
    assert on < 0.02 * beta
    assert off > 0.2 * beta
    assert off > 20 * on


def test_each_sample_bootstraps_through_its_own_action():
    agent, args = make_agent()
    g = torch.Generator(device="cuda").manual_seed(4)
    inputs = chunk_inputs(agent, args, 256, g)
    with torch.no_grad():
        agent.actor.net[0].weight[:, OBS:].normal_()  # make the policy depend on the code
        gram, moment, _ = rl.posterior_chunk(agent, *inputs, torch.tensor(0.3, device="cuda"))
        obs, raw, action, next_obs, raw_next, reward, discount, noise, codes = inputs
        twin, psi = agent.evaluate(obs, raw, action)
        for k in (0, K - 1):
            a_k = agent.actor(next_obs, codes[k].expand(256, -1))
            twin_next, psi_next = agent.evaluate(next_obs, raw_next, a_k)
            design = psi - discount[:, None] * psi_next
            y = reward + discount * twin_next.min(1).values - twin.mean(1) + 0.3 * noise[:, k]
            torch.testing.assert_close(gram[k], design.T @ design, rtol=1e-4, atol=1e-3)
            torch.testing.assert_close(moment[k], design.T @ y, rtol=1e-4, atol=1e-3)
        assert (gram[0] - gram[K - 1]).norm() > 1e-3 * gram[0].norm()  # different codes, different designs


def test_compiled_matches_eager():
    agent, args = make_agent()
    g = torch.Generator(device="cuda").manual_seed(5)
    inputs = chunk_inputs(agent, args, 128, g)
    obs, raw, action, next_obs, _, reward, discount, _, codes = inputs
    weights = torch.randn(K, args.hidden_dim + args.halfspace_features, device="cuda")
    sample = torch.randint(0, K, (128,), device="cuda", generator=g)
    calls = [
        (rl.posterior_chunk, (agent, *inputs, torch.tensor(0.3, device="cuda"))),
        (rl.critic_loss, (agent, obs, action, next_obs, reward, discount)),
        (rl.actor_loss, (agent, obs, raw, sample, codes, weights)),
    ]
    for fn, call in calls:
        eager = fn(*call)
        compiled = torch.compile(fn, fullgraph=True, dynamic=False)(*call)
        for e, c in zip(eager, compiled):
            torch.testing.assert_close(c, e, rtol=1e-4, atol=1e-3)


def test_exploit_rows_ascend_the_mean_critic_only():
    agent, args = make_agent()
    obs = torch.randn(32, OBS, device="cuda")
    codes = torch.randn(K, args.code_dim, device="cuda")
    weights = 100.0 * torch.randn(K, args.hidden_dim + args.halfspace_features, device="cuda")
    _, q, _ = rl.actor_loss(agent, obs, obs, torch.randint(0, K, (32,), device="cuda"), codes, weights)
    base = agent.q_values(obs, agent.actor(obs, torch.zeros(32, args.code_dim, device="cuda"))).mean(1).mean()
    torch.testing.assert_close(q, base)
    assert math.isfinite(q.item())
