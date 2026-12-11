"""CUDA contracts for the SBOPO GPTD Thompson agent (v2: windowed exact posterior); run through mlq."""
import math

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_gptd_ts_v3 as ts
from cleanrl.shared.runtime import configure_runtime


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "Run CUDA contracts through mlq"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_belief(**overrides):
    fields = dict(belief_features=256, zeta_dim=8, belief_lengthscales=(0.5, 1.0, 2.0), belief_chunk=512,
                  evidence_decay=1.0)
    fields.update(overrides)
    return ts.Belief(3, ts.Args(**fields), torch.device("cuda"))


def transitions(rows, generator):
    x = torch.randn(rows, 3, device="cuda", generator=generator)
    x_next = x + 0.3 * torch.randn(rows, 3, device="cuda", generator=generator)
    return x, x_next, torch.full((rows,), 0.9, device="cuda")


def bellman_rows(belief, config, x, x_next, discount):
    return belief.features(x)[config] - discount[:, None] * belief.features(x_next)[config]


def test_planted_hyperparameters_are_recovered_and_calibrated():
    """A fixed delta = w^T phi, w ~ N(0, p I), observed through a growing window recovers its kernel and scales."""
    belief = make_belief()
    g = torch.Generator(device="cuda").manual_seed(3)
    x, xn, disc = transitions(2048, g)
    belief.start(x)
    true_config, prior_var, noise_var = 1, 30.0, 0.04
    w = math.sqrt(prior_var) * torch.randn(belief.args.belief_features, device="cuda", generator=g)
    xs, xns, discs = [], [], []
    for _ in range(8):
        x, xn, disc = transitions(2048, g)
        xs.append(x), xns.append(xn), discs.append(disc)
        X, XN, D = torch.cat(xs), torch.cat(xns), torch.cat(discs)
        y = bellman_rows(belief, true_config, X, XN, D) @ w
        y = y + math.sqrt(noise_var) * torch.randn(y.shape, device="cuda", generator=g)
        stats = belief.update(X, XN, D, y, 2048, prior_cap=1e8)
    assert belief.choice[0] == true_config
    assert abs(math.log10(stats["belief/prior_std"] ** 2 / prior_var)) < 0.75
    assert abs(math.log10(stats["belief/noise_std"] ** 2 / noise_var)) < 0.5
    assert 0.7 < stats["belief/z2"] < 1.4
    # The posterior mean recovers delta at fresh points within its own predictive spread.
    xt = torch.randn(512, 3, device="cuda", generator=g)
    phi = belief.features(xt)[true_config]
    c, pi, ni = belief.choice
    precision = 1.0 / belief.prior_var[pi] + belief.evals[c] / belief.noise_var[ni]
    var = ((phi @ belief.evecs[c]).square() / precision).sum(1)
    z = (phi @ w - phi @ belief.mu) / var.sqrt()
    assert 0.5 < z.square().mean() < 2.0


def test_prequential_score_and_mean_match_dense_gaussian():
    belief = make_belief(belief_features=64, belief_lengthscales=(1.0,),
                         prior_var_grid=(1.0, 1.0, 1), noise_var_grid=(-1.0, -1.0, 1))
    g = torch.Generator(device="cuda").manual_seed(4)
    x, xn, disc = transitions(600, g)
    belief.start(x)
    y = torch.randn(600, device="cuda", generator=g)
    fresh = 200
    stats = belief.update(x, xn, disc, y, fresh, prior_cap=1e8)
    D = bellman_rows(belief, 0, x, xn, disc).double()
    yd = y.double()
    cov = 10.0 * D @ D.T + 0.1 * torch.eye(600, device="cuda", dtype=torch.float64)
    old = slice(0, 400)
    full = torch.distributions.MultivariateNormal(torch.zeros(600, device="cuda", dtype=torch.float64), cov)
    part = torch.distributions.MultivariateNormal(torch.zeros(400, device="cuda", dtype=torch.float64), cov[old, old])
    expected = float(full.log_prob(yd) - part.log_prob(yd[old]))
    assert stats["belief/evidence_per_row"] * fresh == pytest.approx(expected, rel=1e-3, abs=1e-2)
    mu = torch.linalg.solve(torch.eye(64, device="cuda", dtype=torch.float64) / 10.0 + D.T @ D / 0.1,
                            D.T @ yd / 0.1)
    assert (belief.mu.double() - mu).norm() < 1e-3 * mu.norm()


def test_thompson_root_is_the_posterior_covariance():
    belief = make_belief()
    g = torch.Generator(device="cuda").manual_seed(5)
    x, x_next, discount = transitions(4096, g)
    belief.start(x)
    belief.update(x, x_next, discount, torch.randn(4096, device="cuda", generator=g), 4096, prior_cap=1e8)
    c, pi, ni = belief.choice
    precision = 1.0 / belief.prior_var[pi] + belief.evals[c] / belief.noise_var[ni]
    root = (belief.evecs[c] * precision.rsqrt()) @ belief.evecs[c].T
    torch.testing.assert_close(belief.G, belief.sketch.T @ root)
    sigma = (belief.evecs[c] / precision) @ belief.evecs[c].T
    assert (root @ root - sigma).norm() < 1e-4 * sigma.norm()


def test_prior_selection_respects_value_range_cap():
    belief = make_belief()
    g = torch.Generator(device="cuda").manual_seed(6)
    x, xn, disc = transitions(4096, g)
    belief.start(x)
    y = 30.0 * torch.randn(4096, device="cuda", generator=g)  # residuals that favour a huge prior
    uncapped = belief.update(x, xn, disc, y, 4096, prior_cap=1e8)["belief/prior_std"]
    capped = belief.update(x, xn, disc, y, 4096, prior_cap=4.0)
    assert capped["belief/prior_std"] <= 2.0 + 1e-6 < uncapped
    assert capped["belief/prior_at_cap"] == 1.0


def test_unvisited_successor_uncertainty_propagates_backward():
    """Two states equidistant from a pinned state b: the one whose successor is b becomes certain, the one
    whose successor was never constrained keeps (nearly) prior uncertainty."""
    belief = make_belief(belief_lengthscales=(0.5,))
    g = torch.Generator(device="cuda").manual_seed(7)
    belief.start(transitions(4096, g)[0])
    a, a2 = torch.tensor([[0.0, 0.0, 0.0]], device="cuda"), torch.tensor([[1.0, 1.0, 0.0]], device="cuda")
    b, far = torch.tensor([[1.0, 0.0, 0.0]], device="cuda"), torch.tensor([[1.0, 4.0, 4.0]], device="cuda")
    xs = torch.cat([b.expand(200, -1), a, a2])
    xn = torch.cat([b.expand(200, -1), b, far])
    disc = torch.cat([torch.zeros(200, device="cuda"), torch.full((2,), 0.99, device="cuda")])
    belief.update(xs, xn, disc, torch.zeros(202, device="cuda"), 202, prior_cap=1e8)
    sigma = (belief.evecs[0] / (1.0 + belief.evals[0] / 1e-2)) @ belief.evecs[0].T  # prior 1, noise 0.01
    phi = belief.features(torch.cat([a, a2]))[0]
    variance = (phi @ sigma * phi).sum(1)
    assert variance[1] > 5 * variance[0]


@pytest.mark.parametrize("loss", ["actor", "critic"])
def test_compiled_losses_match_eager(loss):
    args = ts.Args(zeta_dim=8, actor_hidden=32, hidden_dim=32, zs_dim=16)
    agent = ts.Agent(17, 6, args).cuda()
    obs, raw = torch.randn(64, 17, device="cuda"), torch.randn(64, 17, device="cuda")
    if loss == "actor":
        inputs = (obs, raw, torch.randn(64, 8, device="cuda"), torch.randn(23, 128, device="cuda"),
                  torch.rand(128, device="cuda"), torch.randn(8, 128, device="cuda"), torch.randn(128, device="cuda"),
                  0.125)
        fn = ts.actor_loss
    else:
        inputs = (obs, torch.rand(64, 6, device="cuda") * 2 - 1, torch.randn(64, 17, device="cuda"),
                  torch.rand(64, 6, device="cuda") * 2 - 1, torch.randn(64, device="cuda"),
                  torch.full((64,), 0.99, device="cuda"))
        fn = ts.critic_loss
    eager = fn(agent, *inputs)
    compiled = torch.compile(fn, fullgraph=True, dynamic=False)(agent, *inputs)
    for e, c in zip(eager, compiled):
        torch.testing.assert_close(c, e, rtol=1e-4, atol=1e-4)


def test_actor_starts_zeta_blind_and_exploit_rows_carry_no_spread():
    args = ts.Args(zeta_dim=8, actor_hidden=32, hidden_dim=32, zs_dim=16)
    agent = ts.Agent(17, 6, args).cuda()
    obs = torch.randn(32, 17, device="cuda")
    torch.testing.assert_close(agent.actor(obs, torch.zeros(32, 8, device="cuda")),
                               agent.actor(obs, torch.randn(32, 8, device="cuda")))
    _, _, spread_std, explore = ts.actor_loss(agent, obs, obs, torch.randn(32, 8, device="cuda"),
                                              torch.randn(23, 64, device="cuda"), torch.zeros(64, device="cuda"),
                                              torch.zeros(8, 64, device="cuda"), torch.zeros(64, device="cuda"), 0.1)
    assert spread_std == 0 and explore == 0


def test_chain_has_the_documented_known_answer():
    env = gym.make("ContinuousChain-v0")
    obs, _ = env.reset(seed=0)
    total, done = 0.0, False
    while not done:  # full speed until the goal region, then stand still
        obs, reward, terminated, truncated, _ = env.step(np.array([1.0 if obs[0] < 0.95 else 0.0], dtype=np.float32))
        total += reward
        done = terminated or truncated
    assert 50.0 < total < 51.0
    env.reset(seed=0)
    assert sum(env.step(np.zeros(1, dtype=np.float32))[1] for _ in range(100)) == 0.0
