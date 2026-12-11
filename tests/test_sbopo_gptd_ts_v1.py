"""CUDA contracts for the SBOPO GPTD Thompson agent (v1); run through mlq."""
import math

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.sbopo import ppo_continuous_action_sbopo_gptd_ts_v1 as ts
from cleanrl.shared.runtime import configure_runtime


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "Run CUDA contracts through mlq"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_belief(**overrides):
    fields = dict(belief_features=256, zeta_dim=8, belief_lengthscales=(0.5, 1.0, 2.0),
                  belief_forgetting=(0.5, 1.0), belief_chunk=512, evidence_decay=1.0)
    fields.update(overrides)
    return ts.Belief(3, ts.Args(**fields), torch.device("cuda"))


def transitions(rows, generator):
    x = torch.randn(rows, 3, device="cuda", generator=generator)
    x_next = x + 0.3 * torch.randn(rows, 3, device="cuda", generator=generator)
    return x, x_next, torch.full((rows,), 0.9, device="cuda")


def test_planted_gptd_hyperparameters_are_recovered_and_calibrated():
    """Residuals drawn from the belief's own generative model must recover its kernel and scales.

    The critic absorbs every residual it has trained on, so each fresh batch's error delta is a draw
    from the current posterior with mean zero: w ~ N(0, Sigma_true), y = d^T w + noise."""
    belief = make_belief()
    g = torch.Generator(device="cuda").manual_seed(3)
    belief.start(transitions(8192, g)[0])
    true_config, prior_var, noise_var = 3, 30.0, 0.04  # configs are ell x lambda: (1.0, retention 1.0)
    for _ in range(12):
        x, x_next, discount = transitions(4096, g)
        precision = 1.0 / prior_var + belief.evals[true_config] / noise_var
        xi = torch.randn(belief.args.belief_features, device="cuda", generator=g)
        w = belief.evecs[true_config] @ (xi * precision.rsqrt())
        phi = belief.features(x)[true_config] - discount[:, None] * belief.features(x_next)[true_config]
        y = phi @ w + math.sqrt(noise_var) * torch.randn(4096, device="cuda", generator=g)
        stats = belief.update(x, x_next, discount, y)
    assert stats["belief/lengthscale"] == pytest.approx(math.sqrt(3.0))
    assert stats["belief/forgetting"] == 1.0
    assert abs(math.log10(stats["belief/prior_std"] ** 2 / prior_var)) < 0.75
    assert abs(math.log10(stats["belief/noise_std"] ** 2 / noise_var)) < 0.5
    assert 0.7 < stats["belief/z2"] < 1.4
    assert stats["belief/evidence_gain_per_row"] > 0


def test_thompson_root_is_the_posterior_covariance():
    belief = make_belief()
    g = torch.Generator(device="cuda").manual_seed(4)
    x, x_next, discount = transitions(4096, g)
    belief.start(x)
    belief.update(x, x_next, discount, torch.randn(4096, device="cuda", generator=g))
    c, pi, ni = belief.choice
    rebuilt = (belief.evecs[c] * belief.evals[c]) @ belief.evecs[c].T
    assert (rebuilt - belief.S[c]).norm() < 1e-4 * belief.S[c].norm()  # includes the null-floor truncation
    precision = 1.0 / belief.prior_var[pi] + belief.evals[c] / belief.noise_var[ni]
    root = (belief.evecs[c] * precision.rsqrt()) @ belief.evecs[c].T
    torch.testing.assert_close(belief.G, belief.sketch.T @ root)
    # root^2 inverts the posterior precision in its own eigenbasis
    sigma = (belief.evecs[c] / precision) @ belief.evecs[c].T
    assert (root @ root - sigma).norm() < 1e-4 * sigma.norm()


def test_unvisited_successor_uncertainty_propagates_backward():
    """Two states equidistant from a pinned state b: the one whose successor is b becomes certain, the one
    whose successor was never constrained keeps (nearly) prior uncertainty."""
    belief = make_belief(belief_forgetting=(1.0,), belief_lengthscales=(0.5,))
    g = torch.Generator(device="cuda").manual_seed(5)
    belief.start(transitions(4096, g)[0])
    a, a2 = torch.tensor([[0.0, 0.0, 0.0]], device="cuda"), torch.tensor([[1.0, 1.0, 0.0]], device="cuda")
    b, far = torch.tensor([[1.0, 0.0, 0.0]], device="cuda"), torch.tensor([[1.0, 4.0, 4.0]], device="cuda")
    xs = torch.cat([b.expand(200, -1), a, a2])
    xn = torch.cat([b.expand(200, -1), b, far])
    disc = torch.cat([torch.zeros(200, device="cuda"), torch.full((2,), 0.99, device="cuda")])
    belief.update(xs, xn, disc, torch.zeros(202, device="cuda"))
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
        proj, offset = torch.randn(23, 128, device="cuda"), torch.rand(128, device="cuda")
        G = torch.randn(8, 128, device="cuda")
        inputs = (obs, raw, torch.randn(64, 8, device="cuda"), proj, offset, G, 0.125)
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


def test_actor_starts_zeta_blind_and_exploit_rows_carry_no_bonus():
    args = ts.Args(zeta_dim=8, actor_hidden=32, hidden_dim=32, zs_dim=16)
    agent = ts.Agent(17, 6, args).cuda()
    obs = torch.randn(32, 17, device="cuda")
    torch.testing.assert_close(agent.actor(obs, torch.zeros(32, 8, device="cuda")),
                               agent.actor(obs, torch.randn(32, 8, device="cuda")))
    _, _, bonus_std, explore = ts.actor_loss(agent, obs, obs, torch.randn(32, 8, device="cuda"),
                                             torch.randn(23, 64, device="cuda"), torch.zeros(64, device="cuda"),
                                             torch.zeros(8, 64, device="cuda"), 0.1)
    assert bonus_std == 0 and explore == 0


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
