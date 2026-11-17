"""Contracts for q_sale v23: AvgL1Norm actor, exact analytic Fisher, raw observation frame."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_avgl1_raw_v23 import (
    Agent,
    AvgL1HostActor,
    RawObservationFrame,
    analytic_beta_fisher_product,
    canonical_observation_pairs,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v23 mirrors CUDA actors")


def _agent(state_dim=17, action_dim=6):
    space = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (action_dim,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), np.float32),
    )
    args = SimpleNamespace(baseline_samples=4, zs_dim=32, hidden_dim=32)
    return Agent(space, args).cuda()


def test_analytic_fisher_product_matches_autograd_through_avgl1norm():
    torch.manual_seed(0)
    agent = _agent().double()
    actor = agent.actor
    # Raw-scale inputs, as v23 feeds them: velocities far outside [-1, 1].
    obs = (torch.randn(64, 17, device="cuda", dtype=torch.float64) * torch.linspace(0.3, 12, 17, device="cuda"))
    weights = tuple(p.detach().clone() for p in actor.parameters())
    w0, b0, w3, b3, w5, b5 = weights
    pre1 = F.linear(obs, w0, b0)
    scale1 = pre1.abs().mean(-1, keepdim=True).clamp(min=1e-8)
    normed1 = pre1 / scale1
    sign1 = pre1.sign()
    hidden1 = normed1.tanh()
    hidden2 = F.linear(hidden1, w3, b3).tanh()
    logits = F.linear(hidden2, w5, b5)
    slope = logits.sigmoid()
    alpha, beta = (1 + F.softplus(logits)).chunk(2, -1)
    common = -torch.polygamma(1, alpha + beta)
    aa, bb, cross = torch.polygamma(1, alpha) + common, torch.polygamma(1, beta) + common, common
    vector = torch.randn(sum(w.numel() for w in weights), device="cuda", dtype=torch.float64)

    analytic = analytic_beta_fisher_product(obs, normed1, scale1, sign1, hidden1, hidden2, slope,
                                            weights, aa, bb, cross, vector)

    names = [name for name, _ in actor.named_parameters()]
    def concentrations(flat):
        params, offset = {}, 0
        for name, w in zip(names, weights):
            params[name] = flat[offset:offset + w.numel()].view_as(w)
            offset += w.numel()
        return torch.cat((1 + F.softplus(torch.func.functional_call(actor, params, (obs,)))).chunk(2, -1), -1)
    base = torch.cat([w.flatten() for w in weights])
    tangent = torch.func.jvp(concentrations, (base,), (vector,))[1]
    da, db = tangent.chunk(2, -1)
    ga, gb = (aa * da + cross * db) / obs.shape[0], (cross * da + bb * db) / obs.shape[0]
    pullback = torch.func.vjp(concentrations, base)[1]
    (expected,) = pullback(torch.cat((ga, gb), -1))
    torch.testing.assert_close(analytic, expected, rtol=1e-10, atol=1e-12)


def test_host_actor_matches_cuda_actor_on_raw_observations():
    torch.manual_seed(1)
    agent = _agent()
    host = AvgL1HostActor(agent.actor, 16)
    for _ in range(3):
        with torch.no_grad():
            for p in agent.actor.parameters():
                p.add_(0.05 * torch.randn_like(p))
        host.refresh()
        obs = (np.random.default_rng(2).normal(size=(16, 17)) * np.linspace(0.3, 12, 17)).astype(np.float32)
        with torch.no_grad():
            expected = agent.actor(torch.as_tensor(obs, device="cuda")).cpu().numpy()
        np.testing.assert_allclose(host(obs), expected, rtol=1e-4, atol=1e-5)


def test_raw_frame_is_exact_identity_without_clamping():
    frame = RawObservationFrame(4, (17,))
    raw = np.random.default_rng(3).normal(size=(4, 17)).astype(np.float32) * 30
    np.testing.assert_array_equal(frame.normalize(raw), raw)
    np.testing.assert_array_equal(frame.raw, raw)
    means = torch.as_tensor(frame.means, dtype=torch.float32)
    scales = torch.as_tensor(np.sqrt(frame.variances + frame.epsilon), dtype=torch.float32)
    t = torch.as_tensor(raw)
    obs, _ = canonical_observation_pairs(t, t, torch.arange(4), means, scales)
    torch.testing.assert_close(obs, t, rtol=0, atol=0)
    assert obs.abs().max() > 10  # the v21 clamp would have cut these
