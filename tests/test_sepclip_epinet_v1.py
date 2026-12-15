"""GPU contracts for the linear-index critic and the lagged GAE mixture."""
from types import SimpleNamespace

import pytest
import torch

from cleanrl import ppo_continuous_action_sepclip_epinet_v1 as epi
from cleanrl.shared.ppo_loop import compute_gae


@pytest.fixture
def rng():
    assert torch.cuda.is_available(), "Run through mlq with CUDA"
    epi.configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    return torch.Generator(device="cuda").manual_seed(1)


def trajectory(rng):
    steps, lanes, width = 37, 3, 1 + epi.Epinet.rank
    values = torch.randn(steps, lanes, width, generator=rng, device="cuda")
    finals = torch.randn(values.shape, generator=rng, device="cuda")
    tail = torch.randn(lanes, width, generator=rng, device="cuda")
    rewards = torch.randn(steps, lanes, generator=rng, device="cuda")
    terms, truncs = torch.zeros_like(rewards), torch.zeros_like(rewards)
    terms[3, 0] = terms[-1, 0] = 1
    truncs[5, 1] = truncs[-1, 1] = 1
    return SimpleNamespace(rewards=rewards, terminations=terms, truncations=truncs), values, finals, tail


def test_shared_index_projection_commutes_with_compiled_gae(rng):
    batch, values, finals, tail = trajectory(rng)
    rewards = torch.zeros_like(values)
    rewards[..., 0] = batch.rewards
    masks = batch.terminations, batch.truncations
    gae = epi.get_gae_fn(compiled=True, mode="default")
    actual = epi.vector_gae(gae, rewards, values, *masks, finals, tail, 0.99, 0.95)
    z = torch.randn(values.shape[-1], device="cuda", generator=rng)
    z[0] = 1
    expected = compute_gae(batch.rewards, values @ z, *masks, finals @ z, tail @ z, 0.99, 0.95)
    for packed, projected in zip(actual, expected):
        torch.testing.assert_close(packed @ z, projected, atol=2e-5, rtol=2e-5)


def test_mix_accounts_for_cross_covariance_and_sampling_penalty(rng):
    short = torch.tensor([[1., 0.]] * 4, device="cuda")
    long = torch.tensor([[1., 0.], [0., 1.], [0., 0.], [0., 0.]], device="cuda")
    gap = torch.tensor([0., 0., 0., 2.], device="cuda")
    expected = torch.tensor([0., 0.5, 1., 0.2], device="cuda")
    torch.testing.assert_close(epi.bootstrap_mix(short, long, gap), expected)


@pytest.mark.parametrize("actor_mix", [False, True])
def test_lagged_gate_and_unchanged_critic_targets(rng, actor_mix):
    batch, values, finals, tail = trajectory(rng)
    args = epi.Args(actor_mix=actor_mix)
    model = epi.Epinet(17, "cuda", rng)
    # Repeated features deliberately make the unregularized system singular.
    rows = batch.rewards.numel()
    features = torch.ones(rows, 128, device="cuda")
    prior = torch.zeros(rows, model.rank, device="cuda")
    gate = torch.full((rows,), 0.25, device="cuda")
    original_state = torch.cuda.get_rng_state()
    actor, critic, metrics = epi.epistemic_advantages(
        model, compute_gae, args, batch, values, tail, finals, features, prior, gate, rng,
    )
    assert torch.equal(original_state, torch.cuda.get_rng_state())
    inputs = (batch.rewards, values[..., 0], batch.terminations, batch.truncations,
              finals[..., 0], tail[..., 0], args.gamma)
    short, expected = compute_gae(*inputs, args.gae_lambda)
    long, _ = compute_gae(*inputs, args.long_lambda)
    torch.testing.assert_close(actor, short + 0.25 * (long - short) if actor_mix else short)
    torch.testing.assert_close(critic, expected)
    assert metrics["epinet/solve_info"] == 0
    assert model.weights.isfinite().all() and model.weights.abs().sum() > 0


def test_cost_weighted_gate_distinguishes_cheap_and_costly_decisions(rng):
    from cleanrl import ppo_continuous_action_sepclip_epinet_moments_v4 as moments

    short = torch.ones((2, 1), device="cuda")
    long = torch.zeros_like(short)
    gap = torch.tensor([0., 3.], device="cuda")
    gain, cost = moments.bootstrap_moments(short, long, gap)
    weight = moments.risk_weight(gain.mean(), cost.mean())
    shadow = epi.bootstrap_mix(short, long, gap).mean()
    torch.testing.assert_close(weight, torch.full_like(weight, 2 / 11))
    assert moments.risk_change(weight, gain, cost) < moments.risk_change(shadow, gain, cost)


def test_moment_gate_uses_previous_fit_and_preserves_critic(rng):
    from cleanrl import ppo_continuous_action_sepclip_epinet_moments_v4 as moments

    batch, values, finals, tail = trajectory(rng)
    args = moments.Args()
    model = moments.Epinet(17, "cuda", rng)
    rows = batch.rewards.numel()
    obs = torch.randn(rows, 17, device="cuda", generator=rng)
    hidden = torch.randn(rows, 64, device="cuda", generator=rng)
    features, prior, u, gate = model(obs, hidden)
    torch.testing.assert_close(u, prior)
    assert not gate.any()
    values[..., 1:] = u.view(*batch.rewards.shape, -1)
    inputs = (batch.rewards, values[..., 0], batch.terminations, batch.truncations,
              finals[..., 0], tail[..., 0], args.gamma)
    short, expected = compute_gae(*inputs, args.gae_lambda)
    long, _ = compute_gae(*inputs, args.long_lambda)
    for _ in range(2):
        weight = moments.risk_weight(gate[:, 0], gate[:, 1]).reshape_as(short)
        actor, critic, metrics = moments.epistemic_advantages(
            model, compute_gae, args, batch, values, tail, finals, features, prior, gate, rng,
        )
        torch.testing.assert_close(actor, short + weight * (long - short))
        torch.testing.assert_close(critic, expected)
        assert metrics["epinet/solve_info"] == 0
        features, prior, u, gate = model(obs, hidden)
        assert gate.isfinite().all() and gate.abs().sum() > 0
