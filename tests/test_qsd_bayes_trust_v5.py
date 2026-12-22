"""CUDA float64 tests for qsd_bayes_trust_v5: the K-head ensemble reproduces the twin
critic at K = 2, the frozen prior is zero-sum across heads, per-state per-head
cotangents and their parameter-space assembly match autograd, and the SOCP blocks
reduce to the Fisher step and agree with the closed-form solvers."""
from __future__ import annotations

import pytest
import torch
from torch.distributions import Beta

from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
DTYPE = torch.float64
STATE, ACTION, ZS, HIDDEN = 17, 6, 32, 48


@pytest.fixture(scope="module")
def mod():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    import cleanrl.ppo_continuous_action_qsd_bayes_trust_v5 as module

    return module


def _inputs(gen, n=64):
    make = lambda *shape: torch.randn(*shape, device=DEVICE, dtype=DTYPE, generator=gen)
    return make(n, STATE), torch.rand(n, ACTION, device=DEVICE, dtype=DTYPE, generator=gen) * 2 - 1, make(n, ZS), make(n, ZS)


def test_two_heads_reproduce_twin_outputs_and_gradients(mod):
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import Critic

    torch.manual_seed(0)
    twin = Critic(STATE, ACTION, ZS, HIDDEN).to(DEVICE, DTYPE)
    ensemble = mod.EnsembleCritic(STATE, ACTION, ZS, HIDDEN, 2, prior_coef=0.0, twin=twin).to(DEVICE, DTYPE)
    gen = torch.Generator(device=DEVICE).manual_seed(1)
    inputs = [x.requires_grad_(True) for x in _inputs(gen)]
    cotangent = torch.randn(64, 2, device=DEVICE, dtype=DTYPE, generator=gen)
    q_twin, q_ens = twin(*inputs), ensemble(*inputs)
    torch.testing.assert_close(q_ens, q_twin, rtol=0, atol=1e-12)
    grads_twin = torch.autograd.grad((q_twin * cotangent).sum(), [*inputs, *twin.parameters()])
    grads_ens = torch.autograd.grad((q_ens * cotangent).sum(), [*inputs, *ensemble.parameters()])
    for a, b in zip(grads_twin[:4], grads_ens[:4]):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)
    by_name = dict(zip((name for name, _ in twin.named_parameters()), grads_twin[4:]))
    mapped = dict(zip((name for name, _ in ensemble.named_parameters()), grads_ens[4:]))
    for head, names in enumerate((("q01", "q1", "q2", "q3"), ("q02", "q4", "q5", "q6"))):
        for layer, name in enumerate(names):
            for kind in ("weight", "bias"):
                expected = by_name[f"{name}.{kind}"]
                got = mapped[f"{kind[0]}{layer}"][head]
                torch.testing.assert_close(got, expected.reshape(got.shape), rtol=0, atol=1e-12)


def test_per_head_inputs_and_head_slicing(mod):
    torch.manual_seed(2)
    critic = mod.EnsembleCritic(STATE, ACTION, ZS, HIDDEN, 8, prior_coef=0.5).to(DEVICE, DTYPE)
    critic.td_ms.fill_(4.0)
    critic.prior_readout -= critic.prior_readout.mean(0)  # re-center after the fp64 cast
    gen = torch.Generator(device=DEVICE).manual_seed(3)
    state, action, zsa, zs = _inputs(gen)
    shared = critic(state, action, zsa, zs)
    per_head = critic(state, action.expand(8, -1, -1), zsa.expand(8, -1, -1), zs)
    torch.testing.assert_close(per_head, shared, rtol=0, atol=1e-12)
    torch.testing.assert_close(critic(state, action, zsa, zs, heads=2), shared[:, :2], rtol=0, atol=1e-12)


def test_prior_is_zero_sum_unit_scale_and_action_sensitive(mod):
    torch.manual_seed(4)
    critic = mod.EnsembleCritic(STATE, ACTION, ZS, HIDDEN, 8, prior_coef=1.0).to(DEVICE, DTYPE)
    gen = torch.Generator(device=DEVICE).manual_seed(5)
    state, action, zsa, zs = _inputs(gen, 2048)
    prior = critic.prior(state, action, 8)
    assert prior.shape == (8, 2048)
    assert prior.sum(0).abs().max() < 1e-12
    assert 0.5 < prior.square().mean().sqrt() < 2.0
    other = critic.prior(state, torch.rand_like(action) * 2 - 1, 8)
    assert ((prior - other).square().mean() / prior.square().mean()) > 0.3
    critic.td_ms.fill_(9.0)
    with_prior = critic(state, action, zsa, zs)
    critic.prior_coef = 0.0
    without = critic(state, action, zsa, zs)
    torch.testing.assert_close(with_prior - without, 3.0 * prior.T, rtol=0, atol=1e-10)
    torch.testing.assert_close(with_prior.mean(-1), without.mean(-1), rtol=0, atol=1e-10)


def _toy_heads(gen, heads):
    w = torch.randn(heads, ACTION, device=DEVICE, dtype=DTYPE, generator=gen)
    u = torch.randn(heads, STATE, device=DEVICE, dtype=DTYPE, generator=gen) * 0.3

    def head_values(states, actions):  # actions (K, N, d) -> (N, K)
        linear = (actions * w[:, None]).sum(-1) + (states @ u.T).T
        return (torch.tanh(linear) + 0.1 * actions.square().sum(-1)).T

    return head_values


def test_head_cotangents_match_autograd(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(6)
    heads, samples, n = 3, 4, 32
    states = torch.randn(n, STATE, device=DEVICE, dtype=DTYPE, generator=gen)
    head_values = _toy_heads(gen, heads)
    alpha = 1 + torch.rand(n, ACTION, device=DEVICE, dtype=DTYPE, generator=gen) * 5
    beta = 1 + torch.rand(n, ACTION, device=DEVICE, dtype=DTYPE, generator=gen) * 5
    repeated = states.repeat(samples, 1)
    torch.manual_seed(7)
    g, _ = mod.head_cotangents(alpha, beta, lambda a: head_values(repeated, a), samples, heads)
    assert g.shape == (n, heads, ACTION, 2)
    for k in range(heads):
        a_ref, b_ref = alpha.clone().requires_grad_(True), beta.clone().requires_grad_(True)
        torch.manual_seed(7)
        native = Beta(a_ref.expand(samples, -1, -1), b_ref.expand(samples, -1, -1), validate_args=False).rsample()
        actions = (2 * native.clamp(1e-6, 1 - 1e-6) - 1).reshape(samples * n, ACTION)
        q = head_values(repeated, actions.expand(heads, -1, -1))[:, k]
        da, db = torch.autograd.grad(q.sum() / samples, (a_ref, b_ref))
        torch.testing.assert_close(g[:, k, :, 0], da, rtol=1e-9, atol=1e-11)
        torch.testing.assert_close(g[:, k, :, 1], db, rtol=1e-9, atol=1e-11)


def test_assembled_parameter_gradient_matches_pathwise_autograd(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(8)
    heads, samples, n = 4, 2, 48
    states = torch.randn(n, STATE, device=DEVICE, dtype=DTYPE, generator=gen)
    head_values = _toy_heads(gen, heads)
    weights = (torch.randn(STATE, 2 * ACTION, device=DEVICE, dtype=DTYPE, generator=gen) * 0.3).requires_grad_(True)

    def policy():
        return (1 + torch.nn.functional.softplus(states @ weights) * 4).chunk(2, -1)

    repeated = states.repeat(samples, 1)
    torch.manual_seed(9)
    alpha, beta = policy()
    g, _ = mod.head_cotangents(alpha, beta, lambda a: head_values(repeated, a), samples, heads)
    gbar = g.mean(1)
    surrogate = (torch.cat((alpha, beta), -1) * torch.cat((gbar[..., 0], gbar[..., 1]), -1).detach()).sum() / n
    (assembled,) = torch.autograd.grad(surrogate, weights)
    torch.manual_seed(9)
    alpha, beta = policy()
    native = Beta(alpha, beta, validate_args=False).rsample((samples,)).clamp(1e-6, 1 - 1e-6)
    actions = (2 * native - 1).reshape(samples * n, ACTION)
    q = head_values(repeated, actions.expand(heads, -1, -1))
    (reference,) = torch.autograd.grad(q.mean(), weights)
    torch.testing.assert_close(assembled, reference, rtol=1e-9, atol=1e-12)


def _blocks(gen, n=256):
    alpha = 1.5 + torch.rand(n, ACTION, device=DEVICE, dtype=DTYPE, generator=gen) * 50
    beta = 1.5 + torch.rand(n, ACTION, device=DEVICE, dtype=DTYPE, generator=gen) * 50
    common = -torch.polygamma(1, alpha + beta)
    aa, bb = torch.polygamma(1, alpha) + common, torch.polygamma(1, beta) + common
    fisher = torch.stack((torch.stack((aa, common), -1), torch.stack((common, bb), -1)), -2)
    g = torch.randn(n, 8, ACTION, 2, device=DEVICE, dtype=DTYPE, generator=gen)
    gbar = g.mean(1) * 3
    centered = g - g.mean(1, keepdim=True)
    sigma = torch.einsum("nkdi,nkdj->ndij", centered, centered) / 7
    return fisher, sigma, gbar, centered


def test_socp_blocks_identity_and_kkt_consistency(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(10)
    fisher, sigma, gbar, centered = _blocks(gen)
    M, g_eff, active = mod.posterior_metric_blocks(fisher, sigma, gbar, 2.0, 0.0, 0.0)
    assert torch.equal(M, fisher) and torch.equal(g_eff, gbar) and bool(active.all())
    lam_kl, lam_epi, kappa = 2.0, 0.7, 0.8
    M, g_eff, active = mod.posterior_metric_blocks(fisher, sigma, gbar, lam_kl, lam_epi, kappa, newton_steps=40)
    H = lam_kl * fisher + lam_epi * sigma
    _, d_ref, active_ref = mod.socp_kkt_nu(H, sigma, gbar, kappa, newton_steps=40)
    assert torch.equal(active, active_ref) and 0 < float(active.double().mean()) < 1
    d = torch.linalg.solve(lam_kl * M, g_eff.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(d, d_ref, rtol=1e-7, atol=1e-9)
    # K = 2: Sigma = v v', the closed form shifts the gradient.
    v = centered[:, 0]
    sigma1 = v.unsqueeze(-1) * v.unsqueeze(-2)
    M, g_eff, _ = mod.posterior_metric_blocks(fisher, sigma1, gbar, lam_kl, lam_epi, kappa, rank_one=v)
    d = torch.linalg.solve(lam_kl * M, g_eff.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(d, mod.socp_rank1(lam_kl * fisher + lam_epi * sigma1, gbar, v, kappa), rtol=1e-9, atol=1e-11)
