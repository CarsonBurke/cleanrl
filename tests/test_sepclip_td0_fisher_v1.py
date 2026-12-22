"""CUDA contracts for sepclip_td0_fisher_v1's hand-derived natural actor step. Run through mlq."""
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cleanrl import ppo_continuous_action_sepclip_td0_fisher_v1 as m  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

OBS, ACT = 17, 6


@pytest.fixture(autouse=True)
def cuda_runtime():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    assert torch.cuda.is_available(), "CUDA is mandatory; submit contracts through mlq"


def make_agent(dtype=torch.float32, splitk=64, seed=0):
    torch.manual_seed(seed)
    envs = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (ACT,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (OBS,), np.float32),
    )
    agent = m.Agent(envs, splitk).cuda()
    with torch.no_grad():  # move off the near-uniform init so (α,β) and I_Beta vary
        agent.actor.head[0].weight.normal_()
        agent.actor.head[0].bias.uniform_(-1, 1)
        agent.actor.readout_gain.uniform_(0.5, 2.5)
    agent.normalize_matrices()
    return agent.to(dtype)


def module_alpha_beta(agent, x, params=None):
    names = {id(p): n for n, p in agent.actor.named_parameters()}
    tensors = m.actor_parameters(agent.actor)
    params = tensors if params is None else params
    logits = functional_call(agent.actor, {names[id(t)]: p for t, p in zip(tensors, params)}, (x,))
    return 1.0 + F.softplus(logits)


def random_tangent(params, generator):
    return tuple(torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=generator) for p in params)


def test_forward_matches_module():
    agent = make_agent()
    x = torch.randn(1024, OBS, device="cuda")
    params = m.actor_parameters(agent.actor)
    torch.testing.assert_close(m.actor_logits(params, x), agent.actor(x), rtol=1e-5, atol=1e-5)


def test_jvp_and_vjp_match_autograd():
    agent = make_agent(torch.float64, splitk=0)
    x = torch.randn(512, OBS, device="cuda", dtype=torch.float64)
    params = tuple(p.detach() for p in m.actor_parameters(agent.actor))
    generator = torch.Generator(device="cuda").manual_seed(1)
    tangent = random_tangent(params, generator)
    logits, cache = m.actor_forward_cache(params, x)
    _, reference = jvp(lambda *p: module_alpha_beta(agent, x, p), params, tangent)
    torch.testing.assert_close(m.actor_jvp(params, cache, x, tangent), reference, rtol=1e-10, atol=1e-10)

    cotangent = torch.randn(512, 2 * ACT, device="cuda", dtype=torch.float64, generator=generator)
    leaves = tuple(p.clone().requires_grad_() for p in params)
    expected = torch.autograd.grad(module_alpha_beta(agent, x, leaves), leaves, cotangent)
    for got, want in zip(m.actor_vjp(params, cache, x, cotangent), expected):
        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)


def test_fisher_product_matches_kl_hessian():
    """J^T I_Beta J v equals the double-backward Hessian of the exact joint KL at θ_old."""
    agent = make_agent(torch.float64, splitk=0)
    x = torch.randn(512, OBS, device="cuda", dtype=torch.float64)
    params = tuple(p.detach() for p in m.actor_parameters(agent.actor))
    old_alpha, old_beta = module_alpha_beta(agent, x).chunk(2, -1)
    logits, cache = m.actor_forward_cache(params, x)
    aa, bb, cross = m.beta_fisher_blocks(old_alpha, old_beta, x.shape[0])
    generator = torch.Generator(device="cuda").manual_seed(2)
    tangent = random_tangent(params, generator)

    def unclamped_kl(alpha, beta):
        a, b = old_alpha, old_beta
        value = (torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
                 - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(a + b)
                 + (a - alpha) * (torch.digamma(a) - torch.digamma(a + b))
                 + (b - beta) * (torch.digamma(b) - torch.digamma(a + b)))
        return value.mean(0).sum()

    leaves = tuple(p.clone().requires_grad_() for p in params)
    kl = unclamped_kl(*module_alpha_beta(agent, x, leaves).chunk(2, -1))
    gradient = torch.autograd.grad(kl, leaves, create_graph=True)
    directional = sum((g * t).sum() for g, t in zip(gradient, tangent))
    expected = torch.autograd.grad(directional, leaves)
    got = m.fisher_product(params, cache, x, aa, bb, cross, tangent)
    for g, e in zip(got, expected):
        torch.testing.assert_close(g, e, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("gate", [False, True])
def test_gradient_matches_straight_through_autograd(gate):
    """Prepared gradient = P ∇ mean(Â · logπ_st) at θ_old (delight v1's mean-scope construction)."""
    agent = make_agent(torch.float64, splitk=0)
    args = m.validate_args(m.Args(num_envs=4, num_steps=128, compile=False, capture_update=False,
                                  delight_gate=gate))
    step = m.NaturalActorStep(agent, args, torch.device("cuda"))
    x = torch.randn(args.batch_size, OBS, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        alpha, beta = module_alpha_beta(agent, x).chunk(2, -1)
        native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
    advantages = torch.randn(args.batch_size, device="cuda", dtype=torch.float64)
    surprisal = m.beta_tail_surprisal(alpha, beta, native, 20.0).double()
    params = tuple(p.detach() for p in m.actor_parameters(agent.actor))
    *_, gradient, gates = step._prepare_impl(params, x, native, advantages, surprisal)

    normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    expected_gates = torch.sigmoid(normalized * surprisal) if gate else torch.ones_like(normalized)
    torch.testing.assert_close(gates, expected_gates)
    leaves = tuple(p.clone().requires_grad_() for p in params)
    a, b = module_alpha_beta(agent, x, leaves).chunk(2, -1)
    total = a + b
    mean, kappa, mu = a / total, total.detach(), (a / total).detach()
    location = m.beta_log_density(mean * kappa, (1 - mean) * kappa, native).sum(-1)
    scale = m.beta_log_density(mu * total, (1 - mu) * total, native).sum(-1)
    logprob = expected_gates * (location - location.detach()) + (scale - scale.detach())
    expected = torch.autograd.grad((normalized * logprob).mean(), leaves)
    expected = m.flatten(m.tangent_project(params, list(expected)))
    torch.testing.assert_close(gradient, expected, rtol=1e-9, atol=1e-12)


def test_projected_operator_is_tangent_and_symmetric():
    agent = make_agent(torch.float64, splitk=0)
    args = m.validate_args(m.Args(num_envs=4, num_steps=128, compile=False, capture_update=False))
    step = m.NaturalActorStep(agent, args, torch.device("cuda"))
    x = torch.randn(args.batch_size, OBS, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        alpha, beta = module_alpha_beta(agent, x).chunk(2, -1)
        native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
    step.load_rollout(x, native, torch.randn(args.batch_size, device="cuda", dtype=torch.float64))
    size = step.gradient.numel()
    u, v = torch.randn(size, device="cuda", dtype=torch.float64), torch.randn(size, device="cuda", dtype=torch.float64)
    fu, fv = step._product_impl(u), step._product_impl(v)
    torch.testing.assert_close(u @ fv, v @ fu, rtol=1e-9, atol=1e-12)
    assert float(v @ fv) > 0
    for weight, part, axis in zip(step.base, step.split(fv), m.SPHERE_AXES):
        if axis is not None:
            assert float((weight * part).sum(axis).abs().max()) < 1e-10
    # The surrogate gradient lives in the same tangent space.
    for weight, part, axis in zip(step.base, step.split(step.gradient), m.SPHERE_AXES):
        if axis is not None:
            assert float((weight * part).sum(axis).abs().max()) < 1e-10


@pytest.mark.parametrize("compile_", [False, True])
@pytest.mark.parametrize("gate", [False, True])
def test_natural_step_respects_kl_budget(compile_, gate):
    agent = make_agent()
    args = m.validate_args(m.Args(num_envs=4, num_steps=512, compile=compile_, capture_update=compile_,
                                  delight_gate=gate))
    step = m.NaturalActorStep(agent, args, torch.device("cuda"))
    generator = torch.Generator(device="cuda").manual_seed(3)
    for rollout in range(3):
        x = torch.randn(args.batch_size, OBS, device="cuda", generator=generator)
        with torch.no_grad():
            alpha, beta = module_alpha_beta(agent, x).chunk(2, -1)
            native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
        # Advantage rewards pushing the first action dimension up: a real, learnable signal.
        advantages = (native[:, 0] - 0.5) + 0.1 * torch.randn(args.batch_size, device="cuda", generator=generator)
        report = step.train_rollout(x, native, advantages)
        assert report["fisher/accepted"] == 1.0, report
        assert 0.0 < report["fisher/kl"] <= args.kl_target, report
        assert report["fisher/kl"] > 0.5 * args.kl_target, report  # expansion reaches the boundary
        assert report["fisher/surrogate_gain"] >= 0.0
        assert report["fisher/cg_rel_residual"] < 0.1  # 80 damped iterations; approximate is expected
        assert 0 < report["fisher/cg_iters"] <= args.cg_iterations
        with torch.no_grad():  # independent check through the module forward
            new_alpha, new_beta = module_alpha_beta(agent, x).chunk(2, -1)
            kl = m.exact_beta_kl(alpha, beta, new_alpha, new_beta)
            assert float(kl) <= args.kl_target + 1e-5
            gain = (((new_alpha[:, 0] / (new_alpha[:, 0] + new_beta[:, 0]))
                     - (alpha[:, 0] / (alpha[:, 0] + beta[:, 0]))).mean())
            assert float(gain) > 0  # the mean of the rewarded dimension moved up
        for weight, axis in zip(m.actor_parameters(agent.actor), m.SPHERE_AXES):
            if axis is not None:
                norms = torch.linalg.vector_norm(weight, dim=axis)
                torch.testing.assert_close(norms, torch.ones_like(norms), rtol=1e-5, atol=1e-5)
