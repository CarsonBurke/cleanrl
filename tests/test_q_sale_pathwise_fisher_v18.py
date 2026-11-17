"""Natural proposal geometry, fixed-Q gradients, CUDA capture ownership and hard KL."""
import ast
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_v18 import (
    Agent, Args, ActorTrainer, CriticTrainer, LAPBuffer, analytic_beta_fisher_product,
    exact_beta_kl, flat_actor, optimizer_checkpoint_state, split_actor, validate_args,
)
from cleanrl.shared.runtime import configure_runtime


@pytest.fixture(autouse=True)
def runtime():
    assert torch.cuda.is_available()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def system(dtype=torch.float32, **overrides):
    options = dict(num_envs=2, num_steps=8, actor_gradient_batch_size=8, actor_gradient_passes=2,
                   hidden_dim=16, zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=4,
                   target_update_samples=8, replay_capacity=32, actor_validation_samples=4,
                   actor_validation_batch_size=32, actor_kl_refinements=3)
    options.update(overrides)
    args = validate_args(Args(**options))
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32),
                             single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32))
    agent = Agent(spaces, args).cuda().to(dtype)
    return args, agent, ActorTrainer(agent, args, torch.device("cuda"))


def stage(agent, args):
    dtype = next(agent.actor.parameters()).dtype
    policy = torch.randn(args.batch_size, agent.state_dim, device="cuda", dtype=dtype)
    canonical = .3*policy+2
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(policy))
        native = Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1-1e-6)
        logprob = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1)
    labels = torch.zeros(args.batch_size, device="cuda", dtype=dtype)
    return policy, canonical, native, logprob, labels, alpha, beta


def test_critic_sale_and_raw_dataflow_are_identical_to_frozen_v17():
    root = Path(__file__).resolve().parents[1]/"cleanrl"
    def definitions(path):
        return {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(path.read_text()).body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    before = definitions(root/"ppo_continuous_action_q_sale_pathwise_canonical_v17.py")
    after = definitions(root/"ppo_continuous_action_q_sale_pathwise_fisher_v18.py")
    for name in ("Encoder", "Critic", "Agent", "ActorQView", "LAPBuffer", "CriticTrainer",
                 "canonical_observation_pairs", "normalize_rows", "normalized_gae_inputs", "lap_huber"):
        assert after[name] == before[name]
    args = validate_args(Args())
    assert args.actor_gradient_passes*args.batch_size*args.pathwise_samples == 10*16384
    assert not hasattr(args, "actor_lr") and not hasattr(args, "anneal_lr")
    assert optimizer_checkpoint_state(None) is None


def independent_autograd_fisher(agent, observations, vector):
    named = list(agent.actor.named_parameters())
    parameters = tuple(p for _, p in named)
    direction = tuple(split_actor(vector, parameters))
    def policy_parameters(*values):
        logits = torch.func.functional_call(agent.actor, {name: value for (name, _), value in zip(named, values)}, (observations,))
        return 1+torch.nn.functional.softplus(logits)
    _, tangent = torch.autograd.functional.jvp(policy_parameters, parameters, direction)
    da, db = tangent.double().chunk(2, -1)
    alpha, beta = agent.policy(observations)
    a, b = alpha.double(), beta.double()
    cross = -torch.polygamma(1, a+b)
    ga = ((torch.polygamma(1, a)+cross)*da+cross*db)/len(observations)
    gb = (cross*da+(torch.polygamma(1, b)+cross)*db)/len(observations)
    return flat_actor(torch.autograd.grad((alpha, beta), parameters,
                                         grad_outputs=(ga.to(alpha), gb.to(beta)))).detach()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_analytic_fisher_matches_independent_autograd_and_keeps_frozen_basis(dtype):
    args, agent, actor = system(dtype=dtype)
    policy, canonical, native, logprob, labels, _, _ = stage(agent, args)
    actor.load_rollout(policy, native, logprob, labels, canonical)
    vector = torch.randn_like(actor.cg_x).to(dtype)
    vector /= vector.norm()
    expected = independent_autograd_fisher(agent, policy, vector)
    actual = actor.fisher_product(vector)
    tolerance = 3e-6 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance/100)
    other = torch.randn_like(vector); other /= other.norm()
    product = actor.fisher_product(other)
    torch.testing.assert_close(vector@product, other@actual, rtol=tolerance*5, atol=tolerance/100)
    assert vector@actual >= 0
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.add_(torch.randn_like(p)*.1)
    torch.testing.assert_close(actor.fisher_product(vector), actual, rtol=0, atol=0)


def test_fisher_quadratic_matches_fp64_exact_forward_kl_second_difference():
    args, agent, actor = system(dtype=torch.float64)
    policy, canonical, native, logprob, labels, alpha, beta = stage(agent, args)
    actor.load_rollout(policy, native, logprob, labels, canonical)
    direction = torch.randn_like(actor.cg_x); direction /= direction.norm()
    base = [p.detach().clone() for p in agent.actor.parameters()]
    parts = split_actor(direction, actor.parameters)
    values = []
    with torch.no_grad():
        for sign in (-1, 1):
            for p, saved, tangent in zip(actor.parameters, base, parts):
                p.copy_(saved+sign*.001*tangent)
            a, b = agent.policy(policy)
            values.append(exact_beta_kl(alpha, beta, a, b))
        for p, saved in zip(actor.parameters, base):
            p.copy_(saved)
    torch.testing.assert_close(sum(values)/.001**2, direction@actor.fisher_product(direction), atol=1e-8, rtol=.003)


def test_captured_cg_matches_known_damped_system_and_freezes_after_convergence():
    args, agent, actor = system(dtype=torch.float64, actor_cg_iterations=80, actor_cg_tolerance=1e-10)
    policy, canonical, native, logprob, labels, _, _ = stage(agent, args)
    actor.load_rollout(policy, native, logprob, labels, canonical)
    diagonal = torch.linspace(.1, 1., actor.cg_x.numel(), device="cuda", dtype=torch.float64)
    actor.fisher_product = lambda vector: diagonal*vector
    actor.capture()
    rhs = torch.randn_like(actor.cg_x)
    solution, product, residual = actor.solve(rhs)
    torch.cuda.synchronize()
    torch.testing.assert_close(solution, rhs/(diagonal+args.actor_fisher_damping), rtol=1e-8, atol=1e-9)
    true = (rhs-product-args.actor_fisher_damping*solution).norm()/rhs.norm()
    torch.testing.assert_close(residual, true, rtol=1e-6, atol=1e-15)
    assert residual < args.actor_cg_tolerance
    assert actor.cg_count < args.actor_cg_iterations
    frozen = solution.clone()
    actor.graphs[1].replay()
    torch.testing.assert_close(actor.cg_x, frozen, rtol=0, atol=0)
    # A global .5 scalar clip cancels when the natural proposal is normalized.
    scaled, _, _ = actor.solve(.1*rhs)
    first = frozen/torch.sqrt((frozen*diagonal*frozen).sum())
    second = scaled/torch.sqrt((scaled*diagonal*scaled).sum())
    torch.testing.assert_close(first, second, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("zero_rhs", [False, True])
def test_captured_cg_nonpositive_curvature_or_zero_gradient_stops_without_state_corruption(zero_rhs):
    args, agent, actor = system(dtype=torch.float64)
    policy, canonical, native, logprob, labels, _, _ = stage(agent, args)
    actor.load_rollout(policy, native, logprob, labels, canonical)
    actor.fisher_product = lambda vector: -vector
    actor.capture()
    rhs = torch.zeros_like(actor.cg_x) if zero_rhs else torch.ones_like(actor.cg_x)
    solution, _, relative = actor.solve(rhs)
    torch.cuda.synchronize()
    torch.testing.assert_close(solution, torch.zeros_like(solution), atol=0, rtol=0)
    assert torch.isfinite(solution).all() and torch.isfinite(relative)
    assert int(actor.cg_failed) == int(not zero_rhs)
    assert int(actor.cg_count) == int(not zero_rhs)
    assert float(relative) == (0. if zero_rhs else 1.)


def test_capture_warmup_is_invisible_and_gradient_passes_do_not_write_any_parameters_or_grads():
    args, agent, actor = system()
    policy, canonical, native, logprob, labels, _, _ = stage(agent, args)
    actor.load_rollout(policy, native, logprob, labels, canonical)
    for p in agent.parameters():
        if p.requires_grad:
            p.grad = torch.full_like(p, 3.)
    before = {name: (p.detach().clone(), None if p.grad is None else p.grad.clone()) for name, p in agent.named_parameters()}
    random_state = torch.cuda.get_rng_state()
    actor.capture()
    torch.cuda.synchronize()
    torch.testing.assert_close(actor.gradient_sum, torch.zeros_like(actor.gradient_sum), atol=0, rtol=0)
    torch.testing.assert_close(torch.cuda.get_rng_state(), random_state, atol=0, rtol=0)
    actor.graphs[0].replay()
    first = actor.gradient_sum.clone()
    actor.graphs[0].replay()
    torch.cuda.synchronize()
    assert not torch.equal(actor.gradient_sum, 2*first)
    for name, p in agent.named_parameters():
        value, gradient = before[name]
        torch.testing.assert_close(p, value, atol=0, rtol=0)
        if gradient is not None:
            torch.testing.assert_close(p.grad, gradient, atol=0, rtol=0)
    torch.testing.assert_close(actor.critic_observations, canonical)
    assert actor.optimizer is None


@pytest.mark.parametrize("reject", [False, True])
def test_natural_proposal_exact_kl_and_rejected_actor_rollback(reject):
    args, agent, actor = system(actor_kl_target=.003, actor_cg_iterations=30)
    policy, canonical, native, logprob, labels, alpha, beta = stage(agent, args)
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    actor.expected_q_gain = lambda *a: (torch.tensor(-10. if reject else 1., device="cuda"), torch.tensor(.001, device="cuda"))
    generator = torch.Generator(device="cuda").manual_seed(19)
    updates = actor.train_rollout(policy, native, logprob, labels, generator,
                                  critic_observations=canonical, old_alpha=alpha, old_beta=beta)
    with torch.no_grad():
        a, b = agent.policy(policy)
        measured = exact_beta_kl(alpha, beta, a, b)
    assert measured <= args.actor_kl_target-args.actor_kl_margin
    torch.testing.assert_close(measured, torch.tensor(actor.last_report["joint_kl"], device="cuda", dtype=torch.float64))
    assert actor.last_report["gradient_action_queries"] == args.batch_size*args.actor_gradient_passes
    assert actor.last_report["gradient_chunks"] == 4
    assert actor.last_report["cg_status"] in {"converged", "approximate"}
    assert updates == int(not reject)
    for name, p in agent.named_parameters():
        if reject or not name.startswith("actor."):
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    if not reject:
        assert actor.last_report["budget_utilization"] > .7


def test_validation_is_independent_of_gradient_rng_and_uses_canonical_critic_coordinates():
    args, agent, actor = system()
    policy, canonical, native, logprob, labels, alpha, beta = stage(agent, args)
    actor.load_rollout(policy, native, logprob, labels, canonical)
    random_state = torch.cuda.get_rng_state()
    gain, sem = actor.expected_q_gain(alpha, beta, alpha, beta, 13)
    torch.testing.assert_close(torch.cuda.get_rng_state(), random_state, rtol=0, atol=0)
    assert gain == 0 and sem == 0
    seen = []
    original = actor.validation_q
    def record(states, actions):
        seen.append(states.detach().clone())
        return original(states, actions)
    actor.validation_q = record
    actor.expected_q_gain(alpha, beta, alpha+1, beta, 13)
    torch.testing.assert_close(seen[0], canonical.repeat(args.actor_validation_samples, 1)[:args.actor_validation_batch_size])


def test_full_production_critic_natural_actor_lifecycle_three_rollouts():
    args = validate_args(Args())
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
                             single_action_space=gym.spaces.Box(-1., 1., (6,), np.float32))
    agent = Agent(spaces, args).cuda()
    buffer = LAPBuffer(args.batch_size, 17, 6, torch.device("cuda"))
    critic = CriticTrainer(agent, buffer, args, torch.device("cuda"))
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    generator = torch.Generator(device="cuda").manual_seed(37)
    for rollout in range(3):
        policy, canonical, native, logprob, labels, alpha, beta = stage(agent, args)
        fields = {"raw_observations": canonical.view(args.num_steps, args.num_envs, 17),
                  "raw_next": torch.randn(args.num_steps, args.num_envs, 17, device="cuda"),
                  "native_actions": native.view(args.num_steps, args.num_envs, 6),
                  "raw_rewards": torch.randn(args.num_steps, args.num_envs, 1, device="cuda")*.1,
                  "env_ids": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(args.num_steps, -1, -1),
                  "clusters": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(args.num_steps, -1, -1)}
        flags = torch.zeros(args.num_steps, args.num_envs, device="cuda")
        buffer.add(fields, flags, flags, fresh=True)
        critic.train_rollout()
        actor.train_rollout(policy, native, logprob, labels, generator,
                             critic_observations=canonical, old_alpha=alpha, old_beta=beta)
        torch.cuda.synchronize()
        assert actor.last_report["gradient_chunks"] == 80
        assert actor.last_report["gradient_action_queries"] == 163840
        assert actor.last_report["joint_kl"] <= .03-args.actor_kl_margin
        assert actor.last_report["cg_iterations"] <= 80
        assert np.isfinite(actor.last_report["cg_true_relative_residual"])
        assert torch.isfinite(actor.metrics_history).all()
        assert critic.updates == (rollout+1)*1024
