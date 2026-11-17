"""Contract checks for the matched trunk and Beta-head experiment."""

from itertools import product
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Beta, kl_divergence

from cleanrl import ppo_continuous_action_q_sale_matched_actor_precision_v46 as candidate
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="SALE-Q contract requires CUDA")
ARMS = tuple(product(("tanh", "residual"), ("softplus", "mode_softplus")))


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def _agent(arch, head, **overrides):
    spaces = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
    )
    args = candidate.validate_args(candidate.Args(actor_arch=arch, beta_head=head, **overrides))
    return args, candidate.Agent(spaces, args).cuda()


def _give_nonzero_head(agent):
    with torch.no_grad():
        torch.nn.init.normal_(agent.actor.head.weight, std=.15)


def test_architecture_and_head_do_not_change_environment_initial_law_or_critic_rng():
    obs = torch.linspace(-3., 3., 17*16, device="cuda").view(16, 17)
    reference_state, reference_rng, reference_shapes = None, None, None
    for arch, head in ARMS:
        torch.manual_seed(1)
        _, agent = _agent(arch, head)
        same_state = {name: tensor.clone() for name, tensor in agent.state_dict().items()
                      if not name.startswith("actor.") or name.startswith("actor.stem.")}
        after_init = torch.random.get_rng_state()
        with torch.no_grad():
            shapes = torch.cat(agent.policy(obs), -1)
        torch.testing.assert_close(
            shapes, torch.full_like(shapes, 1+np.log(2)), rtol=0, atol=0,
        )
        host = candidate.ZsHostActor(agent.actor, agent.actor_encoder, 16)
        host_shapes = beta_concentrations_host(host(obs.cpu().numpy()), head)
        np.testing.assert_array_equal(np.concatenate(host_shapes, -1), shapes.cpu().numpy())
        if reference_state is None:
            reference_state, reference_rng, reference_shapes = same_state, after_init, shapes
        else:
            torch.testing.assert_close(same_state, reference_state, rtol=0, atol=0)
            torch.testing.assert_close(after_init, reference_rng, rtol=0, atol=0)
            torch.testing.assert_close(shapes, reference_shapes, rtol=0, atol=0)


def test_mode_head_total_concentration_is_independent_of_the_mode():
    logits = torch.tensor(
        [[-100., -5., -1., 0., 1., 5., 100.], [100., 5., 1., 0., -1., -5., -100.]],
        device="cuda", dtype=torch.float64,
    )
    precision = torch.full_like(logits, 4.0)
    a, b = candidate.beta_shapes(torch.cat((logits, precision), -1), "mode_softplus")
    expected = 2.0+2.0*torch.nn.functional.softplus(precision)
    torch.testing.assert_close(a+b, expected, rtol=3e-16, atol=2e-15)
    assert (a >= 1).all() and (b >= 1).all()
    torch.testing.assert_close((a-b)/(a+b), (1-2/expected)*(logits/2).tanh(),
                               rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("arch,head", ARMS)
def test_host_concentrations_and_fused_sampler_match_cuda_after_refresh(arch, head):
    _, agent = _agent(arch, head)
    host = candidate.ZsHostActor(agent.actor, agent.actor_encoder, 16)
    assert host.stem.fused and host.policy.fused and all(mirror.fused for mirror in host.encoder)
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(16, 17)).astype(np.float32)
    _give_nonzero_head(agent)
    with torch.no_grad():
        agent.actor_encoder.zs1.weight.add_(.03*torch.randn_like(agent.actor_encoder.zs1.weight))
        expected = agent.policy(torch.as_tensor(obs, device="cuda"))
    host.refresh()
    logits = host(obs)
    shapes = beta_concentrations_host(logits, head)
    for actual, target in zip(shapes, expected):
        np.testing.assert_allclose(actual, target.cpu(), rtol=1e-5, atol=1e-5)

    low = agent.action_low.cpu().numpy()
    high = agent.action_high.cpu().numpy()
    sampler = make_beta_sampler(16, 6, low, high, parameterization=head)
    assert sampler.fused
    captured = []

    class CaptureBeta:
        def beta(self, alpha, beta):
            captured.extend((alpha.copy(), beta.copy()))
            return np.linspace(0., 1., alpha.size).reshape(alpha.shape)

    native, action = sampler(logits, CaptureBeta())
    for actual, target in zip(captured, shapes, strict=True):
        np.testing.assert_array_max_ulp(actual, target, maxulp=1)
    assert native.min() >= np.float32(1e-6)
    assert native.max() <= np.float32(1-1e-6)
    np.testing.assert_allclose(action, low+(high-low)*native, rtol=0, atol=1e-7)


@pytest.mark.parametrize("arch,head", ARMS)
def test_actor_fisher_and_kl_gradient_match_dense_references(arch, head):
    _, agent = _agent(arch, head, actor_width=8, actor_blocks=2, hidden_dim=16, zs_dim=8)
    agent.double()
    _give_nonzero_head(agent)
    obs = torch.randn(5, 17, device="cuda", dtype=torch.float64)
    zs = agent.actor_encoder.zs(obs).detach()
    weights = tuple(p.detach().clone() for p in agent.actor.parameters())
    flat = candidate.flat_actor(weights)

    def shapes(values):
        return candidate.actor_concentrations(agent.actor, values, obs, zs)

    def flat_shapes(vector):
        return shapes(tuple(candidate.split_actor(vector, weights)))

    a, b = flat_shapes(flat).chunk(2, -1)
    jacobian = torch.func.jacrev(flat_shapes)(flat)
    cross = -torch.polygamma(1, a+b)
    aa, bb = torch.polygamma(1, a)+cross, torch.polygamma(1, b)+cross
    vector = torch.randn_like(flat)
    da, db = (jacobian@vector).chunk(2, -1)
    tangent = torch.cat((aa*da+cross*db, cross*da+bb*db), -1)/len(obs)
    fisher = candidate.beta_fisher_product(shapes, weights, aa, bb, cross, vector)
    torch.testing.assert_close(fisher, torch.einsum("rdp,rd->p", jacobian, tangent), rtol=1e-9, atol=1e-12)
    assert vector@fisher > 0

    old_a, old_b = a*1.13, b*1.31
    old_beta = Beta(old_a, old_b, validate_args=False)

    def objective(vector):
        alpha, beta = flat_shapes(vector).chunk(2, -1)
        return kl_divergence(old_beta, Beta(alpha, beta, validate_args=False)).sum(-1).mean()

    torch.testing.assert_close(candidate.exact_beta_kl(old_a, old_b, a, b), objective(flat),
                               rtol=1e-11, atol=1e-13)
    descent = candidate.beta_kl_descent(shapes, weights, a, b, old_a, old_b)
    torch.testing.assert_close(descent, -torch.func.grad(objective)(flat), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("arch,head", ARMS)
def test_compiled_critic_and_actor_step_respects_the_behavior_kl(arch, head):
    args, agent = _agent(
        arch, head, num_envs=2, num_steps=16, actor_gradient_batch_size=16,
        actor_gradient_passes=2, actor_cg_iterations=30, zs_distill_cg_iterations=10,
        critic_batch_size=16, critic_updates_per_rollout=4, target_update_samples=32,
        actor_validation_samples=4, actor_validation_batch_size=64,
        zs_dim=8, hidden_dim=16,
    )
    _give_nonzero_head(agent)
    device = torch.device("cuda")
    critic_buffer = candidate.LAPBuffer(args.batch_size, 17, 6, device)
    critic = candidate.CriticTrainer(agent, critic_buffer, args, device)
    actor = candidate.ActorTrainer(agent, args, device)
    rng = torch.Generator(device=device).manual_seed(1)
    policy_obs = torch.randn(args.batch_size, 17, device=device)
    critic_obs = .3*policy_obs+2.
    with torch.no_grad():
        alpha, beta = (tensor.clone() for tensor in agent.policy(policy_obs))
        behavior = Beta(alpha, beta, validate_args=False)
        native = behavior.sample().clamp(1e-6, 1-1e-6)
        logprob = (behavior.log_prob(native)-agent.log_action_scale).sum(-1)

    shape = (args.num_steps, args.num_envs)
    envs = torch.arange(args.num_envs, device=device).float().view(1, -1, 1).expand(*shape, -1)
    fields = {"raw_observations": critic_obs.view(*shape, 17),
              "raw_next": torch.randn(*shape, 17, device=device),
              "native_actions": native.view(*shape, 6),
              "raw_rewards": torch.randn(*shape, 1, device=device),
              "env_ids": envs, "clusters": envs}
    flags = torch.zeros(*shape, device=device)
    critic_buffer.add(fields, flags, flags, fresh=True)
    assert critic.train_rollout().isfinite().all()
    actor.expected_q_gain = lambda *a: (torch.tensor(1., device=device), torch.tensor(.001, device=device))
    labels = torch.zeros(args.batch_size, device=device)
    updates = actor.train_rollout(policy_obs, native, logprob, labels, rng, critic_observations=critic_obs,
                                  old_alpha=alpha, old_beta=beta, encoder_version=critic.target_version)
    with torch.no_grad():
        actual_kl = candidate.exact_beta_kl(alpha, beta, *agent.policy(policy_obs))
    assert updates == 1
    assert 0 < actual_kl <= args.actor_kl_target-args.actor_kl_margin
    assert actor.last_report["joint_kl"] == pytest.approx(float(actual_kl), rel=1e-5, abs=1e-8)
    assert actor.last_report["cg_failed_curvature"] == 0
