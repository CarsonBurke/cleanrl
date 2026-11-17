"""Contracts for q_sale v31: the Beta-law distribution critic Q~(s, m, v) with its Stein/Fisher tangent."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_q_sale_distribution_critic_v31 as candidate
from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28 as v28
from cleanrl.ppo_continuous_action_q_sale_distribution_critic_v31 import (
    ActorQView,
    ActorTrainer,
    Agent,
    Args,
    ZsHostActor,
    analytic_beta_fisher_product,
    beta_fisher_tangent,
    beta_law,
    beta_law_jacobian,
    concentration_vjp,
    distribution_actor_loss,
    exact_beta_kl,
    validate_args,
)
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v31 mirrors CUDA actors")
ROOT = Path(__file__).resolve().parents[1]/"cleanrl"
CUDA = torch.device("cuda")


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(0)


def _spaces(state_dim, action_dim):
    return SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (action_dim,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), np.float32),
    )


def _agent(state_dim=17, action_dim=6, sale_distribution="mean"):
    args = SimpleNamespace(baseline_samples=4, zs_dim=32, hidden_dim=32, sale_distribution=sale_distribution)
    return Agent(_spaces(state_dim, action_dim), args).cuda()


def _perturb(module, scale):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale*torch.randn_like(p))


def _definitions(filename):
    return {node.name: node for node in ast.parse((ROOT/filename).read_text()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))}


def test_actor_fisher_host_and_buffer_machinery_is_v28():
    mine = _definitions("ppo_continuous_action_q_sale_distribution_critic_v31.py")
    base = _definitions("ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28.py")
    same = lambda a, b: ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    for name in ("ZsActor", "ZsHostActor", "TrackingObsNorm", "analytic_beta_fisher_product", "concentration_vjp",
                 "analytic_beta_kl_descent", "exact_beta_kl", "exact_beta_kl_dimensions", "beta_kl",
                 "normalize_rows", "canonical_observation_pairs", "normalized_gae_inputs", "lap_huber"):
        assert same(mine[name], base[name]), name


def test_defaults_are_arm_a_and_cli_flags_resolve():
    args = validate_args(Args(critic_data="fresh", critic_updates_per_rollout=1024, compile=True,
                              compile_mode="reduce-overhead", env_threads=2, num_envs=16))
    assert (args.actor_objective, args.sale_distribution, args.target_query) == ("distribution", "mean", "distribution")
    assert args.point_query and args.distribution_query and args.zs_snapshot == "distill"
    assert args.actor_gradient_passes == 1  # deterministic objective: repeated passes are exact copies
    assert validate_args(Args(actor_objective="pathwise")).actor_gradient_passes == 10
    for bad, match in ((dict(actor_objective="x"), "actor_objective"), (dict(target_query="x"), "target_query"),
                       (dict(sale_distribution="x"), "sale_distribution"),
                       (dict(point_query=False, distribution_query=False), "at least one")):
        with pytest.raises(ValueError, match=match):
            validate_args(Args(**bad))


@pytest.mark.parametrize("target,objective", [("distribution", "pathwise"), ("sample", "distribution"),
                                              ("distribution", "distribution")])
def test_point_only_ablation_cannot_read_the_untrained_law_coordinate(target, objective):
    with pytest.raises(ValueError, match="distribution_query=False requires"):
        validate_args(Args(distribution_query=False, target_query=target, actor_objective=objective))
    args = validate_args(Args(distribution_query=False, target_query="sample", actor_objective="pathwise"))
    assert not args.distribution_query


# ---- the Beta law, its Jacobian and the Fisher tangent ----

def _law_inverse(mean, std):
    """(m, v) on [-1, 1] back to (alpha, beta)."""
    mu, sigma = (mean+1)/2, std/2
    total = mu*(1-mu)/sigma.square()-1
    return mu*total, (1-mu)*total


def test_law_jacobian_matches_autograd():
    alpha = torch.rand(64, device=CUDA, dtype=torch.float64)*20+1
    beta = torch.rand(64, device=CUDA, dtype=torch.float64)*20+1
    expected = torch.func.vmap(torch.func.jacrev(lambda a, b: torch.stack(beta_law(a, b)), argnums=(0, 1)))(alpha, beta)
    dm_da, dm_db, dv_da, dv_db = beta_law_jacobian(alpha, beta)
    torch.testing.assert_close(torch.stack((dm_da, dv_da), -1), expected[0], rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(torch.stack((dm_db, dv_db), -1), expected[1], rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(torch.stack(_law_inverse(*beta_law(alpha, beta))), torch.stack((alpha, beta)))


def _tangent_correction(law_value, alpha, beta, native):
    """D = d law_value(m, v) along t_(m,v), by autograd forward mode."""
    t_mean, t_std = beta_fisher_tangent(alpha, beta, native)
    return torch.func.jvp(law_value, beta_law(alpha, beta), (t_mean, t_std))


def test_tangent_reconstructs_score_span_functions_exactly():
    # f(x) = c0 + c1 log x + c2 log(1-x) lies in span{1, score}: E[f] + D must equal f pointwise.
    alpha = torch.tensor([1.3, 4., 25., 2.], device=CUDA, dtype=torch.float64)
    beta = torch.tensor([2.2, 1.1, 40., 9.], device=CUDA, dtype=torch.float64)
    c = torch.tensor([.7, -1.9, 2.4], device=CUDA, dtype=torch.float64)

    def expected_f(mean, std):
        a, b = _law_inverse(mean, std)
        return c[0]+c[1]*(torch.digamma(a)-torch.digamma(a+b))+c[2]*(torch.digamma(b)-torch.digamma(a+b))
    native = Beta(alpha, beta).sample((256,))
    a, b = alpha.expand_as(native), beta.expand_as(native)
    value, correction = _tangent_correction(expected_f, a, b, native)
    f = c[0]+c[1]*native.log()+c[2]*torch.log1p(-native)
    torch.testing.assert_close(value+correction, f, rtol=1e-8, atol=1e-8)


def test_tangent_is_mean_zero_and_the_l2_projection_onto_the_score_span():
    # f(x) = c1 x + c2 x^2 + c3 x^3 is NOT in the span; its law value is closed form in (m, v).
    generator = torch.Generator(device=CUDA).manual_seed(3)
    alpha = torch.tensor([1.5, 3., 12.], device=CUDA, dtype=torch.float64)
    beta = torch.tensor([2.5, 1.2, 7.], device=CUDA, dtype=torch.float64)
    c = (1.3, -2., 1.7)

    def moments(a, b):
        total = a+b
        return a/total, a*(a+1)/(total*(total+1)), a*(a+1)*(a+2)/(total*(total+1)*(total+2))

    def law_value(mean, std):
        first, second, third = moments(*_law_inverse(mean, std))
        return c[0]*first+c[1]*second+c[2]*third
    count = 2_000_000
    concentration = torch.stack((alpha, beta), -1).expand(count, -1, -1)
    native = torch._sample_dirichlet(concentration, generator=generator)[..., 0]
    a, b = alpha.expand_as(native), beta.expand_as(native)
    value, correction = _tangent_correction(law_value, a, b, native)
    f = c[0]*native+c[1]*native**2+c[2]*native**3
    residual = f-value-correction
    total = a+b
    score = torch.stack((native.log()-torch.digamma(a)+torch.digamma(total),
                         torch.log1p(-native)-torch.digamma(b)+torch.digamma(total)), -1)
    scale = f.std(0)
    assert (correction.mean(0).abs()/scale < 3e-3).all()                        # E[D] = 0
    assert (residual.mean(0).abs()/scale < 3e-3).all()                          # E[f] = Q~
    orthogonal = (residual[..., None]*score).mean(0)/(scale[:, None]*score.std(0))
    assert (orthogonal.abs() < 3e-3).all()                                       # residual _|_ score
    explained = 1-residual.var(0)/f.var(0)
    assert (explained > .9).all()                                                # a smooth f is mostly captured
    # The projection beats any other score-span correction (it is the least-squares one).
    centered = f-f.mean(0)
    for _ in range(4):
        other = correction*(1+.2*torch.randn((), device=CUDA, dtype=torch.float64))
        assert (residual.square().mean(0) < (centered-other).square().mean(0)).all()


def test_large_concentration_tangent_is_the_gaussian_hermite_tangent():
    # Gaussian (mu, sigma): F^-1 score = (sigma eps, sigma (eps^2-1)/2), latent-Q's tangents.
    alpha = torch.full((9,), 4e4, device=CUDA, dtype=torch.float64)
    beta = torch.full((9,), 6e4, device=CUDA, dtype=torch.float64)
    mean, std = beta_law(alpha, beta)
    eps = torch.linspace(-2, 2, 9, device=CUDA, dtype=torch.float64)
    native = (mean+std*eps+1)/2
    t_mean, t_std = beta_fisher_tangent(alpha, beta, native)
    torch.testing.assert_close(t_mean, std*eps, rtol=0, atol=2e-2*float(std[0]))
    torch.testing.assert_close(t_std, .5*std*(eps.square()-1), rtol=0, atol=2e-2*float(std[0]))


# ---- manual forward mode through zsa and the critic ----

@pytest.mark.parametrize("arm", ["mean", "tangent"])
def test_manual_critic_and_zsa_tangent_match_torch_jvp_including_weight_gradients(arm):
    agent = _agent(sale_distribution=arm).double()
    _perturb(agent.critic, .1)
    _perturb(agent.fixed_encoder, .1)
    n, d = 32, agent.action_dim
    state = torch.randn(n, 17, device=CUDA, dtype=torch.float64)
    alpha, beta = (torch.rand(n, d, device=CUDA, dtype=torch.float64)*5+1 for _ in range(2))
    mean, std = beta_law(alpha, beta)
    t_mean, t_std = (torch.randn(n, d, device=CUDA, dtype=torch.float64) for _ in range(2))
    encoder, critic = agent.fixed_encoder, agent.critic
    zs = encoder.zs(state)

    def composed(m, v):
        return critic(state, m, v, encoder.zsa(zs, m, v), zs)
    expected_q, expected_tangent = torch.func.jvp(composed, (mean, std), (t_mean, t_std))
    zsa, t_zsa = encoder.zsa(zs, mean, std, tangent=(t_mean, t_std))
    q, tangent = critic(state, mean, std, zsa, zs, tangent=(t_mean, t_std, t_zsa))
    torch.testing.assert_close(q, expected_q, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(tangent, expected_tangent, rtol=1e-10, atol=1e-12)
    # Tangent rows on the first K of N value rows (the point rows ride along without one).
    q_more, tangent_k = critic(torch.cat((state, state)), torch.cat((mean, mean*0)), torch.cat((std, std*0)),
                               torch.cat((zsa, zsa)), torch.cat((zs, zs)), tangent=(t_mean, t_std, t_zsa))
    torch.testing.assert_close(q_more[:n], q, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(tangent_k, tangent, rtol=1e-12, atol=1e-12)
    # Critic weights receive the exact gradient through the tangent (inputs detached).
    weights = tuple(critic.parameters())
    manual = torch.autograd.grad(critic(state, mean, std, zsa, zs, tangent=(t_mean, t_std, t_zsa))[1].sum(), weights,
                                 allow_unused=True, materialize_grads=True)  # head biases do not move a tangent
    names = [name for name, _ in critic.named_parameters()]

    def tangent_sum(*params):
        return torch.func.jvp(lambda m, v: torch.func.functional_call(
            critic, dict(zip(names, params)), (state, m, v, encoder.zsa(zs, m, v), zs)), (mean, std), (t_mean, t_std))[1].sum()
    reference = torch.func.grad(tangent_sum, argnums=tuple(range(len(weights))))(*weights)
    for got, want in zip(manual, reference):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-11)


# ---- critic losses ----

def _critic_system(rows=64, module=candidate, state_dim=4, action_dim=2, **overrides):
    options = dict(num_envs=2, num_steps=rows//2, actor_gradient_batch_size=32,
                   hidden_dim=16, zs_dim=8, critic_batch_size=16, critic_updates_per_rollout=4,
                   target_update_samples=32, replay_capacity=rows, actor_cg_iterations=8,
                   actor_validation_samples=4, actor_validation_batch_size=64)
    options.update(overrides)
    args = module.validate_args(module.Args(**options))
    agent = module.Agent(_spaces(state_dim, action_dim), args).cuda()
    with torch.no_grad():
        agent.actor[4].weight.mul_(30.)
    buffer = module.LAPBuffer(rows, state_dim, action_dim, CUDA)
    trainer = module.CriticTrainer(agent, buffer, args, CUDA)
    shape = (args.num_steps, args.num_envs)
    envs = torch.arange(args.num_envs, device=CUDA).float().view(1, -1, 1).expand(*shape, -1)
    alpha = torch.rand(*shape, action_dim, device=CUDA)*4+1
    beta = torch.rand(*shape, action_dim, device=CUDA)*4+1
    fields = {"raw_observations": torch.randn(*shape, state_dim, device=CUDA),
              "raw_next": torch.randn(*shape, state_dim, device=CUDA),
              "native_actions": Beta(alpha, beta).sample().clamp(1e-6, 1-1e-6),
              "behavior_alpha": alpha, "behavior_beta": beta,
              "raw_rewards": torch.randn(*shape, 1, device=CUDA)*3, "env_ids": envs, "clusters": envs}
    flags = torch.zeros(*shape, device=CUDA)
    buffer.add(fields, flags, flags, fresh=True)
    trainer.min_target.fill_(-10.)
    trainer.max_target.fill_(10.)
    return args, agent, buffer, trainer, fields


def _rows(trainer, indices):
    rows = trainer.buffer.data[indices]
    fields = trainer.buffer.fields
    normalized = candidate.normalize_rows(rows, fields, trainer.obs_means, trainer.obs_scales, trainer.reward_scales)
    return normalized, candidate.behavior_law_rows(rows, fields)


INDICES = [1, 4, 1, 7, 15, 8, 3, 11, 0, 9, 13, 14, 9, 10, 12, 6]


@pytest.mark.parametrize("cached", [True, False])
def test_point_only_sampled_target_loss_is_v28_loss(cached):
    options = dict(critic_feature_cache=cached)
    _, mine_agent, _, mine, fields = _critic_system(distribution_query=False, target_query="sample",
                                                    actor_objective="pathwise", **options)
    _, base_agent, base_buffer, base, _ = _critic_system(module=v28, **options)
    with torch.no_grad():
        base_buffer.data.zero_()
        base_buffer.add({k: v for k, v in fields.items() if not k.startswith("behavior")},
                        *(torch.zeros(fields["env_ids"].shape[:2], device=CUDA),)*2, fresh=True)
        for name in ("actor", "encoder", "fixed_encoder", "fixed_encoder_target", "actor_encoder"):
            getattr(base_agent, name).load_state_dict(getattr(mine_agent, name).state_dict())
        for critic in ("critic", "critic_target"):
            state = {k: v.clone() for k, v in getattr(mine_agent, critic).state_dict().items()}
            for layer in ("q01", "q02"):  # v31's extra std columns only ever multiply zeros at points
                state[f"{layer}.weight"] = state[f"{layer}.weight"][:, :4+2]
            getattr(base_agent, critic).load_state_dict(state)
    for trainer in (mine, base):
        trainer.refresh_feature_cache(refresh_policy=True)
    indices = torch.tensor(INDICES, device=CUDA)
    normalized, law = _rows(mine, indices)
    torch.cuda.manual_seed(5)
    extra = (indices,) if cached else ()
    got = (mine._cached_critic_loss if cached else mine._critic_loss)(*normalized, law, *extra)
    torch.cuda.manual_seed(5)
    want = (base._cached_critic_loss if cached else base._critic_loss)(*normalized, *extra)
    for left, right in zip(got[:7], want):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mine._encoder_loss(*normalized[:3], law)[0], base._encoder_loss(*normalized[:3]))


@pytest.mark.parametrize("arm,target", [("mean", "distribution"), ("tangent", "distribution"), ("mean", "sample")])
def test_cached_loss_equals_live_loss(arm, target):
    _, agent, _, trainer, _ = _critic_system(sale_distribution=arm, target_query=target)
    _perturb(agent.fixed_encoder, .3)
    _perturb(agent.critic_target, .1)
    trainer.refresh_feature_cache(refresh_policy=True)
    indices = torch.tensor(INDICES, device=CUDA)
    normalized, law = _rows(trainer, indices)
    state = torch.cuda.get_rng_state()
    expected = trainer._critic_loss(*normalized, law)
    torch.cuda.set_rng_state(state)
    actual = trainer._cached_critic_loss(*normalized, law, indices)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-5)


def test_query_loss_is_mean_of_point_and_distribution_hubers_with_max_priority():
    _, agent, _, trainer, _ = _critic_system()
    trainer.refresh_feature_cache(refresh_policy=True)
    indices = torch.tensor(INDICES, device=CUDA)
    (observations, actions, next_observations, rewards, terminations), law = _rows(trainer, indices)
    loss, td, targets, *_ = trainer._cached_critic_loss(observations, actions, next_observations, rewards,
                                                        terminations, law, indices)
    with torch.no_grad():
        alpha, beta = agent.policy(next_observations)
        next_q = agent.distribution_q_values(next_observations, alpha, beta, target=True).min(1, keepdim=True).values
        y = rewards+trainer.args.gamma*(1-terminations)*next_q.clamp(-10., 10.)
        torch.testing.assert_close(targets, y, rtol=1e-5, atol=1e-5)
        mean, std, t_mean, t_std = law
        encoder, critic = agent.fixed_encoder, agent.critic
        zs = encoder.zs(observations)
        point = (agent.q_values(observations, actions)-y).abs()
    law_q, correction = torch.func.jvp(lambda m, v: critic(observations, m, v, encoder.zsa(zs, m, v), zs),
                                       (mean, std), (t_mean, t_std))
    law_td = (law_q+correction-y).abs()
    expected = (candidate.lap_huber(point)+candidate.lap_huber(law_td))/2
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(td, torch.maximum(point, law_td), rtol=1e-5, atol=1e-5)


def test_arm_b_encoder_distribution_loss_uses_the_zsa_tangent():
    _, agent, _, trainer, _ = _critic_system(sale_distribution="tangent")
    indices = torch.tensor(INDICES, device=CUDA)
    (observations, actions, next_observations, _, _), law = _rows(trainer, indices)
    loss, point_loss, distribution_loss = trainer._encoder_loss(observations, actions, next_observations, law)
    encoder = agent.encoder
    mean, std, t_mean, t_std = law
    with torch.no_grad():
        target, zs = encoder.zs(next_observations), encoder.zs(observations)
        value, correction = torch.func.jvp(lambda m, v: encoder.zsa(zs, m, v), (mean, std), (t_mean, t_std))
        torch.testing.assert_close(distribution_loss, F.mse_loss(value+correction, target), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(point_loss, F.mse_loss(encoder.zsa(zs, actions), target), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(loss, (point_loss+distribution_loss)/2)


@pytest.mark.parametrize("overrides", [dict(), dict(sale_distribution="tangent"), dict(target_query="sample"),
                                       dict(point_query=False)])
def test_captured_critic_training_is_finite_and_tracks_target_refreshes(overrides):
    args, agent, _, trainer, _ = _critic_system(**overrides)
    for _ in range(2):
        metrics = trainer.train_rollout()
    torch.cuda.synchronize()
    assert trainer.graph is not None and trainer.target_version == 4
    assert torch.isfinite(metrics).all()
    named = dict(zip(trainer.metric_names, metrics.tolist()))
    if args.distribution_query:
        assert named["distribution_tangent_rms"] > 0 and named["law_tangent_std_rms"] > 0
    # The cached law bootstrap is the live target critic's after the final refresh.
    if args.target_query == "distribution":
        _, _, next_observations, _, _ = candidate.normalize_rows(
            trainer.buffer.data, trainer.buffer.fields, trainer.obs_means, trainer.obs_scales, trainer.reward_scales)
        with torch.no_grad():
            alpha, beta = agent.policy(next_observations)
            expected = agent.distribution_q_values(next_observations, alpha, beta, target=True).min(1, keepdim=True).values
        torch.testing.assert_close(trainer.cached_next_q, expected, rtol=1e-4, atol=1e-4)


# ---- actor ----

def _system(head_scale=30., **overrides):
    options = dict(num_envs=2, num_steps=8, actor_gradient_batch_size=8,
                   hidden_dim=16, zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=4,
                   target_update_samples=8, replay_capacity=32, actor_validation_samples=4,
                   actor_validation_batch_size=32, actor_kl_refinements=3, actor_kl_target=.003,
                   actor_cg_iterations=30)
    options.update(overrides)
    args = validate_args(Args(**options))
    agent = Agent(_spaces(4, 2), args).cuda()
    with torch.no_grad():
        agent.actor[4].weight.mul_(head_scale)
    _perturb(agent.critic, .3)
    return args, agent, ActorTrainer(agent, args, CUDA)


@pytest.mark.parametrize("arm", ["mean", "tangent"])
def test_distribution_actor_gradient_is_the_law_chain_rule(arm):
    args, agent, _ = _system(sale_distribution=arm)
    agent = agent.double()
    obs = torch.randn(32, 4, device=CUDA, dtype=torch.float64)
    critic_obs = .3*obs+2
    with torch.no_grad():
        zs = agent.actor_encoder.zs(obs)
        alpha, beta = agent.policy(obs, zs)
    native = Beta(alpha, beta).sample()
    view = ActorQView(agent)
    loss, _ = distribution_actor_loss(agent, obs, native, torch.zeros(32, device=CUDA, dtype=torch.float64),
                                      args, view, critic_obs, zs)
    params = tuple(agent.actor.parameters())
    gradient = torch.cat([g.flatten() for g in torch.autograd.grad(loss, params)])
    # Independent route: dQ~/d(m, v) by input autograd, J_law, then v28's analytic concentration VJP.
    mean, std = (x.detach().requires_grad_() for x in beta_law(alpha, beta))
    encoder = agent.fixed_encoder
    czs = encoder.zs(critic_obs)
    q = agent.critic(critic_obs, mean, std, encoder.zsa(czs, mean, std), czs).mean(1)
    dq_dm, dq_dv = torch.autograd.grad(q.sum(), (mean, std))
    dm_da, dm_db, dv_da, dv_db = beta_law_jacobian(alpha, beta)
    ga, gb = -(dq_dm*dm_da+dq_dv*dv_da)/32, -(dq_dm*dm_db+dq_dv*dv_db)/32
    w0, b0, w2, b2, w4, b4 = (p.detach() for p in params)
    joint1 = torch.cat((F.linear(obs, w0, b0).tanh(), zs), -1)
    hidden2 = F.linear(joint1, w2, b2).tanh()
    slope = F.linear(hidden2, w4, b4).sigmoid()
    expected = concentration_vjp(obs, joint1, hidden2, slope, (w0, b0, w2, b2, w4, b4), ga, gb)
    torch.testing.assert_close(gradient, expected, rtol=1e-9, atol=1e-12)
    if arm == "tangent":
        assert dq_dv.abs().max() > 0


def test_fisher_product_still_matches_autograd():
    agent = _agent().double()
    actor = agent.actor
    _perturb(actor, .3)
    obs = torch.randn(64, 17, device=CUDA, dtype=torch.float64)*2
    with torch.no_grad():
        zs = agent.actor_encoder.zs(obs)
    weights = tuple(p.detach().clone() for p in actor.parameters())
    w0, b0, w2, b2, w4, b4 = weights
    joint1 = torch.cat((F.linear(obs, w0, b0).tanh(), zs), -1)
    hidden2 = F.linear(joint1, w2, b2).tanh()
    logits = F.linear(hidden2, w4, b4)
    alpha, beta = (1+F.softplus(logits)).chunk(2, -1)
    names = [name for name, _ in actor.named_parameters()]

    def concentrations(flat):
        params, offset = {}, 0
        for name, w in zip(names, weights):
            params[name] = flat[offset:offset+w.numel()].view_as(w)
            offset += w.numel()
        return torch.cat((1+F.softplus(torch.func.functional_call(actor, params, (obs, zs)))).chunk(2, -1), -1)
    base = torch.cat([w.flatten() for w in weights])
    common = -torch.polygamma(1, alpha+beta)
    aa, bb, cross = torch.polygamma(1, alpha)+common, torch.polygamma(1, beta)+common, common
    vector = torch.randn(base.numel(), device=CUDA, dtype=torch.float64)
    analytic = analytic_beta_fisher_product(obs, joint1, hidden2, logits.sigmoid(), weights, aa, bb, cross, vector)
    tangent = torch.func.jvp(concentrations, (base,), (vector,))[1]
    da, db = tangent.chunk(2, -1)
    ga, gb = (aa*da+cross*db)/obs.shape[0], (cross*da+bb*db)/obs.shape[0]
    (expected,) = torch.func.vjp(concentrations, base)[1](torch.cat((ga, gb), -1))
    torch.testing.assert_close(analytic, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("objective", ["distribution", "pathwise"])
def test_natural_step_with_each_objective_stays_in_budget_and_gates_on_point_queries(objective):
    args, agent, actor = _system(actor_objective=objective)
    policy = torch.randn(args.batch_size, 4, device=CUDA)
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(policy))
        native = Beta(alpha, beta).sample().clamp(1e-6, 1-1e-6)
        logprob = (Beta(alpha, beta).log_prob(native)-agent.log_action_scale).sum(-1)
    generator = torch.Generator(device=CUDA).manual_seed(19)
    updates = actor.train_rollout(policy, native, logprob, torch.zeros_like(logprob), generator,
                                  critic_observations=.3*policy+2, old_alpha=alpha, old_beta=beta, encoder_version=0)
    with torch.no_grad():
        measured = float(exact_beta_kl(alpha, beta, *agent.policy(policy)))
    report = actor.last_report
    assert measured <= args.actor_kl_target-args.actor_kl_margin
    assert report["gradient_chunks"] == args.actor_gradient_passes*args.batch_size//args.minibatch_size
    if updates:
        gains = [a for a in report["attempts"] if a["phase"] == "gain"]
        assert gains and math.isfinite(gains[-1]["gain"])
        # The gate's gain is the sampled POINT-query paired MC, recomputed independently here.
        gain, _ = actor.expected_q_gain(alpha, beta, *agent.policy(policy), report["validation_seed"])
        assert float(gain) == pytest.approx(gains[-1]["gain"], rel=1e-5, abs=1e-7)
    assert torch.isfinite(actor.gradient_sum).all() and float(actor.gradient_sum.norm()) > 0


def test_host_actor_matches_cuda_actor_in_arm_b():
    agent = _agent(sale_distribution="tangent")
    host = ZsHostActor(agent.actor, agent.actor_encoder, 16)
    _perturb(agent.actor, .05)
    _perturb(agent.actor_encoder, .05)
    host.refresh()
    obs = np.clip(np.random.default_rng(2).normal(size=(16, 17))*2, -10, 10).astype(np.float32)
    with torch.no_grad():
        tensor = torch.as_tensor(obs, device=CUDA)
        expected = agent.actor(tensor, agent.actor_encoder.zs(tensor)).cpu().numpy()
    np.testing.assert_allclose(host(obs), expected, rtol=1e-4, atol=1e-5)


def test_law_sensitivity_reports_finite_dq_dv():
    args, agent, _ = _system(sale_distribution="tangent")
    obs = torch.randn(64, 4, device=CUDA)
    stats = candidate.law_sensitivity(agent, obs, obs)
    assert all(torch.isfinite(v) for v in stats.values()) and float(stats["law/dq_dv_abs_mean"]) > 0
    assert all(p.grad is None for p in agent.critic.parameters())
