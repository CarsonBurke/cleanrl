"""Contracts for q_sale v30: v28 with SiTU-GLU actor stages and a re-derived analytic Beta Fisher."""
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

from cleanrl import ppo_continuous_action_q_sale_fast_zs_situglu_actor_v30 as candidate
from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28 as base
from cleanrl.shared.host_actor import SiTUGLUBranch, situ_glu
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v30 mirrors CUDA actors")
ROOT = Path(__file__).resolve().parents[1]/"cleanrl"


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(0)


def _spaces(state_dim, action_dim):
    return SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (action_dim,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), np.float32),
    )


def _agent(state_dim=17, action_dim=6, zs_dim=32):
    args = SimpleNamespace(baseline_samples=4, zs_dim=zs_dim, hidden_dim=32)
    return candidate.Agent(_spaces(state_dim, action_dim), args).cuda()


def _perturb(module, scale):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale*torch.randn_like(p))


def _definitions(filename):
    return {node.name: node for node in ast.parse((ROOT/filename).read_text()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))}


def test_only_the_actor_architecture_and_its_derivatives_differ_from_v28():
    mine = _definitions("ppo_continuous_action_q_sale_fast_zs_situglu_actor_v30.py")
    v28 = _definitions("ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28.py")
    changed = {"Agent", "ZsHostActor", "analytic_beta_fisher_product", "concentration_vjp",
               "analytic_beta_kl_descent", "ActorTrainer", "validate_args", "checkpoint_payload", "main"}
    added = {"ZsSiTUActor", "replaced_tanh_second_moment", "situ_actor_stage", "SiTUBasis",
             "situ_glu_linearization", "situ_basis"}
    assert set(mine) == (set(v28)-{"ZsActor"}) | added
    for name in set(v28)-changed-{"ZsActor"}:
        assert ast.dump(mine[name]) == ast.dump(v28[name]), name
    for field in vars(base.Args()):
        if field != "exp_name":
            assert getattr(candidate.Args(), field) == getattr(base.Args(), field), field


def test_actor_layout_and_init_scale():
    agent = _agent()
    first, second, head = agent.actor
    assert isinstance(first, SiTUGLUBranch) and isinstance(second, SiTUGLUBranch)
    assert (first.in_dim, first.out_dim, second.in_dim, second.out_dim) == (17, 64, 64+32, 64)
    assert len(list(agent.actor.parameters())) == 8
    # Head init is v28's: orthogonal std 0.01, zero bias.
    torch.testing.assert_close(head.weight@head.weight.T, 1e-4*torch.eye(12, device="cuda"), rtol=0, atol=1e-9)
    assert not head.bias.any()
    # target_out_var is the replaced Linear(sqrt 2)+tanh stage's design-point E[tanh^2].
    z = torch.randn(2_000_000, dtype=torch.float64)
    for in_dim, expected_variance in ((17, 2*17/64), (11, 2*11/64), (96, 2.), (320, 2.)):
        mc = torch.tanh(math.sqrt(expected_variance)*z).square().mean().item()
        assert candidate.replaced_tanh_second_moment(in_dim, 64) == pytest.approx(mc, rel=2e-3)
    # The stage really is initialized to that target (init_situglu_branch's down std).
    target = candidate.replaced_tanh_second_moment(17, 64)
    down_std = math.sqrt(target*64/(first.hidden_dim*1.2630450818573506))
    torch.testing.assert_close(first.down.weight.T@first.down.weight,
                               down_std**2*torch.eye(first.hidden_dim, device="cuda"), rtol=0, atol=1e-6)
    # On unit-variance inputs the stage's measured output scale is the same order as v28's tanh stage.
    old = base.Agent(_spaces(17, 6), SimpleNamespace(baseline_samples=4, zs_dim=32, hidden_dim=32)).cuda()
    obs = torch.randn(65536, 17, device="cuda")
    with torch.no_grad():
        situ, tanh = first(obs).square().mean().item(), old.actor[1](old.actor[0](obs)).square().mean().item()
    assert .5 < situ/tanh < 2


def test_situ_linearization_matches_situ_glu_and_autograd_across_the_caps():
    gate = torch.linspace(-30, 30, 4001, device="cuda", dtype=torch.float64)[:, None].expand(-1, 7).contiguous()
    up = torch.linspace(-120, 120, 7, device="cuda", dtype=torch.float64).expand(4001, -1).contiguous()
    product, gate_slope, up_slope = candidate.situ_glu_linearization(gate, up)
    torch.testing.assert_close(product, situ_glu(gate, up), rtol=0, atol=0)
    g, u = gate.clone().requires_grad_(), up.clone().requires_grad_()
    expected_gate, expected_up = torch.autograd.grad(situ_glu(g, u).sum(), (g, u))
    torch.testing.assert_close(gate_slope, expected_gate, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(up_slope, expected_up, rtol=1e-12, atol=1e-14)


def _assert_matches(actual, expected):
    # rtol 1e-10 elementwise; atol at FP64 roundoff of the vector's scale (saturated
    # stages make entries span ~1e5 to ~0, where only absolute error is meaningful).
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-13*expected.abs().max().item())


def _fisher_reference(gain=1.):
    agent = _agent().double()
    actor = agent.actor
    _perturb(actor, .3)  # leave the 0.01 head init so SiTU/softplus curvature is exercised
    with torch.no_grad():
        for stage in actor[:2]:
            stage.gate.weight.mul_(gain)
            stage.up.weight.mul_(gain)
    obs = torch.randn(64, 17, device="cuda", dtype=torch.float64)*2.
    with torch.no_grad():
        zs = agent.actor_encoder.zs(obs)
    weights = tuple(p.detach().clone() for p in actor.parameters())
    basis, logits = candidate.situ_basis(obs, zs, weights)
    alpha, beta = (1+F.softplus(logits)).chunk(2, -1)
    names = [name for name, _ in actor.named_parameters()]

    def concentrations(flat):
        params, offset = {}, 0
        for name, w in zip(names, weights):
            params[name] = flat[offset:offset+w.numel()].view_as(w)
            offset += w.numel()
        return torch.cat((1+F.softplus(torch.func.functional_call(actor, params, (obs, zs)))).chunk(2, -1), -1)
    flat = torch.cat([w.flatten() for w in weights])
    torch.testing.assert_close(logits, actor(obs, zs), rtol=1e-13, atol=1e-15)
    return obs, basis, weights, alpha, beta, concentrations, flat


@pytest.mark.parametrize("gain", [1., 6.])  # 6x drives gate/up preactivations into the caps
def test_analytic_fisher_product_matches_torch_func_jvp_vjp(gain):
    obs, basis, weights, alpha, beta, concentrations, flat = _fisher_reference(gain)
    if gain > 1:
        gates = F.linear(obs, weights[0])
        assert gates.abs().max() > 8 and F.linear(basis.joint1, weights[4]).abs().max() > 25
    common = -torch.polygamma(1, alpha+beta)
    aa, bb, cross = torch.polygamma(1, alpha)+common, torch.polygamma(1, beta)+common, common
    for seed in range(3):
        vector = torch.randn(flat.numel(), device="cuda", dtype=torch.float64,
                             generator=torch.Generator(device="cuda").manual_seed(seed))
        analytic = candidate.analytic_beta_fisher_product(obs, basis, weights, aa, bb, cross, vector)
        tangent = torch.func.jvp(concentrations, (flat,), (vector,))[1]
        da, db = tangent.chunk(2, -1)
        ga, gb = (aa*da+cross*db)/obs.shape[0], (cross*da+bb*db)/obs.shape[0]
        (expected,) = torch.func.vjp(concentrations, flat)[1](torch.cat((ga, gb), -1))
        _assert_matches(analytic, expected)
    # zs feeds the second stage's gate/up weight gradients (their zs columns).
    g1, u1, d1, g2 = weights[:4]
    offset = g1.numel()+u1.numel()+d1.numel()
    assert expected[offset:offset+g2.numel()].view_as(g2)[:, 64:].abs().max() > 0


def test_concentration_vjp_matches_torch_func_vjp():
    obs, basis, weights, *_, concentrations, flat = _fisher_reference(gain=3.)
    cotangent = torch.randn(obs.shape[0], 12, device="cuda", dtype=torch.float64)
    ga, gb = cotangent.chunk(2, -1)
    (expected,) = torch.func.vjp(concentrations, flat)[1](cotangent)
    actual = candidate.concentration_vjp(obs, basis, weights, ga, gb)
    _assert_matches(actual, expected)


def test_analytic_kl_descent_is_minus_autograd_kl_gradient():
    obs, basis, weights, alpha, beta, concentrations, flat = _fisher_reference(gain=3.)
    old_alpha, old_beta = alpha.detach()*(1+.3*torch.rand_like(alpha)), beta.detach()+.4*torch.rand_like(beta)

    def kl(vector):
        a, b = concentrations(vector).chunk(2, -1)
        return candidate.beta_kl(old_alpha, old_beta, a, b).sum(-1).mean()
    expected = -torch.func.grad(kl)(flat)
    analytic = candidate.analytic_beta_kl_descent(obs, basis, weights, alpha, beta, old_alpha, old_beta)
    _assert_matches(analytic, expected)


def test_host_actor_matches_cuda_actor_and_tracks_param_and_snapshot_refresh():
    agent = _agent(zs_dim=256)
    host = candidate.ZsHostActor(agent.actor, agent.actor_encoder, 16)
    assert host.head.fused and host.tail.fused and all(m.fused for m in host.encoder)
    rng = np.random.default_rng(2)
    for round_ in range(4):
        # Alternate actor-only and snapshot-only changes so refresh() must pick up each.
        _perturb(agent.actor if round_ % 2 else agent.actor_encoder, .05)
        if round_ == 3:
            with torch.no_grad():
                agent.actor[2].weight.mul_(30.)
        obs = np.clip(rng.normal(size=(16, 17))*2, -10, 10).astype(np.float32)
        stale = host(obs).copy()
        host.refresh()
        with torch.no_grad():
            tensor = torch.as_tensor(obs, device="cuda")
            expected = agent.actor(tensor, agent.actor_encoder.zs(tensor)).cpu().numpy()
        # FP32 host vs device: absolute error scales with the logits (x30 head in the last round).
        atol = 2e-6*np.abs(expected).max()
        np.testing.assert_allclose(host(obs), expected, rtol=1e-4, atol=atol)
        if round_:
            assert not np.allclose(stale, expected, rtol=1e-4, atol=atol)


# ---- the ActorTrainer around the re-derived Fisher ----

def _system(head_scale=30., **overrides):
    options = dict(num_envs=2, num_steps=8, actor_gradient_batch_size=8, actor_gradient_passes=2,
                   hidden_dim=16, zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=4,
                   target_update_samples=8, replay_capacity=32, actor_validation_samples=4,
                   actor_validation_batch_size=32, actor_kl_refinements=3, actor_kl_target=.003,
                   actor_cg_iterations=30, zs_snapshot="gated")
    options.update(overrides)
    args = candidate.validate_args(candidate.Args(**options))
    agent = candidate.Agent(_spaces(4, 2), args).cuda()
    with torch.no_grad():
        agent.actor[2].weight.mul_(head_scale)  # make the policy actually depend on its inputs
    return args, agent, candidate.ActorTrainer(agent, args, torch.device("cuda"))


def _stage(agent, args):
    policy = torch.randn(args.batch_size, agent.state_dim, device="cuda")
    with torch.no_grad():
        alpha, beta = (x.clone() for x in agent.policy(policy))
        native = Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1-1e-6)
        logprob = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1)
    return policy, .3*policy+2, native, logprob, torch.zeros(args.batch_size, device="cuda"), alpha, beta


def _run(args, agent, actor, gain=1.):
    policy, canonical, native, logprob, labels, alpha, beta = _stage(agent, args)
    actor.expected_q_gain = lambda *a: (torch.tensor(gain, device="cuda"), torch.tensor(.001, device="cuda"))
    generator = torch.Generator(device="cuda").manual_seed(19)
    updates = actor.train_rollout(policy, native, logprob, labels, generator, critic_observations=canonical,
                                  old_alpha=alpha, old_beta=beta, encoder_version=5)
    with torch.no_grad():
        a, b = agent.policy(policy)
        measured = float(exact_kl(alpha, beta, a, b))
    return updates, measured


exact_kl = candidate.exact_beta_kl


def test_trainer_basis_and_compiled_fisher_match_the_reference_derivation():
    args, agent, actor = _system(compile=True)
    policy, canonical, native, logprob, labels, *_ = _stage(agent, args)
    actor.load_rollout(policy, native, logprob, labels, canonical)
    with torch.no_grad():
        zs = agent.actor_encoder.zs(policy)
        weights = tuple(p.detach().clone() for p in agent.actor.parameters())
        reference, _ = candidate.situ_basis(policy, zs, weights)
    for name, got, want in zip(candidate.SiTUBasis._fields, actor.basis, reference):
        torch.testing.assert_close(got, want, rtol=0, atol=0, msg=name)
    vector = torch.randn(actor.cg_x.numel(), device="cuda", dtype=torch.float64)
    expected = candidate.analytic_beta_fisher_product(policy, reference, weights, actor.aa, actor.bb,
                                                      actor.cross, vector)
    # FP32 Inductor vs eager FP32: reassociation error relative to the product's scale.
    torch.testing.assert_close(actor.fisher_product(vector), expected, rtol=1e-4,
                               atol=1e-6*expected.abs().max().item())


def test_gated_switch_is_charged_to_the_trust_budget_and_step_is_accepted():
    args, agent, actor = _system()
    with torch.no_grad():
        for p, q in zip(agent.fixed_encoder.parameters(), agent.actor_encoder.parameters()):
            p.copy_(q+.02*torch.randn_like(q))
    target = [p.detach().clone() for p in agent.fixed_encoder.parameters()]
    updates, measured = _run(args, agent, actor)
    report = actor.zs_report
    assert 0 < report["zs_switch_kl"] <= args.actor_kl_target-args.actor_kl_margin
    assert report["zs_switch_accepted"] == 1
    assert all(torch.equal(a, b) for a, b in zip(target, agent.actor_encoder.parameters()))
    assert updates == 1 and report["zs_switch_kl"] < measured <= args.actor_kl_target-args.actor_kl_margin
    assert actor.last_report["joint_kl"] == pytest.approx(measured, rel=1e-6, abs=1e-12)
    assert actor.last_report["cg_true_relative_residual"] < 1 and actor.last_report["cg_failed_curvature"] == 0


def test_rejected_step_restores_the_behavior_actor_exactly():
    args, agent, actor = _system()
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    updates, measured = _run(args, agent, actor, gain=-10.)
    assert updates == 0
    for name, p in agent.named_parameters():
        torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    assert measured < 1e-9


def test_production_shape_gated_lifecycle_stays_in_budget():
    args = candidate.validate_args(candidate.Args(zs_snapshot="gated"))
    agent = candidate.Agent(_spaces(17, 6), args).cuda()
    device = torch.device("cuda")
    buffer = candidate.LAPBuffer(args.batch_size, 17, 6, device)
    critic = candidate.CriticTrainer(agent, buffer, args, device)
    actor = candidate.ActorTrainer(agent, args, device)
    generator = torch.Generator(device="cuda").manual_seed(37)
    accepted = 0
    for rollout in range(3):
        policy, canonical, native, logprob, labels, alpha, beta = _stage(agent, args)
        shape = (args.num_steps, args.num_envs)
        envs = torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, -1)
        fields = {"raw_observations": canonical.view(*shape, 17), "raw_next": torch.randn(*shape, 17, device="cuda"),
                  "native_actions": native.view(*shape, 6), "raw_rewards": torch.randn(*shape, 1, device="cuda")*.1,
                  "env_ids": envs, "clusters": envs}
        flags = torch.zeros(*shape, device="cuda")
        buffer.add(fields, flags, flags, fresh=True)
        critic.train_rollout()
        accepted += actor.train_rollout(policy, native, logprob, labels, generator, critic_observations=canonical,
                                        old_alpha=alpha, old_beta=beta, encoder_version=critic.target_version)
        torch.cuda.synchronize()
        assert actor.last_report["joint_kl"] <= args.actor_kl_target-args.actor_kl_margin
        assert actor.last_report["cg_failed_curvature"] == 0
        assert torch.isfinite(actor.metrics_history).all()
    assert accepted >= 1
