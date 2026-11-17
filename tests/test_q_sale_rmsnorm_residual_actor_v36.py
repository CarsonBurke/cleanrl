"""Contracts for q_sale v36: v28 with a pre-RMSNorm residual SiTU-GLU actor and an AD Beta Fisher."""
import ast
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28 as base
from cleanrl import ppo_continuous_action_q_sale_rmsnorm_residual_actor_v36 as candidate
from cleanrl.shared.host_actor import SiTUGLUBranch
from cleanrl.shared.norm_residual import NormResidualTrunk
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v36 mirrors CUDA actors")
ROOT = Path(__file__).resolve().parents[1]/"cleanrl"
exact_kl = candidate.exact_beta_kl


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(0)


def _spaces(state_dim, action_dim):
    return SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (action_dim,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), np.float32),
    )


def _agent(state_dim=17, action_dim=6, zs_dim=32, actor_width=64, actor_blocks=3):
    args = SimpleNamespace(baseline_samples=4, zs_dim=zs_dim, hidden_dim=32,
                           actor_width=actor_width, actor_blocks=actor_blocks)
    return candidate.Agent(_spaces(state_dim, action_dim), args).cuda()


def _perturb(module, scale):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale*torch.randn_like(p))


def _definitions(filename):
    return {node.name: node for node in ast.parse((ROOT/filename).read_text()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))}


def test_only_the_actor_architecture_and_its_derivatives_differ_from_v28():
    mine = _definitions("ppo_continuous_action_q_sale_rmsnorm_residual_actor_v36.py")
    v28 = _definitions("ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28.py")
    removed = {"ZsActor", "analytic_beta_fisher_product", "analytic_beta_kl_descent"}
    changed = {"Args", "Agent", "ZsHostActor", "concentration_vjp", "ActorTrainer", "CriticTrainer",
               "validate_args", "checkpoint_payload", "main"}
    added = {"ZsResidualActor", "actor_concentrations", "beta_fisher_product", "beta_kl_descent"}
    assert set(mine) == (set(v28)-removed) | added
    for name in set(v28)-changed-removed:
        assert ast.dump(mine[name]) == ast.dump(v28[name]), name
    # CriticTrainer differs by one comment only: its executable definition is v28's.
    assert ast.dump(mine["CriticTrainer"]) == ast.dump(v28["CriticTrainer"])
    for field in vars(base.Args()):
        if field != "exp_name":
            assert getattr(candidate.Args(), field) == getattr(base.Args(), field), field
    assert (candidate.Args().actor_width, candidate.Args().actor_blocks) == (64, 3)


def test_actor_is_the_shared_pre_rmsnorm_residual_trunk_with_a_unit_rms_head_input():
    agent = _agent()
    trunk, head = agent.actor
    assert isinstance(trunk, NormResidualTrunk) and len(agent.actor) == 2
    assert (trunk.placement, trunk.norm_kind, trunk.activation) == ("pre", "rms", "stiglu")
    assert (trunk.in_dim, trunk.width, trunk.n_blocks, trunk.output_scale) == (17+32, 64, 3, 1.0)
    assert all(isinstance(block, SiTUGLUBranch) for block in trunk.blocks)
    norms = (*trunk.block_norms, trunk.final_norm)
    assert all(type(norm) is nn.RMSNorm and norm.weight is None for norm in norms)
    # Head init is v28's: orthogonal std 0.01, zero bias.
    torch.testing.assert_close(head.weight@head.weight.T, 1e-4*torch.eye(12, device="cuda"), rtol=0, atol=1e-9)
    assert not head.bias.any()
    # The head input is unit-RMS for every row, however large the residual stream grows.
    obs, zs = torch.randn(512, 17, device="cuda")*3, torch.randn(512, 32, device="cuda")
    for stream_gain in (1., 300.):
        with torch.no_grad():
            trunk.in_proj.weight.mul_(stream_gain)
            features = trunk(torch.cat((obs, zs), -1))
        torch.testing.assert_close(features.square().mean(-1), torch.ones(512, device="cuda"), rtol=1e-4, atol=0)
    with torch.no_grad():
        logits = agent.actor(obs, zs)
    assert logits.shape == (512, 12) and logits.abs().max() <= head.weight.norm(dim=1).max()*8+1e-6


def _fisher_reference(rows=24):
    agent = _agent().double()
    actor = agent.actor
    _perturb(actor, .3)
    with torch.no_grad():
        actor[1].weight.mul_(20.)  # leave softplus' linear regime so its curvature is exercised
    obs = torch.randn(rows, 17, device="cuda", dtype=torch.float64)*2.
    with torch.no_grad():
        zs = agent.actor_encoder.zs(obs)
    weights = tuple(p.detach().clone() for p in actor.parameters())

    def concentrations(values):
        return candidate.actor_concentrations(actor, values, obs, zs)

    def flat_concentrations(flat):
        return concentrations(tuple(candidate.split_actor(flat, weights)))
    flat = candidate.flat_actor(weights)
    with torch.no_grad():
        expected = torch.cat(agent.policy(obs, zs), -1)
    torch.testing.assert_close(concentrations(weights), expected, rtol=1e-13, atol=1e-15)
    alpha, beta = expected.chunk(2, -1)
    return concentrations, flat_concentrations, weights, flat, alpha, beta


def _assert_matches(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-12*expected.abs().max().item())


def test_fisher_product_matches_the_dense_jacobian_fisher():
    concentrations, flat_concentrations, weights, flat, alpha, beta = _fisher_reference()
    jacobian = torch.func.jacrev(flat_concentrations)(flat)  # (rows, 2d, parameters)
    common = -torch.polygamma(1, alpha+beta)
    aa, bb, cross = torch.polygamma(1, alpha)+common, torch.polygamma(1, beta)+common, common
    for seed in range(3):
        vector = torch.randn(flat.numel(), device="cuda", dtype=torch.float64,
                             generator=torch.Generator(device="cuda").manual_seed(seed))
        da, db = (jacobian@vector).chunk(2, -1)
        cotangent = torch.cat((aa*da+cross*db, cross*da+bb*db), -1)/alpha.shape[0]
        expected = torch.einsum("rkp,rk->p", jacobian, cotangent)
        actual = candidate.beta_fisher_product(concentrations, weights, aa, bb, cross, vector)
        _assert_matches(actual, expected)
        assert vector@actual > 0
    # Every parameter group, gates and zs input columns included, carries Fisher mass.
    for part in candidate.split_actor(expected, weights):
        assert part.abs().max() > 0
    assert candidate.split_actor(expected, weights)[0][:, 17:].abs().max() > 0


def test_concentration_vjp_and_kl_descent_match_autograd():
    concentrations, flat_concentrations, weights, flat, alpha, beta = _fisher_reference()
    cotangent = torch.randn(alpha.shape[0], 12, device="cuda", dtype=torch.float64)
    (expected,) = torch.func.vjp(flat_concentrations, flat)[1](cotangent)
    _assert_matches(candidate.concentration_vjp(concentrations, weights, cotangent), expected)
    old_alpha, old_beta = alpha*(1+.3*torch.rand_like(alpha)), beta+.4*torch.rand_like(beta)

    def kl(vector):
        a, b = flat_concentrations(vector).chunk(2, -1)
        return candidate.beta_kl(old_alpha, old_beta, a, b).sum(-1).mean()
    descent = candidate.beta_kl_descent(concentrations, weights, alpha, beta, old_alpha, old_beta)
    _assert_matches(descent, -torch.func.grad(kl)(flat))


def test_host_actor_matches_cuda_actor_and_tracks_param_and_snapshot_refresh():
    agent = _agent(zs_dim=256)
    host = candidate.ZsHostActor(agent.actor, agent.actor_encoder, 16)
    assert host.policy.fused and all(m.fused for m in host.encoder)
    rng = np.random.default_rng(2)
    for round_ in range(4):
        # Alternate actor-only and snapshot-only changes so refresh() must pick up each.
        _perturb(agent.actor if round_ % 2 else agent.actor_encoder, .05)
        if round_ == 3:
            with torch.no_grad():
                agent.actor[1].weight.mul_(30.)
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


# ---- the ActorTrainer around the AD Fisher ----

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
        agent.actor[1].weight.mul_(head_scale)  # make the policy actually depend on its inputs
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


def test_trainer_basis_and_compiled_fisher_match_the_eager_reference():
    args, agent, actor = _system(compile=True)
    policy, canonical, native, logprob, labels, *_ = _stage(agent, args)
    actor.load_rollout(policy, native, logprob, labels, canonical)
    with torch.no_grad():
        zs = agent.actor_encoder.zs(policy)
        weights = tuple(p.detach().clone() for p in agent.actor.parameters())
        alpha, beta = (x.double() for x in agent.policy(policy, zs))
    torch.testing.assert_close(actor.actor_zs, zs, rtol=0, atol=0)
    torch.testing.assert_close(actor.basis_alpha, alpha, rtol=1e-6, atol=0)
    torch.testing.assert_close(actor.basis_beta, beta, rtol=1e-6, atol=0)
    torch.testing.assert_close(actor.cross, -torch.polygamma(1, alpha+beta), rtol=1e-5, atol=0)

    def concentrations(values):
        return candidate.actor_concentrations(agent.actor, values, policy, zs)
    vector = torch.randn(actor.cg_x.numel(), device="cuda", dtype=torch.float64)
    expected = candidate.beta_fisher_product(concentrations, weights, actor.aa, actor.bb, actor.cross, vector)
    # FP32 Inductor vs eager FP32: reassociation error relative to the product's scale.
    torch.testing.assert_close(actor.fisher_product(vector), expected, rtol=1e-4,
                               atol=1e-6*expected.abs().max().item())
    # Moving the live actor must not move the frozen reference the product is linearized at.
    _perturb(agent.actor, .1)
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


def test_distill_refit_lowers_the_switch_kl_before_the_q_step():
    args, agent, actor = _system(zs_snapshot="distill")
    with torch.no_grad():
        for p, q in zip(agent.fixed_encoder.parameters(), agent.actor_encoder.parameters()):
            p.copy_(q+.05*torch.randn_like(q))
    updates, measured = _run(args, agent, actor)
    report = actor.zs_report
    assert measured <= args.actor_kl_target-args.actor_kl_margin
    assert report["zs_distill_kl_before"] > 0 and report["zs_distill_steps"] >= 1
    assert report["zs_distill_kl_after"] < report["zs_distill_kl_before"]


def test_rejected_step_restores_the_behavior_actor_exactly():
    args, agent, actor = _system()
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    updates, measured = _run(args, agent, actor, gain=-10.)
    assert updates == 0
    for name, p in agent.named_parameters():
        torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    assert measured < 1e-9


@pytest.mark.parametrize("mode", ["distill", "gated"])
def test_production_shape_lifecycle_stays_in_budget(mode):
    args = candidate.validate_args(candidate.Args(zs_snapshot=mode))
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
