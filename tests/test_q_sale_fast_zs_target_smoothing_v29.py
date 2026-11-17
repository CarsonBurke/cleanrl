"""Contracts for q_sale v29: v28 plus TD7 target-policy smoothing on the TD-target next action."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl import ppo_continuous_action_q_sale_fast_zs_target_smoothing_v29 as candidate
from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28 as base
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v29 trains a CUDA critic")
ROOT = Path(__file__).resolve().parents[1]/"cleanrl"


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(0)


def _definitions(filename):
    return {node.name: node for node in ast.parse((ROOT/filename).read_text()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))}


def test_only_the_critic_target_and_its_plumbing_differ_from_v28():
    mine = _definitions("ppo_continuous_action_q_sale_fast_zs_target_smoothing_v29.py")
    v28 = _definitions("ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_zs_v28.py")
    changed = {"Args", "CriticTrainer", "validate_args", "checkpoint_payload", "main"}
    assert set(mine) == set(v28) | {"smoothed_target_actions"}
    for name in set(v28)-changed:
        assert ast.dump(mine[name]) == ast.dump(v28[name]), name
    defaults = candidate.Args()
    assert (defaults.target_policy_noise, defaults.target_noise_clip) == (.2, .5)
    for field in vars(base.Args()):
        if field != "exp_name":
            assert getattr(defaults, field) == getattr(base.Args(), field), field


def test_smoothing_noise_statistics_and_clipping():
    generator = torch.Generator(device="cuda").manual_seed(5)
    shape = (4, 250000, 6)
    native = torch.distributions.Beta(torch.full(shape, .7, device="cuda"),
                                      torch.full(shape, .7, device="cuda")).sample().clamp(1e-6, 1-1e-6)
    noise = torch.randn(shape, device="cuda", generator=generator)*.2
    actions = candidate.smoothed_target_actions(native, noise, .5)
    applied = noise.clamp(-.5, .5)
    torch.testing.assert_close(actions, (2*native-1+applied).clamp(-1, 1), rtol=0, atol=0)
    # N(0, .2^2) is clipped at 2.5 sigma: P(|z| > 2.5) = erfc(2.5/sqrt 2).
    clipped = (noise.abs() > .5).float().mean().item()
    assert clipped == pytest.approx(math.erfc(2.5/math.sqrt(2)), rel=.03)
    assert noise.std().item() == pytest.approx(.2, rel=2e-3) and abs(noise.mean().item()) < 1e-3
    assert applied.abs().max().item() == .5 and actions.abs().max().item() == 1.
    # U-shaped Beta puts mass at the edges, so the outer clip binds on a visible fraction.
    assert .05 < (actions.abs() == 1).float().mean().item() < .5
    unsmoothed = candidate.smoothed_target_actions(native, None, .5)
    assert torch.equal(unsmoothed, 2*native-1)


def _spaces(state_dim, action_dim):
    return SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (action_dim,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), np.float32),
    )


def _critic_system(module, rows=512, seed=3, **overrides):
    options = dict(num_envs=2, num_steps=rows // 2, actor_gradient_batch_size=64, actor_gradient_passes=2,
                   hidden_dim=32, zs_dim=16, critic_batch_size=128, critic_updates_per_rollout=6,
                   target_update_samples=256, replay_capacity=rows, actor_cg_iterations=8,
                   actor_validation_samples=4, actor_validation_batch_size=64, zs_snapshot="gated")
    options.update(overrides)
    torch.manual_seed(seed)
    args = module.validate_args(module.Args(**options))
    agent = module.Agent(_spaces(5, 3), args).cuda()
    with torch.no_grad():
        agent.actor[4].weight.mul_(30.)
    buffer = module.LAPBuffer(rows, 5, 3, torch.device("cuda"))
    trainer = module.CriticTrainer(agent, buffer, args, torch.device("cuda"))
    shape = (args.num_steps, args.num_envs)
    envs = torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, -1)
    fields = {"raw_observations": torch.randn(*shape, 5, device="cuda"),
              "raw_next": torch.randn(*shape, 5, device="cuda"),
              "native_actions": torch.rand(*shape, 3, device="cuda")*.8+.1,
              "raw_rewards": torch.randn(*shape, 1, device="cuda")*3, "env_ids": envs, "clusters": envs}
    flags = torch.zeros(*shape, device="cuda")
    buffer.add(fields, flags, flags, fresh=True)
    trainer.min_target.fill_(-10.)
    trainer.max_target.fill_(10.)
    return args, agent, buffer, trainer


def _state(agent, trainer):
    state = {k: v.detach().clone() for k, v in agent.state_dict().items()}
    state.update(priority=trainer.buffer.priority.clone(), metrics=trainer.metrics_accumulator.clone(),
                 running_min=trainer.running_min.clone(), running_max=trainer.running_max.clone(),
                 **{f"history/{k}": v.clone() for k, v in trainer.history.items()})
    return state


def _train(module, compile_, **overrides):
    _, agent, _, trainer = _critic_system(module, compile=compile_, **overrides)
    torch.manual_seed(17)
    states = []
    for _ in range(2):  # the second burst replays the captured graphs
        trainer.train_rollout()
        states.append(_state(agent, trainer))
    torch.cuda.synchronize()
    return states, trainer


@pytest.mark.parametrize("compile_", [False, True])
def test_zero_noise_reproduces_v28_exactly(compile_):
    reference, _ = _train(base, compile_)
    mine, trainer = _train(candidate, compile_, target_policy_noise=0.)
    assert trainer.target_noise is None
    for want, got in zip(reference, mine):
        assert want.keys() == got.keys()
        for name in want:
            assert torch.equal(want[name], got[name]), name
    # And the default smoothing actually changes the critic fit.
    smoothed, _ = _train(candidate, compile_)
    assert not torch.equal(reference[-1]["critic.q3.weight"], smoothed[-1]["critic.q3.weight"])


def test_captured_replays_draw_fresh_noise_at_the_configured_scale():
    args, _, _, trainer = _critic_system(candidate, critic_updates_per_rollout=1, critic_batch_size=512,
                                         target_update_samples=4096)
    draws = []
    for _ in range(4):
        trainer.train_rollout()
        draws.append(trainer.target_noise.clone())
    assert trainer.graph is not None
    for earlier, later in zip(draws, draws[1:]):
        assert not torch.equal(earlier, later)
    stacked = torch.stack(draws)
    assert stacked.shape[1:] == (args.next_policy_samples, args.critic_batch_size, 3)
    assert stacked.std().item() == pytest.approx(args.target_policy_noise, rel=.06)


def test_cached_smoothed_target_matches_live_target_and_differs_from_unsmoothed():
    args, agent, _, trainer = _critic_system(candidate, rows=64, critic_batch_size=16, target_update_samples=32)
    trainer.refresh_feature_cache(refresh_policy=True)
    indices = torch.tensor([1, 4, 1, 7, 15, 8, 3, 11, 0, 9, 13, 14, 9, 10, 12, 6], device="cuda")
    arguments = candidate.normalize_rows(trainer.buffer.data[indices], trainer.buffer.fields, trainer.obs_means,
                                         trainer.obs_scales, trainer.reward_scales)
    noise = torch.randn(args.next_policy_samples, 16, 3, device="cuda")*args.target_policy_noise
    state = torch.cuda.get_rng_state()
    live = trainer._critic_loss(*arguments, noise)
    torch.cuda.set_rng_state(state)
    cached = trainer._cached_critic_loss(*arguments, indices, noise)
    torch.cuda.set_rng_state(state)
    plain = trainer._cached_critic_loss(*arguments, indices)
    for got, want in zip(cached, live):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)
    # Same Beta draws (same RNG state); only the smoothing moves the bootstrap.
    assert not torch.allclose(cached[5], plain[5])
    # Reconstruct the bootstrap from the same Beta draw to pin where the noise enters.
    torch.cuda.set_rng_state(state)
    with torch.no_grad():
        alpha, beta = trainer.cached_alpha[indices], trainer.cached_beta[indices]
        native = torch.distributions.Beta(alpha, beta).sample((1,)).clamp(1e-6, 1-1e-6)
        physical = (2*native-1+noise.clamp(-.5, .5)).clamp(-1, 1).reshape(16, 3)
        target_zs = trainer.cached_target_zs[indices]
        next_obs = arguments[2]
        expected = agent.critic_target(next_obs, physical, agent.fixed_encoder_target.zsa(target_zs, physical),
                                       target_zs).min(1).values.unsqueeze(-1)
    torch.testing.assert_close(cached[5], expected, rtol=1e-5, atol=1e-6)


def test_validate_args_rejects_invalid_smoothing():
    with pytest.raises(ValueError, match="target_policy_noise"):
        candidate.validate_args(candidate.Args(target_policy_noise=-.1))
    with pytest.raises(ValueError, match="target_noise_clip"):
        candidate.validate_args(candidate.Args(target_noise_clip=0.))
    assert candidate.validate_args(candidate.Args(target_policy_noise=0.)).target_policy_noise == 0.
