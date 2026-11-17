"""Matched canonical-state control: unchanged v13 core without its KL controller."""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_q_sale_pathwise_canonical_v17 as control
from cleanrl import ppo_continuous_action_q_sale_pathwise_kl_v13 as reference
from cleanrl.shared.runtime import configure_runtime


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "canonical pathwise contracts require CUDA"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def system(module=control, **overrides):
    options = dict(num_envs=2, num_steps=8, num_minibatches=2, update_epochs=2,
                   hidden_dim=16, zs_dim=8, critic_batch_size=4,
                   critic_updates_per_rollout=3, target_update_samples=8,
                   replay_capacity=32, baseline_samples=2,
                   next_policy_samples=1, compile=True, target_range=False)
    options.update(overrides)
    args = module.validate_args(module.Args(**options))
    spaces = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32),
    )
    return args, module.Agent(spaces, args).cuda()


def rollout(agent, args):
    raw = torch.randn(args.batch_size, 4, device="cuda")
    raw_next = torch.randn_like(raw)
    owners = torch.arange(args.num_envs, device="cuda").repeat(args.num_steps).float()
    means = torch.tensor([[2., -1., 3., -2.], [-2., 3., -1., 2.]], device="cuda")
    scales = torch.tensor([[3., 2., 4., 2.], [2., 4., 3., 5.]], device="cuda")
    canonical, canonical_next = control.canonical_observation_pairs(raw, raw_next, owners, means, scales)
    historical = raw+.5
    native = torch.rand(args.batch_size, 2, device="cuda")*.6+.2
    with torch.no_grad():
        alpha, beta = agent.policy(historical)
        logp = (Beta(alpha, beta).log_prob(native)-agent.log_action_scale).sum(-1)
    labels = torch.randn(args.batch_size, device="cuda")
    return historical, canonical, native, logp, labels, raw, raw_next, owners, canonical_next


def test_matched_critic_policy_and_base_trainer_code_are_identical_to_frozen_v13():
    reference_bytes = Path(reference.__file__).read_bytes()
    assert hashlib.sha256(reference_bytes).hexdigest() == control.MATCHED_V13_SHA256
    left = {node.name: node for node in ast.parse(reference_bytes).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    right = {node.name: node for node in ast.parse(Path(control.__file__).read_text()).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    for name in ("Agent", "Encoder", "Critic", "CriticTrainer", "LAPBuffer", "ActorQView",
                 "ActorTrainer", "canonical_observation_pairs", "normalize_rows",
                 "normalized_gae_inputs", "pathwise_actor_loss"):
        assert ast.dump(left[name], include_attributes=False) == ast.dump(right[name], include_attributes=False), name
    assert not hasattr(control, "KLActorTrainer")
    args = control.validate_args(control.Args())
    assert args.update_epochs*args.num_minibatches == 320
    assert args.critic_updates_per_rollout*args.critic_batch_size/args.batch_size == 16
    assert not any(name.startswith("actor_kl_") for name in vars(args))


@pytest.mark.parametrize("minibatches", [1, 2])
def test_captured_actor_matches_v13_base_with_same_rng_and_split_coordinates(minibatches):
    reference_args, reference_agent = system(reference, num_minibatches=minibatches)
    args, agent = system(control, num_minibatches=minibatches)
    agent.load_state_dict(reference_agent.state_dict())
    historical, canonical, native, logp, labels, *_ = rollout(agent, args)
    assert not torch.equal(historical, canonical)
    before = [p.detach().clone() for p in agent.actor.parameters()]
    trainers = (reference.ActorTrainer(reference_agent, reference_args, torch.device("cuda")),
                control.ActorTrainer(agent, args, torch.device("cuda")))
    for trainer in trainers:
        trainer.load_rollout(historical, native, logp, labels, canonical)
        trainer.capture()
    start_rng = torch.cuda.get_rng_state().clone()
    end_rng, shuffle_states = [], []
    for trainer in trainers:
        torch.cuda.set_rng_state(start_rng)
        generator = torch.Generator(device="cuda").manual_seed(41)
        count = trainer.train_rollout(historical, native, logp, labels, generator,
                                      critic_observations=canonical)
        torch.cuda.synchronize()
        assert count == args.update_epochs*minibatches
        end_rng.append(torch.cuda.get_rng_state().clone())
        shuffle_states.append(generator.get_state().clone())
        torch.testing.assert_close(trainer.observations, historical, rtol=0, atol=0)
        torch.testing.assert_close(trainer.critic_observations, canonical, rtol=0, atol=0)
    for left, right in zip(reference_agent.actor.parameters(), agent.actor.parameters()):
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-7)
        left_state, right_state = trainers[0].optimizer.state[left], trainers[1].optimizer.state[right]
        for key in left_state:
            torch.testing.assert_close(left_state[key], right_state[key], rtol=2e-5, atol=2e-7)
    torch.testing.assert_close(trainers[0].metrics_history, trainers[1].metrics_history, rtol=2e-5, atol=2e-6)
    assert torch.equal(end_rng[0], end_rng[1])
    assert torch.equal(shuffle_states[0], shuffle_states[1])
    assert any(not torch.equal(initial, current) for initial, current in zip(before, agent.actor.parameters()))
    assert all(p.grad is None for p in agent.critic.parameters())


def test_pathwise_gradient_ignores_stored_gae_and_old_action_ratio():
    args, agent = system(compile=False)
    historical, canonical, native, logp, labels, *_ = rollout(agent, args)
    view = control.ActorQView(agent)
    seed = torch.cuda.get_rng_state().clone()
    first, _ = control.actor_loss(agent, historical, native, logp, labels, args, view, canonical)
    first_gradient = torch.autograd.grad(first, tuple(agent.actor.parameters()))
    torch.cuda.set_rng_state(seed)
    second, _ = control.actor_loss(agent, historical, 1-native, logp+100,
                                   labels*100-50, args, view, canonical)
    second_gradient = torch.autograd.grad(second, tuple(agent.actor.parameters()))
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    for left, right in zip(first_gradient, second_gradient):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert sum(float(g.square().sum()) for g in first_gradient) > 0


def test_unconstrained_actor_executes_all_steps_even_past_the_v13_kl_budget():
    args, agent = system(compile=False, actor_lr=.2)
    historical, canonical, native, logp, labels, *_ = rollout(agent, args)
    with torch.no_grad():
        old_alpha, old_beta = (value.clone() for value in agent.policy(historical))
    trainer = control.ActorTrainer(agent, args, torch.device("cuda"))
    class LinearActionQ:
        def __call__(self, states, actions):
            return actions.sum(-1, keepdim=True).expand(-1, 2)
    trainer.critic_view = LinearActionQ()
    count = trainer.train_rollout(historical, native, logp, labels,
        torch.Generator(device="cuda").manual_seed(6), critic_observations=canonical)
    alpha, beta = agent.policy(historical)
    assert count == args.update_epochs*args.num_minibatches
    assert control.exact_beta_kl(old_alpha, old_beta, alpha, beta) > .03
    assert int(next(iter(trainer.optimizer.state.values()))["step"]) == count


def test_canonical_critic_and_unconstrained_actor_survive_interleaved_captured_bursts():
    args, agent = system()
    buffer = control.LAPBuffer(args.replay_capacity, 4, 2, torch.device("cuda"))
    critic = control.CriticTrainer(agent, buffer, args, torch.device("cuda"))
    actor = control.ActorTrainer(agent, args, torch.device("cuda"))
    gae = control.make_gae_fn(args)
    generator = torch.Generator(device="cuda").manual_seed(9)
    critic.obs_means.copy_(torch.tensor([[2., -1., 3., -2.], [-2., 3., -1., 2.]], device="cuda"))
    critic.obs_scales.copy_(torch.tensor([[3., 2., 4., 2.], [2., 4., 3., 5.]], device="cuda"))
    for _ in range(3):
        historical, canonical, native, logp, labels, raw, raw_next, owners, canonical_next = rollout(agent, args)
        fields = {
            "raw_observations": raw.view(args.num_steps, args.num_envs, 4),
            "raw_next": raw_next.view(args.num_steps, args.num_envs, 4),
            "native_actions": native.view(args.num_steps, args.num_envs, 2),
            "raw_rewards": torch.ones(args.num_steps, args.num_envs, 1, device="cuda"),
            "env_ids": owners.view(args.num_steps, args.num_envs, 1),
            "clusters": torch.arange(args.batch_size, device="cuda").view(args.num_steps, args.num_envs, 1).float()//4,
        }
        boundaries = torch.zeros(args.num_steps, args.num_envs, device="cuda")
        buffer.add(fields, boundaries, boundaries, fresh=True)
        critic.train_rollout()
        with torch.no_grad():
            values = agent.get_value(historical, canonical).clone()
            next_values = agent.get_value(historical+.2, canonical_next).clone()
            advantage, _ = gae(torch.ones_like(boundaries), values.view_as(boundaries),
                boundaries, boundaries, next_values.view_as(boundaries), args.gamma, args.gae_lambda)
        updates = actor.train_rollout(historical, native, logp, advantage.flatten(),
                                      generator, critic_observations=canonical)
        torch.cuda.synchronize()
        assert updates == args.update_epochs*args.num_minibatches
        assert torch.isfinite(actor.metrics_history).all()
    assert critic.updates == 3*args.critic_updates_per_rollout
    assert critic.sampled_examples == 3*args.critic_updates_per_rollout*args.critic_batch_size


def test_checkpoint_explicitly_marks_unbounded_canonical_control_and_diagnostic_labels():
    args, agent = system(compile=False)
    buffer = control.LAPBuffer(args.replay_capacity, 4, 2, torch.device("cuda"))
    critic = control.CriticTrainer(agent, buffer, args, torch.device("cuda"))
    actor = control.ActorTrainer(agent, args, torch.device("cuda"))
    obs = SimpleNamespace(means=np.zeros((2, 4)), variances=np.ones((2, 4)), counts=np.ones(2))
    reward = SimpleNamespace(means=np.zeros(2), variances=np.ones(2), counts=np.ones(2), returns=np.zeros(2))
    payload = control.checkpoint_payload(agent, critic, actor.optimizer, args, obs, reward,
                                         100, 1, None, None, None)
    assert payload["version"] == 17
    assert payload["actor_controller_enabled"] is False
    assert payload["actor_kl_constrained"] is False
    assert payload["q_gain_gate_enabled"] is False
    assert "actor_trust_region" not in payload
    assert payload["actor_Q_source"] == "postfit_action_return_canonical_unconstrained"
    assert payload["actor_audit_schema"] == "pathwise_canonical_unconstrained_v17"
    assert payload["actor_advantages_role"] == payload["actor_ratio_role"] == "diagnostic_only"
    assert payload["score_actor_audit_supported"] is False
    assert payload["matched_v13_implementation_sha256"] == control.MATCHED_V13_SHA256
    assert payload["observation_coordinates"]["critic_fit"] == "same_canonical_observation_pairs"
