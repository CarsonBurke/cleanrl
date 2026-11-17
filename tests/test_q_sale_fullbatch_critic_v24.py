"""Contracts for q_sale v24: full-rollout LAP-weighted critic steps on the v21 trainer."""
import copy
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_fullbatch_critic_v24 as module
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="v24 requires CUDA")


@pytest.fixture(autouse=True)
def cuda_runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def system(*, state_dim=4, action_dim=2, **overrides):
    options = dict(num_envs=2, num_steps=8, actor_gradient_batch_size=8, hidden_dim=16, zs_dim=8,
                   critic_fullbatch_steps=8, target_refreshes_per_rollout=4, baseline_samples=3,
                   next_policy_samples=2, target_range=False, compile=False)
    options.update(overrides)
    args = module.validate_args(module.Args(**options))
    spaces = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1., 1., (action_dim,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), np.float32))
    agent = module.Agent(spaces, args).cuda()
    buffer = module.LAPBuffer(args.batch_size, state_dim, action_dim, "cuda")
    trainer = module.CriticTrainer(agent, buffer, args, "cuda")
    return args, agent, buffer, trainer


def fill(args, agent, buffer):
    shape = (args.num_steps, args.num_envs)
    fields = {
        "raw_observations": torch.randn(*shape, agent.state_dim, device="cuda"),
        "raw_next": torch.randn(*shape, agent.state_dim, device="cuda"),
        "native_actions": .1+.8*torch.rand(*shape, agent.action_dim, device="cuda"),
        "raw_rewards": 3*torch.randn(*shape, 1, device="cuda"),
        "env_ids": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, 1),
        "clusters": torch.zeros(*shape, 1, device="cuda"),
    }
    terms = torch.zeros(*shape, device="cuda")
    buffer.add(fields, terms, terms.clone())


def grads(parameters):
    return [p.grad.detach().clone() for p in parameters]


def prepared(**overrides):
    args, agent, buffer, trainer = system(**overrides)
    fill(args, agent, buffer)
    # Non-uniform priorities, as after a step, so the weighting is exercised.
    buffer.replace_priorities(.5+torch.rand(args.batch_size, device="cuda")*3)
    trainer.load_rows()
    trainer.compute_targets()
    return args, agent, buffer, trainer


def test_weighted_fullbatch_gradient_is_exact_lap_minibatch_expectation():
    args, agent, buffer, trainer = prepared()
    probabilities = buffer.priority/buffer.priority.sum()
    trainer.accumulate_gradients()
    actual_encoder, actual_critic = grads(trainer.encoder_parameters), grads(trainer.critic_parameters)

    # v21's minibatch losses (F.mse_loss, lap_huber) on a single row i are
    # loss_i; E_{i~p}[grad] = sum_i p_i grad loss_i, for any minibatch size.
    rows = trainer.rows
    expected_encoder = [torch.zeros_like(g) for g in actual_encoder]
    expected_critic = [torch.zeros_like(g) for g in actual_critic]
    for i in range(args.batch_size):
        o, a, n = (rows[k][i:i+1] for k in ("observations", "actions", "next_observations"))
        with torch.no_grad():
            target = agent.encoder.zs(n)
        loss = F.mse_loss(agent.encoder.zsa(agent.encoder.zs(o), a), target)
        for total, g in zip(expected_encoder, torch.autograd.grad(loss, trainer.encoder_parameters)):
            total.add_(probabilities[i]*g)
        with torch.no_grad():
            zs = agent.fixed_encoder.zs(o)
            zsa = agent.fixed_encoder.zsa(zs, a)
        td = (agent.critic(o, a, zsa, zs)-trainer.targets[i:i+1]).abs()
        loss = module.lap_huber(td, args.min_priority)
        for total, g in zip(expected_critic, torch.autograd.grad(loss, trainer.critic_parameters)):
            total.add_(probabilities[i]*g)
    for left, right in zip(actual_encoder+actual_critic, expected_encoder+expected_critic):
        torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-6)
    # Both Huber regimes must be exercised for the check to mean anything.
    assert (trainer.td < args.min_priority).any() and (trainer.td >= args.min_priority).any()


def test_chunked_accumulation_equals_unchunked():
    torch.manual_seed(3)
    args, agent, buffer, whole = prepared()
    chunked = module.CriticTrainer(agent, buffer, module.validate_args(
        module.Args(**{**vars(args), "critic_chunk_rows": 4})), "cuda")
    assert len(chunked.chunks) == 4 and len(whole.chunks) == 1
    chunked.load_rows()
    chunked.targets.copy_(whole.targets)  # next-action draws are the only RNG
    whole_losses = whole.accumulate_gradients()
    expected = grads(whole.encoder_parameters)+grads(whole.critic_parameters)
    chunked_losses = chunked.accumulate_gradients()
    actual = grads(chunked.encoder_parameters)+grads(chunked.critic_parameters)
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-7)
    for left, right in zip(chunked_losses, whole_losses):
        torch.testing.assert_close(left, right)
    torch.testing.assert_close(chunked.td, whole.td)


def test_target_refresh_cadence_and_priority_replacement():
    args, agent, buffer, trainer = system(target_range=True)
    refreshes = []
    original = trainer.hard_update
    trainer.hard_update = lambda: (refreshes.append(trainer.updates), original())[1]
    per_rollout = []
    for _ in range(4):
        fill(args, agent, buffer)
        before = len(refreshes)
        trainer.train_rollout()
        per_rollout.append(len(refreshes)-before)
        # Every row's priority is replaced by its own LAP priority; none stay at 1.
        expected = trainer.td.max(1).values.clamp_min(args.min_priority).pow(args.lap_alpha)
        torch.testing.assert_close(buffer.priority, expected)
    period = args.critic_fullbatch_steps//args.target_refreshes_per_rollout
    # Strict step clock: a refresh between every `period` critic steps. The one
    # due after a rollout's last step is applied before the next rollout's first.
    assert refreshes == list(range(period, 4*args.critic_fullbatch_steps, period))
    assert per_rollout == [args.target_refreshes_per_rollout-1] + [args.target_refreshes_per_rollout]*3
    assert trainer.steps_since_refresh == period
    assert torch.equal(trainer.history["target_versions"],
                       torch.tensor([12, 12, 13, 13, 14, 14, 15, 15], device="cuda"))
    assert trainer.max_target > trainer.min_target


def test_minibatch_args_are_gone_and_validation_rejects_bad_clocks():
    for name in ("critic_batch_size", "critic_updates_per_rollout", "target_update_samples", "replay_capacity"):
        assert not hasattr(module.Args, name)
    args = module.Args()
    assert (args.critic_fullbatch_steps, args.target_refreshes_per_rollout) == (64, 4)
    assert args.critic_lr == args.encoder_lr == 2.4e-3
    for bad in (dict(target_refreshes_per_rollout=3), dict(critic_chunk_rows=1000), dict(critic_data="replay")):
        with pytest.raises(ValueError):
            module.validate_args(module.Args(**bad))


def test_captured_compiled_step_matches_eager_step():
    torch.manual_seed(5)
    args, agent, buffer, eager = prepared(compile=True, critic_chunk_rows=8)
    # A zero target critic makes targets = rewards, so the comparison does not
    # depend on graph-vs-eager next-action RNG streams.
    for parameter in agent.critic_target.parameters():
        parameter.data.zero_()
    agent_copy = copy.deepcopy(agent)
    buffer_copy = copy.deepcopy(buffer)
    captured = module.CriticTrainer(agent_copy, buffer_copy, args, "cuda")
    captured.load_rows()
    captured.capture()
    state = torch.cuda.get_rng_state()
    captured.graph.replay()
    torch.cuda.set_rng_state(state)
    eager._step()
    for left, right in zip(agent_copy.critic.parameters(), agent.critic.parameters()):
        torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-6)
    for left, right in zip(agent_copy.encoder.parameters(), agent.encoder.parameters()):
        torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(buffer_copy.priority, buffer.priority, rtol=1e-4, atol=1e-6)
