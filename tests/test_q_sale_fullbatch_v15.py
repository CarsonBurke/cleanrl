"""Full-rollout LAP expectations, fresh coverage, and production CUDA graphs.

These are mathematical and production-shape lifecycle contracts, not reduced
training runs. Execute through mlq; the lifecycle uses real16k/16 critic steps
and320-step uncapped pathwise actor bursts across four fresh rollouts.
"""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_q_sale_fullbatch_v15 as module
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import VectorRewardNorm


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "full-rollout SALE contracts require CUDA"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def system(*, production=False, **overrides):
    options = {} if production else dict(
        num_envs=2, num_steps=8, num_minibatches=2, update_epochs=2,
        hidden_dim=16, zs_dim=8, critic_updates_per_rollout=3,
        target_update_samples=20, baseline_samples=3, next_policy_samples=2,
        target_range=False, compile=False,
    )
    options.update(overrides)
    args = module.validate_args(module.Args(**options))
    state_dim, action_dim = (17, 6) if production else (4, 2)
    spaces = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1., 1., (action_dim,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,), np.float32))
    agent = module.Agent(spaces, args).cuda()
    buffer = module.FullRolloutBuffer(args.batch_size, state_dim, action_dim, "cuda")
    trainer = module.CriticTrainer(agent, buffer, args, "cuda")
    return args, agent, buffer, trainer


def data(args, agent, *, reward_offset=0.):
    shape = (args.num_steps, args.num_envs)
    fields = {
        "raw_observations": torch.randn(*shape, agent.state_dim, device="cuda"),
        "raw_next": torch.randn(*shape, agent.state_dim, device="cuda"),
        "native_actions": .1+.8*torch.rand(*shape, agent.action_dim, device="cuda"),
        "raw_rewards": .1*torch.randn(*shape, 1, device="cuda")+reward_offset,
        "env_ids": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(*shape, 1),
        "clusters": torch.arange(args.batch_size, device="cuda").float().view(*shape, 1)//4,
    }
    terms = torch.zeros(*shape, device="cuda")
    return fields, terms, terms.clone()


def gradients(loss, parameters):
    return tuple(g.detach().clone() for g in torch.autograd.grad(loss, tuple(parameters)))


def assert_gradients_close(actual, expected):
    for left, right in zip(actual, expected):
        torch.testing.assert_close(left, right, rtol=2e-4, atol=2e-5)


def optimizer_snapshot(optimizer):
    return [value.detach().clone() for state in optimizer.state.values()
            for value in state.values() if isinstance(value, torch.Tensor)]


def test_control_preserves_v12_architecture_actor_rule_and_learning_rates():
    original_path = Path(module.__file__).with_name("ppo_continuous_action_q_sale_pathwise_v12.py")
    original = ast.parse(original_path.read_text())
    current = ast.parse(Path(module.__file__).read_text())
    # Agent value/Q routing and actor input buffers intentionally change to
    # correct v12's historical-policy versus end-normalized-critic mismatch.
    keep = {"Encoder", "Critic", "ActorQView", "score_actor_loss"}
    for name in keep:
        old = next(node for node in original.body if getattr(node, "name", None) == name)
        new = next(node for node in current.body if getattr(node, "name", None) == name)
        assert ast.dump(old) == ast.dump(new), f"batching control changed {name}"
    for name in ("__init__", "policy", "q_values"):
        old_agent = next(node for node in original.body if getattr(node, "name", None) == "Agent")
        new_agent = next(node for node in current.body if getattr(node, "name", None) == "Agent")
        old = next(node for node in old_agent.body if getattr(node, "name", None) == name)
        new = next(node for node in new_agent.body if getattr(node, "name", None) == name)
        assert ast.dump(old) == ast.dump(new), f"coordinate correction changed Agent.{name}"
    args = module.validate_args(module.Args())
    assert args.critic_batch_size == args.batch_size == 16384
    assert args.critic_updates_per_rollout == 16
    assert args.critic_batch_size*args.critic_updates_per_rollout == 1024*256
    assert (args.actor_lr, args.encoder_lr, args.critic_lr) == (3e-4, 3e-4, 3e-4)
    assert args.target_update_samples == 64000 and args.actor_mode == "pathwise"
    assert args.max_grad_norm == .5 and args.critic_reward_units == "raw"
    assert not hasattr(args, "replay_capacity")
    with pytest.raises(ValueError, match="fresh"):
        module.validate_args(module.Args(critic_data="replay"))
    with pytest.raises(ValueError, match="entire rollout"):
        module.validate_args(module.Args(critic_batch_size=256))
    with pytest.raises(ValueError, match="indivisible"):
        module.validate_args(module.Args(target_update_samples=8000))


def test_fresh_buffer_contains_every_row_once_and_resets_priorities():
    args, agent, buffer, _ = system()
    fields, terms, truncs = data(args, agent)
    fields["raw_observations"].flatten(0, 1)[:, 0].copy_(torch.arange(args.batch_size, device="cuda"))
    buffer.add(fields, terms, truncs)
    buffer.priority.copy_(torch.arange(1, args.batch_size+1, device="cuda"))
    rows, indices, probability = buffer.full_rollout()
    torch.testing.assert_close(indices, torch.arange(args.batch_size, device="cuda"), rtol=0, atol=0)
    torch.testing.assert_close(rows[:, 0], indices.float(), rtol=0, atol=0)
    assert indices.unique().numel() == args.batch_size
    torch.testing.assert_close(probability, buffer.priority/buffer.priority.sum())
    assert float(probability.sum().cpu()) == pytest.approx(1., abs=1e-6)
    fields["raw_observations"].add_(100.)
    buffer.add(fields, terms, truncs)
    torch.testing.assert_close(buffer.priority, torch.ones(args.batch_size, device="cuda"))
    torch.testing.assert_close(buffer.data[:, 0], indices.float()+100.)
    assert buffer.max_priority == 1 and buffer.size == args.batch_size and buffer.ptr == 0
    assert not hasattr(buffer, "sample")
    with pytest.raises(ValueError, match="complete"):
        buffer.add({name: value[:-1] for name, value in fields.items()}, terms[:-1], truncs[:-1])


def test_detached_priority_weighted_huber_has_original_scale_and_twins():
    td = torch.tensor([[.25, 2.], [.5, 1.5]], device="cuda", requires_grad=True)
    weights = torch.tensor([.8, .2], device="cuda", requires_grad=True)
    loss = graph_compile(module.priority_weighted_huber)(td, weights, 1.)
    expected = .8*(.5*.25**2+2)+.2*(.5*.5**2+1.5)
    torch.testing.assert_close(loss, torch.tensor(expected, device="cuda"))
    loss.backward()
    torch.testing.assert_close(td.grad, torch.tensor([[.2, .8], [.1, .2]], device="cuda"))
    assert weights.grad is None


def test_weighted_encoder_gradient_equals_exact_expected_lap_row_gradient():
    args, agent, buffer, trainer = system()
    fields, terms, truncs = data(args, agent)
    buffer.add(fields, terms, truncs)
    buffer.priority.copy_(torch.arange(1, args.batch_size+1, device="cuda").float().square())
    rows, _, weights = buffer.full_rollout()
    obs, acts, next_obs, _, _ = module.normalize_rows(rows, buffer.fields, trainer.obs_means, trainer.obs_scales, trainer.reward_scales)
    actual = graph_compile(trainer._encoder_loss)(obs, acts, next_obs, weights)
    actual_grad = gradients(actual, agent.encoder.parameters())
    reference = copy.deepcopy(agent.encoder)
    expected_grad = [torch.zeros_like(p) for p in reference.parameters()]
    # Enumerate the exact probability law, rather than comparing against a
    # noisy Monte Carlo sampler or reproducing the full-batch reduction.
    expected_loss = torch.zeros((), device="cuda")
    for i in range(args.batch_size):
        with torch.no_grad():
            target = reference.zs(next_obs[i:i+1])
        prediction = reference.zsa(reference.zs(obs[i:i+1]), acts[i:i+1])
        row_loss = F.mse_loss(prediction, target)
        expected_loss.add_(weights[i]*row_loss.detach())
        for accumulated, row_grad in zip(expected_grad, gradients(row_loss, reference.parameters())):
            accumulated.add_(weights[i]*row_grad)
    torch.testing.assert_close(actual, expected_loss, rtol=1e-5, atol=1e-6)
    assert_gradients_close(actual_grad, expected_grad)


def test_weighted_critic_gradient_equals_exact_expected_lap_row_gradient():
    args, agent, buffer, trainer = system()
    fields, terms, truncs = data(args, agent, reward_offset=2.)
    terms.fill_(1.)  # Independent deterministic targets isolate exact LAP expectation.
    buffer.add(fields, terms, truncs)
    buffer.priority.copy_(torch.arange(1, args.batch_size+1, device="cuda").float().square())
    rows, _, weights = buffer.full_rollout()
    obs, acts, next_obs, reward, done = module.normalize_rows(rows, buffer.fields, trainer.obs_means, trainer.obs_scales, trainer.reward_scales)
    actual = graph_compile(trainer._critic_loss)(obs, acts, next_obs, reward, done, weights)[0]
    actual_grad = gradients(actual, agent.critic.parameters())
    reference = copy.deepcopy(agent.critic)
    expected_grad = [torch.zeros_like(p) for p in reference.parameters()]
    expected_loss = torch.zeros((), device="cuda")
    for i in range(args.batch_size):
        with torch.no_grad():
            zs = agent.fixed_encoder.zs(obs[i:i+1])
            zsa = agent.fixed_encoder.zsa(zs, acts[i:i+1])
        td = (reference(obs[i:i+1], acts[i:i+1], zsa, zs)-reward[i:i+1]).abs()
        row_loss = module.lap_huber(td, args.min_priority)
        expected_loss.add_(weights[i]*row_loss.detach())
        for accumulated, row_grad in zip(expected_grad, gradients(row_loss, reference.parameters())):
            accumulated.add_(weights[i]*row_grad)
    torch.testing.assert_close(actual, expected_loss, rtol=1e-5, atol=1e-6)
    assert_gradients_close(actual_grad, expected_grad)


def test_encoder_and_critic_losses_keep_actor_and_frozen_routes_isolated():
    _, agent, _, trainer = system()
    obs, next_obs, acts = (torch.randn(7, dim, device="cuda") for dim in (4, 4, 2))
    weights = torch.full((7,), 1/7, device="cuda", requires_grad=True)
    graph_compile(trainer._encoder_loss)(obs, acts, next_obs, weights).backward()
    assert any(p.grad is not None for p in agent.encoder.parameters())
    assert all(p.grad is None for p in agent.critic.parameters())
    assert all(p.grad is None for p in agent.actor.parameters())
    assert weights.grad is None
    agent.zero_grad(set_to_none=True)
    graph_compile(trainer._critic_loss)(obs, acts, next_obs, torch.ones(7, 1, device="cuda"),
                                       torch.zeros(7, 1, device="cuda"), weights)[0].backward()
    assert any(p.grad is not None for p in agent.critic.parameters())
    for network in (agent.encoder, agent.fixed_encoder, agent.critic_target, agent.actor):
        assert all(p.grad is None for p in network.parameters())
    assert weights.grad is None


def test_captured_full_step_restores_warmup_uses_current_weights_and_replaces_priorities():
    args, agent, buffer, trainer = system(compile=True)
    fields, terms, truncs = data(args, agent)
    buffer.add(fields, terms, truncs)
    buffer.priority.copy_(torch.arange(1, args.batch_size+1, device="cuda"))
    before_priorities = buffer.priority.clone()
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    trainer.capture()
    for name, p in agent.named_parameters():
        torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    torch.testing.assert_close(buffer.priority, before_priorities, rtol=0, atol=0)
    for optimizer in (trainer.encoder_optimizer, trainer.critic_optimizer):
        for state in optimizer.state.values():
            assert state["step"] == 0
            assert torch.count_nonzero(state["exp_avg"]) == 0
            assert torch.count_nonzero(state["exp_avg_sq"]) == 0
    assert all(torch.count_nonzero(value) == 0 for value in trainer.history.values())
    trainer.graph.replay()
    expected_weights = before_priorities/before_priorities.sum()
    torch.testing.assert_close(trainer.history["probabilities"][0], expected_weights)
    torch.testing.assert_close(trainer.history["row_loss_weights"][0], expected_weights)
    torch.testing.assert_close(trainer.history["indices"][0], buffer.indices, rtol=0, atol=0)
    expected_priority = trainer.history["absolute_td"][0].clamp_min(args.min_priority).pow(args.lap_alpha)
    torch.testing.assert_close(buffer.priority, expected_priority)
    current_weights = buffer.priority/buffer.priority.sum()
    trainer.graph.replay()
    torch.testing.assert_close(trainer.history["row_loss_weights"][1], current_weights)
    for name, p in agent.named_parameters():
        if name.startswith(("actor.", "fixed_encoder.", "critic_target.", "fixed_encoder_target.")):
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    assert any(not torch.equal(p, before[name]) for name, p in agent.named_parameters() if name.startswith("critic."))
    assert any(not torch.equal(p, before[name]) for name, p in agent.named_parameters() if name.startswith("encoder."))


def test_target_refresh_count_preserves_nondivisible_row_visit_clock_across_rollouts():
    args, agent, buffer, trainer = system(compile=True)
    for rollout in range(2):
        fields, terms, truncs = data(args, agent, reward_offset=rollout)
        buffer.add(fields, terms, truncs)
        actor_before = [p.detach().clone() for p in agent.actor.parameters()]
        metrics = trainer.train_rollout()
        assert torch.isfinite(metrics).all()
        visits = (rollout+1)*args.critic_updates_per_rollout*args.batch_size
        assert trainer.sampled_examples == visits
        assert trainer.target_version == visits//args.target_update_samples
        assert trainer.next_target_update == (visits//args.target_update_samples+1)*args.target_update_samples
        assert trainer.updates == (rollout+1)*args.critic_updates_per_rollout
        expected_versions = (torch.arange(args.critic_updates_per_rollout, device="cuda")
                             +rollout*args.critic_updates_per_rollout)*args.batch_size//args.target_update_samples
        torch.testing.assert_close(trainer.history["target_versions"], expected_versions, rtol=0, atol=0)
        for actual, expected in zip(agent.actor.parameters(), actor_before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_target_staging_keeps_previous_fixed_encoder_in_target():
    _, agent, buffer, trainer = system()
    with torch.no_grad():
        for p in agent.encoder.parameters():
            p.fill_(3.)
        for p in agent.fixed_encoder.parameters():
            p.fill_(2.)
        for p in agent.fixed_encoder_target.parameters():
            p.fill_(1.)
        for p in agent.critic.parameters():
            p.fill_(4.)
        trainer.running_min.fill_(-2.)
        trainer.running_max.fill_(7.)
    trainer.hard_update()
    assert all(torch.all(p == 2.) for p in agent.fixed_encoder_target.parameters())
    assert all(torch.all(p == 3.) for p in agent.fixed_encoder.parameters())
    assert all(torch.all(p == 4.) for p in agent.critic_target.parameters())
    assert trainer.min_target == -2 and trainer.max_target == 7


def test_checkpoint_records_weighted_history_and_rejects_legacy_schema():
    args, agent, buffer, trainer = system(compile=True)
    fields, terms, truncs = data(args, agent)
    buffer.add(fields, terms, truncs)
    trainer.train_rollout()
    actor = module.ActorTrainer(agent, args, "cuda")
    obs_norm = module.TrackingObsNorm(args.num_envs, (agent.state_dim,))
    rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
    prefit = module.prefit_snapshot(agent, trainer, actor.optimizer, 123)
    payload = module.checkpoint_payload(agent, trainer, actor.optimizer, args, obs_norm, rew_norm,
                                        123, 2, {}, prefit, None)
    assert payload["version"] == 15
    assert payload["critic_batching"] == "full_rollout_priority_weighted"
    assert not payload["mechanism_audit_supported"] and not payload["legacy_resampled_history_audit_supported"]
    assert "training_history" not in payload and "training_history" not in prefit
    history = payload["full_rollout_history"]
    assert history["row_loss_weights"].shape == (3, 16)
    torch.testing.assert_close(history["row_loss_weights"], history["probabilities"], rtol=0, atol=0)
    torch.testing.assert_close(history["row_loss_weights"].sum(1), torch.ones(3))
    assert payload["training_history_semantics"]["target_clock"]["interval_row_visits"] == 20
    assert payload["reward_units"]["critic"] == "raw"
    assert payload["input_coordinate_schema"] == "split_policy_historical_critic_end_owner_v1"
    assert payload["actor_Q_source"] == "postfit_action_return_split_coordinates"
    assert "policy inputs stay historical" in payload["base_v12_additional_correction"]


def test_nonidentity_owner_normalization_matches_critic_fit_and_teacher_inputs():
    args, agent, buffer, trainer = system()
    fields, terms, truncs = data(args, agent)
    buffer.add(fields, terms, truncs)
    trainer.obs_means.copy_(torch.tensor([[2., -3., 1., 4.], [-1., 2., 3., -2.]], device="cuda"))
    trainer.obs_scales.copy_(torch.tensor([[.5, 2., 3., 4.], [2., .25, 1., .5]], device="cuda"))
    canonical = module.normalize_critic_observations(fields["raw_observations"].flatten(0, 1),
        fields["env_ids"], trainer.obs_means, trainer.obs_scales)
    next_canonical = module.normalize_critic_observations(fields["raw_next"].flatten(0, 1),
        fields["env_ids"], trainer.obs_means, trainer.obs_scales)
    fitted, _, fitted_next, _, _ = module.normalize_rows(buffer.data, buffer.fields, trainer.obs_means,
                                                        trainer.obs_scales, trainer.reward_scales)
    torch.testing.assert_close(canonical, fitted)
    torch.testing.assert_close(next_canonical, fitted_next)
    historical = (fields["raw_observations"].flatten(0, 1)*.4+.7).clamp(-10., 10.)
    next_historical = (fields["raw_next"].flatten(0, 1)*.6-.3).clamp(-10., 10.)
    assert not torch.allclose(historical, canonical)
    # A known state-only critic makes every MC baseline exact, independent of
    # action sampling. The policy outputs still expose which inputs it read.
    def state_only_q(observations, actions, *, target=False):
        return observations[:, :1].expand(-1, 2)
    agent.q_values = state_only_q
    policy = graph_compile(agent.policy)
    statistics = graph_compile(agent.rollout_statistics)
    value = graph_compile(agent.get_value)
    with torch.no_grad():
        alpha, beta = (part.clone() for part in policy(historical))
        native = fields["native_actions"].flatten(0, 1)
        result = tuple(part.clone() for part in statistics(historical, native, canonical))
        expected_lp = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1)
        teacher = value(historical, canonical).clone()
        next_teacher = value(next_historical, next_canonical).clone()
    torch.testing.assert_close(result[2], alpha)
    torch.testing.assert_close(result[3], beta)
    torch.testing.assert_close(result[1], expected_lp)
    for actual in (result[0], result[6], result[7], teacher):
        torch.testing.assert_close(actual, canonical[:, 0])
    torch.testing.assert_close(next_teacher, next_canonical[:, 0])
    torch.testing.assert_close(result[4], torch.zeros_like(result[4]), atol=1e-6, rtol=0)


class CoordinateCritic:
    """Q(s,a)=s0*a0 exposes the actor's state coordinates in its gradient sign."""
    def __call__(self, observations, actions):
        q = observations[:, 0]*actions[:, 0]
        return q[:, None].expand(-1, 2)


def test_pathwise_actor_gradient_uses_critic_coordinates_and_preserves_policy_law():
    args, agent, _, _ = system(compile=True)
    actor = module.ActorTrainer(agent, args, "cuda")
    actor.critic_view = CoordinateCritic()
    obs = torch.randn(args.batch_size, agent.state_dim, device="cuda")
    native = .1+.8*torch.rand(args.batch_size, agent.action_dim, device="cuda")
    policy = graph_compile(agent.policy)
    with torch.no_grad():
        alpha, beta = policy(obs)
        old_lp = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1).clone()
    labels = torch.zeros(args.batch_size, device="cuda")
    critic_obs = obs.clone()
    critic_obs[:, 0] = 1.
    actor.set_learning_rate(0.)  # Keep policy fixed; only inspect gradient routing.
    actor.load_rollout(obs, native, old_lp, labels, critic_observations=critic_obs)
    indices = torch.arange(args.minibatch_size, device="cuda")
    actor.step(indices)
    first_bias_gradient = agent.actor[-1].bias.grad.clone()
    assert first_bias_gradient[0] < 0 and first_bias_gradient[agent.action_dim] > 0
    # The same captured graph must consume the new critic buffer next call.
    critic_obs[:, 0] = -1.
    actor.load_rollout(obs, native, old_lp, labels, critic_observations=critic_obs)
    actor.step(indices)
    assert agent.actor[-1].bias.grad[0] > 0 and agent.actor[-1].bias.grad[agent.action_dim] < 0
    torch.testing.assert_close(actor.observations, obs, rtol=0, atol=0)
    torch.testing.assert_close(actor.critic_observations, critic_obs, rtol=0, atol=0)
    assert abs(float(actor.metrics_history[0, 2].cpu())) < 1e-5


def test_production_compiled_graph_lifecycle_full16k_with_320_actor_bursts():
    """Four production rollouts catch graph/RNG/parameter-storage invalidation.

    Same large8x16k Beta/Q statistics and GAE interleaves as main, plus every
    full critic step, target copy, and real320-step pathwise actor bursts.
    """
    args, agent, buffer, trainer = system(production=True)
    actor = module.ActorTrainer(agent, args, "cuda")
    statistics = graph_compile(agent.rollout_statistics)
    values = graph_compile(agent.get_value)
    gae = module.make_gae_fn(args)
    actor_generator = torch.Generator(device="cuda").manual_seed(1)
    obs_norm = SimpleNamespace(means=np.zeros((16, 17)), variances=np.ones((16, 17)), epsilon=1e-8)
    rew_norm = SimpleNamespace(variances=np.ones(16), epsilon=1e-8)
    assert args.compile and args.batch_size == 16384 and args.critic_updates_per_rollout == 16
    for rollout in range(4):
        fields, terms, truncs = data(args, agent)
        fields["raw_rewards"].add_(rollout*.01)
        terms[100, 3], truncs[111, 4] = 1, 1
        obs_norm.means.fill(rollout*.02)
        obs_norm.variances.fill(1.+rollout*.1)
        rew_norm.variances.fill(1.+rollout*.2)
        trainer.set_normalizers(obs_norm, rew_norm)
        owners = fields["env_ids"].flatten().long()
        critic_obs = module.normalize_critic_observations(fields["raw_observations"].flatten(0, 1), owners,
                                                         trainer.obs_means, trainer.obs_scales)
        critic_next = module.normalize_critic_observations(fields["raw_next"].flatten(0, 1), owners,
                                                          trainer.obs_means, trainer.obs_scales)
        obs = (fields["raw_observations"].flatten(0, 1)*.7+.4).clamp(-10., 10.)
        next_obs = (fields["raw_next"].flatten(0, 1)*.6-.2).clamp(-10., 10.)
        assert not torch.allclose(obs, critic_obs)
        native = fields["native_actions"].flatten(0, 1)
        with torch.no_grad():
            retained = tuple(value.clone() for value in statistics(obs, native, critic_obs))
            tail = values(next_obs, critic_next).clone()
            base, next_base, rewards, _, _ = module.normalized_gae_inputs(
                retained[0], tail, fields["raw_rewards"], fields["env_ids"], trainer.reward_scales)
            advantages, returns = gae(rewards.view(1024, 16), base.view(1024, 16), terms, truncs,
                                      next_base.view(1024, 16), args.gamma, args.gae_lambda)
            advantages, returns = advantages.clone(), returns.clone()
        assert all(torch.isfinite(value).all() for value in (*retained, tail, advantages, returns))
        buffer.add(fields, terms, truncs)
        metrics = trainer.train_rollout()
        assert torch.isfinite(metrics).all()
        visits = (rollout+1)*16*16384
        assert trainer.updates == (rollout+1)*16 and trainer.sampled_examples == visits
        assert trainer.target_version == visits//64000
        assert trainer.next_target_update == (visits//64000+1)*64000
        torch.testing.assert_close(trainer.history["indices"], buffer.indices.expand(16, -1), rtol=0, atol=0)
        torch.testing.assert_close(trainer.history["observations"][0], critic_obs)
        torch.testing.assert_close(trainer.history["row_loss_weights"], trainer.history["probabilities"], rtol=0, atol=0)
        torch.testing.assert_close(trainer.history["row_loss_weights"].sum(1), torch.ones(16, device="cuda"))
        expected_versions = (torch.arange(16, device="cuda")+rollout*16)*16384//64000
        torch.testing.assert_close(trainer.history["target_versions"], expected_versions, rtol=0, atol=0)
        assert trainer.history_position == 0
        print(f"v15 production rollout={rollout} critic16x16384 complete", flush=True)
        with torch.no_grad():
            post = tuple(value.clone() for value in statistics(obs, native, critic_obs))
        if rollout:
            names = [(name, p) for name, p in agent.named_parameters() if not name.startswith("actor.")]
            network_before = [(p.detach().clone(), p.grad.detach().clone() if p.grad is not None else None)
                              for _, p in names]
            moments = optimizer_snapshot(trainer.encoder_optimizer)+optimizer_snapshot(trainer.critic_optimizer)
            actor_before = [p.detach().clone() for p in agent.actor.parameters()]
            actual_updates = actor.train_rollout(obs, native, retained[1], post[4], actor_generator,
                                                 critic_observations=critic_obs)
            torch.testing.assert_close(actor.observations, obs, rtol=0, atol=0)
            torch.testing.assert_close(actor.critic_observations, critic_obs, rtol=0, atol=0)
            assert actual_updates == 320 and actor.history_position == 0
            assert torch.isfinite(actor.metrics_history).all() and torch.isfinite(actor.gradient_norms).all()
            assert any(not torch.equal(p, old) for p, old in zip(agent.actor.parameters(), actor_before))
            for (name, p), (old, old_grad) in zip(names, network_before):
                torch.testing.assert_close(p, old, rtol=0, atol=0, msg=f"actor changed {name}")
                if old_grad is None:
                    assert p.grad is None
                else:
                    torch.testing.assert_close(p.grad, old_grad, rtol=0, atol=0)
            after = optimizer_snapshot(trainer.encoder_optimizer)+optimizer_snapshot(trainer.critic_optimizer)
            for actual, expected in zip(after, moments):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            print(f"v15 production rollout={rollout} actor320 complete; critic/encoder isolated", flush=True)
        torch.cuda.synchronize()
