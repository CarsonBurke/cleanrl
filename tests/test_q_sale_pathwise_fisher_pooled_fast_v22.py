"""Dispatch/cache invariants, target staging, RNG and live SALE action gradients."""
import ast
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_pooled_norm_v21 as reference
from cleanrl import ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_v22 as candidate
from cleanrl.shared.runtime import configure_runtime


@pytest.fixture(autouse=True)
def runtime():
    assert torch.cuda.is_available()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def system(*, cache=True, block=1, updates=4, target=64000, batch=16, rows=64, compiled=True, draws=1, module=candidate, fused=True, autotune=False):
    settings = dict(num_envs=2, num_steps=rows//2, actor_gradient_batch_size=min(32, rows),
                    actor_gradient_passes=2, hidden_dim=16, zs_dim=8, critic_batch_size=batch,
                    critic_updates_per_rollout=updates, target_update_samples=target,
                    replay_capacity=rows, next_policy_samples=draws, compile=compiled,
                    actor_cg_iterations=8, actor_validation_samples=4, actor_validation_batch_size=64)
    if module is candidate:
        settings.update(critic_feature_cache=cache, critic_graph_block_size=block,
                        critic_fuse_sample=fused, critic_fuse_finish=fused, critic_autotune=autotune)
    args = module.validate_args(module.Args(**settings))
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32),
                             single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32))
    agent = module.Agent(spaces, args).cuda()
    buffer = module.LAPBuffer(rows, 4, 2, torch.device("cuda"))
    trainer = module.CriticTrainer(agent, buffer, args, torch.device("cuda"))
    fields = {"raw_observations": torch.randn(args.num_steps, args.num_envs, 4, device="cuda"),
              "raw_next": torch.randn(args.num_steps, args.num_envs, 4, device="cuda"),
              "native_actions": torch.rand(args.num_steps, args.num_envs, 2, device="cuda")*.8+.1,
              "raw_rewards": torch.randn(args.num_steps, args.num_envs, 1, device="cuda")*3,
              "env_ids": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(args.num_steps, -1, -1),
              "clusters": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(args.num_steps, -1, -1)}
    flags = torch.zeros(args.num_steps, args.num_envs, device="cuda")
    buffer.add(fields, flags, flags, fresh=True)
    trainer.min_target.fill_(-10.); trainer.max_target.fill_(10.)
    return args, agent, buffer, trainer


def normalized(trainer, indices=None):
    rows = trainer.buffer.data if indices is None else trainer.buffer.data[indices]
    return candidate.normalize_rows(rows, trainer.buffer.fields, trainer.obs_means, trainer.obs_scales, trainer.reward_scales)


def test_fisher_actor_critic_architecture_and_online_encoder_loss_match_frozen21():
    root = Path(__file__).resolve().parents[1]/"cleanrl"
    def definitions(filename):
        return {node.name: node for node in ast.parse((root/filename).read_text()).body if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    left = definitions("ppo_continuous_action_q_sale_pathwise_fisher_pooled_norm_v21.py")
    right = definitions("ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_v22.py")
    for name in ("Agent", "Encoder", "Critic", "ActorQView", "ActorTrainer", "analytic_beta_fisher_product",
                 "pathwise_actor_loss", "LAPBuffer", "normalize_rows", "normalized_gae_inputs", "TrackingObsNorm"):
        assert ast.dump(left[name], include_attributes=False) == ast.dump(right[name], include_attributes=False)
    methods = lambda node: {method.name: ast.dump(method, include_attributes=False) for method in node.body if isinstance(method, ast.FunctionDef)}
    old, new = methods(left["CriticTrainer"]), methods(right["CriticTrainer"])
    assert old["_encoder_loss"] == new["_encoder_loss"]
    assert old["_critic_loss"] == new["_critic_loss"]
    source = (root/"ppo_continuous_action_q_sale_pathwise_fisher_pooled_fast_v22.py").read_text()
    assert '"losses/pre_gradient_approx_kl"' in source
    assert '"losses/final_policy_sampled_kl"' in source
    assert '"losses/approx_kl"' not in source
    fast = definitions("ppo_continuous_action_q_sale_pathwise_fisher_fast_v19.py")
    assert ast.dump(fast["CriticTrainer"], include_attributes=False) == ast.dump(right["CriticTrainer"], include_attributes=False)


def test_pooled_observation_frames_and_reward_units_match_v21():
    from cleanrl.shared.vector_norm import PooledObsNorm, VectorRewardNorm

    assert issubclass(candidate.TrackingObsNorm, PooledObsNorm)
    assert candidate.VectorRewardNorm is VectorRewardNorm
    actual, expected = candidate.TrackingObsNorm(2, (4,)), reference.TrackingObsNorm(2, (4,))
    batches = (
        (np.array([[1., 2., 3., 4.], [20., 30., 40., 50.]], dtype=np.float32), None),
        (np.array([[7., 8., 9., 10.]], dtype=np.float32), np.array([1])),
        (np.full((2, 4), 3., dtype=np.float32), None),
    )
    for observations, rows in batches:
        np.testing.assert_array_equal(actual.normalize(observations, rows=rows), expected.normalize(observations, rows=rows))
        for name in ("means", "variances", "counts", "raw"):
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
        np.testing.assert_array_equal(actual.means[0], actual.means[1])
        np.testing.assert_array_equal(actual.variances[0], actual.variances[1])
    args, _, buffer, trainer = system()
    rewards = candidate.VectorRewardNorm(args.num_envs, args.gamma)
    trainer.set_normalizers(actual, rewards)
    row = buffer.data[0].clone()
    row[buffer.fields["env_ids"]] = 0
    buffer.data[0].copy_(row)
    row[buffer.fields["env_ids"]] = 1
    buffer.data[1].copy_(row)
    trainer.refresh_feature_cache(refresh_policy=True)
    for name in ("cached_zs", "cached_zsa", "cached_target_zs", "cached_alpha", "cached_beta"):
        table = getattr(trainer, name)
        torch.testing.assert_close(table[0], table[1], rtol=2e-6, atol=2e-6)
    normalized_rows = normalized(trainer, torch.tensor([0, 1], device="cuda"))
    torch.testing.assert_close(normalized_rows[3], buffer.data[:2, buffer.fields["raw_rewards"]], rtol=0, atol=0)


@pytest.mark.parametrize("draws", [1, 3])
@pytest.mark.parametrize("compiled", [False, True])
def test_cached_fixed_input_loss_targets_and_gradients_match_live_features(draws, compiled):
    _, agent, buffer, trainer = system(cache=True, draws=draws, compiled=compiled)
    trainer.obs_means.copy_(torch.randn_like(trainer.obs_means)*.3)
    trainer.obs_scales.copy_(torch.rand_like(trainer.obs_scales)+.8)
    trainer.refresh_feature_cache(refresh_policy=True)
    indices = torch.tensor([1, 4, 1, 7, 15, 8, 3, 11, 0, 9, 13, 14, 9, 10, 12, 6], device="cuda")
    arguments = normalized(trainer, indices)
    live = reference.graph_compile(trainer._critic_loss) if compiled else trainer._critic_loss
    cached = trainer.critic_loss_fn if compiled else trainer._cached_critic_loss
    state = torch.cuda.get_rng_state()
    expected = live(*arguments)
    expected_gradient = torch.autograd.grad(expected[0], trainer.critic_parameters)
    expected_rng = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(state)
    actual = cached(*arguments, indices)
    actual_gradient = torch.autograd.grad(actual[0], trainer.critic_parameters)
    actual_rng = torch.cuda.get_rng_state()
    torch.cuda.synchronize()
    assert torch.equal(expected_rng, actual_rng)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)
    for got, want in zip(actual_gradient, expected_gradient):
        torch.testing.assert_close(got, want, rtol=3e-5, atol=3e-6)
    assert not trainer.cached_zs.requires_grad and not trainer.cached_zsa.requires_grad


def test_cache_refreshes_policy_data_and_normalizers_at_burst_start():
    _, agent, buffer, trainer = system(cache=True, updates=1)
    trainer.refresh_feature_cache(refresh_policy=True)
    old_zs, old_alpha = trainer.cached_zs.clone(), trainer.cached_alpha.clone()
    with torch.no_grad():
        buffer.data[:, buffer.fields["raw_observations"]].add_(2.)
        buffer.data[:, buffer.fields["raw_next"]].sub_(1.)
        agent.actor[-1].bias.add_(.7)
        trainer.obs_means.add_(.4)
        trainer.obs_scales.mul_(1.5)
    trainer.train_rollout()
    observations, actions, next_observations, _, _ = normalized(trainer)
    with torch.no_grad():
        zs = agent.fixed_encoder.zs(observations)
        alpha, beta = agent.policy(next_observations)
    torch.testing.assert_close(trainer.cached_zs, zs, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(trainer.cached_alpha, alpha, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(trainer.cached_beta, beta, rtol=2e-5, atol=2e-6)
    assert not torch.equal(old_zs, trainer.cached_zs)
    assert not torch.equal(old_alpha, trainer.cached_alpha)


def test_encoder_target_staging_refreshes_only_immutable_encoder_feature_tables():
    _, agent, _, trainer = system(cache=True)
    trainer.refresh_feature_cache(refresh_policy=True)
    previous = {key: value.clone() for key, value in agent.fixed_encoder.state_dict().items()}
    alpha, beta = trainer.cached_alpha.clone(), trainer.cached_beta.clone()
    generation = trainer.cache_generation
    with torch.no_grad():
        for p in agent.encoder.parameters():
            p.add_(torch.randn_like(p)*.02)
    online = {key: value.clone() for key, value in agent.encoder.state_dict().items()}
    trainer.hard_update()
    for key, value in agent.fixed_encoder_target.state_dict().items():
        torch.testing.assert_close(value, previous[key], rtol=0, atol=0)
    for key, value in agent.fixed_encoder.state_dict().items():
        torch.testing.assert_close(value, online[key], rtol=0, atol=0)
    observations, actions, next_observations, _, _ = normalized(trainer)
    with torch.no_grad():
        zs = agent.fixed_encoder.zs(observations)
        zsa = agent.fixed_encoder.zsa(zs, actions)
        target_zs = agent.fixed_encoder_target.zs(next_observations)
    for got, want in ((trainer.cached_zs, zs), (trainer.cached_zsa, zsa), (trainer.cached_target_zs, target_zs)):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(trainer.cached_alpha, alpha, rtol=0, atol=0)
    torch.testing.assert_close(trainer.cached_beta, beta, rtol=0, atol=0)
    assert trainer.cache_generation == generation+1 and trainer.cache_target_version == trainer.target_version == 1


@pytest.mark.parametrize("block", [1, 16])
def test_capture_is_invisible_and_all_critic_graphs_keep_grad_storage(block):
    _, agent, buffer, trainer = system(cache=True, block=block)
    before = {key: value.clone() for key, value in agent.state_dict().items()}
    priority = buffer.priority.clone()
    random_state = torch.cuda.get_rng_state()
    shuffle = torch.Generator(device="cuda").manual_seed(31)
    shuffle_state = shuffle.get_state()
    trainer.capture()
    torch.cuda.synchronize()
    assert torch.equal(torch.cuda.get_rng_state(), random_state)
    assert torch.equal(shuffle.get_state(), shuffle_state)
    torch.testing.assert_close(buffer.priority, priority, rtol=0, atol=0)
    for key, value in agent.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    for optimizer in (trainer.encoder_optimizer, trainer.critic_optimizer):
        for state in optimizer.state.values():
            assert all(torch.count_nonzero(value) == 0 for value in state.values() if isinstance(value, torch.Tensor))
    pointers = [p.grad.data_ptr() for p in (*trainer.encoder_parameters, *trainer.critic_parameters)]
    trainer.graph.replay()
    if trainer.block_graph is not None:
        trainer.block_graph.replay()
    trainer.graph.replay()
    torch.cuda.synchronize()
    assert pointers == [p.grad.data_ptr() for p in (*trainer.encoder_parameters, *trainer.critic_parameters)]


@pytest.mark.parametrize("cache", [False, True])
def test_block_dispatch_never_crosses_real_250_step_target_boundary(cache):
    args, agent, _, trainer = system(cache=cache, block=16, updates=260, batch=256, rows=512)
    updates = []
    original = trainer.hard_update
    def record():
        previous = {key: value.clone() for key, value in agent.fixed_encoder.state_dict().items()}
        online = {key: value.clone() for key, value in agent.encoder.state_dict().items()}
        original()
        for key, value in agent.fixed_encoder_target.state_dict().items():
            torch.testing.assert_close(value, previous[key], rtol=0, atol=0)
        for key, value in agent.fixed_encoder.state_dict().items():
            torch.testing.assert_close(value, online[key], rtol=0, atol=0)
        updates.append(trainer.sampled_examples)
    trainer.hard_update = record
    trainer.train_rollout()
    assert updates == [64000]
    assert trainer.updates == 260 and trainer.sampled_examples == 260*256
    assert trainer.next_target_update == 128000
    torch.testing.assert_close(trainer.history["target_versions"][:250], torch.zeros(250, device="cuda", dtype=torch.long))
    torch.testing.assert_close(trainer.history["target_versions"][250:], torch.ones(10, device="cuda", dtype=torch.long))
    assert trainer.last_graph_launches < args.critic_updates_per_rollout


@pytest.mark.parametrize("fused", [False, True])
def test_single_uncached_step_matches_frozen21_parameters_gradients_adam_lap_and_rng(fused):
    _, left_agent, left_buffer, left = system(cache=False, module=reference)
    _, right_agent, right_buffer, right = system(cache=False, module=candidate, fused=fused)
    right_agent.load_state_dict(left_agent.state_dict())
    right_buffer.data.copy_(left_buffer.data)
    right_buffer.priority.copy_(left_buffer.priority)
    random_state = torch.cuda.get_rng_state()
    left.capture()
    torch.cuda.set_rng_state(random_state)
    right.capture()
    torch.cuda.set_rng_state(random_state); left.graph.replay()
    left_rng = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(random_state); right.graph.replay()
    right_rng = torch.cuda.get_rng_state()
    torch.cuda.synchronize()
    assert torch.equal(left_rng, right_rng)
    torch.testing.assert_close(left.history["indices"], right.history["indices"], rtol=0, atol=0)
    torch.testing.assert_close(left.buffer.priority, right.buffer.priority, rtol=2e-6, atol=2e-7)
    torch.testing.assert_close(left.metrics, right.metrics, rtol=3e-6, atol=3e-7)
    for name, parameter in left_agent.named_parameters():
        other = dict(right_agent.named_parameters())[name]
        torch.testing.assert_close(parameter, other, rtol=2e-6, atol=2e-7)
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, rtol=3e-6, atol=3e-7)
    for name in ("encoder_optimizer", "critic_optimizer"):
        first, second = getattr(left, name), getattr(right, name)
        for lp, rp in zip(first.param_groups[0]["params"], second.param_groups[0]["params"]):
            for key, value in first.state[lp].items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, second.state[rp][key], rtol=3e-6, atol=3e-7)


def test_actor_q_uses_live_sale_action_route_despite_critic_feature_cache():
    args, agent, _, trainer = system(cache=True)
    trainer.refresh_feature_cache(refresh_policy=True)
    observations = normalized(trainer)[0][:16]
    actions = torch.randn(16, agent.action_dim, device="cuda").tanh().requires_grad_()
    view = candidate.ActorQView(agent)
    full = torch.autograd.grad(view(observations, actions).mean(), actions)[0]
    with torch.no_grad():
        zs = agent.fixed_encoder.zs(observations)
    zsa = agent.fixed_encoder.zsa(zs, actions)
    sale = torch.autograd.grad(zsa.square().mean(), actions)[0]
    assert full.norm() > 0 and sale.norm() > 0
    torch.testing.assert_close(full, torch.autograd.grad(agent.q_values(observations, actions).mean(), actions)[0])


def test_autotune_options_are_limited_to_critic_compilation(monkeypatch):
    calls = []
    def record(function, **kwargs):
        calls.append(kwargs)
        return function
    monkeypatch.setattr(torch, "compile", record)
    args, agent, _, _ = system(autotune=True)
    critic_calls = list(calls)
    assert len(critic_calls) == 5
    assert all(call["options"]["max_autotune"] and call["options"]["max_autotune_gemm"] for call in critic_calls)
    assert all(call["options"]["max_autotune_gemm_backends"] == "ATEN,TRITON" for call in critic_calls)
    candidate.ActorTrainer(agent, args, torch.device("cuda"))
    actor_calls = calls[len(critic_calls):]
    assert actor_calls and all("max_autotune" not in call["options"] for call in actor_calls)
    assert all(call["options"]["triton.cudagraphs"] is False for call in calls)


def test_three_production_critic_cache_fisher_actor_bursts():
    args = candidate.validate_args(candidate.Args())
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
                             single_action_space=gym.spaces.Box(-1., 1., (6,), np.float32))
    agent = candidate.Agent(spaces, args).cuda()
    buffer = candidate.LAPBuffer(args.batch_size, 17, 6, torch.device("cuda"))
    critic = candidate.CriticTrainer(agent, buffer, args, torch.device("cuda"))
    actor = candidate.ActorTrainer(agent, args, torch.device("cuda"))
    shuffle = torch.Generator(device="cuda").manual_seed(37)
    for rollout in range(3):
        policy = torch.randn(args.batch_size, 17, device="cuda")
        canonical = policy*.3+1
        with torch.no_grad():
            alpha, beta = (x.clone() for x in agent.policy(policy))
            native = Beta(alpha, beta, validate_args=False).sample().clamp(1e-6, 1-1e-6)
            logprob = (Beta(alpha, beta, validate_args=False).log_prob(native)-agent.log_action_scale).sum(-1)
        data = {"raw_observations": canonical.view(args.num_steps, args.num_envs, 17),
                "raw_next": torch.randn(args.num_steps, args.num_envs, 17, device="cuda"),
                "raw_rewards": torch.randn(args.num_steps, args.num_envs, 1, device="cuda")*.1,
                "native_actions": native.view(args.num_steps, args.num_envs, 6),
                "env_ids": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(args.num_steps, -1, -1),
                "clusters": torch.arange(args.num_envs, device="cuda").float().view(1, -1, 1).expand(args.num_steps, -1, -1)}
        flags = torch.zeros(args.num_steps, args.num_envs, device="cuda")
        buffer.add(data, flags, flags, fresh=True)
        critic.train_rollout()
        actor.train_rollout(policy, native, logprob, torch.zeros(args.batch_size, device="cuda"), shuffle,
                             critic_observations=canonical, old_alpha=alpha, old_beta=beta)
        assert critic.updates == (rollout+1)*1024
        assert actor.last_report["gradient_action_queries"] == 163840
        assert actor.last_report["cg_replays"] == 80
        assert actor.last_report["joint_kl"] <= .03-args.actor_kl_margin
        assert torch.isfinite(critic.metrics).all()
