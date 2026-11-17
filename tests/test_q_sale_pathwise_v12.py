"""TD7 representation, target staging, on-policy labels, and captured-update contracts."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_pathwise_v12 import (
    ActorTrainer, ActorQView, Agent, Args, CriticTrainer, LAPBuffer, TrackingObsNorm, actor_loss, avg_l1_norm,
    beta_kl, checkpoint_payload, pathwise_actor_loss, lap_huber, normalize_rows, raw_transition_observations,
    save_checkpoint, validate_args, optimizer_checkpoint_state, cpu_tree, normalized_gae_inputs, needs_prefit_snapshot, prefit_snapshot,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import VectorRewardNorm


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "SALE-Q tests require CUDA"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def small_system(**overrides):
    options = dict(num_envs=2, num_steps=8, num_minibatches=2, hidden_dim=16,
                   zs_dim=8, critic_batch_size=4, critic_updates_per_rollout=4,
                   target_update_samples=8, replay_capacity=32, baseline_samples=3,
                   next_policy_samples=2, compile=False, actor_mode="q")
    options.update(overrides)
    args = validate_args(Args(**options))
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (4,), np.float32))
    agent = Agent(spaces, args).cuda()
    buffer = LAPBuffer(args.replay_capacity, 4, 2, torch.device("cuda"))
    trainer = CriticTrainer(agent, buffer, args, torch.device("cuda"))
    return args, agent, buffer, trainer


def add_data(buffer):
    fields = {
        "raw_observations": torch.randn(8, 2, 4, device="cuda"),
        "raw_next": torch.randn(8, 2, 4, device="cuda"),
        "native_actions": torch.rand(8, 2, 2, device="cuda")*.8+.1,
        "raw_rewards": torch.randn(8, 2, 1, device="cuda"),
        "env_ids": torch.tensor([0., 1.], device="cuda").view(1, 2, 1).expand(8, -1, -1),
        "clusters": torch.arange(16, device="cuda").view(8, 2, 1).float()//4,
    }
    buffer.add(fields, torch.zeros(8, 2, device="cuda"), torch.zeros(8, 2, device="cuda"), fresh=True)
    return fields


def test_sale_encoder_matches_author_formula_and_uses_action_path():
    _, agent, _, _ = small_system()
    state = torch.randn(12, 4, device="cuda")
    action = torch.randn(12, 2, device="cuda", requires_grad=True)
    encoder = agent.encoder
    expected = avg_l1_norm(encoder.zs3(torch.nn.functional.elu(encoder.zs2(torch.nn.functional.elu(encoder.zs1(state))))))
    zs = encoder.zs(state)
    torch.testing.assert_close(zs, expected)
    torch.testing.assert_close(zs.abs().mean(-1), torch.ones(12, device="cuda"))
    zsa = encoder.zsa(zs, action)
    expected_zsa = encoder.zsa3(torch.nn.functional.elu(encoder.zsa2(torch.nn.functional.elu(encoder.zsa1(torch.cat((zs, action), 1))))))
    torch.testing.assert_close(zsa, expected_zsa)
    assert torch.autograd.grad(zsa.square().sum(), action)[0].abs().sum() > 0


def test_critic_features_reconstruct_unrestricted_twins_and_reach_all_inputs():
    _, agent, _, _ = small_system()
    state = torch.randn(12, 4, device="cuda", requires_grad=True)
    action = torch.randn(12, 2, device="cuda", requires_grad=True)
    zs = torch.randn(12, 8, device="cuda", requires_grad=True)
    zsa = torch.randn(12, 8, device="cuda", requires_grad=True)
    features = agent.critic.features(state, action, zsa, zs)
    values = agent.critic(state, action, zsa, zs)
    reconstructed = (features*agent.critic.head_weight[:, None, :]).sum(-1)+agent.critic.head_bias[:, None]
    torch.testing.assert_close(values, reconstructed.T)
    assert features.shape == (2, 12, 16)
    for gradient in torch.autograd.grad(values.sum(), (state, action, zsa, zs)):
        assert gradient.abs().sum() > 0


def test_encoder_refresh_copies_old_fixed_before_online_encoder():
    _, agent, buffer, trainer = small_system()
    add_data(buffer)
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


def test_target_refresh_counts_sampled_examples_not_full_rollout_updates():
    _, _, buffer, trainer = small_system(critic_updates_per_rollout=3)
    add_data(buffer)
    class Replay:
        def replay(self):
            trainer.metrics.zero_()
    trainer.graph = Replay()
    trainer.train_rollout()
    assert trainer.sampled_examples == 12 and trainer.updates == 3
    assert trainer.target_version == 1 and trainer.next_target_update == 16
    trainer.train_rollout()
    assert trainer.sampled_examples == 24 and trainer.target_version == 3


def test_huber_scale_and_priority_floor_match_author_td7():
    errors = torch.tensor([[.25, 2.], [.5, 1.5]], device="cuda", requires_grad=True)
    loss = lap_huber(errors, 1.)
    torch.testing.assert_close(loss, torch.tensor((.5*.25**2+2+.5*.5**2+1.5)/2, device="cuda"))
    loss.backward()
    torch.testing.assert_close(errors.grad, torch.tensor([[.125, .5], [.25, .5]], device="cuda"))
    priorities = errors.detach().max(1).values.clamp_min(1.).pow(.4)
    assert torch.all(priorities >= 1.)


def test_fresh_buffer_discards_old_rows_and_resets_priorities():
    _, _, buffer, _ = small_system()
    fields = add_data(buffer)
    buffer.priority[:buffer.size].fill_(5.)
    buffer.max_priority.fill_(5.)
    buffer.add(fields, torch.ones(8, 2, device="cuda"), torch.zeros(8, 2, device="cuda"), fresh=True)
    assert buffer.size == 16
    torch.testing.assert_close(buffer.priority[:16], torch.ones(16, device="cuda"))
    assert torch.count_nonzero(buffer.priority[16:]) == 0
    buffer.add(fields, torch.zeros(8, 2, device="cuda"), torch.zeros(8, 2, device="cuda"), fresh=False)
    assert buffer.size == 32


def test_lap_sampling_never_selects_unused_rows_and_reports_actual_probabilities():
    _, _, buffer, _ = small_system()
    add_data(buffer)
    buffer.priority[:15].fill_(1.)
    buffer.priority[15] = 1000.
    _, indices, probability = buffer.sample(1024)
    assert torch.all(indices < buffer.size)
    assert (indices == 15).float().mean() > .95
    torch.testing.assert_close(probability, buffer.priority[indices]/buffer.priority.sum())


def test_raw_replay_renormalizes_observations_and_keeps_raw_rewards():
    _, _, buffer, _ = small_system()
    add_data(buffer)
    rows = buffer.data[:2].clone()
    f = buffer.fields
    rows[:, f["raw_observations"]] = torch.tensor([[2., 4., 6., 8.], [6., 8., 10., 12.]], device="cuda")
    rows[:, f["raw_next"]] = rows[:, f["raw_observations"]]+1
    rows[:, f["raw_rewards"]] = torch.tensor([[2.], [8.]], device="cuda")
    means = torch.tensor([[1., 2., 3., 4.], [3., 4., 5., 6.]], device="cuda")
    scales = means.clone()
    norm, _, _, reward, _ = normalize_rows(rows, f, means, scales, torch.tensor([2., 4.], device="cuda"))
    torch.testing.assert_close(norm, torch.ones_like(norm))
    torch.testing.assert_close(reward.flatten(), torch.tensor([2., 8.], device="cuda"))


@pytest.mark.parametrize("range_enabled", [True, False])
def test_twin_min_bootstrap_target_range_and_terminal_mask(range_enabled):
    args, agent, _, trainer = small_system(target_range=range_enabled)
    with torch.no_grad():
        for p in agent.critic_target.parameters():
            p.zero_()
        agent.critic_target.q3.bias.fill_(5.)
        agent.critic_target.q6.bias.fill_(3.)
        trainer.min_target.fill_(-1.)
        trainer.max_target.fill_(1.)
    state = torch.randn(4, 4, device="cuda")
    action = torch.randn(4, 2, device="cuda")
    done = torch.tensor([[0.], [1.], [0.], [1.]], device="cuda")
    _, _, target, _, clipped_fraction, before, after = trainer._critic_loss(state, action, state, torch.full((4, 1), 2., device="cuda"), done)
    expected_bootstrap = 1. if range_enabled else 3.
    torch.testing.assert_close(target, 2.+args.gamma*(1-done)*expected_bootstrap)
    torch.testing.assert_close(before, torch.full_like(before, 3.))
    torch.testing.assert_close(after, torch.full_like(after, expected_bootstrap))
    assert clipped_fraction == float(range_enabled)


def test_sale_and_critic_losses_do_not_update_actor_or_frozen_encoder():
    _, agent, _, trainer = small_system()
    state, next_state = torch.randn(4, 4, device="cuda"), torch.randn(4, 4, device="cuda")
    action = torch.randn(4, 2, device="cuda")
    trainer._encoder_loss(state, action, next_state).backward()
    assert any(p.grad is not None for p in agent.encoder.parameters())
    assert all(p.grad is None for p in agent.critic.parameters())
    agent.zero_grad(set_to_none=True)
    trainer._critic_loss(state, action, next_state, torch.ones(4, 1, device="cuda"), torch.zeros(4, 1, device="cuda"))[0].backward()
    assert any(p.grad is not None for p in agent.critic.parameters())
    assert all(p.grad is None for p in agent.encoder.parameters())
    assert all(p.grad is None for p in agent.actor.parameters())
    assert all(p.grad is None for p in agent.fixed_encoder.parameters())


def test_pre_fit_actor_labels_are_detached_snapshots():
    _, agent, _, _ = small_system()
    state, native = torch.randn(12, 4, device="cuda"), torch.rand(12, 2, device="cuda")*.8+.1
    with torch.no_grad():
        snapshot = tuple(x.clone() for x in agent.rollout_statistics(state, native))
        old_q_adv = snapshot[4].clone()
        for p in agent.critic.parameters():
            p.mul_(2.)
    assert all(not x.requires_grad for x in snapshot)
    torch.testing.assert_close(snapshot[4], old_q_adv)
    with torch.no_grad():
        new_q = agent.q_values(state, 2*native-1).mean(1)
    assert not torch.allclose(snapshot[6], new_q)


def test_mc_value_is_twin_mean_policy_expectation_with_reproducible_draws():
    _, agent, _, _ = small_system()
    states = torch.randn(7, 4, device="cuda")
    with torch.no_grad():
        rng = torch.cuda.get_rng_state()
        actual = agent.get_value(states)
        torch.cuda.set_rng_state(rng)
        alpha, beta = agent.policy(states)
        native = Beta(alpha, beta).sample((agent.baseline_samples,)).clamp(1e-6, 1-1e-6)
        repeated = states[None].expand(agent.baseline_samples, -1, -1).reshape(-1, 4)
        expected = agent.q_values(repeated, (2*native-1).reshape(-1, 2)).mean(1).view(agent.baseline_samples, -1).mean(0)
    torch.testing.assert_close(actual, expected)


def test_compiled_beta_draws_are_capture_safe_and_advance_rng():
    alpha = torch.full((16, 2), 2., device="cuda")
    beta = torch.full_like(alpha, 3.)
    output = torch.empty_like(alpha)
    sample = graph_compile(lambda a, b: Beta(a, b, validate_args=False).sample())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            output.copy_(sample(alpha, beta))
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output.copy_(sample(alpha, beta))
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    first = output.clone()
    graph.replay()
    second = output.clone()
    assert torch.all((first > 0) & (first < 1))
    assert not torch.equal(first, second)


def test_captured_sale_step_restores_warmup_and_preserves_fixed_models():
    _, agent, buffer, trainer = small_system(compile=True, target_range=False)
    add_data(buffer)
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    priorities = buffer.priority.clone()
    trainer.capture()
    for name, p in agent.named_parameters():
        torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    torch.testing.assert_close(buffer.priority, priorities, rtol=0, atol=0)
    trainer.graph.replay()
    assert any(not torch.equal(p, before[name]) for name, p in agent.named_parameters() if name.startswith("critic."))
    assert any(not torch.equal(p, before[name]) for name, p in agent.named_parameters() if name.startswith("encoder."))
    for name, p in agent.named_parameters():
        if name.startswith(("actor.", "fixed_encoder.", "critic_target.", "fixed_encoder_target.")):
            torch.testing.assert_close(p, before[name], rtol=0, atol=0)
    assert trainer.history_position == 1
    torch.testing.assert_close(trainer.history["probabilities"][0], torch.full((4,), 1/16, device="cuda"))


def test_compiled_ppo_forward_backward_matches_eager_and_routes_only_actor():
    args, agent, _, _ = small_system()
    state, native = torch.randn(16, 4, device="cuda"), torch.rand(16, 2, device="cuda")*.8+.1
    with torch.no_grad():
        alpha, beta = agent.policy(state)
        old_logprob = (Beta(alpha, beta).log_prob(native)-agent.log_action_scale).sum(-1)
    labels = torch.randn(16, device="cuda")
    def objective(obs, act, old, adv):
        return actor_loss(agent, obs, act, old, adv, args)
    expected_loss, expected_metrics = objective(state, native, old_logprob, labels)
    expected_loss.backward()
    gradients = [p.grad.clone() for p in agent.actor.parameters()]
    agent.zero_grad(set_to_none=True)
    compiled = graph_compile(objective)
    loss, metrics = compiled(state, native, old_logprob, labels)
    loss.backward()
    torch.testing.assert_close(loss, expected_loss, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(metrics, expected_metrics, atol=1e-6, rtol=1e-5)
    for p, expected in zip(agent.actor.parameters(), gradients):
        torch.testing.assert_close(p.grad, expected, atol=1e-5, rtol=1e-4)
    assert all(p.grad is None for p in agent.critic.parameters())
    assert all(p.grad is None for p in agent.encoder.parameters())


def test_checkpoint_preserves_prefit_sources_optimizers_history_and_normalizers(tmp_path):
    args, agent, buffer, trainer = small_system()
    add_data(buffer)
    obs_norm, rew_norm = TrackingObsNorm(2, (4,)), VectorRewardNorm(2, args.gamma)
    optimizer = torch.optim.Adam(agent.actor.parameters(), lr=args.actor_lr)
    prefit = {"critic": {k: v.detach().clone() for k, v in agent.critic.state_dict().items()},
              "fixed_encoder": agent.fixed_encoder.state_dict(), "actor": agent.actor.state_dict()}
    audit = {"observations": torch.randn(16, 4, device="cuda"), "native_actions": torch.rand(16, 2, device="cuda")}
    payload = checkpoint_payload(agent, trainer, optimizer, args, obs_norm, rew_norm, 100, 2, audit, prefit, None)
    save_checkpoint(tmp_path, payload, "test")
    loaded = torch.load(tmp_path/"checkpoint.pt", weights_only=False)
    assert loaded["prefit_matches_audit"]
    assert set(loaded["optimizers"]) == {"actor", "critic", "encoder"}
    assert loaded["training_history"]["targets"].device.type == "cpu"
    assert loaded["training_history"]["clusters"].shape == (4, 4, 1)
    assert (tmp_path/"checkpoint_100.pt").exists()
    torch.testing.assert_close(loaded["prefit"]["critic"]["q3.weight"], prefit["critic"]["q3.weight"].cpu())
    assert "obs_counts" in loaded["normalizers"]


def test_tracking_normalization_keeps_final_transition_and_reset_distinct():
    norm = TrackingObsNorm(2, (4,))
    reset = np.zeros((2, 4))
    finals = np.empty(2, dtype=object)
    finals[:] = [None, np.full(4, 7.)]
    infos = {"final_observation": finals, "_final_observation": [False, True]}
    actual_transition = raw_transition_observations(reset, [False, False], [False, True], infos)
    norm.normalize_step(reset, [False, False], [False, True], infos)
    np.testing.assert_array_equal(actual_transition[1], np.full(4, 7.))
    np.testing.assert_array_equal(norm.raw, reset)


def test_duplicate_priority_updates_use_the_largest_observed_error():
    _, _, buffer, _ = small_system()
    add_data(buffer)
    indices = torch.tensor([3, 3, 4, 3], device="cuda")
    buffer.update_priorities(indices, torch.tensor([2., 7., 4., 5.], device="cuda"))
    torch.testing.assert_close(buffer.priority[3:5], torch.tensor([7., 4.], device="cuda"))
    torch.testing.assert_close(buffer.priority[:3], torch.ones(3, device="cuda"))


def test_production_graph_lifetime_across_rollouts():
    """Exercise graph ownership across the large intervening forwards that v7 missed.

    Q_SALE_GRAPH_IMPL=v7 checks the frozen failing implementation. Interleave
    can be none, refill, beta, forward, gae, or all to isolate the failing boundary.
    """
    import importlib
    import os
    implementation = os.environ.get("Q_SALE_GRAPH_IMPL", "v12")
    module = importlib.import_module({
        "v7": "cleanrl.ppo_continuous_action_q_sale_v7",
        "v8": "cleanrl.ppo_continuous_action_q_sale_graph_v8",
        "v9": "cleanrl.ppo_continuous_action_q_sale_fast_v9",
        "v10": "cleanrl.ppo_continuous_action_q_sale_raw_v10",
        "v11": "cleanrl.ppo_continuous_action_q_sale_td7_update_v11",
        "v12": "cleanrl.ppo_continuous_action_q_sale_pathwise_v12",
    }[implementation])
    interleave = os.environ.get("Q_SALE_GRAPH_INTERLEAVE", "all")
    assert interleave in {"none", "refill", "beta", "forward", "gae", "all"}
    target_updates = os.environ.get("Q_SALE_GRAPH_TARGET_UPDATES", "1") != "0"
    args = module.validate_args(module.Args(
        actor_mode="pathwise" if implementation == "v12" else "q", critic_data="fresh", num_envs=16, num_steps=1024,
        hidden_dim=256, zs_dim=256, critic_batch_size=256,
        critic_updates_per_rollout=1024 if implementation == "v12" else 256,
        target_update_samples=64000 if target_updates else 640000000,
        compile=True, baseline_samples=8,
    ))
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (6,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32))
    agent = module.Agent(spaces, args).cuda()
    buffer = module.LAPBuffer(args.batch_size, 17, 6, torch.device("cuda"))
    trainer = module.CriticTrainer(agent, buffer, args, torch.device("cuda"))
    states = torch.randn(args.batch_size, 17, device="cuda")
    native = torch.rand(args.batch_size, 6, device="cuda")*.8+.1
    next_states = torch.randn_like(states)
    fields = {
        "raw_observations": states.view(1024, 16, 17),
        "raw_next": next_states.view(1024, 16, 17),
        "native_actions": native.view(1024, 16, 6),
        "raw_rewards": torch.randn(1024, 16, 1, device="cuda")*.1,
        "env_ids": torch.arange(16, device="cuda").float().view(1, 16, 1).expand(1024, -1, -1),
        "clusters": torch.arange(16, device="cuda").float().view(1, 16, 1).expand(1024, -1, -1),
    }
    terms = torch.zeros(1024, 16, device="cuda")
    observations_norm = SimpleNamespace(means=np.zeros((16, 17)), variances=np.ones((16, 17)), epsilon=1e-8)
    reward_norm = SimpleNamespace(variances=np.ones(16), epsilon=1e-8)
    statistics = graph_compile(agent.rollout_statistics)
    values = graph_compile(agent.get_value)
    gae = (module.make_gae_fn(args) if implementation != "v7" else
           module.get_gae_fn(compiled=True, mode=args.compile_mode, explicit_next_values=True))
    retained = None
    gae_values = torch.zeros(1024, 16, device="cuda")
    actor_optimizer = torch.optim.Adam(agent.actor.parameters(), lr=args.actor_lr, fused=True)
    captured_actor = module.ActorTrainer(agent, args, torch.device("cuda")) if implementation in {"v9", "v10", "v11", "v12"} else None
    def actor_objective(obs, actions, old_logprobs, labels):
        return module.actor_loss(agent, obs, actions, old_logprobs, labels, args)
    compiled_actor = (torch.compile(actor_objective, fullgraph=True, dynamic=False, mode=args.compile_mode)
                      if implementation == "v7" else graph_compile(actor_objective))
    actor_generator = torch.Generator(device="cuda").manual_seed(123)
    for rollout in range(4 if implementation in {"v9", "v10", "v11", "v12"} else 3):
        # Match first-iteration compilation order and retain snapshots through
        # the critic burst just as the real actor update does.
        if rollout == 0 or interleave in {"forward", "all"}:
            with torch.no_grad():
                retained = tuple(value.clone() for value in statistics(states, native))
                tail = values(next_states).clone()
            torch.cuda.synchronize()
            assert all(torch.isfinite(value).all() for value in retained)
            assert torch.isfinite(tail).all()
            print(f"{implementation} {interleave} rollout={rollout} large-forwards-complete", flush=True)
        elif interleave == "beta":
            alpha = torch.full((8, args.batch_size, 6), 2., device="cuda")
            beta = torch.full_like(alpha, 3.)
            with torch.no_grad():
                detached_draws = Beta(alpha, beta, validate_args=False).sample()
            torch.cuda.synchronize()
            assert torch.isfinite(detached_draws).all()
            print(f"{implementation} beta rollout={rollout} beta-draws-complete", flush=True)
        if rollout == 0 or interleave in {"gae", "all"}:
            with torch.no_grad():
                base = retained[0].view(1024, 16) if retained is not None else gae_values
                next_base = tail.view(1024, 16) if retained is not None else gae_values
                advantages, returns = gae(fields["raw_rewards"].squeeze(-1), base,
                                          terms, terms, next_base, args.gamma, args.gae_lambda)
                advantages, returns = advantages.clone(), returns.clone()
            torch.cuda.synchronize()
            assert torch.isfinite(advantages).all() and torch.isfinite(returns).all()
            print(f"{implementation} {interleave} rollout={rollout} gae-complete", flush=True)
        if rollout == 0 or interleave in {"refill", "all"}:
            buffer.add(fields, terms, terms, fresh=True)
            trainer.set_normalizers(observations_norm, reward_norm)
            torch.cuda.synchronize()
        print(f"{implementation} {interleave} rollout={rollout} critic-burst-start", flush=True)
        metrics = trainer.train_rollout()
        torch.cuda.synchronize()
        assert torch.isfinite(metrics).all()
        assert trainer.updates == (rollout+1)*args.critic_updates_per_rollout
        print(f"{implementation} {interleave} rollout={rollout} critic-burst-complete", flush=True)
        if rollout > 0 and interleave == "all":
            # The real trainer skips only the initial actor burst. Two calls
            # cover the actor compiler's warmup/record boundary before the
            # following manual critic replay.
            if captured_actor is not None:
                actual_updates = captured_actor.train_rollout(states, native, retained[1], retained[4], actor_generator)
                assert actual_updates == args.update_epochs*args.num_minibatches
            else:
                for _ in range(2):
                    loss, _ = compiled_actor(states[:512], native[:512], retained[1][:512], retained[4][:512])
                    actor_optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), args.max_grad_norm)
                    actor_optimizer.step()
            torch.cuda.synchronize()
            print(f"{implementation} all rollout={rollout} actor-updates-complete", flush=True)
    assert retained is not None


def test_beta_graph_survives_large_eager_and_compiled_sampling_between_replays():
    small_alpha = torch.full((256, 6), 2., device="cuda")
    small_beta = torch.full_like(small_alpha, 3.)
    output = torch.empty_like(small_alpha)
    sample = graph_compile(lambda a, b: Beta(a, b, validate_args=False).sample())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            output.copy_(sample(small_alpha, small_beta))
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output.copy_(sample(small_alpha, small_beta))
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    first = output.clone()
    large_alpha = torch.full((8, 16384, 6), 2., device="cuda")
    large_beta = torch.full_like(large_alpha, 3.)
    for large_sample in (lambda: Beta(large_alpha, large_beta, validate_args=False).sample(),
                         lambda: sample(large_alpha, large_beta)):
        large_output = large_sample()
        torch.cuda.synchronize()
        assert torch.isfinite(large_output).all()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(output).all()
        assert not torch.equal(output, first)
        first = output.clone()


def actor_rollout_data(agent, count):
    observations = torch.randn(count, agent.state_dim, device="cuda")
    native = torch.rand(count, agent.action_dim, device="cuda")*.8+.1
    with torch.no_grad():
        alpha, beta = agent.policy(observations)
        logprobs = (Beta(alpha, beta).log_prob(native)-agent.log_action_scale).sum(-1)
    advantages = torch.randn(count, device="cuda")*4
    return observations, native, logprobs, advantages


def test_actor_capture_warmup_leaves_parameters_moments_metrics_and_lr_unchanged():
    args, agent, _, _ = small_system(compile=True, update_epochs=2)
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    actor.load_rollout(*actor_rollout_data(agent, args.batch_size))
    actor.set_learning_rate(1.7e-4)
    before = [p.detach().clone() for p in agent.actor.parameters()]
    actor.capture()
    for p, expected in zip(agent.actor.parameters(), before):
        torch.testing.assert_close(p, expected, rtol=0, atol=0)
        state = actor.optimizer.state[p]
        assert state["step"] == 0
        assert torch.count_nonzero(state["exp_avg"]) == 0
        assert torch.count_nonzero(state["exp_avg_sq"]) == 0
    assert torch.count_nonzero(actor.metrics_history) == 0
    assert torch.count_nonzero(actor.gradient_norms) == 0
    assert actor.history_position == 0
    torch.testing.assert_close(actor.learning_rate, torch.tensor(1.7e-4, device="cuda"))
    actor.step(torch.arange(args.minibatch_size, device="cuda"))
    assert any(not torch.equal(p, previous) for p, previous in zip(agent.actor.parameters(), before))


@pytest.mark.parametrize("normalize", [True, False])
def test_captured_actor_matches_eager_ppo_adam_across_shuffle_annealing_and_zero_lr(normalize):
    import copy
    from cleanrl.shared.ppo_loop import device_minibatches
    args, agent, _, _ = small_system(compile=True, update_epochs=2, norm_adv=normalize)
    reference = copy.deepcopy(agent)
    captured = ActorTrainer(agent, args, torch.device("cuda"))
    eager = torch.optim.Adam(reference.actor.parameters(), lr=args.actor_lr, eps=1e-5, fused=True)
    generator = torch.Generator(device="cuda").manual_seed(42)
    reference_generator = torch.Generator(device="cuda").manual_seed(42)
    lr_pointer = captured.learning_rate.data_ptr()
    for learning_rate in (3e-4, 1.7e-4, 0.):
        data = actor_rollout_data(agent, args.batch_size)
        captured.set_learning_rate(learning_rate)
        eager.param_groups[0]["lr"] = learning_rate
        actual_updates = captured.train_rollout(*data, generator)
        reference_metrics, reference_norms = [], []
        for _ in range(args.update_epochs):
            for indices in device_minibatches(args.batch_size, args.minibatch_size,
                                              torch.device("cuda"), reference_generator):
                loss, metrics = actor_loss(reference, *(value[indices] for value in data), args)
                eager.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(reference.actor.parameters(), args.max_grad_norm, foreach=True)
                eager.step()
                reference_metrics.append(metrics.detach())
                reference_norms.append(norm.detach())
        torch.cuda.synchronize()
        assert actual_updates == args.update_epochs*args.num_minibatches
        assert captured.learning_rate.data_ptr() == lr_pointer
        assert captured.optimizer.param_groups[0]["lr"] is captured.learning_rate
        torch.testing.assert_close(captured.metrics_history, torch.stack(reference_metrics), atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(captured.gradient_norms, torch.stack(reference_norms), atol=2e-5, rtol=2e-4)
        for actual, expected in zip(agent.actor.parameters(), reference.actor.parameters()):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            actual_state, expected_state = captured.optimizer.state[actual], eager.state[expected]
            torch.testing.assert_close(actual_state["step"], expected_state["step"], atol=0, rtol=0)
            torch.testing.assert_close(actual_state["exp_avg"], expected_state["exp_avg"], atol=2e-6, rtol=2e-4)
            torch.testing.assert_close(actual_state["exp_avg_sq"], expected_state["exp_avg_sq"], atol=2e-7, rtol=3e-4)


def test_annealed_actor_checkpoint_reloads_as_ordinary_cuda_adam_without_cpu_lr():
    import copy
    args, agent, _, _ = small_system(compile=True, update_epochs=2)
    captured = ActorTrainer(agent, args, torch.device("cuda"))
    data = actor_rollout_data(agent, args.batch_size)
    captured.load_rollout(*data)
    captured.set_learning_rate(1.1e-4)
    indices = torch.arange(args.minibatch_size, device="cuda")
    captured.step(indices)
    exported = cpu_tree(optimizer_checkpoint_state(captured.optimizer))
    assert isinstance(exported["param_groups"][0]["lr"], float)
    assert captured.optimizer.param_groups[0]["lr"] is captured.learning_rate
    restored = copy.deepcopy(agent)
    restored_optimizer = torch.optim.Adam(restored.actor.parameters(), lr=args.actor_lr, eps=1e-5, fused=True)
    restored_optimizer.load_state_dict(exported)
    assert isinstance(restored_optimizer.param_groups[0]["lr"], float)
    next_indices = torch.arange(args.minibatch_size, args.batch_size, device="cuda")
    captured.step(next_indices)
    loss, _ = actor_loss(restored, *(value[next_indices] for value in data), args)
    restored_optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(restored.actor.parameters(), args.max_grad_norm, foreach=True)
    restored_optimizer.step()
    for actual, expected in zip(agent.actor.parameters(), restored.actor.parameters()):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(captured.optimizer.state[actual]["exp_avg"],
                                   restored_optimizer.state[expected]["exp_avg"], atol=2e-6, rtol=2e-4)


def test_raw_critic_rewards_are_unclipped_and_independent_of_reward_normalizer_scale():
    _, agent, buffer, trainer = small_system()
    add_data(buffer)
    rows = buffer.data[:4].clone()
    rows[:, buffer.fields["raw_rewards"]] = torch.tensor([[200.], [-300.], [40.], [-50.]], device="cuda")
    observations, actions, next_observations, rewards, terminations = normalize_rows(
        rows, buffer.fields, trainer.obs_means, trainer.obs_scales,
        torch.tensor([1000., 1e-5], device="cuda"),
    )
    torch.testing.assert_close(rewards, rows[:, buffer.fields["raw_rewards"]], atol=0, rtol=0)
    with torch.no_grad():
        trainer.min_target.zero_()
        trainer.max_target.zero_()
    target = trainer._critic_loss(observations, actions, next_observations, rewards, terminations)[2]
    # The standard target-range mechanism clips the bootstrap, not raw rewards.
    torch.testing.assert_close(target, rewards, atol=0, rtol=0)


def test_frozen_owner_gae_units_match_raw_return_recursion_with_time_limits():
    from cleanrl.shared.ppo_loop import compute_gae_from_next_values
    # Columns deliberately correspond to owners [2,0,1], not column indices.
    env_ids = torch.tensor([2, 0, 1], device="cuda").view(1, 3, 1).expand(3, -1, -1)
    scales = torch.tensor([2., 4., 8.], device="cuda")
    raw_values = torch.tensor([[8., 2., 4.], [16., 4., 8.], [24., 6., 12.]], device="cuda")
    raw_next = torch.tensor([[40., 10., 20.], [48., 12., 24.], [56., 14., 28.]], device="cuda")
    raw_rewards = torch.tensor([[4., 1., 2.], [8., 2., 4.], [12., 3., 6.]], device="cuda")
    terms = torch.zeros(3, 3, device="cuda")
    truncs = torch.zeros_like(terms)
    truncs[0, 1] = 1
    terms[1, 2] = 1
    values, next_values, rewards, owner_scales, clip_fraction = normalized_gae_inputs(
        raw_values, raw_next, raw_rewards, env_ids, scales,
    )
    expected_scales = torch.tensor([8., 2., 4.], device="cuda").view(1, 3).expand(3, -1)
    torch.testing.assert_close(owner_scales.view(3, 3), expected_scales)
    torch.testing.assert_close(values.view(3, 3), raw_values/expected_scales)
    torch.testing.assert_close(next_values.view(3, 3), raw_next/expected_scales)
    torch.testing.assert_close(rewards.view(3, 3), raw_rewards/expected_scales)
    assert clip_fraction == 0
    raw_advantages, raw_returns = compute_gae_from_next_values(raw_rewards, raw_values, terms, truncs, raw_next, .9, .8)
    normalized_advantages, normalized_returns = compute_gae_from_next_values(
        rewards.view(3, 3), values.view(3, 3), terms, truncs, next_values.view(3, 3), .9, .8,
    )
    torch.testing.assert_close(normalized_advantages, raw_advantages/expected_scales)
    torch.testing.assert_close(normalized_returns, raw_returns/expected_scales)
    # Truncation bootstraps its actual final state and terminates the trace.
    torch.testing.assert_close(normalized_advantages[0, 1], (raw_rewards[0, 1]+.9*raw_next[0, 1]-raw_values[0, 1])/2)
    torch.testing.assert_close(normalized_advantages[1, 2], (raw_rewards[1, 2]-raw_values[1, 2])/4)


def test_gae_clips_only_normalized_rewards_and_reports_the_active_fraction():
    raw_values = torch.tensor([100., -80.], device="cuda")
    raw_next = raw_values+20
    raw_rewards = torch.tensor([200., -100.], device="cuda")
    env = torch.tensor([1, 0], device="cuda")
    values, next_values, rewards, _, fraction = normalized_gae_inputs(
        raw_values, raw_next, raw_rewards, env, torch.tensor([20., 2.], device="cuda"),
    )
    torch.testing.assert_close(values, torch.tensor([50., -4.], device="cuda"))
    torch.testing.assert_close(next_values, torch.tensor([60., -3.], device="cuda"))
    torch.testing.assert_close(rewards, torch.tensor([10., -5.], device="cuda"))
    torch.testing.assert_close(fraction, torch.tensor(.5, device="cuda"))
    torch.testing.assert_close(raw_rewards, torch.tensor([200., -100.], device="cuda"))


def test_ppo_q_actor_gradient_is_invariant_to_global_raw_reward_units():
    args, agent, _, _ = small_system(norm_adv=True)
    observations, native, old_logprobs, advantages = actor_rollout_data(agent, args.batch_size)
    with torch.no_grad():
        agent.actor[-1].bias.add_(.1)
    expected_loss, _ = actor_loss(agent, observations, native, old_logprobs, advantages, args)
    expected_loss.backward()
    expected_gradients = [p.grad.clone() for p in agent.actor.parameters()]
    agent.zero_grad(set_to_none=True)
    loss, _ = actor_loss(agent, observations, native, old_logprobs, 37*advantages, args)
    loss.backward()
    torch.testing.assert_close(loss, expected_loss, atol=1e-6, rtol=1e-5)
    for actual, expected in zip(agent.actor.parameters(), expected_gradients):
        torch.testing.assert_close(actual.grad, expected, atol=2e-6, rtol=2e-5)


def test_raw_checkpoint_annotations_distinguish_q_and_gae_values():
    args, agent, buffer, trainer = small_system()
    add_data(buffer)
    obs_norm, rew_norm = TrackingObsNorm(2, (4,)), VectorRewardNorm(2, args.gamma)
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    raw_baseline = torch.tensor([100., 200.], device="cuda")
    owner_scales = torch.tensor([10., 20.], device="cuda")
    audit = {"mc_baseline": raw_baseline, "gae_values": raw_baseline/owner_scales,
             "gae_reward_scales": owner_scales, "gae_rewards": torch.ones(2, device="cuda"),
             "rewards": torch.ones(2, device="cuda"),
             "rollout_normalized_rewards": torch.tensor([.8, 1.2], device="cuda")}
    payload = checkpoint_payload(agent, trainer, actor.optimizer, args, obs_norm, rew_norm, 100, 2, audit, None, None)
    assert payload["args"]["critic_reward_units"] == "raw"
    assert payload["reward_units"]["critic"] == "raw"
    assert payload["reward_units"]["mc_baseline"] == "raw"
    assert payload["reward_units"]["actor_advantages"] == "raw"
    assert payload["reward_units"]["gae_scale_snapshot"] == "end_of_rollout"
    torch.testing.assert_close(payload["audit_batch"]["mc_baseline"], torch.tensor([100., 200.]))
    torch.testing.assert_close(payload["audit_batch"]["gae_values"], torch.tensor([10., 10.]))
    with pytest.raises(ValueError, match="raw-reward TD7"):
        validate_args(Args(critic_reward_units="normalized"))



def test_nonperiodic_final_checkpoint_preserves_matched_prefit_history_and_sources(tmp_path):
    args, agent, buffer, trainer = small_system()
    add_data(buffer)
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    # A real final full rollout ends below the next periodic 8M threshold.
    final_step, iteration, total_iterations = 7_995_008, 487, 487
    assert final_step < 8_000_000
    assert not needs_prefit_snapshot(periodic=False, stopping=False, iteration=486, num_iterations=total_iterations)
    assert needs_prefit_snapshot(periodic=False, stopping=False, iteration=iteration, num_iterations=total_iterations)
    assert needs_prefit_snapshot(periodic=True, stopping=False, iteration=486, num_iterations=total_iterations)
    assert needs_prefit_snapshot(periodic=False, stopping=True, iteration=486, num_iterations=total_iterations)
    # Give the prefitting provenance a distinguishable completed prior burst.
    trainer.updates = 256
    trainer.sampled_examples = 65536
    trainer.history["targets"].fill_(7.)
    first_parameter = next(agent.actor.parameters())
    actor.optimizer.state[first_parameter] = {
        "step": torch.tensor(5., device="cuda"),
        "exp_avg": torch.full_like(first_parameter, .25),
        "exp_avg_sq": torch.full_like(first_parameter, .125),
    }
    snapshot = prefit_snapshot(agent, trainer, actor.optimizer, final_step)
    assert snapshot["history_valid"]
    assert snapshot["critic_updates"] == 256
    assert snapshot["sampled_examples"] == 65536
    expected_actor = snapshot["actor"]["4.weight"].clone()
    expected_critic = snapshot["critic"]["q3.weight"].clone()
    with torch.no_grad():
        agent.actor[-1].weight.add_(1.)
        agent.critic.q3.weight.add_(2.)
        trainer.history["targets"].fill_(9.)
        actor.optimizer.state[first_parameter]["exp_avg"].fill_(.5)
    obs_norm, rew_norm = TrackingObsNorm(2, (4,)), VectorRewardNorm(2, args.gamma)
    audit = {"observations": torch.randn(16, 4, device="cuda"), "native_actions": torch.rand(16, 2, device="cuda")}
    earlier = checkpoint_payload(agent, trainer, actor.optimizer, args, obs_norm, rew_norm,
                                 7_000_000, 427, audit, None, None)
    save_checkpoint(tmp_path, earlier, "periodic")
    final = checkpoint_payload(agent, trainer, actor.optimizer, args, obs_norm, rew_norm,
                               final_step, iteration, audit, snapshot, torch.tensor([1, 2]))
    save_checkpoint(tmp_path, final, "final")
    loaded = torch.load(tmp_path/f"checkpoint_{final_step}.pt", weights_only=False)
    assert loaded["checkpoint_reason"] == "final"
    assert loaded["prefit_matches_audit"]
    assert loaded["prefit"]["global_step"] == final_step
    assert loaded["prefit"]["history_valid"]
    torch.testing.assert_close(loaded["prefit"]["actor"]["4.weight"], expected_actor)
    torch.testing.assert_close(loaded["prefit"]["critic"]["q3.weight"], expected_critic)
    torch.testing.assert_close(loaded["prefit"]["training_history"]["targets"], torch.full((4, 4, 1), 7.))
    torch.testing.assert_close(loaded["training_history"]["targets"], torch.full((4, 4, 1), 9.))
    assert "actor" in loaded["prefit"]["optimizers"]
    torch.testing.assert_close(loaded["prefit"]["optimizers"]["actor"]["state"][0]["exp_avg"],
                               torch.full_like(first_parameter.cpu(), .25))
    torch.testing.assert_close(loaded["optimizers"]["actor"]["state"][0]["exp_avg"],
                               torch.full_like(first_parameter.cpu(), .5))
    assert isinstance(loaded["prefit"]["optimizers"]["actor"]["param_groups"][0]["lr"], float)
    assert torch.load(tmp_path/"checkpoint_7000000.pt", weights_only=False)["counters"]["global_step"] == 7_000_000
    assert torch.load(tmp_path/"checkpoint.pt", weights_only=False)["counters"]["global_step"] == final_step


def test_captured_td7_critic_and_encoder_adam_use_unclipped_large_gradients():
    import copy
    args, agent, buffer, trainer = small_system(compile=True)
    fields = add_data(buffer)
    fields["raw_rewards"].fill_(100.)
    buffer.add(fields, torch.zeros(8, 2, device="cuda"), torch.zeros(8, 2, device="cuda"), fresh=True)
    # SALE's normalized readout keeps the target scale while this small weight
    # scale makes the unnormalized gradient large enough to expose clipping.
    with torch.no_grad():
        agent.encoder.zs3.weight.mul_(1e-4)
        agent.encoder.zs3.bias.mul_(1e-4)
    reference = copy.deepcopy(agent)
    encoder_optimizer = torch.optim.Adam(reference.encoder.parameters(), lr=args.encoder_lr, eps=1e-8, fused=True)
    critic_optimizer = torch.optim.Adam(reference.critic.parameters(), lr=args.critic_lr, eps=1e-8, fused=True)
    trainer.capture()
    trainer.graph.replay()
    torch.cuda.synchronize()
    observations = trainer.history["observations"][0]
    actions = trainer.history["actions"][0]
    next_observations = trainer.history["next_observations"][0]
    targets = trainer.history["targets"][0]
    with torch.no_grad():
        encoder_target = reference.encoder.zs(next_observations)
    encoder_prediction = reference.encoder.zsa(reference.encoder.zs(observations), actions)
    encoder_loss = torch.nn.functional.mse_loss(encoder_prediction, encoder_target)
    encoder_optimizer.zero_grad(set_to_none=True)
    encoder_loss.backward()
    encoder_norm = torch.nn.utils.get_total_norm([p.grad for p in reference.encoder.parameters()], foreach=True)
    assert encoder_norm > .5
    encoder_optimizer.step()
    with torch.no_grad():
        zs = reference.fixed_encoder.zs(observations)
        zsa = reference.fixed_encoder.zsa(zs, actions)
    prediction = reference.critic(observations, actions, zsa, zs)
    critic_loss = lap_huber((prediction-targets).abs(), args.min_priority)
    critic_optimizer.zero_grad(set_to_none=True)
    critic_loss.backward()
    critic_norm = torch.nn.utils.get_total_norm([p.grad for p in reference.critic.parameters()], foreach=True)
    assert critic_norm > .5
    critic_optimizer.step()
    metrics = dict(zip(trainer.metric_names, trainer.metrics))
    torch.testing.assert_close(metrics["encoder_pre_norm"], encoder_norm, rtol=5e-4, atol=1e-4)
    torch.testing.assert_close(metrics["critic_pre_norm"], critic_norm, rtol=5e-4, atol=1e-4)
    torch.testing.assert_close(metrics["encoder_post_norm"], metrics["encoder_pre_norm"], rtol=0, atol=0)
    torch.testing.assert_close(metrics["critic_post_norm"], metrics["critic_pre_norm"], rtol=0, atol=0)
    for actual_module, reference_module, actual_optimizer, reference_optimizer in (
        (agent.encoder, reference.encoder, trainer.encoder_optimizer, encoder_optimizer),
        (agent.critic, reference.critic, trainer.critic_optimizer, critic_optimizer),
    ):
        for actual, expected in zip(actual_module.parameters(), reference_module.parameters()):
            torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
            actual_state, reference_state = actual_optimizer.state[actual], reference_optimizer.state[expected]
            torch.testing.assert_close(actual_state["step"], reference_state["step"], rtol=0, atol=0)
            torch.testing.assert_close(actual_state["exp_avg"], reference_state["exp_avg"], atol=3e-5, rtol=5e-4)
            torch.testing.assert_close(actual_state["exp_avg_sq"], reference_state["exp_avg_sq"], atol=3e-5, rtol=1e-3)
        # With initially zero moments, clipping to 0.5 would cap this norm at
        # 0.1*0.5. The recorded moments must instead retain the full gradient.
        moment_norm = torch.nn.utils.get_total_norm(
            [actual_optimizer.state[p]["exp_avg"] for p in actual_module.parameters()], foreach=True,
        )
        assert moment_norm > .05


def test_captured_actor_still_clips_gradients_at_half_despite_unclipped_td7_updates():
    args, agent, _, _ = small_system(compile=True, norm_adv=False)
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    observations, native, logprobs, advantages = actor_rollout_data(agent, args.batch_size)
    actor.load_rollout(observations, native, logprobs, advantages*100)
    actor.step(torch.arange(args.minibatch_size, device="cuda"))
    torch.cuda.synchronize()
    assert actor.gradient_norms[0] > .5
    moment_norm = torch.nn.utils.get_total_norm(
        [actor.optimizer.state[p]["exp_avg"] for p in agent.actor.parameters()], foreach=True,
    )
    assert moment_norm <= .050001
    assert args.critic_gradient_rule == args.encoder_gradient_rule == "unclipped_td7"
    assert args.max_grad_norm == .5


def test_checkpoint_explicitly_records_author_gradient_rules():
    args, agent, buffer, trainer = small_system()
    add_data(buffer)
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    obs_norm, rew_norm = TrackingObsNorm(2, (4,)), VectorRewardNorm(2, args.gamma)
    payload = checkpoint_payload(agent, trainer, actor.optimizer, args, obs_norm, rew_norm, 100, 2, {}, None, None)
    assert payload["version"] == 12
    assert payload["gradient_rules"] == {"critic": "unclipped_td7", "encoder": "unclipped_td7",
                                         "actor": "global_l2_clip", "actor_max_grad_norm": .5}
    with pytest.raises(ValueError, match="unclipped author TD7"):
        validate_args(Args(critic_gradient_rule="clipped"))


def test_beta_implicit_pathwise_gradient_matches_quadratic_expectation_with_mc_confidence():
    # Independent replicate gradients estimate Monte Carlo uncertainty. This
    # never finite-differences Gamma draws under a replayed RNG seed.
    replicas, samples = 128, 512
    dtype = torch.float64
    alpha = torch.full((replicas, 1), 2.3, device="cuda", dtype=dtype, requires_grad=True)
    beta = torch.full_like(alpha, 3.7, requires_grad=True)
    class Encoder:
        def zs(self, states):
            return torch.zeros_like(states)
        def zsa(self, zs, actions):
            return actions
    class Quadratic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Parameter(torch.tensor(1.2, device="cuda", dtype=dtype))
            self.quadratic = torch.nn.Parameter(torch.tensor(-.7, device="cuda", dtype=dtype))
        def forward(self, states, actions, zsa, zs):
            value = self.linear*actions+self.quadratic*actions.square()
            return value.expand(-1, 2)
    agent = SimpleNamespace(critic=Quadratic(), fixed_encoder=Encoder(),
                            policy=lambda states: (alpha, beta),
                            log_action_scale=torch.tensor([np.log(2.)], device="cuda", dtype=dtype))
    args = SimpleNamespace(pathwise_samples=samples, clip_coef=.2)
    observations = torch.zeros(replicas, 1, device="cuda", dtype=dtype)
    old_native = torch.full_like(alpha, .4)
    old_logprob = (Beta(alpha, beta).log_prob(old_native)-agent.log_action_scale).sum(-1).detach()
    loss, _ = pathwise_actor_loss(agent, observations, old_native, old_logprob, args)
    gradients = [value.flatten()*replicas for value in torch.autograd.grad(loss, (alpha, beta))]
    a = torch.tensor(2.3, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.tensor(3.7, device="cuda", dtype=dtype, requires_grad=True)
    total = a+b
    mean = 2*a/total-1
    second = 4*a*(a+1)/(total*(total+1))-4*a/total+1
    expectation = -(1.2*mean-.7*second)
    exact = torch.autograd.grad(expectation, (a, b))
    for estimates, expected in zip(gradients, exact):
        standard_error = estimates.std()/np.sqrt(replicas)
        assert (estimates.mean()-expected).abs() <= 6*standard_error+1e-4
    # Transform the same independent estimates into policy mean/concentration
    # coordinates; both policy degrees of freedom must receive a signal.
    mu, concentration = 2.3/6., 6.
    estimated_mean = (gradients[0]-gradients[1])*concentration*mu*(1-mu)
    estimated_concentration = (gradients[0]*mu+gradients[1]*(1-mu))*concentration
    exact_mean = (exact[0]-exact[1])*concentration*mu*(1-mu)
    exact_concentration = (exact[0]*mu+exact[1]*(1-mu))*concentration
    for estimates, expected in ((estimated_mean, exact_mean), (estimated_concentration, exact_concentration)):
        assert expected.abs() > 1e-3
        assert (estimates.mean()-expected).abs() <= 6*estimates.std()/np.sqrt(replicas)+1e-4
    assert all(p.grad is None for p in agent.critic.parameters())


def test_actor_q_view_preserves_raw_and_sale_action_derivatives_without_param_gradients():
    _, agent, _, _ = small_system(actor_mode="pathwise")
    view = ActorQView(agent)
    states = torch.randn(16, 4, device="cuda")
    actions = (torch.rand(16, 2, device="cuda")*1.6-.8).requires_grad_()
    zs = agent.fixed_encoder.zs(states)
    zsa = agent.fixed_encoder.zsa(zs, actions)
    full = agent.critic(states, actions, zsa, zs)
    expected = torch.autograd.grad(full.sum(), actions, retain_graph=True)[0]
    raw_only = agent.critic(states, actions, zsa.detach(), zs)
    direct = torch.autograd.grad(raw_only.sum(), actions)[0]
    actual = view(states, actions)
    actual_gradient = torch.autograd.grad(actual.sum(), actions)[0]
    torch.testing.assert_close(actual, full)
    torch.testing.assert_close(actual_gradient, expected)
    assert (actual_gradient-direct).abs().sum() > 1e-7
    for name, parameter in agent.critic.named_parameters():
        assert parameter.requires_grad
        assert parameter.grad is None
        assert not view.parameters[name].requires_grad
        assert view.parameters[name].data_ptr() == parameter.data_ptr()


def test_detached_actor_q_views_read_inplace_current_critic_updates():
    _, agent, _, _ = small_system(actor_mode="pathwise")
    view = ActorQView(agent)
    states, actions = torch.randn(16, 4, device="cuda"), torch.randn(16, 2, device="cuda")
    evaluate = graph_compile(view.__call__)
    before = evaluate(states, actions).clone()
    with torch.no_grad():
        agent.critic.q3.bias.add_(2.)
        agent.critic.q6.bias.add_(2.)
    after = evaluate(states, actions).clone()
    torch.testing.assert_close(after, before+2., atol=1e-6, rtol=1e-5)
    assert all(parameter.grad is None for parameter in agent.critic.parameters())


def test_captured_pathwise_steps_advance_rng_and_leave_critic_buffers_and_adam_untouched():
    args, agent, buffer, critic = small_system(actor_mode="pathwise", compile=True)
    add_data(buffer)
    critic.train_rollout()
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    data = actor_rollout_data(agent, args.batch_size)
    actor.load_rollout(*data)
    actor.set_learning_rate(0.)
    untouched = {name: (p.detach().clone(), None if p.grad is None else p.grad.detach().clone(),
                         p.requires_grad, None if p.grad is None else p.grad.data_ptr())
                 for name, p in agent.named_parameters() if not name.startswith("actor.")}
    original_optimizer = cpu_tree(critic.critic_optimizer.state_dict())
    original_encoder_optimizer = cpu_tree(critic.encoder_optimizer.state_dict())
    indices = torch.arange(args.minibatch_size, device="cuda")
    actor.step(indices)
    actor.step(indices)
    torch.cuda.synchronize()
    assert not torch.equal(actor.metrics_history[0, 0], actor.metrics_history[1, 0])
    assert actor.gradient_norms[:2].min() > 0
    for name, parameter in agent.named_parameters():
        if name in untouched:
            value, gradient, requires_grad, grad_pointer = untouched[name]
            torch.testing.assert_close(parameter, value, rtol=0, atol=0)
            assert parameter.requires_grad == requires_grad
            if gradient is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
                assert parameter.grad.data_ptr() == grad_pointer
    for optimizer, previous in ((critic.critic_optimizer, original_optimizer),
                                (critic.encoder_optimizer, original_encoder_optimizer)):
        current = cpu_tree(optimizer.state_dict())
        for parameter, previous_state in previous["state"].items():
            for key, value in previous_state.items():
                torch.testing.assert_close(current["state"][parameter][key], value, rtol=0, atol=0)


def test_pathwise_checkpoint_disables_score_audit_and_saves_postfit_q_source():
    args, agent, buffer, critic = small_system(actor_mode="pathwise")
    add_data(buffer)
    actor = ActorTrainer(agent, args, torch.device("cuda"))
    obs_norm, rew_norm = TrackingObsNorm(2, (4,)), VectorRewardNorm(2, args.gamma)
    snapshot = {"critic": agent.critic.state_dict(), "fixed_encoder": agent.fixed_encoder.state_dict(),
                "actor": agent.actor.state_dict(), "global_step": 100, "target_version": 3}
    payload = checkpoint_payload(agent, critic, actor.optimizer, args, obs_norm, rew_norm,
                                 100, 2, {}, None, None, actor_q_snapshot=snapshot)
    assert payload["actor_update"] == "pathwise"
    assert payload["actor_Q_source"] == "postfit"
    assert payload["actor_advantages_role"] == "diagnostic_only"
    assert payload["actor_ratio_role"] == "diagnostic_only"
    assert not payload["score_actor_audit_supported"]
    assert payload["actor_q_snapshot_matches_audit"]
    assert payload["actor_q_snapshot"]["target_version"] == 3
    args.actor_mode = "q"
    control = checkpoint_payload(agent, critic, actor.optimizer, args, obs_norm, rew_norm,
                                 100, 2, {}, None, None, actor_q_snapshot=snapshot)
    assert control["actor_update"] == "q"
    assert control["actor_Q_source"] == "postfit"
    assert control["actor_advantages_role"] == "score_surrogate"
    with pytest.raises(ValueError, match="no entropy"):
        validate_args(Args(actor_mode="pathwise", ent_coef=.1))
