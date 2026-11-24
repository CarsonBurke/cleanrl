"""Unit tests for q_sale_hist_v3 (CUDA-graph LR tensor, LCB twin-Q, host/GPU conc cap parity, history actor pool, fast Polyak distill)."""
import gymnasium as gym
import numpy as np
import torch

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import exact_beta_kl
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v3 import (
    Args,
    FastPolyakDistillActorTrainer,
    V3Agent,
    V3CriticTrainer,
    V3RecencyLAPBuffer,
    actor_q_scalar,
    beta_concentrations_host_capped,
    schedule_conc_cap,
    schedule_cosine_lr,
    validate_args,
)


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def _dummy_rollout_fields(batch_size, state_dim, act_dim, device, fill_obs=0.0):
    t = batch_size // 16
    return (
        {
            "raw_observations": torch.full((t, 16, state_dim), fill_obs, device=device) + 0.01 * torch.randn(t, 16, state_dim, device=device),
            "native_actions": torch.rand(t, 16, act_dim, device=device).clamp(0.05, 0.95),
            "raw_next": torch.randn(t, 16, state_dim, device=device),
            "raw_rewards": torch.randn(t, 16, 1, device=device),
            "env_ids": torch.arange(16, device=device, dtype=torch.float32).view(1, 16, 1).expand(t, 16, 1).contiguous(),
        },
        torch.zeros(t, 16, device=device),
        torch.zeros(t, 16, device=device),
    )


def test_cuda_graph_critic_lr_tensor_updates_live():
    """Verify 0-d CUDA tensor LR genuinely takes effect inside captured block_graph.replay()."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    args = validate_args(
        Args(
            num_envs=16,
            num_steps=16,
            history_span=2,
            critic_batch_size=32,
            critic_graph_block_size=4,
            target_update_samples=1024,
            critic_updates_per_rollout=16,
            critic_lr=3e-4,
            critic_lr_min=1e-4,
            next_policy_samples=4,
            actor_gradient_batch_size=128,
            compile=False,
        )
    )
    agent = V3Agent(_DummyEnv(), args).to(device)
    buf = V3RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, 17, 6, device)
    fields, term, trunc = _dummy_rollout_fields(args.batch_size, 17, 6, device)
    buf.add(fields, term, trunc)
    trainer = V3CriticTrainer(agent, buf, args, device)
    trainer.train_segment(4, refresh_policy=True)
    assert trainer.block_graph is not None

    # Set LR=0.0 -> captured graph replay MUST leave critic parameters bit-identical!
    trainer.set_critic_lr(0.0)
    before_zero = [p.detach().clone() for p in agent.critic.parameters()]
    trainer.train_segment(4, refresh_policy=False)
    delta_zero = max((p - b).abs().max().item() for p, b in zip(agent.critic.parameters(), before_zero))
    assert delta_zero == 0.0, f"expected 0.0 delta at lr=0.0 inside CUDA graph, got {delta_zero}"

    # Set LR=3e-4 -> captured graph replay MUST update critic parameters!
    trainer.set_critic_lr(3e-4)
    before_pos = [p.detach().clone() for p in agent.critic.parameters()]
    trainer.train_segment(4, refresh_policy=False)
    delta_pos = max((p - b).abs().max().item() for p, b in zip(agent.critic.parameters(), before_pos))
    assert delta_pos > 1e-5, f"expected active critic updates at lr=3e-4, got {delta_pos}"


def test_actor_q_lcb_value_and_both_twin_gradients():
    """Verify LCB twin-Q scalar penalizes |Q1-Q2| and flows gradient through BOTH twins."""
    q = torch.tensor([[10.0, 6.0], [4.0, 4.0], [2.0, 8.0]], device="cuda", requires_grad=True)
    val = actor_q_scalar(q, 0.35)
    expected = torch.tensor([8.0 - 0.35 * 4.0, 4.0 - 0.35 * 1e-4, 5.0 - 0.35 * 6.0], device="cuda")
    assert torch.allclose(val, expected, atol=1e-4)
    val.sum().backward()
    # For Q1=10 > Q2=6: d/dQ1 = 0.5 - 0.35 = 0.15, d/dQ2 = 0.5 + 0.35 = 0.85 (both positive!)
    assert torch.allclose(q.grad[0], torch.tensor([0.15, 0.85], device="cuda"), atol=1e-4)
    assert torch.allclose(q.grad[2], torch.tensor([0.85, 0.15], device="cuda"), atol=1e-4)


def test_conc_cap_host_gpu_parity_and_compiled_fisher():
    """Verify host and GPU smooth concentration cap agree to <1e-6 KL and work with compiled Fisher JVP/VJP."""
    torch.manual_seed(1)
    device = torch.device("cuda")
    args = validate_args(
        Args(
            num_envs=16,
            num_steps=16,
            actor_width=128,
            actor_kl_target=0.04,
            conc_cap_start=50.0,
            conc_cap_end=140.0,
            actor_gradient_batch_size=128,
            actor_gradient_passes=1,
            actor_cg_iterations=10,
            actor_validation_samples=2,
            actor_validation_batch_size=256,
            compile=True,
        )
    )
    agent = V3Agent(_DummyEnv(), args).to(device)
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.add_(0.5 * torch.randn_like(p))
        # Push concentration logits high so cap actually engages even at cap=140!
        agent.actor.head.bias[6:].fill_(300.0)
    obs = torch.randn(args.batch_size, 17, device=device)
    for cap in (50.0, 100.0, 140.0):
        agent.set_conc_cap(cap)
        with torch.no_grad():
            zs = agent.actor_encoder.zs(obs)
            logits = agent.actor(obs, zs)
            ga, gb = agent.policy(obs, zs)
            assert float((ga + gb).max()) <= cap + 1e-4
            assert float((ga + gb).max()) > cap - 2.0
            ha, hb = beta_concentrations_host_capped(logits.cpu().numpy(), "mode_softplus", cap - 2.0)
            kl = float(exact_beta_kl(torch.as_tensor(ha, device=device), torch.as_tensor(hb, device=device), ga, gb))
            assert kl < 1e-6, f"host/GPU cap mismatch KL={kl} at cap={cap}"

    # Verify compiled actor_trainer (gradient + Fisher JVP/VJP + gain gate) executes cleanly and picks up live cap updates after capture
    agent.set_conc_cap(50.0)
    actor = FastPolyakDistillActorTrainer(agent, args, device)
    nat = torch.rand(args.batch_size, 6, device=device).clamp(0.05, 0.95)
    with torch.no_grad():
        a0, b0 = (x.clone() for x in agent.policy(obs))
        lp0 = (torch.distributions.Beta(a0, b0, validate_args=False).log_prob(nat) - agent.log_action_scale).sum(-1)
    gen = torch.Generator(device=device).manual_seed(7)
    actor.train_rollout(obs, nat, lp0, gen, critic_observations=obs, old_alpha=a0, old_beta=b0, encoder_version=1, skip_distill=True)
    assert np.isfinite(actor.last_report["joint_kl"])
    assert actor.last_report["joint_kl"] <= args.actor_kl_target
    with torch.no_grad():
        actor.probe_vector.fill_(0.01)
        actor.graphs[2].replay()
        probe_50 = actor.probe_result.clone()
        agent.set_conc_cap(140.0)
        actor._load_fisher_basis()
        actor.graphs[2].replay()
        probe_140 = actor.probe_result.clone()
        assert (probe_140 - probe_50).abs().max().item() > 1e-4, "captured Fisher graph must reflect live nu_max_buf updates"


def test_stratified_history_actor_pool_proportions():
    """Verify V3RecencyLAPBuffer.sample_actor_states stratifies cleanly across num_slots=1, 2, and post-wraparound 4."""
    device = torch.device("cuda")
    buf = V3RecencyLAPBuffer(history_span=4, batch_size=256, history_decay=0.5, state_dim=17, action_dim=6, device=device)
    means = torch.zeros(16, 17, device=device)
    scales = torch.ones(16, 17, device=device)
    gen = torch.Generator(device=device).manual_seed(42)

    fields, term, trunc = _dummy_rollout_fields(256, 17, 6, device, fill_obs=1.0)
    buf.add(fields, term, trunc)
    obs1, _ = buf.sample_actor_states(means, scales, gen)
    assert int((obs1[:, 0].round() == 1).sum()) == 256

    fields, term, trunc = _dummy_rollout_fields(256, 17, 6, device, fill_obs=2.0)
    buf.add(fields, term, trunc)
    obs2, _ = buf.sample_actor_states(means, scales, gen)
    tags2 = obs2[:, 0].round().cpu().numpy()
    assert int((tags2 == 2).sum()) == 171  # 0.50 / 0.75 = 2/3 of 256
    assert int((tags2 == 1).sum()) == 85   # 0.25 / 0.75 = 1/3 of 256

    # Push tags 3, 4, 5 so wraparound occurred and active slots are 5(B0), 4(B1), 3(B2), 2(B3)
    for tag in (3.0, 4.0, 5.0):
        fields, term, trunc = _dummy_rollout_fields(256, 17, 6, device, fill_obs=tag)
        buf.add(fields, term, trunc)
    obs, native = buf.sample_actor_states(means, scales, gen)
    assert obs.shape == (256, 17) and native.shape == (256, 6)
    tags = obs[:, 0].round().cpu().numpy()
    assert int((tags == 5).sum()) == 128  # 50% B_0
    assert int((tags == 4).sum()) == 64   # 25% B_1
    assert int((tags == 3).sum()) == 38   # 15% B_2
    assert int((tags == 2).sum()) == 26   # 10% B_3
    assert int((tags == 1).sum()) == 0    # evicted!


def test_fast_polyak_distill_screens_and_remembers_last_tau():
    """Verify fast Polyak distill skips hopeless taus, remembers last_tau, probes upward, and restores cleanly on failure."""
    torch.manual_seed(2)
    device = torch.device("cuda")
    args = validate_args(
        Args(
            num_envs=16,
            num_steps=16,
            actor_gradient_batch_size=128,
            actor_gradient_passes=1,
            actor_cg_iterations=10,
            actor_validation_samples=2,
            actor_validation_batch_size=256,
            actor_q_lcb_beta=0.35,
            zs_distill_steps=2,
            zs_distill_cg_iterations=5,
            zs_distill_budget=0.008,
            zs_distill_screen_kl=3.0,
            zs_distill_probe_interval=2,
            zs_distill_skip_lag=0.005,
            compile=False,
        )
    )
    agent = V3Agent(_DummyEnv(), args).to(device)
    actor = FastPolyakDistillActorTrainer(agent, args, device)
    obs = torch.randn(args.batch_size, 17, device=device)
    nat = torch.rand(args.batch_size, 6, device=device).clamp(0.05, 0.95)
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.add_(0.25 * torch.randn_like(p))
        a0, b0 = (x.clone() for x in agent.policy(obs))
        lp0 = (torch.distributions.Beta(a0, b0, validate_args=False).log_prob(nat) - agent.log_action_scale).sum(-1)
    actor.load_rollout(obs, nat, lp0, obs)
    actor.capture()
    with torch.no_grad():
        for saved, p in zip(actor.behavior_weights, actor.parameters):
            saved.copy_(p)
        # Call 1 (odd) with identical encoders -> skips cleanly with 0 CG calls!
        before, after, steps, adopted = actor._distill_switch(a0, b0, 0.03)
        assert actor._distill_skipped_fresh == 1 and actor._distill_cg_calls == 0 and not adopted

        # Perturb fixed_encoder heavily so tau=1.0 is screened out (>3.0 KL), smaller tau adopts!
        for p in agent.fixed_encoder.parameters():
            p.add_(0.12 * torch.randn_like(p))
        before, after, steps, adopted = actor._distill_switch(a0, b0, 0.03)
        assert adopted, f"expected Polyak adoption, got before={before}, after={after}"
        assert after <= args.zs_distill_budget + 1e-6
        assert actor._last_tau_idx > 0 and actor._last_distill_tau < 1.0

        # Verify expected_q_gain works cleanly with actor_q_lcb_beta=0.35
        a1, b1 = actor._policy()
        gain, sem = actor.expected_q_gain(a0, b0, a1, b1, seed=123)
        assert torch.isfinite(gain) and torch.isfinite(sem)

        # Verify all-taus-fail restores behavior weights & snapshot bit-for-bit!
        for saved, p in zip(actor.behavior_weights, actor.parameters):
            saved.copy_(p)
        snap_before = [p.detach().clone() for p in agent.actor_encoder.parameters()]
        for p in agent.fixed_encoder.parameters():
            p.fill_(float("nan"))
        actor._distill_call_count = 1  # force even call=2 so skip_lag doesn't trigger
        _, _, _, adopted_nan = actor._distill_switch(a0, b0, 0.03)
        assert not adopted_nan and actor._last_distill_tau == 0.0
        assert all(torch.equal(p, s) for p, s in zip(agent.actor_encoder.parameters(), snap_before))

    # Verify schedules
    assert schedule_conc_cap(0, validate_args(Args(conc_cap_start=50.0, conc_cap_end=140.0))) == 50.0
    assert schedule_conc_cap(6500000, validate_args(Args(conc_cap_start=50.0, conc_cap_end=140.0))) == 140.0
    assert abs(schedule_cosine_lr(1, 100, 3e-4, 1e-4) - 3e-4) < 1e-12
    assert abs(schedule_cosine_lr(100, 100, 3e-4, 1e-4) - 1e-4) < 1e-12
