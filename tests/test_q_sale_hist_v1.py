"""Unit tests for Batch-History TD(0) Q + SALE + Pathwise Beta Fisher (q_sale_hist_v1)."""
import gymnasium as gym
import numpy as np
import torch

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import Agent
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import (
    Args,
    HistoryActorTrainer,
    HistoryCriticTrainer,
    RecencyLAPBuffer,
    validate_args,
)


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def _dummy_rollout_fields(batch_size, obs_dim, act_dim, device):
    return (
        {
            "raw_observations": torch.randn(batch_size, obs_dim, device=device),
            "native_actions": torch.rand(batch_size, act_dim, device=device).clamp(0.05, 0.95),
            "raw_next": torch.randn(batch_size, obs_dim, device=device),
            "raw_rewards": torch.randn(batch_size, 1, device=device),
            "env_ids": torch.randint(0, 16, (batch_size, 1), device=device).float(),
        },
        torch.zeros(batch_size, 1, device=device),
        torch.zeros(batch_size, 1, device=device),
    )


def test_recency_lap_buffer_wraparound_outlier_cap_and_fresh_parity_cuda():
    """Verify recency decay across wraparound, outlier capping on init_p, k0_mass_fraction, and history_span=1 fresh parity."""
    device = torch.device("cuda")
    B, obs_dim, act_dim = 128, 17, 6
    buf = RecencyLAPBuffer(history_span=4, batch_size=B, history_decay=0.5, state_dim=obs_dim, action_dim=act_dim, device=device)

    for it in range(6):  # wraps around slots 0 and 1!
        fields, terms, truncs = _dummy_rollout_fields(B, obs_dim, act_dim, device)
        buf.add(fields, terms, truncs)
        if it == 0:
            # Massive outlier in slot 0: capped by 2.5*mean (~4.43), never raw 100.0
            buf.update_priorities(torch.tensor([0], device=device), torch.tensor([100.0], device=device))
        elif it == 2:
            # Simulate normal critic TD updates on slot 2 (mean=1.0) so slot 3+ init back near 1.0
            buf.update_priorities(
                torch.arange(2 * B, 3 * B, device=device), torch.ones(B, device=device)
            )
            # Re-inject huge stale outlier into slot 0 (now age 2) — MUST NOT affect slot 3 init!
            buf.update_priorities(torch.tensor([1], device=device), torch.tensor([500.0], device=device))

    assert buf.size == 4 * B
    # After 6 adds (slots 0,1,2,3,0,1): slot 1 is age 0 (w=1.0), slot 0 is age 1 (w=0.5), slot 3 is age 2 (w=0.25), slot 2 is age 3 (w=0.125)
    assert buf.last_slot_start == B
    assert abs(buf.recency_weight[B].item() - 1.0) < 1e-6
    assert abs(buf.recency_weight[0].item() - 0.5) < 1e-6
    assert abs(buf.recency_weight[3 * B].item() - 0.25) < 1e-6
    assert abs(buf.recency_weight[2 * B].item() - 0.125) < 1e-6
    # Slot 0's 500.0 outlier at it=2 did NOT contaminate slot 3, 0, or 1!
    assert buf.raw_priority[B].item() < 10.0
    # k0_mass_fraction should be ~1 / (1 + 0.5 + 0.25 + 0.125) = 0.5333 when uniform priorities
    k0_frac = buf.k0_mass_fraction().item()
    assert 0.45 < k0_frac < 0.65

    # Updating row in age-3 slot scales eff_priority strictly by recency_weight=0.125
    buf.update_priorities(torch.tensor([2 * B + 5], device=device), torch.tensor([16.0], device=device))
    assert abs(buf.raw_priority[2 * B + 5].item() - 16.0) < 1e-6
    assert abs(buf.eff_priority[2 * B + 5].item() - 2.0) < 1e-6

    # history_span == 1 exact fresh reset parity
    buf1 = RecencyLAPBuffer(history_span=1, batch_size=B, history_decay=0.5, state_dim=obs_dim, action_dim=act_dim, device=device)
    for _ in range(3):
        f, t, tr = _dummy_rollout_fields(B, obs_dim, act_dim, device)
        buf1.add(f, t, tr)
        assert buf1.size == B and buf1.ptr == 0 and abs(buf1.k0_mass_fraction().item() - 1.0) < 1e-6


def test_compiled_start_of_segment_wraparound_2round_and_distill_guard_cuda():
    """Verify compiled (compile=True) block_size=16 critic, start-of-segment target_version across wraparound, 2-round Fisher, and distill guard."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    args = validate_args(
        Args(
            num_envs=16,
            num_steps=32,  # batch_size = 512
            history_span=3,
            history_decay=0.5,
            num_rounds=2,
            critic_updates_per_rollout=64,  # 32 per round
            critic_batch_size=32,
            critic_graph_block_size=16,
            target_update_samples=512,  # 16 steps per segment -> 2 segments per round
            actor_gradient_batch_size=256,
            actor_gradient_passes=2,
            actor_cg_iterations=10,
            actor_validation_samples=2,
            actor_validation_batch_size=512,
            zs_distill_steps=2,
            zs_distill_cg_iterations=5,
            zs_distill_max_kl=5.0,
            compile=True,
        )
    )
    agent = Agent(_DummyEnv(17, 6), args).to(device)
    buf = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, 17, 6, device)
    critic = HistoryCriticTrainer(agent, buf, args, device)
    actor = HistoryActorTrainer(agent, args, device)
    gen = torch.Generator(device=device).manual_seed(42)

    expected_tv = 0
    for it in range(5):  # exercises buffer wraparound across compiled graphs!
        fields, terms, truncs = _dummy_rollout_fields(args.batch_size, 17, 6, device)
        buf.add(fields, terms, truncs)
        # Round 1: 32 steps = 2 segments of 16 -> iter 0 fires 1 mid-segment refresh, iter>=1 fires start+mid = 2 refreshes
        m1 = critic.train_segment(32, refresh_policy=True)
        expected_tv += 1 if it == 0 else 2
        assert torch.isfinite(m1).all()
        assert critic.last_graph_launches == 2
        assert critic.target_version == expected_tv

        obs = fields["raw_observations"]
        nat = fields["native_actions"]
        with torch.no_grad():
            a0, b0 = (x.clone() for x in actor.policy_statistics(obs))
            lp0 = (torch.distributions.Beta(a0, b0, validate_args=False).log_prob(nat) - agent.log_action_scale).sum(-1)
        acc1 = actor.train_rollout(obs, nat, lp0, gen, critic_observations=obs, old_alpha=a0, old_beta=b0, encoder_version=critic.target_version)
        assert acc1 in (0, 1)
        assert actor.last_report["joint_kl"] <= args.actor_kl_target + 1e-6

        # Round 2: 32 steps -> start+mid = 2 refreshes, skips distill
        m2 = critic.train_segment(32, refresh_policy=True)
        expected_tv += 2
        assert torch.isfinite(m2).all()
        assert critic.target_version == expected_tv
        with torch.no_grad():
            a1, b1 = (x.clone() for x in actor.policy_statistics(obs))
            lp1 = (torch.distributions.Beta(a1, b1, validate_args=False).log_prob(nat) - agent.log_action_scale).sum(-1)
        acc2 = actor.train_rollout(
            obs, nat, lp1, gen, critic_observations=obs, old_alpha=a1, old_beta=b1, encoder_version=critic.target_version, skip_distill=True
        )
        assert acc2 in (0, 1)
        assert actor.last_report["joint_kl"] <= args.actor_kl_target + 1e-6

    # Verify _distill_switch guard (before > zs_distill_max_kl) cleanly restores actor, actor_encoder, and actor_zs!
    with torch.no_grad():
        saved_enc = [p.clone() for p in agent.actor_encoder.parameters()]
        saved_act = [p.clone() for p in agent.actor.parameters()]
        saved_zs = actor.actor_zs.clone()
        # Massively perturb fixed_encoder so raw switch KL >> zs_distill_max_kl (5.0)
        for p in agent.fixed_encoder.parameters():
            p.mul_(50.0).add_(10.0)
        actor.args.zs_distill_max_kl = 1e-6  # force immediate guard trigger
        for saved, p in zip(actor.behavior_weights, actor.parameters):
            saved.copy_(p)
        a_cur, b_cur = (x.clone() for x in actor._policy())
        before, after, steps, adopted = actor._distill_switch(a_cur, b_cur, 0.03)
        assert not adopted and steps == 0 and before == after
        for p, s in zip(agent.actor_encoder.parameters(), saved_enc):
            torch.testing.assert_close(p, s)
        for p, s in zip(agent.actor.parameters(), saved_act):
            torch.testing.assert_close(p, s)
        torch.testing.assert_close(actor.actor_zs, saved_zs)
