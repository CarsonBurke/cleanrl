"""Unit test for Adaptive Polyak-tau zs_distill in q_sale_hist_v2."""
import gymnasium as gym
import numpy as np
import torch

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import Agent
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import (
    Args,
    PolyakDistillActorTrainer,
    validate_args,
)


class _DummyEnv:
    def __init__(self, obs_dim=17, act_dim=6):
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)


def test_polyak_tau_distill_prevents_absorbing_lockout_cuda():
    """Verify Polyak-tau falls back smoothly to tau < 1.0 when tau=1.0 exceeds distill_budget, advancing actor_encoder cleanly."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    args = validate_args(
        Args(
            num_envs=16,
            num_steps=32,
            actor_gradient_batch_size=256,
            actor_gradient_passes=1,
            actor_cg_iterations=10,
            actor_validation_samples=2,
            actor_validation_batch_size=512,
            zs_distill_steps=2,
            zs_distill_cg_iterations=5,
            zs_distill_budget=0.008,
            zs_polyak_taus=True,
            compile=False,
        )
    )
    agent = Agent(_DummyEnv(17, 6), args).to(device)
    actor = PolyakDistillActorTrainer(agent, args, device)
    obs = torch.randn(args.batch_size, 17, device=device)
    nat = torch.rand(args.batch_size, 6, device=device).clamp(0.05, 0.95)
    with torch.no_grad():
        # Give actor head non-zero weights so shifting zs actually shifts policy KL!
        for p in agent.actor.parameters():
            p.add_(0.2 * torch.randn_like(p))
        a0, b0 = (x.clone() for x in agent.policy(obs))
        lp0 = (torch.distributions.Beta(a0, b0, validate_args=False).log_prob(nat) - agent.log_action_scale).sum(-1)
    actor.load_rollout(obs, nat, lp0, obs)
    actor.capture()
    with torch.no_grad():
        for saved, p in zip(actor.behavior_weights, actor.parameters):
            saved.copy_(p)
        old_enc = [p.clone() for p in agent.actor_encoder.parameters()]
        # Perturb fixed_encoder so tau=1.0 exceeds 0.008 distill_budget (~0.5 KL), while smaller Polyak tau fits cleanly!
        for p in agent.fixed_encoder.parameters():
            p.add_(0.02 * torch.randn_like(p))
        before, after, steps, adopted = actor._distill_switch(a0, b0, 0.03)
        assert adopted, f"expected Polyak-tau adoption, got before={before}, after={after}"
        assert after <= args.zs_distill_budget + 1e-6
        assert actor._last_distill_tau in (1.0, 0.5, 0.25, 0.125, 0.0625)
        # Verify actor_encoder genuinely advanced toward fixed_encoder!
        dist_before = sum((o - n).pow(2).sum().item() for o, n in zip(old_enc, agent.fixed_encoder.parameters()))
        dist_after = sum((c - n).pow(2).sum().item() for c, n in zip(agent.actor_encoder.parameters(), agent.fixed_encoder.parameters()))
        assert dist_after < dist_before
