"""CUDA contracts for the sampled natural gradient and full-state trust test."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    Agent,
    actor_concentrations,
    beta_fisher_product,
)
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import (
    Args,
    StreamActor,
    validate_args,
)
from cleanrl.shared.q_sale_fast_actor import FastActor
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA contracts")


def actor(head, sample, dtype):
    configure_runtime(
        cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False
    )
    torch.manual_seed(1)
    env = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
        single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32),
    )
    args = validate_args(
        Args(
            num_steps=8,
            num_envs=16,
            actor_gradient_batch_size=64,
            actor_width=32,
            hidden_dim=64,
            zs_dim=64,
            beta_head=head,
            compile=False,
            actor_validation_samples=4,
            actor_validation_batch_size=77,
        )
    )
    args.fisher_batch_size = sample
    agent = Agent(env, args).to(device="cuda", dtype=dtype)
    torch.nn.init.normal_(agent.actor.head.weight, std=0.15)
    return FastActor(agent, args, torch.device("cuda"))


@pytest.mark.parametrize("head", ["mode_softplus", "softplus"])
@pytest.mark.parametrize("sample", [0, 51])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cached_metric_matches_beta_fisher_on_the_selected_rows(head, sample, dtype):
    fast = actor(head, sample, dtype)
    n = fast.args.batch_size
    obs = torch.randn(n, 17, dtype=dtype, device="cuda")
    actions = torch.full((n, 6), 0.5, dtype=dtype, device="cuda")
    vector = torch.randn_like(fast.cg_direction)
    for _ in range(2):
        rng = torch.cuda.get_rng_state()
        fast.load_rollout(obs, actions, actions[:, 0])
        assert torch.equal(torch.cuda.get_rng_state(), rng)
        idx = fast.fisher_indices.clone()
        assert idx.unique().numel() == (sample or n)
        with torch.no_grad():
            fast.agent.actor.head.bias.add_(0.2)
            fast._load_fisher_basis()
        assert torch.equal(idx, fast.fisher_indices)

        def concentrations(weights, obs=obs, idx=idx):
            return actor_concentrations(
                fast.agent.actor, weights, obs[idx], fast.actor_zs[idx]
            )

        expected = beta_fisher_product(
            concentrations,
            fast.base_weights,
            fast.aa[idx],
            fast.bb[idx],
            fast.cross[idx],
            vector,
        )
        actual = fast.fisher_product(vector)
        tolerance = 1e-11 if dtype == torch.float64 else 2e-5
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
        assert vector @ actual > 0
        obs = -obs


def test_cached_state_encoder_keeps_paired_q_gain_and_standard_error():
    fast = actor("mode_softplus", 17, torch.float32)
    baseline = StreamActor(fast.agent, fast.args, fast.device)
    fast.critic_observations.normal_()
    baseline.critic_observations.copy_(fast.critic_observations)
    alpha = 1.0 + torch.rand(fast.args.batch_size, 6, device="cuda")
    beta = 1.0 + torch.rand_like(alpha)
    inputs = (alpha, beta, alpha + 0.1, beta + 0.5, 1)
    torch.testing.assert_close(
        fast.expected_q_gain(*inputs),
        baseline.expected_q_gain(*inputs),
        rtol=5e-5,
        atol=1e-6,
    )


def test_fisher_sample_cannot_hide_a_kl_violation_on_other_rows():
    fast = actor("mode_softplus", 17, torch.float32)
    n = fast.args.batch_size
    obs = torch.randn(n, 17, device="cuda")
    actions = torch.full((n, 6), 0.5, device="cuda")
    fast.load_rollout(obs, actions, actions[:, 0])
    with torch.no_grad():
        alpha, beta = fast._policy()
        changed = torch.ones(n, device="cuda", dtype=torch.bool)
        changed[fast.fisher_indices] = False
        old_alpha = alpha.clone()
        old_alpha[changed] += 2.0
        kl = fast._candidate_kl(torch.zeros_like(fast.cg_direction), 0, old_alpha, beta)
    assert kl > fast.args.actor_kl_target
