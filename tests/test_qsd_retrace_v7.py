"""qsd_retrace_v7's targets: lambda = 0 is the base's target, lambda > 0 is the backward Retrace recursion along each
env's stored rows, and the captured refresh computes the same targets as the eager one."""
import pytest
import torch

import cleanrl.ppo_continuous_action_qsd_retrace_v7 as v7
from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
SLOTS = 2


@pytest.fixture(scope="module")
def envs():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    env = v7.make_training_env(make_args(), "test_qsd_retrace_v7")
    yield env
    env.close()


def make_args(**overrides):
    return v7._base_validate_args(v7.Args(**dict(
        env_id="HalfCheetah-v4", num_envs=16, total_timesteps=8000000, seed=1, env_threads=2, compile=False, actor_width=256,
        num_steps=512, history_span=8, history_decay=0.7071, critic_updates_per_rollout=2048,
    ) | overrides))


def make_trainer(envs, cls, **overrides):
    """A trainer over SLOTS stored rollouts of random transitions with some terminations and truncations."""
    args = make_args(**overrides)
    torch.manual_seed(3)
    agent = v7.FastEnsAgent(envs, args).to(DEVICE)
    s, d = agent.state_dim, agent.action_dim
    buffer = v7.RetraceBuffer(args.history_span, args.batch_size, args.history_decay, s, d, DEVICE)
    for _ in range(SLOTS):
        lead = (args.num_steps, args.num_envs)
        rand = lambda n: torch.rand(*lead, n, device=DEVICE)  # noqa: E731
        fields = dict(
            raw_observations=rand(s), raw_next=rand(s), raw_rewards=3 * rand(1), native_actions=0.05 + 0.9 * rand(d),
            env_ids=torch.arange(args.num_envs, device=DEVICE).float().expand(lead).unsqueeze(-1),
            behavior_alpha=1 + rand(d), behavior_beta=1 + rand(d),
        )
        buffer.add(fields, (rand(1) < 0.01).float().squeeze(-1), (rand(1) < 0.01).float().squeeze(-1))
    trainer = cls(agent, buffer, args, DEVICE)
    trainer.min_target.fill_(-1e6)
    trainer.max_target.fill_(1e6)
    trainer.pess_beta.fill_(0.05)
    trainer.pess_gate.fill_(1.0)
    return trainer


def refresh(trainer):
    torch.manual_seed(11)
    trainer.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
    return trainer.cached_targets[: trainer.buffer.size].clone()


def test_lambda_zero_is_the_base_target(envs):
    base = refresh(make_trainer(envs, v7.FastEnsCriticV1))
    assert torch.allclose(refresh(make_trainer(envs, v7.RetraceCritic, retrace_lambda=0.0)), base, rtol=1e-5, atol=2e-3)


def test_targets_are_the_backward_recursion(envs):
    one_step = refresh(make_trainer(envs, v7.RetraceCritic, retrace_lambda=0.0)).double().cpu()
    t = make_trainer(envs, v7.RetraceCritic, retrace_lambda=0.9)
    got = refresh(t).double().cpu()
    data = t.buffer.data.double().cpu()
    column = lambda name: data[:, t.buffer.fields[name]]  # noqa: E731
    pi = torch.distributions.Beta(t.cached_alpha.double().cpu()[: len(got)], t.cached_beta.double().cpu()[: len(got)], validate_args=False)
    mu_logprob, next_q = t.buffer.behavior_logprob.double().cpu(), t.cached_next_q.double().cpu()
    want = one_step.clone()
    for i in reversed(range(len(got))):
        last_row = i % t.buffer.batch_size >= t.buffer.batch_size - 16
        if last_row or column("terminations")[i] or column("truncations")[i]:
            continue
        action = column("native_actions")[i + 16]
        ratio = (pi.__class__(pi.concentration1[i], pi.concentration0[i]).log_prob(action).sum() - mu_logprob[i + 16]).exp().clamp(max=1.0)
        want[i] += 0.99 * 0.9 * ratio * (want[i + 16] - next_q[i])
    assert (want - one_step).abs().mean() > 0.1
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-2)


def test_next_q_is_the_target_critic_at_the_stored_action(envs):
    t = make_trainer(envs, v7.RetraceCritic)
    refresh(t)
    data, fields, rows = t.buffer.data, t.buffer.fields, torch.arange(1000, device=DEVICE)
    _, _, next_obs, _, _ = v7.normalize_rows(data[rows], fields, t.obs_means, t.obs_scales, t.reward_scales)
    action = 2 * data[rows + 16][:, fields["native_actions"]] - 1
    critic, encoder = t.agent.critic_target, t.agent.fixed_encoder_target
    _, *terms = v7_terms(encoder, critic, next_obs)
    q = v7.eval_heads_from_terms(encoder, critic, action[None], *terms, state_dim=t.s_dim, zs_dim=t.z_dim, dtype=torch.float32)[0]
    q = q + critic.prior_scale() * critic.prior(next_obs[None], action[None])[0]
    want = q.mean(-1) - 0.05 * q.std(-1)
    assert (t.cached_next_q[rows] - want).abs().max() < 0.02 * want.std() + 0.02


def v7_terms(encoder, critic, obs):
    from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import precompute_ensemble_state_terms

    return precompute_ensemble_state_terms(encoder, critic, obs, dtype=torch.float32)


def test_captured_refresh_matches_eager(envs):
    t = make_trainer(envs, v7.RetraceCritic, compile=True)
    refresh(t)
    t.cached_alpha.mul_(1e8)  # near-deterministic draws, so replay and eager see the same next actions
    t.cached_beta.mul_(1e8)
    with torch.no_grad():
        for p in t.agent.critic_target.parameters():
            p.add_(0.01 * torch.randn_like(p))
    t.target_version += 1
    t.refresh_feature_cache(refresh_policy=False, refresh_norm=False)
    assert t._refresh_graph is not None
    replayed = t.cached_targets[: t.buffer.size].clone()
    t._refresh_body(refresh_policy=False, refresh_norm=False, need_features=True)
    assert torch.allclose(replayed, t.cached_targets[: t.buffer.size], rtol=1e-3, atol=2e-2)
