"""qsd_peng_v9's targets: lambda = 0 is the base's target, lambda > 0 is the backward Peng Q(lambda) recursion along each
env's stored rows, and the captured refresh computes the same targets as the eager one."""
import pytest
import torch

import cleanrl.ppo_continuous_action_qsd_peng_v9 as v9
from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
SLOTS = 2


@pytest.fixture(scope="module")
def envs():
    configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
    env = v9.make_training_env(make_args(), "test_qsd_peng_v9")
    yield env
    env.close()


def make_args(**overrides):
    return v9._base_validate_args(v9.Args(**dict(
        env_id="HalfCheetah-v4", num_envs=16, total_timesteps=8000000, seed=1, env_threads=2, compile=False, actor_width=256,
        num_steps=512, history_span=8, history_decay=0.7071, critic_updates_per_rollout=2048,
    ) | overrides))


def make_trainer(envs, cls, **overrides):
    """A trainer over SLOTS stored rollouts of random transitions with some terminations and truncations."""
    args = make_args(**overrides)
    torch.manual_seed(3)
    agent = v9.FastEnsAgent(envs, args).to(DEVICE)
    s, d = agent.state_dim, agent.action_dim
    buffer = v9.RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, s, d, DEVICE)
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
    base = refresh(make_trainer(envs, v9.FastEnsCriticV1))
    assert torch.allclose(refresh(make_trainer(envs, v9.PengCritic, trace_lambda=0.0)), base, rtol=1e-5, atol=2e-3)


def test_targets_are_the_backward_recursion(envs):
    one_step = refresh(make_trainer(envs, v9.PengCritic, trace_lambda=0.0)).double().cpu()
    t = make_trainer(envs, v9.PengCritic, trace_lambda=0.9)
    got = refresh(t).double().cpu()
    data = t.buffer.data.double().cpu()
    column = lambda name: data[:, t.buffer.fields[name]]  # noqa: E731
    next_value = t.cached_next_value.double().cpu()
    want = one_step.clone()
    for i in reversed(range(len(got))):
        last_row = i % t.buffer.batch_size >= t.buffer.batch_size - 16
        if last_row or column("terminations")[i] or column("truncations")[i]:
            continue
        want[i] += 0.99 * 0.9 * (want[i + 16] - next_value[i])
    assert (want - one_step).abs().mean() > 0.1
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-2)


def test_one_step_target_bootstraps_from_the_cached_value(envs):
    t = make_trainer(envs, v9.PengCritic, trace_lambda=0.0)
    got, n = refresh(t), t.buffer.size
    want = t.cached_rew[:n, 0] + 0.99 * (1 - t.cached_term[:n, 0]) * t.cached_next_value[:n]
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-3)


def test_captured_refresh_matches_eager(envs):
    t = make_trainer(envs, v9.PengCritic, compile=True)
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
