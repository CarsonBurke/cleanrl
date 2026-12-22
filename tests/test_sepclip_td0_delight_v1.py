import importlib
import types

import pytest
import torch
from torch.distributions import Beta

trainer = importlib.import_module("cleanrl.ppo_continuous_action_sepclip_td0_delight_v1")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class TinyAgent(torch.nn.Module):
    def __init__(self, obs_dim=5, act_dim=3):
        super().__init__()
        self.actor = torch.nn.Linear(obs_dim, 2 * act_dim)
        self.critic = torch.nn.Linear(obs_dim, 1)
        self.register_buffer("log_action_scale", torch.full((act_dim,), 2.0).log())

    def get_policy_and_value(self, x):
        alpha, beta = (torch.nn.functional.softplus(self.actor(x)) + 1.0).chunk(2, -1)
        return alpha, beta, self.critic(x)


def make_batch(agent, n=4096):
    torch.manual_seed(0)
    obs = torch.randn(n, 5, device="cuda")
    with torch.no_grad():
        alpha, beta, value = agent.get_policy_and_value(obs)
        native = Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
        logp = (Beta(alpha, beta).log_prob(native) - agent.log_action_scale).sum(-1)
    return dict(
        observations=obs, native_actions=native, old_logprobs=logp,
        advantages=torch.randn(n, device="cuda"), returns=torch.randn(n, device="cuda"),
        old_values=value.flatten(), ratio_low=torch.full((n,), 0.8, device="cuda"),
        ratio_high=torch.full((n,), 1.28, device="cuda"),
    ), alpha, beta, native


def actor_grad(agent, fields, gates, **flags):
    args = types.SimpleNamespace(
        delight_gate=True, gate_scope="mean", norm_adv=True, clip_vloss=False, ent_coef=0.0, vf_coef=0.0,
        clip_coef=0.2, clip_coef_upper=0.28,
    )
    vars(args).update(flags)
    agent.zero_grad()
    loss, _ = trainer.ppo_loss(agent, gates=gates, args=args, **fields)
    loss.backward()
    return torch.cat([p.grad.flatten() for p in agent.actor.parameters()])


def test_unit_mean_gate_is_plain_ppo_gradient():
    agent = TinyAgent().cuda()
    fields, *_ = make_batch(agent)
    ones = torch.ones_like(fields["advantages"])
    gated = actor_grad(agent, fields, ones)
    plain = actor_grad(agent, fields, ones, delight_gate=False)
    torch.testing.assert_close(gated, plain, rtol=1e-4, atol=1e-6)


def test_mean_gate_splits_location_and_concentration():
    agent = TinyAgent().cuda()
    fields, *_ = make_batch(agent)
    ones = torch.ones_like(fields["advantages"])
    location = actor_grad(agent, fields, ones) - actor_grad(agent, fields, torch.zeros_like(ones))
    half = actor_grad(agent, fields, 0.5 * ones)
    torch.testing.assert_close(half, actor_grad(agent, fields, ones) - 0.5 * location, rtol=1e-4, atol=1e-6)


def test_tail_surprisal_is_exponential_on_policy():
    agent = TinyAgent().cuda()
    _, alpha, beta, native = make_batch(agent, n=200_000 // 4)
    surprisal = trainer.beta_tail_surprisal(alpha, beta, native, 20.0)
    assert abs(surprisal.mean().item() - 1.0) < 0.1
    assert (surprisal >= 0).all()
