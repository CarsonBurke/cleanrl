"""Verify the VJP across the actual in-place execution of an optimizer write."""

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
import torch.nn.functional as F

from cleanrl.ppo_continuous_action_lifetime_writer_v3 import Agent, Args, LifetimeWriter, write_group
from cleanrl.shared.runtime import configure_runtime


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_held_out_gradient_matches_attached_forward():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    env = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1, 1, (2,)),
        single_observation_space=gym.spaces.Box(-10, 10, (5,)),
    )
    agent = Agent(env).cuda()
    agent.normalize_matrices()
    writer = LifetimeWriter(agent, Args(), "cuda")
    optimizer = torch.optim.Adam(agent.parameters(), lr=0.002, fused=True)
    before = writer.snapshot()
    for p in agent.parameters():
        p.grad = torch.randn_like(p)
    optimizer.step()
    agent.normalize_matrices()
    proposals = writer.snapshot()
    moments = [
        [writer.flatten(optimizer.state[p][key] for p in group) for key in ("exp_avg", "exp_avg_sq")]
        for group in writer.groups
    ]
    zero = torch.zeros(6, device="cuda")
    writer.step(before, optimizer, zero[0], zero[0], zero)
    features, latent, written = writer.pending
    names = {p: name for name, p in agent.named_parameters()}
    replay = latent.detach().requires_grad_()
    weights = {}
    for i, group in enumerate(writer.groups):
        flat, _ = write_group(before[i], proposals[i], *moments[i], replay[i].tanh())
        for p, w in zip(group, writer.normalized(group, flat)):
            weights[names[p]] = w
            torch.testing.assert_close(p, w)
    state = torch.randn(64, 5, device="cuda")

    def objective(model, x):
        params = {key.split(".", 1)[1]: val for key, val in weights.items() if key.startswith(model + ".")}
        return torch.func.functional_call(getattr(agent, model), params, (x,)).square().mean()

    expected, = torch.autograd.grad(objective("actor", state) + objective("critic", state), replay)

    def loss(x):
        return agent.actor(x).square().mean() + agent.critic(x).square().mean(), None

    writer.verify(loss, {"x": state})
    assert writer.pending is None
    assert expected[:, :2].norm() > 0
    assert not expected[:, 2:].any()
    torch.testing.assert_close(writer.local_gradient, features.T @ F.normalize(expected, dim=1), atol=1e-5, rtol=1e-4)
