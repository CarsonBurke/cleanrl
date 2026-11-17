"""The bandwidth ablation preserves startup and only releases input row norms."""

from dataclasses import asdict
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl import ppo_continuous_action_sepclip_enn_dct_v1 as v1
from cleanrl import ppo_continuous_action_sepclip_enn_free_bandwidth_v2 as v2

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def configure():
    v2.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(module):
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32),
    )
    torch.manual_seed(1)
    return module.Agent(envs).to(DEVICE)


def test_compiled_startup_matches_v1():
    reference, agent = make_agent(v1), make_agent(v2)
    reference_init = torch.compile(reference.normalize_matrices, fullgraph=True,
                                   options={"triton.cudagraphs": False})
    candidate_init = torch.compile(agent.initialize_matrices, fullgraph=True,
                                   options={"triton.cudagraphs": False})
    reference_init()
    candidate_init()
    for name, value in agent.state_dict().items():
        torch.testing.assert_close(value, reference.state_dict()[name], atol=0, rtol=0)
    observations = torch.randn(32, 17, device=DEVICE)
    torch.testing.assert_close(agent.actor(observations), reference.actor(observations), atol=0, rtol=0)
    reference_args, args = asdict(v1.Args()), asdict(v2.Args())
    reference_args.pop("exp_name")
    args.pop("exp_name")
    assert args == reference_args


def test_retraction_preserves_arbitrary_bandwidth_biases_and_coefficients():
    agent = make_agent(v2)
    agent.initialize_matrices()
    with torch.no_grad():
        for trunk in (agent.actor, agent.critic):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                branch.projection.weight.mul_(torch.linspace(0.2, 2.0, branch.hidden_dim, device=DEVICE)[:, None])
                branch.down.weight.mul_(2.0)
                branch.activation.coefficients.normal_()
                branch.projection.bias.normal_()
    preserved = {name: p.clone() for name, p in agent.named_parameters()
                 if "projection" in name or "coefficients" in name}
    retract = torch.compile(agent.normalize_matrices, fullgraph=True,
                            options={"triton.cudagraphs": False})
    retract()
    for name, p in agent.named_parameters():
        if name in preserved:
            torch.testing.assert_close(p, preserved[name], atol=0, rtol=0)
    for trunk in (agent.actor, agent.critic):
        for stage in (trunk.first, trunk.second):
            norms = stage[0].down.weight.norm(dim=0)
            torch.testing.assert_close(norms, torch.ones_like(norms))
        norms = trunk.head[0].weight.norm(dim=1)
        torch.testing.assert_close(norms, torch.ones_like(norms))


def test_compiled_ppo_learns_bandwidth_and_host_refresh_preserves_it():
    agent = make_agent(v2)
    agent.initialize_matrices()
    optimizer = torch.optim.Adam(agent.parameters(), lr=0.0024, eps=1e-5, fused=True)
    args = v2.Args()
    observations = torch.randn(64, 17, device=DEVICE)
    actions = torch.rand(64, 6, device=DEVICE) * 0.98 + 0.01
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations)
        old_logprobs = agent.action_logprob(alpha, beta, actions)
        values = values.flatten()
        advantages = torch.randn_like(values)
        returns = values + advantages

    def loss_fn():
        return v2.ppo_loss(agent, observations, actions, old_logprobs, advantages, returns, values, args)[0]

    compiled_loss = torch.compile(loss_fn, fullgraph=True, mode="reduce-overhead")
    loss = compiled_loss()
    loss.backward()
    for trunk in (agent.actor, agent.critic):
        torch.nn.utils.clip_grad_norm_(trunk.parameters(), args.max_grad_norm, foreach=True)
    optimizer.step()
    projections = {name: p.clone() for name, p in agent.named_parameters() if "projection.weight" in name}
    agent.normalize_matrices()
    for name, value in projections.items():
        torch.testing.assert_close(dict(agent.named_parameters())[name], value, atol=0, rtol=0)
        assert (value.norm(dim=1) - 1).abs().max() > 1e-5
    mirror = v2.ResidualHostMirror(agent.actor, 16)
    host_obs = observations[:16].cpu().numpy().copy()
    with torch.no_grad():
        expected = agent.actor(observations[:16]).cpu().numpy()
    np.testing.assert_allclose(mirror(host_obs), expected, atol=1e-5, rtol=1e-4)
    diagnostics = v2.enn_diagnostics(agent, observations)
    assert all(torch.isfinite(value) for value in diagnostics.values())
