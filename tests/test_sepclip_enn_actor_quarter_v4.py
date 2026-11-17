"""The actor-rate control preserves v3 and leaves critic updates unchanged."""
from dataclasses import asdict
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

from cleanrl import ppo_continuous_action_sepclip_enn_author_init_v3 as v3
from cleanrl import ppo_continuous_action_sepclip_enn_actor_quarter_v4 as v4

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def configure():
    v4.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(module):
    envs = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
                           single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32))
    torch.manual_seed(1)
    agent = module.Agent(envs).to(DEVICE)
    agent.initialize_matrices()
    return agent


def test_initialization_parameter_groups_and_schedule():
    reference, agent = make_agent(v3), make_agent(v4)
    for name, value in agent.state_dict().items():
        torch.testing.assert_close(value, reference.state_dict()[name], atol=0, rtol=0)
    reference_args, args = asdict(v3.Args()), asdict(v4.Args())
    reference_args.pop("exp_name")
    args.pop("exp_name")
    assert args.pop("actor_lr_scale") == 0.25
    assert args == reference_args
    configuration = v4.Args()
    optimizer = v4.make_optimizer(agent, configuration)
    flat = [p for group in optimizer.param_groups for p in group["params"]]
    assert [id(p) for p in flat] == [id(p) for p in agent.parameters()]
    assert len(set(id(p) for p in flat)) == len(flat)
    for fraction in (1., .5, 1 / 487):
        v4.set_learning_rates(optimizer, configuration, fraction)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(.0024 * fraction)
        assert optimizer.param_groups[1]["lr"] == pytest.approx(.0006 * fraction)
    for invalid in (0., -1., float("inf"), float("nan")):
        with pytest.raises(ValueError, match="actor_lr_scale"):
            v4.validate_args(v4.Args(actor_lr_scale=invalid))


@pytest.mark.parametrize("scale", [1., .25])
def test_fused_optimizer_parity_and_critic_independence(scale):
    reference, agent = make_agent(v3), make_agent(v4)
    args = v4.Args(actor_lr_scale=scale)
    reference_args = v3.Args()
    ref_optimizer = torch.optim.Adam(reference.parameters(), lr=.0024, eps=1e-5, fused=True)
    optimizer = v4.make_optimizer(agent, args)
    observations = torch.randn(64, 17, device=DEVICE)
    native = torch.rand(64, 6, device=DEVICE) * .98 + .01
    with torch.no_grad():
        alpha, beta, values = reference.get_policy_and_value(observations)
        logprob = reference.action_logprob(alpha, beta, native)
        advantages = torch.randn(64, device=DEVICE)
        returns = values.flatten() + advantages

    def reference_loss():
        return v3.ppo_loss(reference, observations, native, logprob, advantages, returns, values.flatten(), reference_args)[0]

    def candidate_loss():
        return v4.ppo_loss(agent, observations, native, logprob, advantages, returns, values.flatten(), args)[0]

    loss_models = [torch.compile(fn, fullgraph=True, mode="reduce-overhead")
                   for fn in (reference_loss, candidate_loss)]
    initial = {name: p.detach().clone() for name, p in reference.named_parameters()}
    for step in range(3):
        for model, opt, loss_model in zip((reference, agent), (ref_optimizer, optimizer), loss_models):
            torch.compiler.cudagraph_mark_step_begin()
            loss = loss_model()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for trunk in (model.actor, model.critic):
                nn.utils.clip_grad_norm_(trunk.parameters(), .5, foreach=True)
            opt.step()
            model.normalize_matrices()
        ref_named, named = dict(reference.named_parameters()), dict(agent.named_parameters())
        for name, p in named.items():
            if name.startswith("critic.") or scale == 1:
                torch.testing.assert_close(p, ref_named[name], atol=0, rtol=0)
                for state_name, value in optimizer.state[p].items():
                    torch.testing.assert_close(value, ref_optimizer.state[ref_named[name]][state_name], atol=0, rtol=0)
            elif step == 0 and name.endswith("projection.weight"):
                full = ref_named[name].detach() - initial[name]
                quarter = p.detach() - initial[name]
                assert float(quarter.norm() / full.norm()) == pytest.approx(.25, abs=.002)
