"""CUDA contracts for the SepClip JEPA belief critic; run through mlq."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.lejepa import ppo_continuous_action_sepclip_jepa_critic_v1 as jc
from cleanrl.shared.runtime import configure_runtime

T, N, OBS, ACT = 8, 4, 17, 6


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "Run CUDA contracts through mlq"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make(cond="none", attach=False, sigreg_coef=0.09):
    args = jc.Args(predictor_cond=cond, attach=attach, sigreg_coef=sigreg_coef,
                   sigreg_rows=64, sigreg_proj=32, emb_dim=8, jepa_hidden=32)
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (OBS,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1.0, 1.0, (ACT,), dtype=np.float32),
    )
    return jc.Agent(envs, args).cuda(), args


def loss_inputs(agent):
    obs_seq = torch.randn(T + 1, N, OBS, device="cuda")
    valid = torch.ones(T, N, device="cuda")
    valid[3, 1] = 0.0
    native = torch.rand(T * N, ACT, device="cuda") * 0.8 + 0.1
    with torch.no_grad():
        values, logprobs, cond = (lambda a, b, v, c: (v.flatten(), agent.action_logprob(a, b, native), c))(
            *agent.get_policy_and_value(obs_seq[:-1].flatten(0, 1)))
    indices = torch.randperm(T * N, device="cuda")
    return (obs_seq, valid, cond, indices, native[indices], logprobs[indices],
            torch.randn(T * N, device="cuda"), values[indices] + 1.0, values[indices])


def jepa_grads(agent, args, inputs, vf_coef):
    args.vf_coef = vf_coef
    agent.zero_grad(set_to_none=True)
    jc.ppo_loss(agent, *inputs, args)[0].backward()
    return [p.grad.clone() for p in agent.jepa.parameters()]


def value_reaches_jepa(cond, attach):
    agent, args = make(cond, attach=attach, sigreg_coef=0.0)
    inputs = loss_inputs(agent)
    without, with_value = jepa_grads(agent, args, inputs, 0.0), jepa_grads(agent, args, inputs, 1.0)
    return any(not torch.equal(a, b) for a, b in zip(without, with_value))


@pytest.mark.parametrize("cond", ["none", "concat", "adaln"])
def test_detached_value_loss_does_not_reach_jepa(cond):
    assert not value_reaches_jepa(cond, attach=False)


@pytest.mark.parametrize("cond", ["none", "adaln"])
def test_attached_value_loss_reaches_jepa(cond):
    assert value_reaches_jepa(cond, attach=True)


def test_jepa_never_trains_actor():
    agent, _ = make("concat", attach=True)
    obs = torch.randn(T * N, OBS, device="cuda")
    alpha, beta, value, cond = agent.get_policy_and_value(obs)
    assert not cond.requires_grad
    z = agent.jepa.encoder(obs)
    (agent.jepa.predict(z, cond).square().mean() + agent.sigreg(z) + value.sum()).backward()
    assert all(p.grad is None for p in agent.actor.parameters())


def test_prediction_pairs_are_one_step_and_masked():
    agent, args = make()
    obs_seq, valid, cond = loss_inputs(agent)[:3]
    with torch.no_grad():
        z = agent.jepa.encoder(obs_seq.flatten(0, 1)).view(T + 1, N, -1)
        pred = agent.jepa.predict(z[:-1].flatten(0, 1), cond).view(T, N, -1)
        err = (pred - z[1:]).square().mean(-1)
        expected = (err * valid).sum() / valid.sum()
        _, metrics = jc.ppo_loss(agent, *loss_inputs_with(agent, obs_seq, valid, cond), args)
    torch.testing.assert_close(metrics[6], expected)


def loss_inputs_with(agent, obs_seq, valid, cond):
    rest = loss_inputs(agent)[3:]
    return (obs_seq, valid, cond) + rest


def test_adaln_starts_as_unconditioned_blocks():
    agent, _ = make("adaln")
    z = torch.randn(16, 8, device="cuda")
    c1, c2 = torch.randn(16, 2 * ACT, device="cuda"), torch.randn(16, 2 * ACT, device="cuda")
    torch.testing.assert_close(agent.jepa.predict(z, c1), agent.jepa.predict(z, c2))


def test_sigreg_separates_gaussian_from_collapse():
    sig = jc.SIGReg(rows=4096, num_proj=256, ref_n=256).cuda()
    gaussian = sig(torch.randn(16384, 32, device="cuda"))
    collapsed = sig(0.1 * torch.randn(16384, 32, device="cuda"))
    assert gaussian < 0.5 < collapsed


def test_policy_condition_is_zero_for_uniform_beta():
    ones = torch.ones(3, ACT, device="cuda")
    torch.testing.assert_close(jc.Agent.policy_condition(ones, ones), torch.zeros(3, 2 * ACT, device="cuda"))
