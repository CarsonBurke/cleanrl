"""CUDA contracts for v2's next-step policy forecast; run through mlq."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.lejepa import ppo_continuous_action_sepclip_jepa_critic_v2 as jc
from cleanrl.shared.runtime import configure_runtime

T, N, OBS, ACT = 8, 4, 17, 6


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "Run CUDA contracts through mlq"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make(cond="none", attach=True, sigreg_coef=0.09, policy_pred_coef=1.0):
    args = jc.Args(predictor_cond=cond, attach=attach, sigreg_coef=sigreg_coef,
                   policy_pred_coef=policy_pred_coef, sigreg_rows=64, sigreg_proj=32,
                   emb_dim=8, jepa_hidden=32)
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (OBS,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1.0, 1.0, (ACT,), dtype=np.float32),
    )
    return jc.Agent(envs, args).cuda(), args


def inputs(agent):
    obs_seq = torch.randn(T + 1, N, OBS, device="cuda")
    valid = torch.ones(T, N, device="cuda")
    valid[T - 1, 2] = 0.0
    native = torch.rand(T * N, ACT, device="cuda") * 0.8 + 0.1
    with torch.no_grad():
        alpha, beta, value, cond = agent.get_policy_and_value(obs_seq[:-1].flatten(0, 1))
        logprobs = agent.action_logprob(alpha, beta, native)
        next_cond = torch.cat((cond[N:], agent.condition(obs_seq[-1])))
    indices = torch.randperm(T * N, device="cuda")
    v = value.flatten()
    return (obs_seq, valid, cond, next_cond, indices, native[indices], logprobs[indices],
            torch.randn(T * N, device="cuda"), v[indices] + 1.0, v[indices])


def test_next_cond_is_policy_at_next_observation():
    agent, _ = make()
    obs_seq, _, cond, next_cond = inputs(agent)[:4]
    with torch.no_grad():
        expected = agent.condition(obs_seq[1:].flatten(0, 1))
    torch.testing.assert_close(next_cond, expected)


def test_policy_forecast_metric_matches_masked_mse():
    agent, args = make()
    batch = inputs(agent)
    obs_seq, valid, cond, next_cond = batch[:4]
    with torch.no_grad():
        z = agent.jepa.encoder(obs_seq.flatten(0, 1))
        _, policy_pred = agent.jepa.predict(z[: T * N], cond)
        err = (policy_pred - next_cond).square().mean(-1) * valid.flatten()
        _, metrics = jc.ppo_loss(agent, *batch, args)
    torch.testing.assert_close(metrics[11], err.sum() / valid.sum())


def test_policy_forecast_trains_shared_trunk():
    agent, args = make(sigreg_coef=0.0)
    args.vf_coef = 0.0
    batch = inputs(agent)
    loss, _ = jc.ppo_loss(agent, *batch, args)
    agent.zero_grad(set_to_none=True)
    loss.backward()
    assert agent.jepa.policy_out.weight.grad.abs().sum() > 0
    trunk = agent.jepa.input_proj.weight.grad.clone()
    agent.zero_grad(set_to_none=True)
    args.policy_pred_coef = 0.0
    jc.ppo_loss(agent, *batch, args)[0].backward()
    assert agent.jepa.policy_out.weight.grad is None or agent.jepa.policy_out.weight.grad.abs().sum() == 0
    assert not torch.equal(trunk, agent.jepa.input_proj.weight.grad)
