"""CUDA contracts for the imagined-action control variate (v3); run through mlq."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Beta

from cleanrl.lejepa import ppo_continuous_action_sepclip_jepa_qprop_v3 as qp
from cleanrl.shared.runtime import configure_runtime

T, N, OBS, ACT = 8, 4, 17, 6


@pytest.fixture(autouse=True)
def cuda_runtime():
    assert torch.cuda.is_available(), "Run CUDA contracts through mlq"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make(**overrides):
    args = qp.Args(sigreg_rows=64, sigreg_proj=32, emb_dim=8, jepa_hidden=32, **overrides)
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (OBS,), dtype=np.float32),
        single_action_space=gym.spaces.Box(-1.0, 1.0, (ACT,), dtype=np.float32),
    )
    agent = qp.Agent(envs, args).cuda()
    # AdaLN-zero starts action-blind; give the action pathway weight so Q depends on a.
    with torch.no_grad():
        for block in agent.jepa.blocks:
            block.modulation[-1].weight.normal_(0, 0.5)
    return agent, args


def model_q_env(agent, obs, native):
    with torch.no_grad():
        return agent.model_q(agent.jepa.encoder(obs), agent.physical(native))


@pytest.mark.parametrize("q_model", ["direct", "composed"])
def test_combined_estimator_matches_plain_policy_gradient(q_model):
    """E[residual score] + E[imagined score] == E[A score] at the rollout policy."""
    agent, args = make(q_model=q_model, cv_samples=8)
    # Trainer-scale shapes: K x B x hidden stays far below the ~2 GiB GEMM output
    # size at which this ROCm stack returns wrong results.
    obs = torch.randn(1, OBS, device="cuda").expand(16_384, -1)
    with torch.no_grad():
        alpha, beta = agent.policy_params(obs)
    native = Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
    q = model_q_env(agent, obs, native)
    advantages = 5.0 * (q - q.mean()) / q.std() + torch.randn_like(q)
    a_n, residual, imagined, _, imagined_adv, stats = qp.control_variate(
        agent, obs, native, alpha, beta, advantages, args.cv_samples)
    assert stats[1] > 0.6  # planted advantage is mostly model-explained (K=8 baseline noise)

    def actor_grad(objective):
        return torch.cat([g.flatten() for g in torch.autograd.grad(objective, agent.actor.parameters())])

    a, b = agent.policy_params(obs)
    dist = Beta(a, b)
    logp = dist.log_prob(native).sum(-1)
    plain = actor_grad((a_n * logp).mean())
    a, b = agent.policy_params(obs)
    dist = Beta(a, b)
    combined = actor_grad((residual * dist.log_prob(native).sum(-1)).mean()
                          + (imagined_adv * dist.log_prob(imagined).sum(-1)).mean())
    assert (combined - plain).norm() < 0.15 * plain.norm()


def loss_inputs(agent, args):
    obs_seq = torch.randn(T + 1, N, OBS, device="cuda")
    valid = torch.ones(T, N, device="cuda")
    valid[T - 1, 2] = 0.0
    obs = obs_seq[:-1].flatten(0, 1)
    with torch.no_grad():
        alpha, beta, value = agent.get_policy_and_value(obs)
    native = Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
    logprobs = agent.action_logprob(alpha, beta, native)
    adv = torch.randn(T * N, device="cuda")
    a_n, residual, imagined, imagined_logprob, imagined_adv, _ = qp.control_variate(
        agent, obs, native, alpha, beta, adv, args.cv_samples)
    returns = value.flatten() + 1.0
    idx = torch.randperm(T * N, device="cuda")
    return (obs_seq, valid, agent.physical(native), torch.randn(T * N, device="cuda"),
            torch.zeros(T * N, device="cuda"), a_n, returns, idx, native[idx], logprobs[idx],
            residual[idx], imagined[:, idx], imagined_logprob[:, idx], imagined_adv[:, idx],
            returns[idx], value.flatten()[idx])


def test_compiled_fullgraph_loss_runs_and_matches_eager():
    agent, args = make()
    inputs = loss_inputs(agent, args)
    args.sigreg_coef = 0.0  # SIGReg resamples its projections per call
    eager_loss, eager_metrics = qp.ppo_loss(agent, *inputs, args)
    compiled = torch.compile(lambda *t: qp.ppo_loss(agent, *t, args), fullgraph=True)
    for _ in range(2):
        loss, metrics = compiled(*inputs)
    torch.testing.assert_close(loss, eager_loss, rtol=1e-4, atol=1e-5)
    assert torch.isfinite(metrics).all()


def test_prediction_pairs_are_one_step_and_masked():
    agent, args = make()
    inputs = loss_inputs(agent, args)
    obs_seq, valid, actions = inputs[:3]
    with torch.no_grad():
        z = agent.jepa.encoder(obs_seq.flatten(0, 1)).view(T + 1, N, -1)
        pred = agent.jepa.predict(z[:-1].flatten(0, 1), actions)[0].view(T, N, -1)
        expected = ((pred - z[1:]).square().mean(-1) * valid).sum() / valid.sum()
        _, metrics = qp.ppo_loss(agent, *inputs, args)
    torch.testing.assert_close(metrics[6], expected)


def test_model_objective_trains_model_not_actor_or_critic():
    agent, args = make()
    inputs = list(loss_inputs(agent, args))
    inputs[10] = torch.zeros_like(inputs[10])  # residual advantages
    inputs[13] = torch.zeros_like(inputs[13])  # imagined advantages
    args.vf_coef = 0.0
    loss, _ = qp.ppo_loss(agent, *inputs, args)
    loss.backward()
    assert agent.jepa.encoder[0].weight.grad.abs().sum() > 0
    assert agent.jepa.heads.weight.grad.abs().sum() > 0
    assert agent.jepa.value_head[0].weight.grad.abs().sum() > 0
    for p in list(agent.actor.parameters()) + list(agent.critic.parameters()):
        assert p.grad is None or p.grad.abs().sum() == 0
