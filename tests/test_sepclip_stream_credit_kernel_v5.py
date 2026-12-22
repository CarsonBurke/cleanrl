"""Contract tests for SepClip Stream Credit Kernel v5; run through mlq. CUDA is required: absence fails, it does not skip."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_credit_kernel_v5 as trial
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_lambda_v4 as v4
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.cuda
D, A = 17, 6
DEVICE = "cuda"


@pytest.fixture(autouse=True)
def seeded():
    assert torch.cuda.is_available(), "these tests must really run on CUDA"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(5)


def spaces():
    return SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                           single_action_space=gym.spaces.Box(-1.0, 1.0, (A,)))


def built(module, dtype=torch.float64, **overrides):
    torch.manual_seed(1)
    agent = module.Agent(spaces()).to(DEVICE, dtype=dtype)
    agent.normalize_matrices()
    return agent, module.Args(compile=False, **overrides)


def transitions(count, dtype=torch.float64, done_at=(9, 17, 30, 41)):
    torch.manual_seed(11)
    return [SimpleNamespace(x_next=torch.randn(1, D, device=DEVICE, dtype=dtype),
                            x_transition=torch.randn(1, D, device=DEVICE, dtype=dtype),
                            native=torch.rand(1, A, device=DEVICE, dtype=dtype).clamp(1e-6, 1 - 1e-6),
                            reward=0.3 * torch.randn((), device=DEVICE, dtype=dtype),
                            terminated=torch.tensor(float(t == 17), device=DEVICE, dtype=dtype),
                            done=torch.tensor(float(t in done_at), device=DEVICE, dtype=dtype)) for t in range(count)]


def run(module, items, **overrides):
    agent, args = built(module, **overrides)
    learner = module.StreamLearner(agent, args)
    learner.begin(items[0].x_next)
    for item in items:
        learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done)
    return agent, learner


def test_fixed_prior_reproduces_the_exponential_trace_of_v4():
    items = transitions(60)
    a4, _ = run(v4, items)
    a5, learner = run(trial, items, kernel_mode="fixed")
    for (name, p4, _), (_, p5, _) in zip(a4.actor.blocks(), a5.actor.blocks()):
        assert torch.allclose(p4, p5, atol=1e-10, rtol=1e-10), name
    for p4, p5 in zip(a4.critic.parameters(), a5.critic.parameters()):
        assert torch.allclose(p4, p5, atol=1e-10, rtol=1e-10)


def test_learned_mode_runs_the_prior_until_warmup_then_departs():
    items = transitions(60)
    a4, _ = run(v4, items)
    a5, _ = run(trial, items, kernel_mode="learned", kernel_warmup_steps=1000)
    assert all(torch.allclose(p4, p5, atol=1e-10) for p4, p5 in zip(a4.actor.parameters(), a5.actor.parameters()))
    a6, learner = run(trial, items, kernel_mode="learned", kernel_warmup_steps=20, kernel_ema_log2=4)
    assert not all(torch.allclose(p4, p6, atol=1e-6) for p4, p6 in zip(a4.actor.parameters(), a6.actor.parameters()))
    assert torch.isfinite(learner.heads["actor"].weights).all()
    assert not torch.allclose(learner.heads["actor"].weights, learner.heads["actor"].prior.expand_as(learner.heads["actor"].weights))


def test_unit_index_covers_rows_and_joins_the_readout_bias_and_gain():
    agent, _ = built(trial)
    index, units = trial.unit_index(agent.actor)
    sizes = [p.numel() for _, p, _ in agent.actor.blocks()]
    assert index.numel() == sum(sizes)
    assert units == 43 * 4 + 64 * 2 + 2 * A
    parts = index.split(sizes)
    head_rows = parts[6].view(2 * A, 64)
    assert (head_rows == head_rows[:, :1]).all()
    assert torch.equal(parts[7].cpu(), head_rows[:, 0].cpu()) and torch.equal(parts[8].cpu(), head_rows[:, 0].cpu())
    assert torch.bincount(index).min() > 0


def test_spd_solve_matches_linalg():
    torch.manual_seed(3)
    x = torch.randn(50, 4, 7, dtype=torch.float64, device=DEVICE)
    matrix = x @ x.transpose(-1, -2) + 0.1 * torch.eye(4, dtype=torch.float64, device=DEVICE)
    rhs = torch.randn(50, 4, dtype=torch.float64, device=DEVICE)
    assert torch.allclose(trial.spd_solve(matrix, rhs), torch.linalg.solve(matrix, rhs), atol=1e-10)


def test_bases_statistics_and_parity_follow_a_hand_reference():
    """Replays the head on recorded gradients against an independent loop over the definitions."""
    items = transitions(45)
    agent, args = built(trial, kernel_mode="learned", kernel_warmup_steps=10 ** 9, kernel_ema_log2=4)
    learner = trial.StreamLearner(agent, args)
    head = learner.heads["actor"]
    learner.begin(items[0].x_next)
    rate = 2.0 ** -4
    history, parity = [], 0
    P = head.trace.numel()
    mu = torch.zeros(2, trial.NUM_BASES, P, dtype=torch.float64, device=DEVICE)
    target = torch.zeros(2, P, dtype=torch.float64, device=DEVICE)
    rbar = 0.0
    for item in items:
        delta = learner.td_error(item.x_transition, item.reward, item.terminated)
        gradient = head.flatten(learner.gradients(delta, item.native)["actor"])
        pd = head.process_delta(delta)["processed_delta"]
        history.append(gradient)
        stack = [gradient] + [sum(d ** (k - 1) * history[-1 - k] for k in range(1, len(history))) if len(history) > 1
                              else torch.zeros_like(gradient) for d in trial.BASIS_DECAYS]
        stack = torch.stack(stack)
        e_gamma = sum(trial.GAMMA ** k * history[-1 - k] for k in range(len(history)))
        mu[parity] += rate * (pd * stack - mu[parity])
        target[parity] += rate * ((item.reward - rbar) * e_gamma - target[parity])
        rbar += rate * (float(item.reward) - rbar)
        trace = stack[0] + trial.GAMMA_LAMBDA_PRIOR * stack[2]
        learner.step(item.x_next, item.x_transition, item.native, item.reward, item.terminated, item.done)
        assert torch.allclose(head.trace, trace * (1.0 - item.done), atol=1e-10)
        if item.done:
            history, parity = [], 1 - parity
    assert int(head.parity) == parity
    assert torch.allclose(head.mu, mu, atol=1e-10) and torch.allclose(head.target, target, atol=1e-10)


def test_captured_step_agrees_with_eager_in_fp64():
    items = transitions(40)
    results = []
    for mode in ("eager", "captured"):
        agent, args = built(trial, kernel_mode="learned", kernel_warmup_steps=15, kernel_ema_log2=4)
        learner = trial.StreamLearner(agent, args)
        runner = trial.StepRunner(learner, mode, 64)
        runner.begin(items[0].x_next.cpu().numpy())
        for item in items:
            runner.stage(item.x_next[0].cpu().numpy(), item.x_transition[0].cpu().numpy(), item.native[0].cpu().numpy(),
                         float(item.reward), float(item.terminated), float(item.done))
            runner.step()
        results.append([t.clone() for t in learner.state_tensors()])
    for left, right in zip(*results):
        assert torch.allclose(left.double(), right.double(), atol=1e-9, rtol=1e-9)


def test_kernel_metrics_are_finite_after_warmup():
    items = transitions(60)
    _, learner = run(trial, items, kernel_mode="learned", kernel_warmup_steps=20, kernel_ema_log2=4)
    named = trial.kernel_metrics(learner.heads["actor"])
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in named.values())
