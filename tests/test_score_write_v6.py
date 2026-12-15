"""Exact probability, causality, and blocked-credit checks for self-write v6."""
import itertools

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_score_write_v6 import (
    Agent, D, Draws, Host, block_scores, credit, read, substeps,
)
from cleanrl.shared.ppo_loop import compute_gae
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import make_beta_sampler

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def settle(rewards, va, vw, ga, gw, block):
    t, n = rewards.shape
    ea = torch.zeros_like(ga[0])
    ew = torch.zeros_like(ea)
    ev = torch.zeros_like(ea[:, :1])
    total = torch.zeros_like(ea)
    for i in range(0, t, block):
        j = min(t, i+block)
        tail = va[j] if j < t else torch.zeros_like(va[0])
        r, v, tail = substeps(rewards[i:j], va[i:j], vw[i:j], tail, j == t)
        zero = torch.zeros_like(r)
        adv, _ = compute_gae(r, v, zero, zero, zero, tail, 1., 1.)
        ea, ew, ev, a, w, _ = credit(ea, ew, ev, ga[i:j], gw[i:j], ga[i:j, :, 0], adv)
        total += a + w
    return total


def test_exhaustive_terminal_gradient():
    # Scalar W is the actor, the writer, and a deliberately bad baseline.
    # Two writes with action-dependent directions, three actions, all 32 paths.
    paths = torch.tensor(list(itertools.product((-1., 1.), repeat=5)), device="cuda", dtype=torch.double).T
    initial = torch.tensor(.31, device="cuda", dtype=torch.double, requires_grad=True)
    w = initial.expand(paths.size(1))
    prob = torch.ones_like(w)
    ga, gw, va, vw = [], [], [], []
    for i in range(3):
        a = paths[2*i]
        prob = prob * (a*w).sigmoid()
        ga.append(a * (-a*w).sigmoid())
        va.append(100*w**3)
        vw.append(-80*w*a)
        if i == 2:
            gw.append(torch.zeros_like(w))
            break
        sign = paths[2*i+1]
        z = (a*w).tanh()
        prob = prob * (sign*w*z).sigmoid()
        gw.append(sign * (-sign*w*z).sigmoid() * (z + w*a*(1-z.square())))
        w = w + .8*sign*a
    rewards = torch.zeros_like(torch.stack(va))
    rewards[-1] = (paths[0] == paths[-1]).double() + .3*paths[-1]
    exact, = torch.autograd.grad((prob*rewards[-1]).sum(), initial)
    estimates = settle(rewards, torch.stack(va), torch.stack(vw),
                       torch.stack(ga)[..., None, None], torch.stack(gw)[..., None, None], 2)
    got = (estimates.flatten() * prob.detach()).sum()
    torch.testing.assert_close(got, exact, rtol=1e-10, atol=1e-11)
    without_writes = (torch.stack(ga).sum(0)*prob*rewards[-1]).sum()
    assert (without_writes-exact).abs() > .01


def test_recorded_trajectory_score_and_credit():
    t, n = 15, 3
    agent = Agent(2).cuda().double()
    w0 = agent.matrix.weight
    x, event = torch.randn(2, t, n, D, device="cuda", dtype=w0.dtype)
    key = F.normalize(event, dim=-1)
    sign = torch.randn(t, n, len(w0), device="cuda", dtype=w0.dtype).sign()
    sign[-1] = 0
    sample = torch.rand(t, n, 2, device="cuda", dtype=w0.dtype)
    logs = torch.cat((sample.log(), torch.log1p(-sample)), -1)
    ga, gw, _, out, _, pre, _ = block_scores(w0.expand(n, -1, -1), x, event, key, logs, sign, x.roll(-1, 0), .008)
    rewards = torch.randn(t, n, device="cuda", dtype=w0.dtype)
    future = rewards.flip(0).cumsum(0).flip(0)
    w = w0.expand(n, -1, -1)
    objective = 0
    for i in range(t):
        _, outputs = read(w, x[i])
        a, b = (1+F.softplus(outputs[:, :-1])).chunk(2, -1)
        logp = Beta(a, b).log_prob(sample[i]).sum(-1)
        objective = objective + logp @ (future[i] - outputs[:, -1]).detach()
        if i+1 < t:
            z = (w[:, -D:] @ event[i, :, :, None]).tanh()
            logits = (w @ z).squeeze(-1)
            logp = F.logsigmoid(sign[i] * logits).sum(-1)
            objective = objective + logp @ (future[i+1] - pre[i]).detach()
            w = w + .008*sign[i, :, :, None]*key[i, :, None, :]
    ref, = torch.autograd.grad(objective, w0)
    for block in (1, 4, t):
        got = settle(rewards, out[..., -1], pre, ga, gw, block).sum(0)
        torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-10)
    assert not gw[-1].any()


def test_host_actual_signs_and_preclip_samples():
    agent = Agent(6).cuda()
    host = Host(agent, 4, 17, 1)
    draws = Draws(1)
    sample = make_beta_sampler(4, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
    rng = np.random.default_rng(2)
    tensors = []
    for i in range(32):
        out = host.act(rng.normal(size=(4, 17)).astype(np.float32))
        _, action = sample(np.ascontiguousarray(out[:, :-1]), draws)
        event, key, signs, logits = host.write(action, rng.normal(size=4), rng.normal(size=(4, 17)), .008, i<31)
        tensors.append((host.x.copy(), event, key, signs, logits, draws.log_sample, out))
    x, e, k, signs, logits, logs, out = [torch.as_tensor(np.stack(v), device="cuda", dtype=torch.float32)
                                          for v in zip(*tensors)]
    _, _, _, got, writer, _, _ = block_scores(agent.matrix.weight.expand(4, -1, -1), x, e, k, logs, signs, x, .008)
    torch.testing.assert_close(got, out)
    torch.testing.assert_close(writer, logits)
    assert torch.isfinite(logs).all()
    assert np.linalg.norm(host.offset[:, -D:]) > 0


def test_half_batch_advantages_cancel_other_half():
    from cleanrl.ppo_continuous_action_score_write_v6 import independent_advantages
    rewards, baseline = torch.randn(2, 64, 16, dtype=torch.double, device="cuda")
    peer = (rewards.sum(1, keepdim=True) - rewards) / 15
    result = independent_advantages(rewards - peer - baseline)
    residual = 16/15 * rewards - baseline
    for r, got in zip(residual.chunk(2, 1), result.chunk(2, 1)):
        expected = r - (r.sum(1, keepdim=True) - r) / 7
        torch.testing.assert_close(got, expected)


def test_terminal_settlement_long_after_misleading_value_predictions():
    length = 1024
    scores = torch.zeros(length, 2, 1, 1, dtype=torch.double, device="cuda")
    scores[0] = 1
    va, vw = torch.randn(2, length, 2, dtype=torch.double, device="cuda") * 1000
    vw[0] = 0
    va[1] = 1e5
    rewards = torch.zeros_like(va)
    rewards[0] = -100  # paid before the first write
    rewards[-1, 1] = 1
    actual = settle(rewards, va, vw, torch.zeros_like(scores), scores, 32)
    torch.testing.assert_close(actual.flatten(), rewards[-1], rtol=0, atol=1e-8)
