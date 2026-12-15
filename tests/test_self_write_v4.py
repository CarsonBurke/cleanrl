"""Direct write, replay, Bellman and differentiation contracts for v4 and v5."""
import numpy as np
import pytest
import torch

import cleanrl.ppo_continuous_action_self_write_v4 as v4
import cleanrl.ppo_continuous_action_self_write_innovation_v5 as v5
from cleanrl.shared.ppo_loop import compute_gae
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


@pytest.fixture(params=[v4, v5], ids=["v4", "v5"])
def model(request):
    return request.param


def test_single_matrix_writes_its_own_rule(model):
    Agent, D, delta, read = model.Agent, model.D, model.delta, model.read
    agent = Agent(6).cuda()
    assert list(agent.named_parameters())[0][0] == "matrix.weight"
    assert len(list(agent.parameters())) == 1
    w = agent.matrix.weight[None]
    x, y = torch.randn(2, 1, D, device="cuda")
    change = delta(w, x, y)
    updated = w + change
    for part in (change[:, :-D-14], change[:, -D-14:-D-1], change[:, -D-1:-1]):
        assert part.norm() > 0
    frozen_rule = torch.cat((updated[:, :-D-1], w[:, -D-1:]), 1)
    # The same next experience with only the writer rows reverted.
    assert (delta(updated, y, x) - delta(frozen_rule, y, x)).norm() > 1e-8
    assert (read(updated, y) - read(w, y)).abs().min() > 0


def test_future_loss_reaches_writer_and_matches_finite_difference(model):
    Agent, D, cell = model.Agent, model.D, model.cell
    agent = Agent(6).cuda().double()
    w = agent.matrix.weight
    offset = torch.zeros_like(w)[None]
    data = torch.randn(3, 16, 1, D, device="cuda", dtype=w.dtype)

    def future(detach=False):
        output, _ = agent.replay(offset, *data, cell, detach_delta=detach)
        return output[-1].square().sum()

    stopped, = torch.autograd.grad(future(True), w)
    assert not stopped[-D-1:].any()
    gradient, = torch.autograd.grad(future(), w)
    direction = torch.zeros_like(w)
    direction[-D-1:] = gradient[-D-1:]
    assert direction.norm() > 0
    direction /= direction.norm()
    with torch.no_grad():
        original = w.clone()
        eps = 1e-5
        w.copy_(original + eps * direction)
        plus = future()
        w.copy_(original - eps * direction)
        minus = future()
        w.copy_(original)
    torch.testing.assert_close((plus - minus) / (2 * eps), (gradient * direction).sum(), rtol=1e-6, atol=1e-9)


def test_parallel_replay_matches_live_writes_and_td_across_reset(model):
    Agent, HostWeights, cell, windows = model.Agent, model.HostWeights, model.cell, model.windows
    agent = Agent(6).cuda()
    host = HostWeights(agent, 4, 17, 6)
    rng = np.random.default_rng(1)

    def sample(width):
        return rng.normal(size=(4, width)).astype(np.float32)

    obs = sample(17)
    for _ in range(2):
        host.refresh(agent)
        starts, rows = [], []
        for t in range(24):
            if t % 8 == 0:
                starts.append(host.offset.copy())
            out = host.act(obs)
            final = sample(17)
            event, successor = host.transition(sample(6), sample(1)[:, 0], final, True)
            rows.append((host.x.copy(), event, successor, out))
            obs = final.copy()
            if t == 7:
                obs[0] = sample(17)[0]  # autoreset. Keep the write from the final observation.
        state, event, successor, live = [torch.as_tensor(np.stack(x), device="cuda") for x in zip(*rows)]
        initial = torch.as_tensor(np.concatenate(starts), device="cuda")
        pred, end = agent.replay(initial, windows(state, 8), windows(event, 8), windows(successor, 8), cell)
        torch.testing.assert_close(pred, windows(live, 8))
        torch.testing.assert_close(end[-4:], torch.as_tensor(host.w, device="cuda"))
        values = pred[..., -1].view(8, 3, 4).transpose(0, 1).reshape(24, 4)
        tail = host.act(obs)[:, -1]
        zeros = torch.zeros_like(values)
        _, target = compute_gae(zeros, values, zeros, zeros, zeros, torch.as_tensor(tail, device="cuda"), .99, 0)
        expected = torch.cat((live[1:, :, -1], torch.as_tensor(tail, device="cuda")[None]))
        torch.testing.assert_close(target, .99 * expected)
        with torch.no_grad():
            agent.matrix.weight.add_(torch.randn_like(agent.matrix.weight) * .001)

def test_innovation_is_zero_when_successor_matches_input():
    w = v5.Agent(6).cuda().matrix.weight[None]
    x = torch.randn(1, v5.D, device="cuda")
    assert not v5.delta(w, x, x).any()
