import numpy as np
import pytest
import torch

from cleanrl.cramq.cramq_chunk_v7 import Args, CramQAgent, GibbsActor

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
DEVICE = torch.device("cuda")


def _agent(horizon=4, **overrides):
    args = Args(compile=False, buffer_size=64, batch_size=16, horizon=horizon, **overrides)
    return CramQAgent(state_dim=5, action_dim=3, max_episode_steps=20, args=args, device=DEVICE), args


def _stage_episode(agent, length, rng, terminal):
    for t in range(length):
        agent.stage(
            state=rng.standard_normal(5), bins=rng.integers(0, agent.args.bins, 3), next_state=rng.standard_normal(5),
            reward=float(t), not_done=0.0 if (terminal and t == length - 1) else 1.0,
        )
    agent.flush()


def test_only_chunk_starts_inside_an_episode_are_sampleable():
    agent, args = _agent()
    rng = np.random.default_rng(0)
    _stage_episode(agent, 10, rng, terminal=True)
    _stage_episode(agent, 3, rng, terminal=False)  # shorter than H: nothing sampleable
    priority = agent.priority[:13].cpu()
    # Terminated episode: every row starts a chunk (short ones padded); truncated short one: none.
    assert (priority[:10] > 0).all() and (priority[10:] == 0).all()
    remaining = agent.storage[:13, agent._fields["remaining"]].squeeze(1).cpu()
    assert remaining.tolist() == [10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 3, 2, 1]


@pytest.mark.parametrize("start, expected", [(8, sum(0.99**k * (8 + k) for k in range(4))), (10, 10 + 0.99 * 11)])
def test_chunk_target_uses_exact_h_step_return(start, expected):
    agent, args = _agent()
    rng = np.random.default_rng(1)
    _stage_episode(agent, 12, rng, terminal=True)  # terminal at row 11: no bootstrap
    ind = torch.tensor([start], device=DEVICE)
    remaining = agent.storage[ind, agent._fields["remaining"].start].long()
    offsets = torch.minimum(agent.chunk_offsets, remaining[:, None] - 1)
    rows = agent.storage[(ind[:, None] + offsets) % args.buffer_size]
    inside = (agent.chunk_offsets < remaining[:, None]).float()
    agent.max_target.fill_(1e3)
    agent.min_target.fill_(-1e3)
    _, td, _ = agent._critic_loss_fn(rows, inside, agent.min_target, agent.max_target, agent.log_tau)
    state = rows[:, 0, agent._fields["state"]]
    value, unary, pair, _ = agent.coefficients(agent.critic(state, agent.fixed_encoder.zs(state)))
    q = agent.energy.q_value(value, unary, pair, rows[:, :, agent._fields["bins"]].long().flatten(1).repeat(2, 1))
    torch.testing.assert_close(td.flatten(), (q - expected).abs().detach(), rtol=1e-5, atol=1e-4)


def test_train_graph_and_actor_graph_run_and_stay_on_grid():
    agent, args = _agent()
    rng = np.random.default_rng(2)
    _stage_episode(agent, 20, rng, terminal=False)
    for _ in range(3):
        agent.graph.replay()
    assert torch.isfinite(agent.metrics).all()
    actor = GibbsActor(agent, envs=2, chains=3, sweeps=2, tau_scale=0.5)
    actor.reset()
    for _ in range(4):
        actions = actor.act(rng.standard_normal((2, 5)).astype(np.float32))
        assert actions.shape == (2, 3)
        assert np.isin(actions, agent.energy.centers.cpu().numpy()).all()
    # The executed action is the first step of one of that env's chains.
    first = agent.energy.centers[actor.chain[:, :3]].view(2, 3, 3).cpu().numpy()
    assert all(any(np.array_equal(actions[e], first[e, m]) for m in range(3)) for e in range(2))
