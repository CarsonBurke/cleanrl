"""Contracts of session_belief_v2: blank session starts, carry inside, causal credit, one belief pass."""

import numpy as np
import pytest
import torch

from cleanrl import ppo_continuous_action_lifetime_q_v1 as v1
from cleanrl import ppo_continuous_action_session_belief_v2 as m
from cleanrl.shared.ppo_loop import get_gae_fn
from cleanrl.shared.rollout_update import RolloutUpdate
from scripts import evaluate_session_belief as ev

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICE = "cuda"
OBS, ACT = 4, 3
INPUT = OBS + ACT + 2


def make_agent(seed=0):
    torch.manual_seed(seed)
    agent = m.Agent(OBS, ACT, width=32, layers=2, heads=4, head_dim=8).to(DEVICE)
    for head in (agent.actor, agent.critic, agent.future):
        torch.nn.init.normal_(head.weight, std=0.5)
    return agent


def session_input(batch, episodes, horizon):
    x = torch.randn(batch, episodes * horizon, INPUT, device=DEVICE)
    x[..., -1] = 0
    x[:, ::horizon, -1] = 1
    return x


def flat_blank(agent, batch):
    return [t for layer in agent.initial_state(batch, DEVICE) for t in layer]


def test_scan_matches_the_chunk_loop():
    torch.manual_seed(1)
    b, h, t, d = 2, 3, 13 * m.CHUNK, 8
    q, k = (torch.nn.functional.normalize(torch.randn(b, h, t, d, device=DEVICE), dim=-1) for _ in range(2))
    v, beta = torch.randn(b, h, t, d, device=DEVICE), torch.rand(b, h, t, device=DEVICE)
    log_decay = -torch.logspace(-5, 1, d, device=DEVICE) * torch.rand(b, h, t, d, device=DEVICE)
    state = torch.randn(b, h, d, d, device=DEVICE)
    for a, e in zip(m.kda_scan(q, k, v, beta, log_decay, state), v1.kda_sequence(q, k, v, beta, log_decay, state, m.CHUNK)):
        torch.testing.assert_close(a, e, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("carry", [True, False])
def test_acting_equals_training_over_a_full_session(carry):
    torch.manual_seed(0)
    episodes, horizon = 4, 1000
    agent = m.Agent(OBS, ACT).to(DEVICE)
    for head in (agent.actor, agent.critic, agent.future):
        torch.nn.init.normal_(head.weight, std=0.5)
    x, flat = session_input(2, episodes, horizon), flat_blank(agent, 2)
    acted = []
    with torch.no_grad():
        for t in range(episodes * horizon):
            if t % horizon == 0 and not carry:
                flat = [torch.zeros_like(s) for s in flat]
            heads, flat = m.peek(agent, x[:, t], flat)
            acted.append(torch.cat((heads[0], heads[1][:, None], heads[2][:, None]), -1))
        logits, value, future = agent.heads_of(m.run_session(agent, x, episodes, carry))
    trained = torch.cat((logits, value[..., None], future[..., None]), -1)
    torch.testing.assert_close(torch.stack(acted, 1), trained, atol=1e-3, rtol=1e-3)


def test_context_is_causal_per_stream_and_crosses_resets_only_when_carried():
    agent, episodes, horizon = make_agent(), 3, 100
    x = session_input(2, episodes, horizon)
    changed = x.clone()
    changed[0, 50, :-1] += 3.0
    for carry in (True, False):
        with torch.no_grad():
            moved = (m.run_session(agent, x, episodes, carry) - m.run_session(agent, changed, episodes, carry)).abs()
        assert moved[0, :50].max() < 1e-5 and moved[1].max() < 1e-5
        assert moved[0, 50:horizon].max() > 1e-3
        assert (moved[0, horizon:].max() > 1e-4) == carry
        assert carry or moved[0, horizon:].max() == 0


@pytest.mark.parametrize("compiled", [False, True])
def test_credit_hand_computed(compiled):
    # Three episodes of two steps, one env. gamma = 0.5, lambda = 0.5.
    gae = get_gae_fn(compiled=compiled, mode="default")
    column = lambda *v: torch.tensor(v, device=DEVICE)[:, None]  # noqa: E731
    rewards = column(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    values = column(1.0, 1.0, 0.0, 2.0, 0.0, 0.0)
    finals = column(4.0, 0.0, 2.0)
    futures = column(10.0, 13.0, -5.0, 1.0, 7.0, 70.0)
    within, later = m.credit(gae, rewards, values, finals, futures, 3, 0.5, 0.5)
    # Episode 1: d1 = 2+2-1 = 3, d0 = 1+.5-1 = .5 -> .5+.25*3 = 1.25. Episode 2: d1 = 4+0-2 = 2,
    # d0 = 3+1-0 = 4 -> 4.5. Episode 3: d1 = 6+1 = 7, d0 = 5 -> 6.75.
    assert within.flatten().tolist() == [1.25, 3.0, 4.5, 2.0, 6.75, 7.0]
    # Only the rise of W inside episodes 1 and 2 is paid; never across a reset, never in the last.
    assert later.flatten().tolist() == [3.0, 0.0, 6.0, 0.0, 0.0, 0.0]


def test_future_returns_and_stream_baseline():
    episode_returns = torch.tensor([[1.0, 2.0], [10.0, 20.0], [100.0, 300.0]])
    future = m.future_returns(episode_returns)
    assert future.tolist() == [[110.0, 320.0], [100.0, 300.0], [0.0, 0.0]]
    assert m.relative_to_streams(future).tolist() == [[-105.0, 105.0], [-100.0, 100.0], [0.0, 0.0]]


def test_belief_targets():
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0])[:, None]
    target, mask = m.outcome_targets(torch.zeros(4, 1, OBS), rewards, 2)
    assert target[:, 0, OBS:].tolist() == [[1, 3, 7], [2, 2, 7], [3, 7, 0], [4, 4, 0]]
    assert mask[:, 0, -1].tolist() == [1, 1, 0, 0] and mask[..., :-1].min() == 1


def test_beta_kl_matches_torch():
    p, q = (m.beta_of(torch.randn(50, 6, device=DEVICE, dtype=torch.float64) * 3) for _ in range(2))
    torch.testing.assert_close(m.beta_kl(p, q), torch.distributions.kl_divergence(p, q))


def make_fields(batch, episodes, horizon):
    steps = episodes * horizon
    torch.manual_seed(3)
    logits = torch.randn(batch, steps, 2 * ACT, device=DEVICE)
    native = torch.rand(batch, steps, ACT, device=DEVICE) * 0.9 + 0.05
    r = lambda *s: torch.randn(batch, steps, *s, device=DEVICE)  # noqa: E731
    return {
        "x": session_input(batch, episodes, horizon), "native": native, "logits": logits,
        "log_prob": m.beta_of(logits).log_prob(native).sum(-1), "advantage": r(), "target": r(), "future_target": r(),
        "future_mask": torch.ones(batch, steps, device=DEVICE), "outcome": r(OBS + 3),
        "mask": torch.ones(batch, steps, OBS + 3, device=DEVICE), "kl_coef": torch.ones(batch, device=DEVICE),
    }


def test_targets_never_reach_a_prediction_and_belief_is_absent_from_policy_epochs():
    agent, args = make_agent(), m.Args(episodes=2, num_envs=2)
    fields = make_fields(2, 2, 64)
    moved = {**fields, "outcome": fields["outcome"] + 5.0}
    for with_belief in (True, False):
        loss = m.make_loss(agent, args, with_belief)
        a, b = loss(**fields)[1], loss(**moved)[1]
        index = m.METRICS.index("belief_loss")
        rest = [i for i in range(len(m.METRICS)) if i != index]
        assert torch.equal(a[rest], b[rest])
        assert (a[index] != b[index]).item() == with_belief
    agent.zero_grad()
    m.make_loss(agent, args, False)(**fields)[0].backward()
    assert all(p.grad is None for head in (agent.belief, agent.future) for p in head.parameters())


def test_forecast_gain_is_least_squares_shrinkage():
    truth = torch.randn(20_000, device=DEVICE)
    moments = lambda w: torch.stack(((w * truth).mean(), w.square().mean()))  # noqa: E731
    assert m.forecast_gain(torch.zeros(2, device=DEVICE)) == 0
    assert m.forecast_gain(moments(-truth)) == 0
    torch.testing.assert_close(m.forecast_gain(moments(2 * truth)).item(), 0.5, atol=1e-3, rtol=0)
    assert m.forecast_gain(moments(torch.randn(20_000, device=DEVICE))) < 0.05


def test_two_graphs_share_one_optimizer_and_forecast_heads_move_only_in_its_epoch():
    args = m.Args(episodes=2, num_envs=4)
    fields = make_fields(4, 2, 64)

    def eager(kinds):
        agent = make_agent()
        optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)
        for with_belief in kinds:
            optimizer.zero_grad()
            m.make_loss(agent, args, with_belief)(**{k: v[:2] for k, v in fields.items()})[0].backward()
            torch.nn.utils.clip_grad_norm_([p for p in agent.parameters() if p.grad is not None], args.max_grad_norm)
            optimizer.step()
        return agent

    agent = make_agent()
    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5, fused=True)
    updates, kept = {}, []
    for with_belief in (False, True):
        updates[with_belief] = RolloutUpdate(
            m.make_loss(agent, args, with_belief), optimizer, fields, 2,
            modules=(agent,), clip_groups=(tuple(agent.parameters()),), max_grad_norm=args.max_grad_norm,
        )
        kept.append([p.grad for p in agent.parameters()])
    kinds, indices = (True, False, False, True, False), torch.arange(2, device=DEVICE)
    for i, with_belief in enumerate(kinds):
        heads = [p for head in (agent.belief, agent.future) for p in head.parameters()]
        before = [p.detach().clone() for p in heads]
        updates[with_belief](indices)
        changed = any(not torch.equal(a, b) for a, b in zip(before, heads))
        assert changed == with_belief, i
    for p, e in zip(agent.parameters(), eager(kinds).parameters()):
        torch.testing.assert_close(p, e, atol=3e-5, rtol=1e-3)


def test_belief_contexts():
    agent, episodes, horizon, n = make_agent(), 3, 100, 4
    x = session_input(n, episodes, horizon).transpose(0, 1)
    native = torch.rand(episodes * horizon, n, ACT, device=DEVICE)
    target, mask = m.outcome_targets(torch.randn(episodes * horizon, n, OBS, device=DEVICE), torch.randn(episodes * horizon, n, device=DEVICE), episodes)
    flat, starts = flat_blank(agent, n), []
    with torch.no_grad():
        for t in range(episodes * horizon):
            if t and t % horizon == 0:
                starts.append([s.clone() for s in flat])
            flat = m.peek(agent, x[t], flat)[1]
        whole = m.gaussian_nll(*agent.predict(m.run_session(agent, x.transpose(0, 1), episodes, True), native.transpose(0, 1)), target.transpose(0, 1))
    result = m.belief_by_context(agent, x, native, target, mask, starts, episodes)
    own = (whole * mask.transpose(0, 1)).unflatten(1, (episodes, horizon)).sum(2)[:, 1:].transpose(0, 1) / horizon
    torch.testing.assert_close(result["own"][..., :-1], own[..., :-1], atol=1e-3, rtol=1e-3)
    assert not torch.allclose(result["own"], result["other"], atol=1e-4)
    assert not torch.allclose(result["own"], result["blank"], atol=1e-4)
    assert result["own"][-1, :, -1].abs().max() == 0


def test_rescaling_leaves_raw_values_alone():
    agent = make_agent()
    h = torch.randn(5, 32, device=DEVICE)
    raw = lambda: (agent.value_mean + agent.value_scale * agent.critic(h), agent.future_scale * agent.future(h))  # noqa: E731
    before = raw()
    agent.rescale(torch.randn(50, device=DEVICE) * 30 + 7, torch.randn(50, device=DEVICE) * 400, 0.3)
    for a, b in zip(before, raw()):
        torch.testing.assert_close(a, b, atol=1e-3, rtol=1e-4)


def test_snr_separates_signal_from_noise():
    agent, args = make_agent(), m.Args(episodes=2)
    fields = make_fields(16, 2, 64)
    x = fields["x"][:1].repeat(16, 1, 1)
    native = fields["native"][:1].repeat(16, 1, 1)
    shared, noise = fields["advantage"][:1].repeat(16, 1), fields["advantage"]
    out = m.gradient_snr(agent, args, x, native, {"signal": shared, "noise": noise})
    assert out["snr/signal"] > 1e3 and out["snr/noise"].abs() < 5


def test_evaluation_arms_share_episode_one_and_differ_after():
    torch.manual_seed(0)
    args = m.Args(episodes=2, width=32, heads=4, head_dim=8, num_envs=2)
    agent = m.Agent(17, 6, 32, 2, 4, 8).cuda()
    torch.nn.init.normal_(agent.actor.weight, std=0.5)
    checkpoint = {
        "agent": agent.state_dict(), "obs_mean": np.zeros((2, 17)), "obs_variance": np.ones((2, 17)),
        "obs_epsilon": 1e-8, "args": vars(args), "global_step": 0,
    }
    evaluator = ev.Evaluator(m, checkpoint, streams=4, seed=3, compiled=False)
    own, donors, belief = evaluator.run("own")
    again = evaluator.run("own")[0]
    np.testing.assert_array_equal(own, again)
    for arm in ("blank", "other"):
        returns = evaluator.run(arm, donors)[0]
        np.testing.assert_array_equal(returns[0], own[0])
        assert (returns[1] != own[1]).all()
    assert set(belief) == set(m.CONTEXTS) and all(np.isfinite(v).all() for c in belief.values() for v in c.values())
