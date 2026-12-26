"""Contract of cleanrl/shared/td7_solved.py and of critic_repeat in td7_stack.py. Runs on the card: submit it through mlq."""

import pytest
import torch

from cleanrl.shared.td7_solved import SolvedArm, SolvedTD7
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks

torch.backends.cuda.matmul.allow_tf32 = False
ARMS = [SolvedArm(seed=1), SolvedArm(seed=1, solve="today"), SolvedArm(seed=1, critic_repeat=4, encoder_update_rate=1000), SolvedArm(seed=1, solve="lived")]


def learner():
    torch.manual_seed(0)
    g = SolvedTD7(ARMS, [initial_networks(1, 25, 6, 18)] * 4, 25, 6, 18, 5000, 1000, compile=False)
    row = torch.randn(4001, g.row_dim) * 0.5
    row[:, 25:31] = row[:, 25:31].clamp(-1, 1)
    row[:-1, 31:56] = row[1:, :25]
    row[:, -1] = 1
    row[1999, 31:56] += 1  # an episode ends here
    for lo in range(0, 4000, 1000):
        g.staging[:] = row[lo : lo + 1000]
        g.append([1000] * 4)
    return g


@pytest.mark.parametrize("form", ["instrument", "error"])
def test_solve_is_the_joint_solve_of_all_rows(form):
    g = learner()
    here, after, pay = g.read([1], "lived")
    fact = here[0, 0, :, -1]
    assert fact.sum() == 3998 and fact[1999] == 0 and fact[3999] == 0  # no next act: an episode's last row, and the last row of all
    w = own = g.own_last_layer([1])
    h, n, r, d = here[0].double(), after[0].double(), pay[0].double(), 257
    for _ in range(2):
        lower = torch.einsum("jnd,jd->jn", n, w[0]).argmin(0)
        M, b = 0, 0
        for j in range(2):
            z = torch.zeros(len(r), 2 * d, device="cuda", dtype=torch.float64)
            z[:, j * d : (j + 1) * d] = h[j]
            miss = z.clone()
            for i in range(2):
                miss[:, i * d : (i + 1) * d] -= g.gamma * n[i] * (lower == i)[:, None]
            along = miss if form == "error" else z
            M, b = M + along.T @ miss, b + along.T @ r
        hold = 10.0 * (h.square().sum() / 2 / 3998 / d)
        w = torch.linalg.solve(M + hold * torch.eye(2 * d, device="cuda"), b + hold * own.flatten()).view(1, 2, d)
    mine = g.solve([1], "lived", form, 10.0, 2, (here, after, pay))[0]
    said, meant = (torch.einsum("jnd,jd->jn", h[:, fact > 0], x[0]) for x in (mine, w))
    # Sums in float32 are right to 5e-7, and the solve makes up to 1 / (1 - gamma) times as much and more of it.
    assert (said - meant).square().mean().sqrt() < 1e-3 * meant.square().mean().sqrt()


def test_the_actor_climbs_what_was_adopted_and_others_their_own_critic():
    g = learner()
    g.adopt([1], g.own_last_layer([1]))
    judge, critic = (g.S[name].clone() for name in ("judge", "critic"))
    assert torch.equal(judge, critic) and g.S["solved"].tolist() == [False, True, False, False]
    g.train([2, 2, 0, 0])  # the same seed: only the critic the actor climbs differs, the frozen one or the one just updated
    a, b = g.state_dict("actor", 0), g.state_dict("actor", 1)
    assert all(torch.equal(x, y) for x, y in zip(g.state_dict("critic", 0).values(), g.state_dict("critic", 1).values()))
    assert any(not torch.equal(a[name], b[name]) for name in a)
    assert torch.equal(g.S["judge"], judge)


def test_solves_come_when_due():
    g = learner()
    g.train([500] * 4)
    facts = g.pop_facts()
    assert sorted((k, rows) for k, rows, _ in facts) == [(1, 4000)] * 2 + [(3, 4000)] * 2
    assert all(torch.isfinite(torch.tensor(row)).all() for _, _, row in facts)


def test_critic_repeat():
    g = learner()
    encoder, actor, critic = (g.state_dict(net, 2) for net in ("encoder", "actor", "critic"))
    same = lambda net, was: all(torch.equal(x, y) for x, y in zip(g.state_dict(net, 2).values(), was.values()))  # noqa: E731
    g.train([0, 0, 3, 0])
    assert same("encoder", encoder) and same("actor", actor) and not same("critic", critic)
    g.train([0, 0, 4, 0])
    assert not same("encoder", encoder) and same("actor", actor)
    g.train([0, 0, 1, 0])
    assert not same("actor", actor) and (g.steps[2], g.actor_steps[2]) == (8, 1)
