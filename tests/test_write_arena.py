"""External data, scoring, and finite-horizon reference checks."""
import pytest
import torch

from scripts.write_arena.compete import RELIABILITY, TASKS, Task, generate, interact, oracle


def test_single_offer_and_free_feedback():
    # Single uniformly priced offer, every channel except the uninformative
    # one pays its reliability advantage minus expected price.
    task = Task(1, 1, 0., .1)
    gains = [max(0., abs(r-.5)-.05) for r in RELIABILITY]
    assert oracle(task) == pytest.approx(.75 + sum(gains)/8)
    assert oracle(Task(1, 3, .5, .6)) == pytest.approx(.75)
    assert oracle(TASKS["long"]) > oracle(TASKS["standard"]) > .75
    assert oracle(TASKS["crowded"]) == oracle(TASKS["standard"])


@pytest.mark.parametrize("task", list(TASKS.values()))
def test_world_preserves_signs_and_prices(task):
    gen = torch.Generator(device="cuda").manual_seed(1)
    key, channel, price, flag, cue, truth = generate(task, 128, gen)
    t = task.keys*(1+task.offers)
    assert len(key) == 2*t
    assert not price[flag == 0].any()
    assert (price[flag == 1] >= task.low).all() and (price[flag == 1] <= task.high).all()
    assert (cue.abs() == 1).all()
    for lifetime in range(2):
        _, counts = torch.unique(key[:, lifetime], dim=0, return_counts=True)
        assert len(counts) == task.keys and (counts == 2*(1+task.offers)).all()
        for x in key[-task.keys:, lifetime]:
            match = (key[:, lifetime] == x).all(-1)
            assert truth[match, lifetime].unique().numel() == 1
            assert flag[:t, lifetime][match[:t]].sum() == task.offers
            assert flag[t:, lifetime][match[t:]].sum() == task.offers


def test_net_reward_and_observation_masking():
    class Buyer:
        def reset(self, batch, training):
            self.history = []

        def act(self, slot, channel, price, offer):
            return torch.ones_like(price)

        def observe(self, cue, reward):
            self.history.append((cue, reward))

        def finish(self):
            pass

    data = generate(Task(), 32, torch.Generator(device="cuda").manual_seed(1))
    _, _, price, flag, _, truth = data
    agent = Buyer()
    actual, invalid = interact(agent, data)
    assert not invalid
    expected = ((truth == 1)*(1-flag) - price).sum(0)/16
    torch.testing.assert_close(actual[0], expected)
    blind, _ = interact(agent, data, ablation="blind")
    assert not torch.stack([x for x, _ in agent.history]).any()
    no_quiz, _ = interact(agent, data, ablation="no_quiz_feedback")
    assert (torch.stack([r for _, r in agent.history])[flag == 0] == .5).all()
    torch.testing.assert_close(blind, actual)
    torch.testing.assert_close(no_quiz, actual)


@pytest.mark.parametrize("name", ["hybrid", "counterfactual"])
def test_hypothetical_write_matches_future_read(name):
    from scripts.write_arena.counterfactual import Counterfactual
    from scripts.write_arena.hybrid import Hybrid

    torch.manual_seed(1)
    with torch.no_grad(), torch.device("cuda"):
        model = Hybrid() if name == "hybrid" else Counterfactual()
        slot, channel, _, _, _, _ = generate(Task(), 64, torch.Generator(device="cuda").manual_seed(1))
        keys = model.keys(slot.transpose(0, 1))
        full = model.affinity(keys, keys)
        torch.testing.assert_close(full.diagonal(dim1=1, dim2=2), torch.ones_like(channel.T).float() * model.strength(keys))
        query = keys[:, -1]
        torch.testing.assert_close(full[:, -1:], model.affinity(query[:, None], keys))
        # A realized positive cue must shift the quiz logit by the
        # amount used in planning, even with untrained addressing.
        c = channel[-1]
        ones = torch.ones_like(c).float()
        event = model.tokens(c, ones, ones, ones, -ones)
        actual = full[:, -1, -1] * (event[:, :-1] @ model.decode[:, 0])
        planned = model.strength(query) * (model.channel @ model.decode[:, 0])[c]
        torch.testing.assert_close(actual, planned)
