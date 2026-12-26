"""td7_rate: an arm that asks for nothing new is StackedTD7's; the rate is the pay an act where the pay is the same everywhere; hope opens the gap."""
import pytest
import torch
from tests.test_td7_stack import differences, set_precision, state

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.td7_rate import RateArm, RateTD7
from cleanrl.shared.td7_rate_kda import KdaArm, KdaRateTD7
from cleanrl.shared.td7_stack import LearnerArm, StackedTD7
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


def learner(cls, arms, states):
    g = cls(arms, [s["nets"] for s in states], 25, 6, 18, len(states[0]["storage"]) + 10, 1000)
    for k, saved in enumerate(states):
        g.load(k, saved)
    if cls is RateTD7:
        g.append([0] * len(arms))
    return g


def test_plain_arm_is_td7_whatever_its_neighbours():
    configure_runtime()
    set_precision("fp32")  # claims of 600 in ten bits are off by more than the rows' priorities may be
    saved = state(1)
    a = learner(StackedTD7, [LearnerArm(seed=1)] * 3, [saved] * 3)
    b = learner(RateTD7, [RateArm(seed=1), RateArm(seed=2, rate=True, mean_target=True), RateArm(seed=3, hope=1000.0)], [saved] * 3)
    for g in (a, b):
        g.train([2, 2, 2])
    d = differences(b.dump(0), a.dump(0))
    print({k: f"{x:.2g}" for k, x in d.items()})
    assert max(x for k, x in d.items() if k.endswith("/step")) < 0.1 and d["max_priority"] < 1e-3 and d["priority"] < 5


def test_rate_and_gap():
    """Fresh networks, the same pay for every row, some of them deaths."""
    configure_runtime()
    saved, first = state(1), initial_networks(1, 25, 6, 18)
    rows = saved["storage"].clone().cuda()
    rows[:, -2] = 3.0
    g = RateTD7([RateArm(seed=1, rate=True, mean_target=True), RateArm(seed=1, rate=True, mean_target=True, hope=1000.0)], [first] * 2, 25, 6, 18, 30000, 1000)
    for at in range(0, len(rows), 1000):
        g.staging.copy_(rows[at : at + 1000].cpu())
        g.append([1000, 1000])
    for _ in range(8):
        g.train([1000, 1000])
        last = {k: v for k, _, v in g.pop_logs()}
        print([[round(v[x], 3) for x in ("pay_became", "pay_gain", "q_values", "critic_loss")] for v in last.values()])
    assert abs(last[0]["pay_became"] - 3) < 0.3 and abs(last[0]["q_values"]) < 3
    assert last[1]["pay_gain"] > last[0]["pay_gain"]


def test_doubt_leaves_the_critic_alone_and_stays_small():
    """Same life with and without hope: critic learning is the same until the actor differs; the read is bounded and higher at present acts than at lived ones."""
    configure_runtime()
    saved, first = state(1), initial_networks(1, 25, 6, 18)
    g = KdaRateTD7([KdaArm(seed=1, rate=True, mean_target=True), KdaArm(seed=1, rate=True, mean_target=True, doubt=1.0)], [first] * 2, 25, 6, 18, 30000, 1000)
    for at in range(0, len(saved["storage"]), 1000):
        g.staging.copy_(saved["storage"][at : at + 1000].cpu())
        g.append([1000, 1000])
    for _ in range(6):
        g.train([1000, 1000])
        print({name: round(x, 3) for name, x in g.pop_facts()[-1][2].items()}, [[round(v[x], 2) for x in ("pay_became", "pay_gain", "q_values", "critic_loss")] for _, _, v in g.pop_logs()[-2:]])
        assert not g.S["lift"][:2].any() and torch.isfinite(g.S["lift"]).all()
    g._lift(1)
    facts = g.pop_facts()[-1][2]
    assert facts["lift_now"] > facts["lift_lived"] and facts["rate_hoped"] > 0
