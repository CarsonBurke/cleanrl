"""The arms must differ only in S, and the checkpoint must restore the acting agent exactly."""

import numpy as np
import pytest
import torch

from cleanrl import ppo_continuous_action_lifetime_q_v1 as m
from cleanrl.shared.vector_norm import VectorObsNorm
from scripts import evaluate_lifetime_q_v1 as ev

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(scope="module")
def evaluator(tmp_path_factory):
    torch.manual_seed(0)
    args = m.Args(num_envs=4, width=32, heads=4, head_dim=8)
    agent = m.Agent(17 + 6 + 2, 6, 32, 2, 4, 8).cuda()
    torch.nn.init.normal_(agent.actor.weight, std=0.5)
    torch.nn.init.normal_(agent.critic.weight, std=0.5)
    flat = [torch.randn_like(t) for layer in agent.initial_state(4, "cuda") for t in layer]
    norm = VectorObsNorm(4, (17,))
    norm.normalize(np.random.default_rng(0).normal(size=(4, 17)))
    path = tmp_path_factory.mktemp("run") / "final.pt"
    m.save_checkpoint(path, agent, flat, norm, args, 123)
    built = ev.Evaluator(torch.load(path, weights_only=False), episodes=2, seed=3)
    for restored, original in zip(built.trained, flat):
        assert torch.equal(restored, original)
    for restored, original in zip(built.agent.state_dict().values(), agent.state_dict().values()):
        assert torch.equal(restored, original)
    return built


def test_boundary_states():
    trained = [torch.arange(4.0)[:, None], 10 + torch.arange(4.0)[:, None]]
    assert ev.boundary_state("carry", 1, trained) is None and ev.boundary_state("clear_once", 1, trained) is None
    assert ev.boundary_state("clear_every", 5, trained)[0].abs().sum() == 0
    assert ev.boundary_state("clear_once", 0, trained)[0].abs().sum() == 0
    for episode in range(7):
        memory, lags = ev.boundary_state("swap", episode, trained)
        assert (memory != trained[0]).all()  # never the stream's own S
        assert torch.equal(memory + 10, lags)  # both parts come from one donor


def test_arms_are_paired_and_diverge_only_through_memory(evaluator):
    returns = {arm: evaluator.run(arm, probe_every=250 if arm == "carry" else 0) for arm in ev.ARMS}
    probe = returns["carry"][1]
    returns = {arm: r for arm, (r, _) in returns.items()}
    assert np.array_equal(returns["carry"], evaluator.run("carry")[0])  # deterministic, and probing is passive
    assert np.array_equal(returns["clear_once"][0], returns["clear_every"][0])
    assert np.array_equal(returns["carry"][0], returns["restore_own"][0])
    assert not np.array_equal(returns["clear_once"][1], returns["clear_every"][1])
    assert not np.array_equal(returns["carry"][0], returns["swap"][0])
    assert probe["value_abs_change_swapped"] > 0 and probe["policy_kl_blank"] > 0
    summary = ev.summarize(returns)
    expected = (returns["carry"] - returns["clear_every"]).mean()
    assert summary["paired_difference"]["carry - clear_every"]["mean"] == pytest.approx(expected)


def test_interval_and_slope():
    got = ev.interval([1.0, 2.0, 3.0])
    assert got["mean"] == 2.0 and got["high"] == pytest.approx(2 + 4.302653 / np.sqrt(3), rel=1e-5)
    ramp = 5.0 * np.arange(4)[:, None] + np.array([[0.0, 100.0]])
    summary = ev.summarize({"clear_once": ramp, "clear_every": np.zeros((4, 2))})
    assert summary["slope_per_episode"]["clear_once"]["mean"] == pytest.approx(5.0)
