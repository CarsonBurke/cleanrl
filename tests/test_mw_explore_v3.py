import importlib.util
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mw_explore_v3",
                                              ROOT / "cleanrl/meta_writer/ppo_continuous_action_mw_explore_v3.py")
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
E2E = dict(num_agents=2, num_envs=4, num_steps=256, env_threads=2, compile=False, checkpoint_interval=4,
           diagnostic_interval=3, critic_epochs=2)


class FixedLogits:
    """A stand-in host actor returning the given logits for every row of the group."""

    def __init__(self, logits):
        self.logits = logits

    def forward_rows(self, observations, first):
        return self.logits[first:first + observations.shape[0]]


def policy_for(logits, num_envs=4, seed=0):
    n, act = logits.shape[0], logits.shape[1] // 2
    low, high = -np.ones(act, np.float32), np.ones(act, np.float32)
    return MW.CoupledBetaPolicy(FixedLogits(logits), np.random.default_rng(seed), [(0, n)], act, low, high, num_envs)


def test_pair_rows_pair_each_agents_halves():
    first, mirror = MW.pair_rows(8, 16, 4)
    assert first.tolist() == [0, 1, 4, 5] and mirror.tolist() == [2, 3, 6, 7]
    with pytest.raises(ValueError):
        MW.pair_rows(2, 8, 4)


def test_identical_logits_give_identical_pair_actions_and_fresh_steps():
    rng = np.random.default_rng(1)
    half = rng.normal(size=(2, 12)).astype(np.float32)
    logits = np.concatenate((half, half))  # one agent of 4 envs: env j and j + 2 share logits
    policy = policy_for(logits)
    obs = np.zeros((4, 17), np.float32)
    a1, _ = policy(obs, 0)
    a1 = a1.copy()
    np.testing.assert_array_equal(a1[:2], a1[2:])
    a2, _ = policy(obs, 0)
    assert not np.allclose(a1, a2)  # the stream advanced: steps are independent draws


def test_coupled_gamma_is_exact_marsaglia_tsang():
    rng = np.random.default_rng(3)
    shape = np.full(20000, 2.7)
    pool = shape.shape + (MW.GAMMA_CANDIDATES,)
    draws = MW.coupled_gamma(shape, rng.standard_normal(pool), rng.random(pool), rng)
    assert stats.kstest(draws, stats.gamma(2.7).cdf).pvalue > 1e-3
    # Every proposal rejected (u = 1 fails the log test) falls back to an exact redraw.
    redrawn = MW.coupled_gamma(np.full(5000, 1.5), np.zeros((5000, 4)), np.ones((5000, 4)), rng)
    assert stats.kstest(redrawn, stats.gamma(1.5).cdf).pvalue > 1e-3


def test_mirror_draws_are_exact_beta_and_every_element_stays_coupled():
    """Exact marginals for both halves, and per-element coupling across many pairs and dims at a ~5% shape gap
    (no cascade: one element's differing accept/reject leaves the others coupled)."""
    rng = np.random.default_rng(4)
    head = rng.normal(0.7, 0.5, size=(8, 12)).astype(np.float32)  # 2 agents x 4 pairs of 8 envs, 6 dims
    logits = np.concatenate([np.concatenate((h, h + np.float32(0.07))) for h in np.split(head, 2)])
    policy = policy_for(logits, num_envs=8)
    alpha, beta = MW.beta_concentrations_host(logits)
    draws = np.stack([policy(np.zeros((16, 17), np.float32), 0)[0].copy() for _ in range(3000)])
    for env, dim in ((0, 0), (4, 0), (13, 5)):
        assert stats.kstest(draws[:, env, dim], stats.beta(alpha[env, dim], beta[env, dim]).cdf).pvalue > 1e-3
    first, mirror = MW.pair_rows(0, 16, 8)
    gap = np.abs(draws[:, first] - draws[:, mirror])
    independent = np.abs(draws[:, first] - np.roll(draws[:, mirror], 1, axis=0))
    assert np.median(gap) < 0.1 * np.median(independent)
    assert (gap < 0.05).mean() > 0.95  # nearly every element coupled, whatever its position in the batch


def test_gamma_slope_is_finite_and_continuous_at_huge_shapes():
    alpha = torch.tensor([10.0 ** 6.9, 10.0 ** 7.1, math.exp(19.0), math.exp(20.0)], device="cuda")
    sample = torch._standard_gamma(alpha)
    slope = MW.gamma_slope(alpha, sample)
    assert torch.isfinite(slope).all()
    torch.testing.assert_close(slope, (sample + alpha) / (2 * alpha), rtol=1e-4, atol=0)
    draws = MW.StoredGamma.apply(alpha * 1.01, sample, alpha)
    assert torch.isfinite(draws).all()
    torch.testing.assert_close(draws, sample * 1.01, rtol=1e-4, atol=0)


def test_pair_reset_seed_is_shared_within_pairs_and_reproduces_the_start_state():
    seeds = [MW.pair_reset_seed(123, j, 8) for j in range(8)]
    assert seeds[:4] == seeds[4:] and len(set(seeds[:4])) == 4
    env = gym.make("HalfCheetah-v4")
    a = env.reset(seed=seeds[0])[0]
    env.reset(seed=seeds[1])
    np.testing.assert_array_equal(env.reset(seed=seeds[4])[0], a)
    env.close()


def test_pair_action_gap_reads_coupling():
    x = torch.rand(8, 50, 6, device="cuda")
    coupled = x.clone().unflatten(0, (2, 4))
    coupled[:, 2:] = coupled[:, :2]
    assert MW.pair_action_gap(coupled.flatten(0, 1), 4) < 1e-6
    assert 0.8 < MW.pair_action_gap(x, 4) < 1.2


@pytest.mark.parametrize("coupled", [True, False])
def test_coupled_meta_training_runs_exactly_and_couples_pairs(tmp_path, monkeypatch, coupled):
    monkeypatch.chdir(tmp_path)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    args = MW.Args(exp_name="c", noise="power_spherical", common_random_pairs=coupled, lifetime_steps=8 * 4 * 256,
                   total_timesteps=12 * 4 * 256, **E2E)
    run = Path(MW.main(args))
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    scalars = {tag: [e.value for e in events.Scalars(tag)] for tag in events.Tags()["scalars"]}
    assert all(math.isfinite(v) for values in scalars.values() for v in values)
    assert max(scalars["meta/recompute_logp_error_max"]) < 1e-3 and max(scalars["meta/recompute_rejected"]) == 0
    gaps = scalars["explore/pair_action_gap"]
    assert (max(gaps) < 0.5) if coupled else (min(gaps) > 0.7)
