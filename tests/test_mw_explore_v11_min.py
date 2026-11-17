import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

MODULE_PATH = Path(__file__).resolve().parents[1] / "cleanrl/meta_writer/ppo_continuous_action_mw_explore_v11_min.py"
SPEC = importlib.util.spec_from_file_location("mw_explore_v11_min", MODULE_PATH)
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
ACT = 3
BOUNDS = [(0, 4), (4, 8)]


def lag_correlation(x, lag):
    return float(np.mean([np.corrcoef(row[:-lag], row[lag:])[0, 1] for row in x.reshape(-1, x.shape[-1])]))


def test_pink_sequences_have_unit_marginal_variance_and_long_memory():
    rng = np.random.default_rng(0)
    white, pink, red = (MW.colored_gaussian(rng, (4000,), 1000, exponent) for exponent in (0.0, 1.0, 2.0))
    for x in (white, pink, red):  # marginal, DC term included: colorednoise's own normalization gives 1.07 / 1.31
        assert abs((x ** 2).mean() - 1.0) < 0.03 and abs(x.mean()) < 0.05
    white, pink, red = white[:200], pink[:200], red[:200]
    assert abs(lag_correlation(white, 1)) < 0.01
    assert 0.3 < lag_correlation(pink, 1) < lag_correlation(red, 1)
    assert lag_correlation(pink, 50) > 0.05


class FixedActor:
    def __init__(self, logits):
        self.logits = logits

    def forward_rows(self, observations, first):
        return self.logits[first:first + len(observations)]


def draw(color, steps, rho=0.9, length=500, seed=2):
    logits = np.random.default_rng(1).normal(size=(8, 2 * ACT)).astype(np.float32) * 2.0
    low, high = -np.ones(ACT, np.float32), np.ones(ACT, np.float32)
    policy = MW.CorrelatedBetaPolicy(FixedActor(logits), np.random.default_rng(seed), BOUNDS, ACT, low, high, color, rho,
                                     length)
    native = np.empty((steps, 8, ACT), np.float32)
    for t in range(steps):
        if t % 2:
            native[t] = policy.full(np.zeros((8, 1), np.float32))[0]
        else:
            for begin, end in BOUNDS:
                part, action = policy(np.zeros((end - begin, 1), np.float32), begin)
                np.testing.assert_allclose(action, low + (high - low) * part, rtol=0, atol=1e-6)
                native[t, begin:end] = part
    alpha, beta = MW.beta_concentrations_host(logits)
    return policy, native, alpha, beta


@pytest.mark.parametrize("color", ("ar1", "pink"))
def test_correlated_actions_keep_each_steps_beta_marginal(color):
    steps = 3000
    policy, native, alpha, beta = draw(color, steps)
    for r in range(8):
        for j in range(ACT):  # dependent samples: compare a thinned subset against the exact Beta
            assert stats.kstest(native[::25, r, j], stats.beta(alpha[r, j], beta[r, j]).cdf).pvalue > 1e-3
    z = stats.norm.ppf(stats.beta(alpha[None], beta[None]).cdf(native.astype(np.float64)))
    lag1 = lag_correlation(np.moveaxis(z, 0, -1), 1)
    if color == "ar1":
        assert abs(lag1 - 0.9) < 0.02
    else:
        assert lag1 > 0.3
        assert policy.cursor == {0: (steps - 1) % 500 + 1, 4: (steps - 1) % 500 + 1}


def test_ar1_rho_zero_is_independent_and_validation_rejects_bad_settings():
    _, native, alpha, beta = draw("ar1", 2000, rho=0.0)
    z = stats.norm.ppf(stats.beta(alpha[None], beta[None]).cdf(native.astype(np.float64)))
    assert abs(lag_correlation(np.moveaxis(z, 0, -1), 1)) < 0.02
    for bad in (dict(action_noise="ar1", action_noise_rho=1.0), dict(action_noise="pink", action_noise_length=1)):
        with pytest.raises(ValueError):
            MW.validate_args(MW.Args(**bad))


def read_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


@pytest.mark.parametrize("color", ("ar1", "pink"))
def test_correlated_runs_meta_learn_exactly(tmp_path, monkeypatch, color):
    monkeypatch.chdir(tmp_path)
    E, T, iterations = 4, 128, 6
    args = MW.Args(exp_name=color, num_agents=1, num_envs=E, num_steps=T, writer_dim=128, env_threads=2,
                   total_timesteps=E * (1000 + iterations * T), compile=False, adam_features=True, action_noise=color,
                   action_noise_length=300)
    scalars = read_scalars(Path(MW.main(args)))
    assert all(math.isfinite(v) for tag in scalars for _, v in scalars[tag])
    assert len(scalars["write/kl"]) == iterations
    assert max(v for _, v in scalars["meta/logp_error_max"]) < 1e-4
