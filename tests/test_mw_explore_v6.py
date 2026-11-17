import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mw_explore_v6",
                                              ROOT / "cleanrl/meta_writer/ppo_continuous_action_mw_explore_v6.py")
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)
pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="meta-writer requires CUDA")]
E2E = dict(num_agents=2, num_envs=4, num_steps=256, env_threads=2, compile=False, checkpoint_interval=4,
           diagnostic_interval=3, critic_epochs=2)
ACT = 3


def lag_correlation(x, lag):
    return float(np.mean([np.corrcoef(row[:-lag], row[lag:])[0, 1] for row in x.reshape(-1, x.shape[-1])]))


def test_colored_sequences_have_unit_variance_and_the_requested_memory():
    rng = np.random.default_rng(0)
    white, pink, red = (MW.colored_gaussian(rng, (4000,), 1000, exponent) for exponent in (0.0, 1.0, 2.0))
    for x in (white, pink, red):
        assert abs((x ** 2).mean() - 1.0) < 0.03 and abs(x.mean()) < 0.05  # marginal, DC included
    white, pink, red = white[:200], pink[:200], red[:200]
    assert abs(lag_correlation(white, 1)) < 0.01
    assert 0.3 < lag_correlation(pink, 1) < lag_correlation(red, 1)
    assert lag_correlation(pink, 50) > 0.05  # long memory, unlike any short AR(1)


class FixedActor:
    """forward_rows(observations, first) -> the same logits for every step."""

    def __init__(self, logits):
        self.logits = logits

    def forward_rows(self, observations, first):
        return self.logits[first:first + len(observations)]


@pytest.mark.parametrize("head", ("softplus", "mode_softplus"))
def test_colored_actions_keep_each_steps_beta_marginal_and_correlate_over_time(head):
    rows, steps, length = 8, 3000, 500
    logits = np.random.default_rng(1).normal(size=(rows, 2 * ACT)).astype(np.float32) * 2.0
    low, high = -np.ones(ACT, np.float32), np.ones(ACT, np.float32)
    policy = MW.ColoredBetaPolicy(FixedActor(logits), np.random.default_rng(2), [(0, 4), (4, 8)], ACT, low, high,
                                  head, 1.0, length)
    native = np.empty((steps, rows, ACT), np.float32)
    for t in range(steps):
        for begin, end in ((0, 4), (4, 8)):
            part, action = policy(np.zeros((end - begin, 1), np.float32), begin)
            np.testing.assert_allclose(action, low + (high - low) * part, rtol=0, atol=1e-6)
            native[t, begin:end] = part
    alpha, beta = MW.beta_concentrations_host(logits, head)
    for r in range(rows):
        for j in range(ACT):
            # One stationary marginal per step; colored samples are dependent, so compare on a thinned subset.
            assert stats.kstest(native[::25, r, j], stats.beta(alpha[r, j], beta[r, j]).cdf).pvalue > 1e-3
    u = stats.norm.ppf(stats.beta(alpha[None], beta[None]).cdf(native))
    assert lag_correlation(np.moveaxis(u, 0, -1), 1) > 0.3
    assert policy.cursor == {0: (steps - 1) % length + 1, 4: (steps - 1) % length + 1}  # regenerated lazily


def test_colored_noise_rejects_common_random_pairs_and_degenerate_sequences():
    with pytest.raises(ValueError):
        MW.validate_args(MW.Args(action_noise_exponent=1.0, common_random_pairs=True))
    with pytest.raises(ValueError):
        MW.validate_args(MW.Args(action_noise_exponent=1.0, action_noise_length=1))


def test_colored_meta_training_recomputes_exactly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    args = MW.Args(exp_name="c", noise="power_spherical", action_noise_exponent=1.0, action_noise_length=300,
                   lifetime_steps=8 * 4 * 256, total_timesteps=12 * 4 * 256, **E2E)
    run = Path(MW.main(args))
    events = EventAccumulator(str(run), size_guidance={"scalars": 0})
    events.Reload()
    scalars = {tag: [e.value for e in events.Scalars(tag)] for tag in events.Tags()["scalars"]}
    assert all(math.isfinite(v) for values in scalars.values() for v in values)
    assert max(scalars["meta/recompute_logp_error_max"]) < 1e-3 and max(scalars["meta/recompute_rejected"]) == 0
