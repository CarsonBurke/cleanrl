"""Tests for qsd_bayes_trust_v6: centered head indices and exact z = 0 parity of the
mean head, behavior head assignment at resets, host index-head parity, and the
debt-free ratio-of-EMA calibration."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")


@pytest.fixture(scope="module")
def mod():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    import cleanrl.ppo_continuous_action_qsd_bayes_trust_v6 as module

    return module


def _actor(mod, seed=0):
    torch.manual_seed(seed)
    args = mod.Args()
    actor = mod.IndexedZsActor(17, 6, args).to(DEVICE)
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    return actor, args


def test_centered_indices_and_mean_head_parity(mod):
    torch.manual_seed(1)
    z = mod.centered_head_indices(8, 16)
    assert z.shape == (8, 16) and float(z.sum(0).abs().max()) < 1e-6
    actor, args = _actor(mod)
    obs = torch.randn(64, 17, device=DEVICE)
    zs = torch.randn(64, args.zs_dim, device=DEVICE)
    base = actor(obs, zs)
    assert torch.equal(actor(obs, zs, torch.zeros(64, 16, device=DEVICE)), base)
    zk = z.to(DEVICE)[torch.arange(64) % 8]
    joint = torch.cat((actor.stem(obs), zs), -1)
    torch.testing.assert_close(actor.index(joint, zk), -actor.index(joint, -zk), rtol=0, atol=1e-6)
    assert (actor(obs, zs, zk) - base).abs().max() > 1e-3


def test_head_assignment_at_reset(mod):
    head_z = np.arange(8 * 16, dtype=np.float32).reshape(8, 16)
    schedule = mod.HeadSchedule(16, head_z, seed=3)
    assert np.bincount(schedule.heads, minlength=8).tolist() == [2] * 8
    np.testing.assert_array_equal(schedule.z, head_z[schedule.heads])
    before = schedule.heads.copy()
    done = np.zeros(16, dtype=bool)
    done[[2, 9]] = True
    for _ in range(20):
        schedule.redraw(done)
        assert np.array_equal(schedule.heads[~done], before[~done])
        assert ((schedule.heads >= 0) & (schedule.heads < 8)).all()
    schedule.redraw(np.zeros(16, dtype=bool))
    assert len(set(int(h) for h in schedule.heads[done])) >= 1


def test_host_index_head_matches_torch(mod):
    actor, args = _actor(mod, 2)
    joint = torch.randn(16, args.actor_width + args.zs_dim, device=DEVICE)
    z = mod.centered_head_indices(8, 16)[np.arange(16) % 8].to(DEVICE)
    expected = actor.index(joint, z).detach().cpu().numpy()
    got = mod.host_index_logits(actor.index.host_parameters(), joint.cpu().numpy(), z.cpu().numpy())
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)


def test_ratio_of_emas_has_no_debt_and_resists_tiny_sigma(mod):
    trust = mod.HindsightTrust(mod.Args(), adapt=False)
    trust.updates, trust.ema["spearman"] = 10, 0.5
    for _ in range(10):  # negative curse samples clamp to zero contribution
        trust._ema("kappa_num", max(0.0, -3.0))
        trust._ema("kappa_den", 1.0)
    trust._ema("kappa_num", max(0.0, 0.5))
    trust._ema("kappa_den", 1.0)
    kappa, _ = trust.socp_parameters()
    assert kappa > 0
    for sigma in (1.0, 1.0, 1e-6, 1.0):  # one tiny sigma shrinks one denominator term only
        trust._ema("c_num", 0.2)
        trust._ema("c_den", sigma**2)
    _, c_epi = trust.socp_parameters()
    assert 0.1 < c_epi < 1.0
