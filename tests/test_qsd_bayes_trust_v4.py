"""CUDA float64 tests for qsd_bayes_trust_v4: split odd epinet, odd policy index head,
host NumPy index head parity, and per-env index bookkeeping at episode resets."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
DTYPE = torch.float64


@pytest.fixture(scope="module")
def mod():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    import cleanrl.ppo_continuous_action_qsd_bayes_trust_v4 as module

    return module


def _perturb(module, gen, scale=0.3):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=gen) * scale)


def test_split_epinet_odd_and_action_sensitive(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(1)
    s_dim, a_dim, extra, d_z, n = 17, 6, 8, 16, 64
    net = mod.OddEpinet(s_dim, a_dim, extra, d_z, 64, 1.0).to(DEVICE, DTYPE)
    x = torch.randn(n, s_dim + a_dim + extra, device=DEVICE, dtype=DTYPE, generator=gen)
    z = torch.randn(n, d_z, device=DEVICE, dtype=DTYPE, generator=gen)
    for _ in range(2):
        torch.testing.assert_close(net(x, -z), -net(x, z), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(net(x, torch.zeros_like(z)), torch.zeros(n, device=DEVICE, dtype=DTYPE), rtol=0, atol=1e-12)
        # Broadcast M indices against N rows.
        zm = torch.randn(8, 1, d_z, device=DEVICE, dtype=DTYPE, generator=gen)
        assert net(x[None], zm).shape == (8, n)
        _perturb(net.learned, gen)
    # The prior's action contrast is a material fraction of its level (no state dilution).
    zm = torch.randn(32, 1, d_z, device=DEVICE, dtype=DTYPE, generator=gen)
    state = torch.randn(1, 512, s_dim, device=DEVICE, dtype=DTYPE, generator=gen) * 2
    a1, a2 = (torch.rand(1, 512, a_dim, device=DEVICE, dtype=DTYPE, generator=gen) * 2 - 1 for _ in range(2))
    e1, e2 = net.prior(state, a1, zm), net.prior(state, a2, zm)
    contrast = (e1 - e2).square().mean(0).sqrt().mean()
    level = e1.square().mean(0).sqrt().mean()
    assert contrast / level > 0.3, float(contrast / level)


def test_index_head_odd_and_mean_policy_exact(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(2)
    args = mod.Args()
    actor = mod.IndexedZsActor(17, 6, args).to(DEVICE, DTYPE)
    _perturb(actor, gen, 0.1)
    obs = torch.randn(32, 17, device=DEVICE, dtype=DTYPE, generator=gen)
    zs = torch.randn(32, args.zs_dim, device=DEVICE, dtype=DTYPE, generator=gen)
    z = torch.randn(32, args.zeta_dim, device=DEVICE, dtype=DTYPE, generator=gen)
    base = actor(obs, zs)
    torch.testing.assert_close(actor(obs, zs, torch.zeros_like(z)), base, rtol=0, atol=1e-12)
    plus, minus = actor(obs, zs, z) - base, actor(obs, zs, -z) - base
    torch.testing.assert_close(minus, -plus, rtol=1e-12, atol=1e-12)
    assert plus.abs().max() > 1e-6
    # Zero-init output: a fresh index head leaves every z on the mean policy.
    fresh = mod.IndexedZsActor(17, 6, args).to(DEVICE, DTYPE)
    torch.testing.assert_close(fresh(obs, zs, z), fresh(obs, zs), rtol=0, atol=0)


def test_host_index_head_matches_torch(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(3)
    head = mod.IndexHead(64 + 32, 16, 64, 12).to(DEVICE, torch.float32)
    _perturb(head, gen, 0.2)
    joint = torch.randn(16, 96, device=DEVICE, generator=gen)
    z = torch.randn(16, 16, device=DEVICE, generator=gen)
    expected = head(joint, z).detach().cpu().numpy()
    out = np.empty((16, 12), dtype=np.float32)
    got = mod.host_index_logits(head.host_parameters(), joint.cpu().numpy(), z.cpu().numpy(), out=out)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_index_schedule_redraws_only_finished_envs(mod):
    schedule = mod.IndexSchedule(16, 16, seed=7)
    acted = schedule.current.copy()
    done = np.zeros(16, dtype=bool)
    done[[2, 9]] = True
    schedule.redraw(done)
    keep = ~done
    np.testing.assert_array_equal(schedule.current[keep], acted[keep])
    assert not np.allclose(schedule.current[done], acted[done])
    before = schedule.current.copy()
    schedule.redraw(np.zeros(16, dtype=bool))
    np.testing.assert_array_equal(schedule.current, before)
    schedule.redraw([5])
    assert not np.allclose(schedule.current[5], before[5])
    np.testing.assert_array_equal(np.delete(schedule.current, 5, 0), np.delete(before, 5, 0))
