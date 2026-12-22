"""qsd_fast_ens_v10 (v10_js): Wiener weights, the two-point intercept algebra, rho_lin gating, and the
gradient-path contract (off, or on at rho = 1, is v7 bit for bit)."""
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("QSD_FAST_ENS_TRAINER", str(ROOT / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_v10.py"))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_qsd_fast_ens_v4_indexed as base  # noqa: E402
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env  # noqa: E402

ens, DEVICE = base.ens, base.DEVICE
runtime = base.runtime

_spec = importlib.util.spec_from_file_location(
    "cleanrl.ppo_continuous_action_qsd_fast_ens_v7", ROOT / "cleanrl" / "ppo_continuous_action_qsd_fast_ens_v7.py"
)
v7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v7)


def _heads_q(d=10, n=512, k=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    level = 300.0 * torch.randn(1, n, k, generator=g, dtype=torch.float64)
    slope = torch.randn(d, n, 1, generator=g, dtype=torch.float64) * (1.0 + torch.rand(1, n, k, generator=g, dtype=torch.float64))
    return level + 0.1 * slope


def test_weights_identically_one_at_rho_one():
    q = _heads_q()
    for normalize in (True, False):
        w, raw = ens.wiener_state_weights(q, 1.0, mean_normalize=normalize)
        assert torch.equal(w, torch.ones_like(w)) and torch.equal(raw, torch.ones_like(raw))


def test_weights_scale_and_shift_invariant():
    q = _heads_q()
    shift = 50.0 * torch.randn(1, q.shape[1], q.shape[2], dtype=torch.float64)
    for rho in (0.05, 0.4, 0.8):
        w, raw = ens.wiener_state_weights(q, rho, mean_normalize=False)
        for c in (1e-3, 3.7, 1e4):
            w_c, raw_c = ens.wiener_state_weights(c * q + shift, rho, mean_normalize=False)
            torch.testing.assert_close(raw_c, raw, rtol=1e-8, atol=0)
        assert (raw > 0).all() and (raw <= 1.0).all() and raw.std() > 0


def test_weights_match_explicit_formula():
    q = _heads_q(d=3, n=7, k=5)
    rho = 0.6
    d = q.shape[0]
    v = torch.zeros(q.shape[1], dtype=torch.float64)
    for s in range(q.shape[1]):
        for i in range(d):
            u = q[i, s] - q[:, s].mean(0)
            v[s] += u.var(unbiased=True) / (d - 1)
    expected = rho / (rho + (1 - rho) * v / v.mean())
    w, raw = ens.wiener_state_weights(q, rho, mean_normalize=True)
    torch.testing.assert_close(raw, expected, rtol=1e-12, atol=0)
    torch.testing.assert_close(w.double(), expected / expected.mean(), rtol=1e-6, atol=0)
    # Higher ensemble disagreement on the action contrast -> smaller weight.
    order = torch.argsort(v)
    assert (raw[order].diff() <= 1e-15).all()


def test_two_point_intercept_algebra():
    g = torch.Generator().manual_seed(3)
    for _ in range(20):
        a, b, r1 = (torch.rand(3, generator=g, dtype=torch.float64) * torch.tensor([2.0, 50.0, 0.3]) + 1e-3).tolist()
        G = lambda r: a * r - b * r * r  # noqa: E731
        rh = r1 / 2
        assert ens.two_point_intercept(G(r1), G(rh), r1, rh) == pytest.approx(a, rel=1e-10)
        assert ens.two_point_intercept(G(r1), G(rh), r1, rh) == pytest.approx((4 * G(r1 / 2) - G(r1)) / r1, rel=1e-12)
        assert ens.two_point_curvature(G(r1), G(rh), r1, rh) == pytest.approx(b, rel=1e-9)
        assert ens.two_point_curvature(G(r1), G(rh), r1, rh) == pytest.approx(2 * (2 * G(rh) - G(r1)) / r1**2, rel=1e-12)
        rh = 0.37 * r1  # measured half radius is not exactly r1 / 2
        assert ens.two_point_intercept(G(r1), G(rh), r1, rh) == pytest.approx(a, rel=1e-9)


def test_rho_lin_warmup_and_clip():
    trust = ens.HindsightTrust(base.make_args())
    assert trust.rho_lin == 1.0
    trust.lin_new_ema, trust.lin_old_ema, trust.lin_updates = 0.6, 1.0, 1
    assert trust.rho_lin == 1.0
    trust.lin_updates = 2
    assert trust.rho_lin == pytest.approx(0.6)
    trust.lin_new_ema = -1.0
    assert trust.rho_lin == trust.args.js_rho_min
    trust.lin_new_ema = 3.0
    assert trust.rho_lin == 1.0


@pytest.fixture(scope="module")
def agent_rollout():
    args = base.make_args(actor_width=256)
    envs = make_training_env(args, "test_qsd_fast_ens_v10")
    try:
        torch.manual_seed(1)
        agent = ens.FastEnsAgent(envs, args).to(DEVICE)
    finally:
        envs.close()
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=gen).to(p) * (p.std() if p.numel() > 1 and p.std() > 0 else 0.3))
        agent.critic.td_ms.fill_(2.0)
    n0, k = args.batch_size, args.ensemble_heads
    obs = torch.randn(n0, agent.state_dim, device=DEVICE)
    z = ens.sample_centered_gaussian_z((n0,), k, device=DEVICE)
    native = torch.rand(2 * n0, agent.action_dim, device=DEVICE).clamp(0.01, 0.99)
    return args, agent, obs, z, native


def _gradient(module, args, agent_rollout, rho=None):
    _, agent, obs, z, native = agent_rollout
    actor = module.FastEnsActorV1(agent, args, DEVICE)
    n0 = actor.N0
    actor.state_z[:n0].zero_()
    actor.state_z[n0:].copy_(z)
    actor.row_weights[n0:].copy_(module.continuous_span_weights(z, 1.7))
    rows = obs.repeat(2, 1)
    actor.load_rollout(rows, native, torch.zeros(2 * n0, device=DEVICE), rows)
    actor._pre_zsa1, actor._pre_q0_s, actor._pre_q1_zs = actor.state_terms(actor.critic_observations)
    if rho is not None:
        actor.js_rho = rho
    torch.manual_seed(11)
    actor._compute_actor_gradient()
    return actor.gradient_sum.clone(), actor


def test_gradient_off_and_rho_one_bitwise_v7(agent_rollout):
    args = agent_rollout[0]
    reference, _ = _gradient(v7, args, agent_rollout)
    off, actor_off = _gradient(ens, base.make_args(actor_width=256, js_shrink=False), agent_rollout)
    assert not actor_off.js
    assert torch.equal(off, reference)
    on, actor_on = _gradient(ens, args, agent_rollout, rho=1.0)
    assert actor_on.js and actor_on.grad_chunk < args.actor_gradient_passes * args.pathwise_samples
    assert torch.equal(on, reference)
    shrunk, actor_js = _gradient(ens, args, agent_rollout, rho=0.5)
    assert not torch.equal(shrunk, reference)
    p10, p90, ess, mean = actor_js.js_stats.tolist()
    assert 0 < p10 < p90 <= 2.0 and 0 < ess < 1 and 0.5 < mean <= 1.0
    cosine = torch.nn.functional.cosine_similarity(shrunk, reference, dim=0).item()
    assert 0.5 < cosine < 1.0
