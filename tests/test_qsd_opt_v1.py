"""Independent CUDA float64 contract tests for qsd_opt_v1: continuous-z Gaussian
posterior span over a K-head critic ensemble, gain-spread c_cal calibration,
and the geodesically complete W_mix displacement metric.

Expected module-level exports in cleanrl/ppo_continuous_action_qsd_opt_v1.py:
  sample_centered_gaussian_z(shape_prefix, heads, *, device, dtype=torch.float32, generator=None)
      -> z[*shape_prefix, heads] with z = u - mean(u), u ~ N(0, I_K) (NO variance rescaling!)
  continuous_span_weights(z[..., K], c_cal) -> w[..., K]
      w = 1/K + (c_cal / sqrt(K - 1)) * (z - z.mean(-1, keepdim=True))
  continuous_span_q(q[..., K], z[..., K], c_cal) -> q_z[...]
      q_z = (continuous_span_weights(z, c_cal) * q).sum(-1)
  gain_c_cal_update(num_ema, den_ema, delta_g[N], sigma_delta[N], a_t, decay=0.9)
      -> (num_ema, den_ema, c_cal)
      EMA_t[RMS(delta_g) / a_t] / EMA_t[RMS(sigma_delta) / a_t]
  wmix_blocks(alpha, beta) -> (aa, bb, cross)
      Exact 2x2 metric blocks in (alpha, beta) coordinates matching the KL <-> Fisher
      1:1 Hessian convention: D_mix(phi, phi + d) = 0.5 * d^T W_mix d + O(|d|^3).
      Action-space box half-width = 1 sets the natural length scale (not policy std).
  wmix_divergence(a0, b0, a1, b1) -> per-(s, j) D_mix = 0.5*(mu1 - mu0)^2 + (log sig1 - log sig0)^2
      with mu = 2*alpha/(alpha + beta) - 1, sig = 2*sqrt(alpha*beta / ((alpha+beta)^2 * (alpha+beta+1))).
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from cleanrl.shared.runtime import configure_runtime

DEVICE = torch.device("cuda")
DTYPE = torch.float64
TRAINER_PATH = Path(__file__).resolve().parents[1] / "cleanrl" / "ppo_continuous_action_qsd_opt_v1.py"


@pytest.fixture(scope="module")
def mod():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    if not TRAINER_PATH.exists():
        pytest.fail(f"trainer not found: {TRAINER_PATH}")
    spec = importlib.util.spec_from_file_location("qsd_opt_v1", TRAINER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _zero_sum_orthonormal_basis(k: int, device, dtype) -> torch.Tensor:
    """Helmert orthonormal basis U of shape (K-1, K): U @ 1 = 0, U @ U.T = I_{K-1}, U.T @ U = I_K - 11'/K."""
    rows = []
    for r in range(1, k):
        v = torch.zeros(k, device=device, dtype=dtype)
        v[:r] = 1.0
        v[r] = -float(r)
        v /= math.sqrt(r * (r + 1))
        rows.append(v)
    return torch.stack(rows, 0)


def _sample_cov_unbiased(q: torch.Tensor) -> torch.Tensor:
    """Unbiased (K-1) sample covariance across heads for q of shape (N, K) -> (N, N)."""
    centered = q - q.mean(-1, keepdim=True)
    return (centered @ centered.T) / (q.shape[-1] - 1)


def test_centered_gaussian_z_exact_covariance_and_zero_sum(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(11)
    for k in (2, 4, 8):
        m = 200_000
        z = mod.sample_centered_gaussian_z((m,), k, device=DEVICE, dtype=DTYPE, generator=gen)
        assert z.shape == (m, k)
        assert z.sum(-1).abs().max() < 1e-12
        # Exact population covariance of u - mean(u) is I_K - (1/K) 11^T (NO K/(K-1) rescaling!).
        emp_cov = (z.T @ z) / m
        expected = torch.eye(k, device=DEVICE, dtype=DTYPE) - torch.full((k, k), 1.0 / k, device=DEVICE, dtype=DTYPE)
        torch.testing.assert_close(emp_cov, expected, rtol=0, atol=0.015)


def test_continuous_span_exact_mean_antithetic_and_joint_covariance(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(17)
    n = 24
    for k in (2, 4, 8):
        q = torch.randn(n, k, device=DEVICE, dtype=DTYPE, generator=gen) * 7.0 + 13.0
        q_bar = q.mean(-1)
        cov_ens = _sample_cov_unbiased(q)
        basis = _zero_sum_orthonormal_basis(k, DEVICE, DTYPE)  # (K-1, K)
        for c_cal in (0.7, 2.3):
            # Zero index reproduces exact Qbar.
            z0 = torch.zeros(n, k, device=DEVICE, dtype=DTYPE)
            torch.testing.assert_close(mod.continuous_span_q(q, z0, c_cal), q_bar, rtol=0, atol=1e-12)
            # Antithetic symmetry: 0.5 * (Q_{+z} + Q_{-z}) == Qbar identically.
            z = mod.sample_centered_gaussian_z((n,), k, device=DEVICE, dtype=DTYPE, generator=gen)
            qp = mod.continuous_span_q(q, z, c_cal)
            qm = mod.continuous_span_q(q, -z, c_cal)
            torch.testing.assert_close(0.5 * (qp + qm), q_bar, rtol=0, atol=1e-12)
            # Exact analytical population covariance via orthonormal basis of {z : sum z = 0}:
            # since z = basis^T xi with xi ~ N(0, I_{K-1}), Cov_z(Q_z) = sum_r (Q_{u_r} - Qbar)(Q_{u_r} - Qbar)^T.
            q_basis = mod.continuous_span_q(q[None], basis[:, None], c_cal)  # (K-1, N)
            dev = q_basis - q_bar[None]
            exact_cov = dev.T @ dev
            torch.testing.assert_close(exact_cov, (c_cal**2) * cov_ens, rtol=1e-12, atol=1e-12)
            # Monte-Carlo covariance check with random centered z draws.
            m = 80_000
            zm = mod.sample_centered_gaussian_z((m,), k, device=DEVICE, dtype=DTYPE, generator=gen)
            q_mc = mod.continuous_span_q(q[None], zm[:, None], c_cal)  # (M, N)
            q_mc_centered = q_mc - q_bar[None]
            mc_cov = (q_mc_centered.T @ q_mc_centered) / m
            torch.testing.assert_close(mc_cov, (c_cal**2) * cov_ens, rtol=0.03, atol=0.03 * float(cov_ens.diag().max()) * (c_cal**2))


def test_continuous_span_weights_sum_one_and_state_shift_invariance(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(23)
    n, k = 32, 8
    # Even uncentered z must produce weights summing to 1 (defensive centering in continuous_span_weights).
    raw_z = torch.randn(n, k, device=DEVICE, dtype=DTYPE, generator=gen) + 5.0
    w = mod.continuous_span_weights(raw_z, 1.9)
    torch.testing.assert_close(w.sum(-1), torch.ones(n, device=DEVICE, dtype=DTYPE), rtol=0, atol=1e-12)
    q1 = torch.randn(n, k, device=DEVICE, dtype=DTYPE, generator=gen)
    q2 = torch.randn(n, k, device=DEVICE, dtype=DTYPE, generator=gen)
    shift = torch.randn(n, 1, device=DEVICE, dtype=DTYPE, generator=gen) * 100.0
    # Shared state offset shifts Q_z by +shift and cancels identically in any action contrast Q_z(a1) - Q_z(a2).
    qz1 = mod.continuous_span_q(q1, raw_z, 1.9)
    qz1_s = mod.continuous_span_q(q1 + shift, raw_z, 1.9)
    torch.testing.assert_close(qz1_s - qz1, shift.squeeze(-1), rtol=1e-12, atol=1e-11)
    diff_raw = mod.continuous_span_q(q1, raw_z, 1.9) - mod.continuous_span_q(q2, raw_z, 1.9)
    diff_shifted = mod.continuous_span_q(q1 + shift, raw_z, 1.9) - mod.continuous_span_q(q2 + shift, raw_z, 1.9)
    torch.testing.assert_close(diff_shifted, diff_raw, rtol=1e-12, atol=1e-11)


def test_continuous_span_action_gradient_covariance(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(29)
    n, k, d = 16, 8, 6
    c_cal = 2.15
    w_lin = torch.randn(k, d, device=DEVICE, dtype=DTYPE, generator=gen)
    w_quad = torch.randn(k, d, device=DEVICE, dtype=DTYPE, generator=gen) * 0.3
    actions = (torch.rand(n, d, device=DEVICE, dtype=DTYPE, generator=gen) * 2 - 1).requires_grad_(True)

    def eval_heads(a):
        return (a[:, None] * w_lin[None]).sum(-1) + (a[:, None].square() * w_quad[None]).sum(-1)

    q = eval_heads(actions)  # (N, K)
    # Reference per-head action gradients (N, K, d)
    g_heads = torch.stack([torch.autograd.grad(q[:, h].sum(), actions, retain_graph=True)[0] for h in range(k)], 1)
    g_centered = g_heads - g_heads.mean(1, keepdim=True)
    ref_g_cov = torch.einsum("nki,nkj->nij", g_centered, g_centered) / (k - 1)

    # Exact gradient covariance of Q_z^cal over the (K-1) zero-sum orthonormal basis
    basis = _zero_sum_orthonormal_basis(k, DEVICE, DTYPE)
    g_bar = g_heads.mean(1)
    g_basis = []
    for r in range(k - 1):
        zr = basis[r].expand(n, -1)
        qr = mod.continuous_span_q(eval_heads(actions), zr, c_cal)
        (gr,) = torch.autograd.grad(qr.sum(), actions)
        g_basis.append(gr - g_bar)
    g_basis = torch.stack(g_basis, 1)  # (N, K-1, d)
    span_g_cov = torch.einsum("nri,nrj->nij", g_basis, g_basis)
    torch.testing.assert_close(span_g_cov, (c_cal**2) * ref_g_cov, rtol=1e-12, atol=1e-12)


def test_gain_c_cal_invariance_and_step_size_invariance(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(31)
    n = 512
    c_true = 2.35
    # Exact recovery across varying Q-scales (a_t) and step sizes (r_t)
    num, den = 0.0, 0.0
    for step_idx in range(1, 25):
        a_t = 0.4 + 0.3 * step_idx
        r_t = 0.05 + 0.04 * (step_idx % 5)
        sigma = (torch.rand(n, device=DEVICE, dtype=DTYPE, generator=gen) + 0.1) * r_t * a_t
        # Construct delta_g with exact RMS(delta_g) == c_true * RMS(sigma)
        raw_err = torch.randn(n, device=DEVICE, dtype=DTYPE, generator=gen)
        delta_g = raw_err * (c_true * sigma.square().mean().sqrt() / raw_err.square().mean().sqrt())
        num, den, c_cal = mod.gain_c_cal_update(num, den, delta_g, sigma, a_t, decay=0.9)
    assert abs(c_cal - c_true) < 1e-12

    # Double invariance: (1) Q -> 37 Q leaves c_cal unchanged; (2) sigma -> 19 sigma scales c_cal by 1/19
    sigma = torch.rand(n, device=DEVICE, dtype=DTYPE, generator=gen) + 0.2
    delta_g = torch.randn(n, device=DEVICE, dtype=DTYPE, generator=gen) * 0.7
    a_t = 1.7
    _, _, c_base = mod.gain_c_cal_update(0.0, 0.0, delta_g, sigma, a_t)
    _, _, c_q37 = mod.gain_c_cal_update(0.0, 0.0, 37.0 * delta_g, 37.0 * sigma, 37.0 * a_t)
    _, _, c_s19 = mod.gain_c_cal_update(0.0, 0.0, delta_g, 19.0 * sigma, a_t)
    assert abs(c_q37 - c_base) < 1e-12
    assert abs(19.0 * c_s19 - c_base) < 1e-12


def test_continuous_span_matches_k2_twin(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(37)
    n = 32
    q = torch.randn(n, 2, device=DEVICE, dtype=DTYPE, generator=gen) * 5.0
    basis = _zero_sum_orthonormal_basis(2, DEVICE, DTYPE)  # (1, 2) = [1/sqrt(2), -1/sqrt(2)]
    q_b = mod.continuous_span_q(q, basis.expand(n, -1), 1.0)
    var_span = (q_b - q.mean(-1)).square()
    # Unbiased K-1=1 sample variance of two values (q0, q1) is 0.5 * (q0 - q1)^2.
    expected = 0.5 * (q[:, 0] - q[:, 1]).square()
    torch.testing.assert_close(var_span, expected, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# W_mix geodesically complete displacement metric tests
# ---------------------------------------------------------------------------
def _ref_mu_logsig(alpha: torch.Tensor, beta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = alpha + beta
    mu = 2.0 * alpha / s - 1.0
    log_sig = math.log(2.0) + 0.5 * (alpha.log() + beta.log() - 2.0 * s.log() - (s + 1.0).log())
    return mu, log_sig


def test_wmix_blocks_exact_and_spd(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(41)
    # Cover low, mid, and high concentration regimes including skewed boundary actions.
    alpha = torch.exp(torch.empty(256, 6, device=DEVICE, dtype=DTYPE).uniform_(math.log(1.05), math.log(300.0), generator=gen))
    beta = torch.exp(torch.empty(256, 6, device=DEVICE, dtype=DTYPE).uniform_(math.log(1.05), math.log(300.0), generator=gen))
    aa, bb, cross = mod.wmix_blocks(alpha, beta)
    assert aa.shape == bb.shape == cross.shape == alpha.shape

    s = alpha + beta
    dmu_a, dmu_b = 2.0 * beta / (s * s), -2.0 * alpha / (s * s)
    common = -2.0 / s - 1.0 / (s + 1.0)
    dls_a, dls_b = 0.5 * (1.0 / alpha + common), 0.5 * (1.0 / beta + common)
    ref_aa = dmu_a * dmu_a + 2.0 * dls_a * dls_a
    ref_bb = dmu_b * dmu_b + 2.0 * dls_b * dls_b
    ref_cross = dmu_a * dmu_b + 2.0 * dls_a * dls_b
    torch.testing.assert_close(aa, ref_aa, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(bb, ref_bb, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(cross, ref_cross, rtol=1e-12, atol=1e-12)
    # Strict SPD everywhere.
    det = aa * bb - cross * cross
    assert bool((aa > 0).all() and (bb > 0).all() and (det > 0).all())


def test_wmix_divergence_properties_and_symmetry(mod):
    gen = torch.Generator(device=DEVICE).manual_seed(43)
    a0 = 1.1 + torch.rand(128, 6, device=DEVICE, dtype=DTYPE, generator=gen) * 120.0
    b0 = 1.1 + torch.rand(128, 6, device=DEVICE, dtype=DTYPE, generator=gen) * 120.0
    a1 = 1.1 + torch.rand(128, 6, device=DEVICE, dtype=DTYPE, generator=gen) * 120.0
    b1 = 1.1 + torch.rand(128, 6, device=DEVICE, dtype=DTYPE, generator=gen) * 120.0
    d00 = mod.wmix_divergence(a0, b0, a0, b0)
    assert d00.shape == a0.shape
    torch.testing.assert_close(d00, torch.zeros_like(a0), rtol=0, atol=1e-15)
    d01 = mod.wmix_divergence(a0, b0, a1, b1)
    d10 = mod.wmix_divergence(a1, b1, a0, b0)
    assert bool((d01 > 0).all())
    torch.testing.assert_close(d01, d10, rtol=1e-12, atol=1e-12)
    mu0, ls0 = _ref_mu_logsig(a0, b0)
    mu1, ls1 = _ref_mu_logsig(a1, b1)
    ref = 0.5 * (mu1 - mu0).square() + (ls1 - ls0).square()
    torch.testing.assert_close(d01, ref, rtol=1e-12, atol=1e-12)


def test_wmix_hessian_matches_kl_fisher_convention(mod):
    """Pin the exact 1:1 Hessian convention matching KL <-> Beta Fisher in v7:
      Hessian_{(a1, b1)} wmix_divergence(a0, b0, a1, b1) |_{1=0} == 1.0 * wmix_blocks(a0, b0)
    so D_mix(phi0, phi0 + d) = 0.5 * d^T W_mix d + O(|d|^3) and proposed = sqrt(2*budget / (d^T W d))
    has ZERO silent factor-of-2 discrepancy."""
    gen = torch.Generator(device=DEVICE).manual_seed(47)
    n, d = 64, 6
    a0 = 1.2 + torch.rand(n, d, device=DEVICE, dtype=DTYPE, generator=gen) * 150.0
    b0 = 1.2 + torch.rand(n, d, device=DEVICE, dtype=DTYPE, generator=gen) * 150.0
    aa, bb, cross = mod.wmix_blocks(a0, b0)

    # First verify KL <-> Fisher convention itself is 1.0x (pinning the reference convention).
    a_kl = a0.clone().requires_grad_(True)
    b_kl = b0.clone().requires_grad_(True)
    kl_sum = torch.distributions.kl_divergence(
        torch.distributions.Beta(a0, b0, validate_args=False),
        torch.distributions.Beta(a_kl, b_kl, validate_args=False),
    ).sum()
    g_a_kl, g_b_kl = torch.autograd.grad(kl_sum, (a_kl, b_kl), create_graph=True)
    h_aa_kl, h_ab_kl = torch.autograd.grad(g_a_kl.sum(), (a_kl, b_kl), retain_graph=True)
    _, h_bb_kl = torch.autograd.grad(g_b_kl.sum(), (a_kl, b_kl))
    common = -torch.polygamma(1, a0 + b0)
    torch.testing.assert_close(h_aa_kl, torch.polygamma(1, a0) + common, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(h_bb_kl, torch.polygamma(1, b0) + common, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(h_ab_kl, common, rtol=1e-10, atol=1e-10)

    # Now verify wmix_divergence has the EXACT SAME 1.0x Hessian == wmix_blocks.
    a1 = a0.clone().requires_grad_(True)
    b1 = b0.clone().requires_grad_(True)
    div_sum = mod.wmix_divergence(a0, b0, a1, b1).sum()
    g_a, g_b = torch.autograd.grad(div_sum, (a1, b1), create_graph=True)
    torch.testing.assert_close(g_a, torch.zeros_like(a0), rtol=0, atol=1e-14)
    torch.testing.assert_close(g_b, torch.zeros_like(b0), rtol=0, atol=1e-14)
    h_aa, h_ab = torch.autograd.grad(g_a.sum(), (a1, b1), retain_graph=True)
    h_ba, h_bb = torch.autograd.grad(g_b.sum(), (a1, b1))
    torch.testing.assert_close(h_aa, aa, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(h_bb, bb, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(h_ab, cross, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(h_ba, cross, rtol=1e-11, atol=1e-11)

    # Second-order Taylor expansion check: D_mix(phi0, phi0 + eps*v) / (0.5 * eps^2 * v^T W_mix v) == 1.0.
    va = torch.randn(n, d, device=DEVICE, dtype=DTYPE, generator=gen)
    vb = torch.randn(n, d, device=DEVICE, dtype=DTYPE, generator=gen)
    eps = 1e-6
    exact_d = mod.wmix_divergence(a0, b0, a0 + eps * va, b0 + eps * vb).sum(-1).mean()
    quad_d = 0.5 * (eps**2) * (aa * va * va + 2.0 * cross * va * vb + bb * vb * vb).sum(-1).mean()
    torch.testing.assert_close(exact_d / quad_d, torch.ones((), device=DEVICE, dtype=DTYPE), rtol=1e-5, atol=1e-5)


def test_wmix_logit_conditioning_vs_fisher(mod):
    """Regression: median logit-space condition number at conc~150 under v7's softplus
    head is < 20 for W_mix vs > 100 for Fisher."""
    from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import beta_shapes

    gen = torch.Generator(device=DEVICE).manual_seed(53)
    n, d = 512, 6
    l_a = torch.empty(n, d, device=DEVICE, dtype=DTYPE).uniform_(25.0, 125.0, generator=gen)
    l_b = torch.empty(n, d, device=DEVICE, dtype=DTYPE).uniform_(25.0, 125.0, generator=gen)
    logits = torch.cat((l_a, l_b), -1).requires_grad_(True)
    alpha, beta = beta_shapes(logits, "softplus")
    da_dl = torch.autograd.grad(alpha.sum(), logits, retain_graph=True)[0]
    db_dl = torch.autograd.grad(beta.sum(), logits)[0]
    J = torch.stack((
        torch.stack((da_dl[:, :d], da_dl[:, d:]), -1),
        torch.stack((db_dl[:, :d], db_dl[:, d:]), -1),
    ), -2)  # (N, d, 2, 2)

    a, b = alpha.detach(), beta.detach()
    assert 130.0 < float((a + b).mean()) < 175.0
    waa, wbb, wcross = mod.wmix_blocks(a, b)
    W_ab = torch.stack((torch.stack((waa, wcross), -1), torch.stack((wcross, wbb), -1)), -2)
    cf = -torch.polygamma(1, a + b)
    F_ab = torch.stack((torch.stack((torch.polygamma(1, a) + cf, cf), -1), torch.stack((cf, torch.polygamma(1, b) + cf), -1)), -2)

    W_log = J.transpose(-1, -2) @ W_ab @ J
    F_log = J.transpose(-1, -2) @ F_ab @ J
    ew = torch.linalg.eigvalsh(W_log)
    ef = torch.linalg.eigvalsh(F_log)
    cond_wmix = float((ew[..., 1] / ew[..., 0].clamp_min(1e-30)).median())
    cond_fisher = float((ef[..., 1] / ef[..., 0].clamp_min(1e-30)).median())
    assert cond_wmix < 20.0, f"W_mix median logit cond# too high: {cond_wmix:.2f}"
    assert cond_fisher > 100.0, f"Fisher median logit cond# unexpectedly low: {cond_fisher:.2f}"
