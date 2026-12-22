"""Independent CUDA float64 math tests for qsd_bayes_trust_v1 (Section 6.5 spec).

Loads cleanrl/ppo_continuous_action_qsd_bayes_trust_v1.py dynamically by path
and validates every exposed primitive against independent dense reference solvers
and exact optimality / invariance theorems.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch
from torch.distributions import Beta

from cleanrl.shared.runtime import configure_runtime

TRAINER_PATH = Path(__file__).resolve().parents[1] / "cleanrl" / "ppo_continuous_action_qsd_bayes_trust_v3.py"
DEVICE = torch.device("cuda")
DTYPE = torch.float64


@pytest.fixture(scope="module")
def mod():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for qsd_bayes_trust_v1 tests")
    if not TRAINER_PATH.is_file():
        pytest.skip(f"Trainer not yet present at {TRAINER_PATH}")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    spec = importlib.util.spec_from_file_location("qsd_bayes_trust_v1", TRAINER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_pd_2x2(batch: int, gen: torch.Generator, ill_conditioned: bool = False) -> torch.Tensor:
    """Random strictly positive-definite 2x2 matrices on CUDA float64."""
    if ill_conditioned:
        # High-concentration Beta Fisher blocks have condition numbers ~1e2..1e3.
        alpha = torch.empty(batch, device=DEVICE, dtype=DTYPE).uniform_(1.5, 120.0, generator=gen)
        beta = torch.empty(batch, device=DEVICE, dtype=DTYPE).uniform_(1.5, 120.0, generator=gen)
        common = -torch.polygamma(1, alpha + beta)
        aa = torch.polygamma(1, alpha) + common
        bb = torch.polygamma(1, beta) + common
        return torch.stack((torch.stack((aa, common), -1), torch.stack((common, bb), -1)), -2)
    a = torch.randn(batch, 2, 2, device=DEVICE, dtype=DTYPE, generator=gen)
    eye = torch.eye(2, device=DEVICE, dtype=DTYPE).expand(batch, 2, 2)
    return a.transpose(-1, -2) @ a + 0.25 * eye


def _ref_socp_dense_bisection(H: torch.Tensor, Sigma: torch.Tensor, gbar: torch.Tensor, kappa: torch.Tensor):
    """Independent reference solver for max_d gbar^T d - 0.5 d^T H d - kappa sqrt(d^T Sigma d).

    Uses exact 2x2 dual norm for deadzone detection and 100-step monotone bisection
    on f(nu) = nu * sqrt(d(nu)^T Sigma d(nu)) = kappa where d(nu) = (H + nu Sigma)^-1 gbar.
    """
    eye = torch.eye(2, device=H.device, dtype=H.dtype).expand_as(Sigma)
    S_reg = Sigma + 1e-12 * eye
    dual_norm = (gbar * torch.linalg.solve(S_reg, gbar.unsqueeze(-1)).squeeze(-1)).sum(-1).clamp_min(0.0).sqrt()
    active = dual_norm > kappa

    lo = torch.zeros_like(dual_norm)
    hi = torch.full_like(dual_norm, 1.0)
    # Bracket upper bound hi so f(hi) >= kappa on all active rows.
    for _ in range(40):
        M = H + hi[..., None, None] * Sigma
        d_hi = torch.linalg.solve(M, gbar.unsqueeze(-1)).squeeze(-1)
        f_hi = hi * (d_hi * (Sigma @ d_hi.unsqueeze(-1)).squeeze(-1)).sum(-1).clamp_min(0.0).sqrt()
        need_more = active & (f_hi < kappa)
        if not need_more.any():
            break
        hi = torch.where(need_more, hi * 4.0, hi)

    for _ in range(96):
        mid = 0.5 * (lo + hi)
        M = H + mid[..., None, None] * Sigma
        d_m = torch.linalg.solve(M, gbar.unsqueeze(-1)).squeeze(-1)
        f_m = mid * (d_m * (Sigma @ d_m.unsqueeze(-1)).squeeze(-1)).sum(-1).clamp_min(0.0).sqrt()
        below = f_m < kappa
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)

    nu = torch.where(active, 0.5 * (lo + hi), torch.zeros_like(dual_norm))
    d_act = torch.linalg.solve(H + nu[..., None, None] * Sigma, gbar.unsqueeze(-1)).squeeze(-1)
    d = torch.where(active.unsqueeze(-1), d_act, torch.zeros_like(d_act))
    return nu, d, active


def _unit_circle_dirs(n_dirs: int = 32) -> torch.Tensor:
    angles = torch.linspace(0.0, 2.0 * math.pi, n_dirs + 1, device=DEVICE, dtype=DTYPE)[:-1]
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


def test_odd_epinet_exact_antisymmetry(mod):
    """Test 1: Exact oddness E(x,-z) = -E(x,z), E(x,0) = 0, antithetic mean & odd dE/dx."""
    gen = torch.Generator(device=DEVICE).manual_seed(101)
    in_dim, d_z, batch = 23, 16, 32
    epinet = mod.OddEpinet(in_dim=in_dim, d_z=d_z, width=64, prior_scale=1.0).to(device=DEVICE, dtype=DTYPE)

    x = torch.randn(batch, in_dim, device=DEVICE, dtype=DTYPE, generator=gen)
    z_half = torch.randn(8, batch, d_z, device=DEVICE, dtype=DTYPE, generator=gen)
    z_pos = z_half[0]
    z_zero = torch.zeros_like(z_pos)

    def check_odd_properties():
        e_pos = epinet(x, z_pos)
        e_neg = epinet(x, -z_pos)
        e_zero = epinet(x, z_zero)
        assert e_pos.shape == (batch,)
        assert torch.isfinite(e_pos).all()
        torch.testing.assert_close(e_neg, -e_pos, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(e_zero, torch.zeros_like(e_zero), rtol=0.0, atol=1e-12)

        # Antithetic posterior preserves exact mean q_bar with nonzero epistemic spread.
        z_anti = torch.cat((z_half, -z_half), dim=0)  # (16, B, d_z)
        x_exp = x.unsqueeze(0).expand(16, -1, -1).reshape(16 * batch, in_dim)
        e_anti = epinet(x_exp, z_anti.reshape(16 * batch, d_z)).view(16, batch)
        q_bar = torch.randn(batch, device=DEVICE, dtype=DTYPE, generator=gen)
        q_post = q_bar.unsqueeze(0) + e_anti
        torch.testing.assert_close(q_post.mean(0), q_bar, rtol=1e-12, atol=1e-12)
        assert (e_anti.square().mean(0) > 1e-8).all()

        # Input gradient dE/dx must also be finite and strictly odd in z.
        x_req = x.detach().clone().requires_grad_(True)
        g_pos = torch.autograd.grad(epinet(x_req, z_pos).sum(), x_req)[0]
        g_neg = torch.autograd.grad(epinet(x_req, -z_pos).sum(), x_req)[0]
        assert torch.isfinite(g_pos).all()
        torch.testing.assert_close(g_neg, -g_pos, rtol=1e-11, atol=1e-11)

    # Check at initialization (frozen prior active, learned head typically zero).
    check_odd_properties()

    # Perturb all trainable parameters so the learned branch is nontrivial, then re-verify.
    with torch.no_grad():
        trainable = [p for p in epinet.parameters() if p.requires_grad]
        assert len(trainable) > 0, "OddEpinet must have trainable parameters"
        for p in trainable:
            p.add_(torch.randn(p.shape, device=DEVICE, dtype=DTYPE, generator=gen) * 0.25)
    check_odd_properties()


def test_socp_rank1_closed_form(mod):
    """Test 2: Exact Rank-1 SOCP KKT stationarity, subdifferential, and global optimality."""
    gen = torch.Generator(device=DEVICE).manual_seed(202)
    batch = 64
    H_rand = _make_pd_2x2(batch // 2, gen, ill_conditioned=False)
    H_beta = _make_pd_2x2(batch // 2, gen, ill_conditioned=True)
    H = torch.cat((H_rand, H_beta), dim=0)
    g = torch.randn(batch, 2, device=DEVICE, dtype=DTYPE, generator=gen)
    v = torch.randn(batch, 2, device=DEVICE, dtype=DTYPE, generator=gen)

    # Choose kappa to exercise both shrunk (|a| > kappa*b) and zeroed (|a| <= kappa*b) regimes.
    Hinv_g = torch.linalg.solve(H, g.unsqueeze(-1)).squeeze(-1)
    Hinv_v = torch.linalg.solve(H, v.unsqueeze(-1)).squeeze(-1)
    a = (v * Hinv_g).sum(-1)
    b = (v * Hinv_v).sum(-1)
    ratio = a.abs() / b.clamp_min(1e-12)
    kappa = torch.where(torch.arange(batch, device=DEVICE) % 2 == 0, 0.4 * ratio, 1.8 * ratio)

    d = mod.socp_rank1(H, g, v, kappa)
    assert d.shape == (batch, 2) and torch.isfinite(d).all()

    shrunk = a.abs() > kappa * b
    zeroed = ~shrunk
    assert shrunk.any() and zeroed.any()

    # KKT residual r = g - H d must equal kappa * sign(v^T d) * v on shrunk rows,
    # and satisfy v^T d == 0 with r collinear to v and |r.v| <= kappa ||v||^2 on zeroed rows.
    r = g - (H @ d.unsqueeze(-1)).squeeze(-1)
    vd = (v * d).sum(-1)
    torch.testing.assert_close(
        r[shrunk],
        (kappa[shrunk] * vd[shrunk].sign()).unsqueeze(-1) * v[shrunk],
        rtol=1e-10,
        atol=1e-10,
    )
    torch.testing.assert_close(vd[zeroed], torch.zeros_like(vd[zeroed]), rtol=0.0, atol=1e-11)
    v_norm2 = v[zeroed].square().sum(-1)
    lam = (r[zeroed] * v[zeroed]).sum(-1) / v_norm2
    torch.testing.assert_close(r[zeroed], lam.unsqueeze(-1) * v[zeroed], rtol=1e-10, atol=1e-10)
    assert (lam.abs() <= kappa[zeroed] + 1e-10).all()

    # Independent global optimality dominance across 32 perturbation directions x 3 radii.
    def obj(x):
        hx = (H @ x.unsqueeze(-1)).squeeze(-1)
        return (g * x).sum(-1) - 0.5 * (x * hx).sum(-1) - kappa * (v * x).sum(-1).abs()

    j_star = obj(d)
    tol = 1e-11 * (1.0 + j_star.abs())
    dirs = _unit_circle_dirs(32)
    for eps in (1e-3, 1e-5, 1e-7):
        for u in dirs:
            j_pert = obj(d + eps * u)
            assert (j_star >= j_pert - tol).all()

    # Edge case: kappa = 0 recovers exact H^-1 g.
    d_zero_k = mod.socp_rank1(H, g, v, torch.zeros_like(kappa))
    torch.testing.assert_close(d_zero_k, Hinv_g, rtol=1e-10, atol=1e-10)


def test_socp_general_kkt_residual(mod):
    """Test 3: General M=16 2x2 SOCP KKT residual, deadzone, and independent bisection parity."""
    gen = torch.Generator(device=DEVICE).manual_seed(303)
    batch, M = 64, 16
    H = torch.cat(
        (_make_pd_2x2(batch // 2, gen, ill_conditioned=False), _make_pd_2x2(batch // 2, gen, ill_conditioned=True)),
        dim=0,
    )
    V = torch.randn(batch, M, 2, device=DEVICE, dtype=DTYPE, generator=gen)
    Sigma = (V.transpose(-1, -2) @ V) / M
    gbar = torch.randn(batch, 2, device=DEVICE, dtype=DTYPE, generator=gen)

    # Set kappa cleanly above dual norm on half the rows (deadzone) and below on the other half (active).
    dual_norm = (gbar * torch.linalg.solve(Sigma, gbar.unsqueeze(-1)).squeeze(-1)).sum(-1).clamp_min(0.0).sqrt()
    kappa = torch.where(torch.arange(batch, device=DEVICE) % 2 == 0, 0.35 * dual_norm, 1.65 * dual_norm)

    nu_ref, d_ref, active_ref = _ref_socp_dense_bisection(H, Sigma, gbar, kappa)

    # Test both production newton_steps=6 and tight newton_steps=16.
    nu6, d6, active6 = mod.socp_kkt_nu(H, Sigma, gbar, kappa, newton_steps=6)
    nu16, d16, active16 = mod.socp_kkt_nu(H, Sigma, gbar, kappa, newton_steps=16)

    assert nu6.shape == (batch,) and d6.shape == (batch, 2) and active6.shape == (batch,)
    assert torch.isfinite(nu6).all() and torch.isfinite(d6).all()
    assert torch.equal(active6.bool(), active_ref)
    assert torch.equal(active16.bool(), active_ref)

    # Deadzone rows must have exact d == 0.
    dead = ~active_ref
    torch.testing.assert_close(d6[dead], torch.zeros_like(d6[dead]), rtol=0.0, atol=1e-11)
    torch.testing.assert_close(d16[dead], torch.zeros_like(d16[dead]), rtol=0.0, atol=1e-11)

    # Active rows: exact KKT linear system (H + nu Sigma) d = gbar and complementarity nu ||d||_Sigma = kappa.
    act = active_ref
    assert (nu6[act] >= 0).all() and (nu16[act] >= 0).all()
    for nu, d, kkt_tol, d_tol in ((nu6, d6, 1e-4, 1e-4), (nu16, d16, 1e-9, 1e-8)):
        M_mat = H[act] + nu[act, None, None] * Sigma[act]
        lin_resid = ((M_mat @ d[act].unsqueeze(-1)).squeeze(-1) - gbar[act]).norm(dim=-1)
        s_norm = (d[act] * (Sigma[act] @ d[act].unsqueeze(-1)).squeeze(-1)).sum(-1).clamp_min(0.0).sqrt()
        comp_resid = (nu[act] * s_norm - kappa[act]).abs()
        assert (lin_resid < kkt_tol).all(), f"Max linear KKT residual {lin_resid.max().item():.2e}"
        assert (comp_resid < kkt_tol).all(), f"Max complementarity residual {comp_resid.max().item():.2e}"
        torch.testing.assert_close(d[act], d_ref[act], rtol=d_tol, atol=d_tol)

    # Global SOCP objective dominance around d16.
    def obj(x):
        hx = (H @ x.unsqueeze(-1)).squeeze(-1)
        sx = (x * (Sigma @ x.unsqueeze(-1)).squeeze(-1)).sum(-1).clamp_min(0.0).sqrt()
        return (gbar * x).sum(-1) - 0.5 * (x * hx).sum(-1) - kappa * sx

    j_star = obj(d16)
    tol = 1e-9 * (1.0 + j_star.abs())
    for u in _unit_circle_dirs(32):
        assert (j_star >= obj(d16 + 1e-4 * u) - tol).all()

    # Consistency with rank-1 solver when Sigma = v v^T (+ tiny numerical jitter).
    v = torch.randn(16, 2, device=DEVICE, dtype=DTYPE, generator=gen)
    H16 = _make_pd_2x2(16, gen)
    g16 = torch.randn(16, 2, device=DEVICE, dtype=DTYPE, generator=gen)
    k16 = torch.full((16,), 0.3, device=DEVICE, dtype=DTYPE)
    S_r1 = v.unsqueeze(-1) * v.unsqueeze(-2) + 1e-12 * torch.eye(2, device=DEVICE, dtype=DTYPE)
    d_r1 = mod.socp_rank1(H16, g16, v, k16)
    _, d_gen, _ = mod.socp_kkt_nu(H16, S_r1, g16, k16, newton_steps=20)
    torch.testing.assert_close(d_gen, d_r1, rtol=1e-4, atol=1e-4)


def test_pm_ce_convergence_and_scale_preservation(mod):
    """Test 4: LCB-pinned pm_ce KL accuracy, shift/scale invariance, gradient parity & 3-regime signs."""
    gen = torch.Generator(device=DEVICE).manual_seed(404)
    K = 16
    q = torch.randn(16, 24, K, device=DEVICE, dtype=DTYPE, generator=gen)

    # 1. Exact categorical KL = eps across multiple trust budgets.
    for eps in (0.01, 0.03, 0.10, 0.30):
        eta = mod.solve_pm_ce_eta(q, eps, iters=40)
        p = mod.pm_ce_weights(q, eta)
        assert eta.shape == q.shape[:-1] and p.shape == q.shape
        assert torch.isfinite(eta).all() and torch.isfinite(p).all()
        assert (p >= 0).all()
        torch.testing.assert_close(p.sum(-1), torch.ones_like(eta), rtol=1e-11, atol=1e-11)
        kl = (p * (p.clamp_min(1e-30).log() + math.log(K))).sum(-1)
        torch.testing.assert_close(kl, torch.full_like(kl, eps), rtol=1e-3, atol=1e-5)

    # 2. Constant-Q rows must yield exact uniform weights 1/K with no NaNs.
    q_const = torch.full((8, K), 7.25, device=DEVICE, dtype=DTYPE)
    eta_c = mod.solve_pm_ce_eta(q_const, 0.05, iters=40)
    p_c = mod.pm_ce_weights(q_const, eta_c)
    assert torch.isfinite(p_c).all()
    torch.testing.assert_close(p_c, torch.full_like(p_c, 1.0 / K), rtol=1e-12, atol=1e-12)

    # 3. Shift & scale equivariance + exact pathwise payoff-scale preservation (no 1/std(Q) blow-up!).
    eps = 0.10
    q_base = torch.randn(12, K, device=DEVICE, dtype=DTYPE, generator=gen)
    eta_1 = mod.solve_pm_ce_eta(q_base, eps, iters=40)
    p_1 = mod.pm_ce_weights(q_base, eta_1)
    q_scaled = 5.0 * q_base + 13.7
    eta_5 = mod.solve_pm_ce_eta(q_scaled, eps, iters=40)
    p_5 = mod.pm_ce_weights(q_scaled, eta_5)
    torch.testing.assert_close(p_5, p_1, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(eta_5, 5.0 * eta_1, rtol=1e-3, atol=1e-4)

    # Verify grad of E_z[sg[eta] * log mean exp(Q / sg[eta])] == E_z[sum_k p_k grad Q_k],
    # scales linearly by 5x under Q -> 5Q, and diverges from unnormalized log E_z[Z_z].
    a = torch.full((12, 6), 12.0, device=DEVICE, dtype=DTYPE, requires_grad=True)
    b = torch.full((12, 6), 12.0, device=DEVICE, dtype=DTYPE, requires_grad=True)
    draws = Beta(a, b).rsample((K,)).clamp(1e-6, 1.0 - 1e-6).permute(1, 0, 2)  # (B, K, 6)
    q_diff = (draws[..., 0] - 0.5) - 0.5 * (draws - 0.5).square().sum(-1)  # (B, K)
    eta_d = mod.solve_pm_ce_eta(q_diff.detach(), eps, iters=40).detach()
    p_d = mod.pm_ce_weights(q_diff.detach(), eta_d).detach()

    lse_obj = (eta_d * ((q_diff / eta_d.unsqueeze(-1)).logsumexp(-1) - math.log(K))).mean()
    lin_obj = (p_d * q_diff).sum(-1).mean()
    g_lse = torch.autograd.grad(lse_obj, (a, b), retain_graph=True)
    g_lin = torch.autograd.grad(lin_obj, (a, b), retain_graph=True)
    torch.testing.assert_close(g_lse[0], g_lin[0], rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(g_lse[1], g_lin[1], rtol=1e-10, atol=1e-10)

    q_diff5 = 5.0 * q_diff
    eta_d5 = mod.solve_pm_ce_eta(q_diff5.detach(), eps, iters=40).detach()
    p_d5 = mod.pm_ce_weights(q_diff5.detach(), eta_d5).detach()
    g_lin5 = torch.autograd.grad((p_d5 * q_diff5).sum(-1).mean(), (a, b))
    torch.testing.assert_close(g_lin5[0], 5.0 * g_lin[0], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(g_lin5[1], 5.0 * g_lin[1], rtol=1e-4, atol=1e-5)

    # Normalized E_z[eta log Z_z] vs unnormalized MGF eta log E_z[Z_z] must differ strictly when spread varies.
    q_m = torch.randn(16, 12, K, device=DEVICE, dtype=DTYPE, generator=gen)
    eta_m = mod.solve_pm_ce_eta(q_m, eps, iters=40)
    log_z = (q_m / eta_m.unsqueeze(-1)).logsumexp(-1) - math.log(K)  # (M, B)
    norm_pm = (eta_m * log_z).mean(0)
    unnorm_mgf = eta_m.mean(0) * (log_z.logsumexp(0) - math.log(16))
    assert (unnorm_mgf - norm_pm).abs().mean().item() > 1e-3

    # 4. 3-regime 6D Beta equilibrium sign verification:
    #    - converged peak (g=0, tau=0): collapses (dk > 0)
    #    - climbing slope (g=1, tau=0): holds look-ahead entropy (dk < 0)
    #    - 2-peak posterior (g=0, tau=0.35): interior PM equilibrium (dk < 0 when sharp k=160, dk > 0 when broad k=10)
    N, M, D = 6000, 16, 6
    regimes = [
        ("peak", 0.0, 1.0, 0.0, 40.0, +1),
        ("slope", 1.0, 0.05, 0.0, 40.0, -1),
        ("2peak_sharp", 0.0, 1.0, 0.35, 160.0, -1),
        ("2peak_broad", 0.0, 1.0, 0.35, 10.0, +1),
    ]
    for name, g_val, h_val, tau_val, k_val, expected_sign in regimes:
        m = torch.full((N, D), 0.5, device=DEVICE, dtype=DTYPE, requires_grad=True)
        k_p = torch.full((N, D), k_val, device=DEVICE, dtype=DTYPE, requires_grad=True)
        torch.manual_seed(404)
        acts = Beta(m * k_p, (1.0 - m) * k_p).rsample((K,)).clamp(1e-6, 1.0 - 1e-6).permute(1, 0, 2)  # (N, K, D)
        half = torch.randn(M // 2, N, 1, D, device=DEVICE, dtype=DTYPE, generator=gen) * tau_val
        shifts = torch.cat((half, -half), dim=0)  # (M, N, 1, D)
        diff = acts.unsqueeze(0) - (0.5 + shifts)
        qz = g_val * (acts[..., 0].unsqueeze(0) - 0.5) - 0.5 * h_val * diff.square().sum(-1)  # (M, N, K)
        eta_r = mod.solve_pm_ce_eta(qz.detach(), 0.15, iters=40).detach()
        p_r = mod.pm_ce_weights(qz.detach(), eta_r).detach()
        gk = torch.autograd.grad((p_r * qz).sum(-1).mean(0).sum(), k_p)[0].mean().item()
        assert gk * expected_sign > 0.0, f"Regime {name}: expected dk sign {expected_sign}, got {gk:+.3e}"


def test_policy_ids_scale_invariance_and_noisy_tv(mod):
    """Test 5: Correlated Policy-IDS scale invariance, noisy-TV immunity, and irrelevant-OOD immunity."""
    gen = torch.Generator(device=DEVICE).manual_seed(505)
    B, K, M, D, d_z = 24, 16, 16, 6, 16
    obs_dim = 17
    epinet = mod.OddEpinet(in_dim=obs_dim + D, d_z=d_z, width=64, prior_scale=1.0).to(device=DEVICE, dtype=DTYPE)
    with torch.no_grad():
        for p in epinet.parameters():
            if p.requires_grad:
                p.add_(torch.randn(p.shape, device=DEVICE, dtype=DTYPE, generator=gen) * 0.1)

    obs = torch.randn(B, obs_dim, device=DEVICE, dtype=DTYPE, generator=gen)
    z_half = torch.randn(M // 2, 1, 1, d_z, device=DEVICE, dtype=DTYPE, generator=gen)
    z_anti = torch.cat((z_half, -z_half), dim=0).expand(M, B, K, d_z)
    sigma_ale = torch.empty(B, K, device=DEVICE, dtype=DTYPE).uniform_(0.2, 1.5, generator=gen)

    def ids_grad(scale: float):
        a = torch.full((B, D), 5.0, device=DEVICE, dtype=DTYPE, requires_grad=True)
        b = torch.full((B, D), 7.0, device=DEVICE, dtype=DTYPE, requires_grad=True)
        torch.manual_seed(505)
        acts = Beta(a, b).rsample((K,)).clamp(1e-6, 1.0 - 1e-6).permute(1, 0, 2)  # (B, K, D)
        q_bar = scale * (2.0 * acts[..., 0] - (acts - 0.5).square().sum(-1))  # (B, K)
        sa = torch.cat((obs.unsqueeze(1).expand(B, K, obs_dim), 2.0 * acts - 1.0), dim=-1)
        sa_m = sa.unsqueeze(0).expand(M, B, K, obs_dim + D).reshape(M * B * K, obs_dim + D)
        e_m = (scale * epinet(sa_m, z_anti.reshape(M * B * K, d_z))).view(M, B, K)
        q_z = q_bar.unsqueeze(0) + e_m  # (M, B, K)

        q_star = q_z.amax(dim=-1, keepdim=True)  # (M, B, 1)
        q_star_c = q_star - q_star.mean(dim=0, keepdim=True)
        # Antithetic e_m already has exact zero mean over M.
        cov = (e_m * q_star_c).mean(dim=0)  # (B, K)
        var_epi = e_m.square().mean(dim=0)  # (B, K)
        var_ale = (scale * sigma_ale).square()
        g_vr = cov.square() / (var_epi + var_ale)
        delta = (q_star - q_z).mean(dim=0)  # (B, K)
        lam = (delta.mean(-1) / (2.0 * g_vr.mean(-1).clamp_min(1e-12))).detach()
        obj = (q_bar + lam.unsqueeze(-1) * g_vr).mean()
        return torch.autograd.grad(obj, (a, b))

    # 1. Exact reward-scale invariance: scaling Q_z and sigma_ale by 17.3 scales grad by exact 17.3.
    g1 = ids_grad(1.0)
    g17 = ids_grad(17.3)
    torch.testing.assert_close(g17[0], 17.3 * g1[0], rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(g17[1], 17.3 * g1[1], rtol=1e-9, atol=1e-9)

    # 2. Noisy-TV immunity: huge aleatoric noise on action 0 kills its g_VR.
    q_z = torch.randn(M, B, K, device=DEVICE, dtype=DTYPE, generator=gen)
    q_z = q_z - q_z.mean(0, keepdim=True)
    q_star = q_z.amax(dim=-1, keepdim=True)
    cov = (q_z * (q_star - q_star.mean(0, keepdim=True))).mean(0)
    var_epi = q_z.square().mean(0)
    var_ale_tv = torch.ones(B, K, device=DEVICE, dtype=DTYPE)
    var_ale_tv[:, 0] = 1e8
    g_vr_tv = cov.square() / (var_epi + var_ale_tv)
    assert g_vr_tv[:, 0].mean() < 1e-6 * g_vr_tv[:, 1:].mean()

    # 3. Irrelevant-OOD immunity: strictly dominated action 0 with huge noise orthogonal to Q* has g_VR == 0.
    q_ood = q_z.clone()
    q_ood[:, :, 0] = -1e4  # never optimal
    q_star_ood = q_ood.amax(dim=-1, keepdim=True)
    q_star_c = q_star_ood - q_star_ood.mean(0, keepdim=True)
    # Add huge OOD epistemic spread on action 0 that is exactly orthogonal to q_star_c.
    noise0 = torch.randn(M, B, device=DEVICE, dtype=DTYPE, generator=gen)
    noise0 = noise0 - noise0.mean(0, keepdim=True)
    proj = (noise0 * q_star_c.squeeze(-1)).sum(0) / q_star_c.squeeze(-1).square().sum(0).clamp_min(1e-12)
    noise0 = 50.0 * (noise0 - proj.unsqueeze(0) * q_star_c.squeeze(-1))
    q_ood[:, :, 0] = -1e4 + noise0
    e_ood = q_ood - q_ood.mean(0, keepdim=True)
    cov_ood = (e_ood * q_star_c).mean(0)
    g_vr_ood = cov_ood.square() / (e_ood.square().mean(0) + 1.0)
    torch.testing.assert_close(g_vr_ood[:, 0], torch.zeros(B, device=DEVICE, dtype=DTYPE), rtol=0.0, atol=1e-12)


def test_gain_std_zero_at_origin_and_hindsight_update(mod):
    """Test 6: CRN sigma_Delta(0) == 0, O(s) growth, gain_lcb_objective optimum, and hindsight_update."""
    gen = torch.Generator(device=DEVICE).manual_seed(606)
    N, D_draws, A_dim, obs_dim, M, d_z = 32, 8, 6, 17, 16, 16
    epinet = mod.OddEpinet(in_dim=obs_dim + A_dim, d_z=d_z, width=64, prior_scale=1.0).to(device=DEVICE, dtype=DTYPE)
    obs = torch.randn(N, obs_dim, device=DEVICE, dtype=DTYPE, generator=gen)
    alpha0 = torch.empty(N, A_dim, device=DEVICE, dtype=DTYPE).uniform_(3.0, 20.0, generator=gen)
    beta0 = torch.empty(N, A_dim, device=DEVICE, dtype=DTYPE).uniform_(3.0, 20.0, generator=gen)
    da = torch.randn(N, A_dim, device=DEVICE, dtype=DTYPE, generator=gen)
    db = torch.randn(N, A_dim, device=DEVICE, dtype=DTYPE, generator=gen)
    z_half = torch.randn(M // 2, 1, d_z, device=DEVICE, dtype=DTYPE, generator=gen)
    z_anti = torch.cat((z_half, -z_half), dim=0)  # (M, 1, d_z)

    def crn_eval(alpha, beta):
        g_dir = torch.Generator(device=DEVICE).manual_seed(9991)
        conc = torch.stack((alpha, beta), -1)[None].expand(D_draws, -1, -1, -1)
        native = torch._sample_dirichlet(conc, generator=g_dir)[..., 0].clamp(1e-6, 1.0 - 1e-6)
        act = (2.0 * native - 1.0).reshape(D_draws * N, A_dim)
        x = torch.cat((obs[None].expand(D_draws, -1, -1).reshape(D_draws * N, obs_dim), act), dim=-1)
        x_m = x.unsqueeze(0).expand(M, -1, -1).reshape(M * D_draws * N, obs_dim + A_dim)
        z_m = z_anti.expand(M, D_draws * N, d_z).reshape(M * D_draws * N, d_z)
        return epinet(x_m, z_m).view(M, D_draws * N)

    e0 = crn_eval(alpha0, beta0)

    def sigma_delta(scale: float) -> float:
        es = crn_eval(alpha0 + scale * da, beta0 + scale * db)
        diff_mean = (es - e0).mean(dim=-1)  # (M,)
        return float(diff_mean.square().mean().sqrt().item())

    # 1. Exact sigma_Delta(0) == 0 vs positive level std, and linear O(s) growth near 0.
    assert sigma_delta(0.0) == 0.0
    level_std0 = float(e0.mean(dim=-1).square().mean().sqrt().item())
    assert level_std0 > 1e-4, "Level std should be nonzero at s=0 (contrast with gain std)"
    s1, s2 = sigma_delta(1e-4), sigma_delta(2e-4)
    assert s1 > 0.0 and 1.95 <= (s2 / s1) <= 2.05, f"Expected linear O(s) growth, got ratio {s2/s1:.4f}"

    # 2. Exact gain_lcb_objective formula and interior vs rejected optimum.
    gh = torch.tensor([0.2, 0.5, -0.1], device=DEVICE, dtype=DTYPE)
    sd = torch.tensor([0.05, 0.20, 0.10], device=DEVICE, dtype=DTYPE)
    val = mod.gain_lcb_objective(gh, sd, 1.25, 0.8)
    expected = gh - 1.25 * sd - 0.5 * 0.8 * sd.square()
    torch.testing.assert_close(val, expected, rtol=1e-12, atol=1e-12)

    s_grid = torch.linspace(0.0, 2.0, 4001, device=DEVICE, dtype=DTYPE)
    # Rejected regime: c1 <= kappa * c2 -> argmax is s* = 0.
    obj_rej = mod.gain_lcb_objective(0.4 * s_grid, 0.5 * s_grid, kappa=1.0, c_cal2=1.0)
    assert s_grid[obj_rej.argmax()].item() == 0.0
    # Interior regime: c1 > kappa * c2 -> exact analytical optimum s* = (c1 - kappa*c2) / (c_cal2 * c2^2).
    c1, c2, kap, ccal2 = 1.2, 0.5, 1.0, 2.0
    obj_int = mod.gain_lcb_objective(c1 * s_grid, c2 * s_grid, kappa=kap, c_cal2=ccal2)
    s_exact = (c1 - kap * c2) / (ccal2 * c2 * c2)
    assert abs(s_grid[obj_int.argmax()].item() - s_exact) < 1e-3

    # 3. Hindsight update: exact convergence under optimism bias, calibration, and pessimism clamping.
    kap, ccal2 = 1.0, 1.0
    for _ in range(250):
        # Constant optimism error e = (g_hat - g_real) / sigma_delta = (0.30 - 0.15) / 0.10 = 1.5
        kap, ccal2 = mod.hindsight_update(kap, ccal2, 0.30, 0.15, 0.10)
    assert abs(float(kap) - 1.5) < 1e-3 and abs(float(ccal2)) < 1e-3

    # Calibrated rho = 1 (g_real == g_hat) decays kappa -> 0.
    kap2, ccal2_2 = 1.2, 1.0
    for _ in range(250):
        kap2, ccal2_2 = mod.hindsight_update(kap2, ccal2_2, 0.25, 0.25, 0.10)
    assert 0.0 <= float(kap2) < 1e-3

    # Underestimated gain (g_real > g_hat, e < 0) clamps kappa >= 0 cleanly.
    kap3, ccal2_3 = mod.hindsight_update(0.05, 1.0, 0.10, 0.50, 0.10)
    assert float(kap3) == 0.0 and float(ccal2_3) > 0.0
