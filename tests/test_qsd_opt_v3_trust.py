"""Independent float64 contract tests for qsd_opt_v3's lag-free 2D probe-space
Kalman / Shumway-Stoffer EM hindsight trust estimator.

Expected module-level exports in cleanrl/ppo_continuous_action_qsd_opt_v3.py:
  inverse_mills_ratio(z: float) -> float
      Exact phi(z) / Phi(z) in float64, numerically stable for all z in [-40, 40]
      (e.g. sqrt(2/pi) / scipy.special.erfcx(-z / sqrt(2)) for z <= 0, direct
      phi(z) / Phi(z) for z > 0).

  probe_kalman_rts(z1, z2, r1, rh, Q, R, mu0, P0) -> dict
      2D local-level Kalman filter + RTS smoother in probe space:
        x_0 ~ N(mu0, P0),   x_t = x_{t-1} + w_t,   w_t ~ N(0, Q)  (t >= 1)
        z_t = [z1[t], z2[t]]^T = H_t x_t + xi_t,   H_t = [[1, -r1[t]], [1, -rh[t]]],
        xi_t ~ N(0, R).
      Inputs: 1D arrays z1, z2, r1, rh of shape (T,); 2x2 arrays Q, R, P0; 1D mu0 (2,).
      Returns dict with float64 arrays/scalars:
        "mu_pred":   (T, 2)    one-step prior means mu_{t|t-1} (mu0 at t=0)
        "P_pred":    (T, 2, 2) one-step prior covs  P_{t|t-1}  (P0 at t=0)
        "mu_filt":   (T, 2)    filtered means       mu_{t|t}
        "P_filt":    (T, 2, 2) filtered covs        P_{t|t}    (Joseph symmetric PSD)
        "mu_smooth": (T, 2)    RTS smoothed means   mu_{t|T-1}
        "P_smooth":  (T, 2, 2) RTS smoothed covs    P_{t|T-1}
        "P_cross":   (T, 2, 2) Cov(x_t, x_{t-1} | z_{0:T-1}) for t >= 1 (0 at t=0)
        "loglik":    float     exact marginal log p(z_{0:T-1} | Q, R) incl. -T*log(2*pi)
        "nis":       (T,)      normalized innovation squared e_t^T S_t^{-1} e_t

  probe_em_step(z1, z2, r1, rh, Q, R, mu0, P0, *, floor=1e-6) -> (Q_new, R_new, loglik_before)
      One Shumway-Stoffer EM step:
        R_new = mean_{t=0..T-1}[ (z_t - H_t mu_s[t])(...)^T + H_t P_s[t] H_t^T ]  (+ floor*I)
        Q_new = diag( mean_{t=1..T-1}[ (mu_s[t] - mu_s[t-1])(...)^T
                                       + P_s[t] + P_s[t-1] - P_c[t] - P_c[t]^T ] ) clamped >= floor
      Returns (Q_new, R_new, loglik_before) where loglik_before is the marginal loglik at (Q, R).

  bayes_trust_radius(mu, P, eps_min=0.005, eps_max=0.5) -> (eps_star, a_cond, b_pos)
      Exact Bayes-optimal radius maximizing E[A*r - B*r^2 | data, B >= 0] under (A, B) ~ N(mu, P):
        s_B = sqrt(P[1, 1]),  lam = inverse_mills_ratio(mu[1] / s_B),
        b_pos  = mu[1] + s_B * lam,
        a_cond = mu[0] + (P[0, 1] / s_B) * lam,
        r_star = max(0.0, a_cond) / (2.0 * b_pos),
        eps_star = clip(r_star**2, eps_min, eps_max).

  probe_trust_step(z1, z2, r1, rh, state=None, *, eps_min=0.005, eps_max=0.5,
                   growth=2.0, em_iters=3, warmup=3) -> (eps_next, state_next)
      Causal stateful update for HindsightTrust.update on per-rollout history arrays
      (z1, z2, r1, rh) of length T >= 1. Carries state dict with at least:
        "Q", "R", "mu0", "P0", "eps", "mu", "P", "a_cond", "b_pos", "loglik", "nis".
      Runs em_iters EM updates once T > warmup (warm-started from state["Q"], state["R"]),
      filters the series to obtain (mu, P) at t = T-1, computes raw_eps via bayes_trust_radius,
      and rate-limits eps_next into [prev_eps / growth, prev_eps * growth] clipped to [eps_min, eps_max].
"""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

TRAINER_PATH = Path(
    os.environ.get(
        "QSD_OPT_V3_TRAINER",
        str(Path(__file__).resolve().parents[1] / "cleanrl" / "ppo_continuous_action_qsd_opt_v3.py"),
    )
)


@pytest.fixture(scope="module")
def mod():
    if not TRAINER_PATH.exists():
        pytest.fail(f"trainer not found: {TRAINER_PATH}")
    spec = importlib.util.spec_from_file_location("qsd_opt_v3", TRAINER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Independent dense joint-Gaussian reference (no KF/RTS code reused)
# ---------------------------------------------------------------------------
def _dense_joint_reference(z1, z2, r1, rh, Q, R, mu0, P0):
    """Solve the entire 2T-dimensional linear-Gaussian model in one dense block inversion."""
    T = len(z1)
    dim = 2 * T
    # Prior mean: E[x_t] = mu0 for all t.
    mu_X = np.tile(np.asarray(mu0, dtype=np.float64), T)
    # Prior covariance: Cov(x_i, x_j) = P0 + min(i, j) * Q.
    Sigma_X = np.zeros((dim, dim), dtype=np.float64)
    for i in range(T):
        for j in range(T):
            Sigma_X[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = P0 + min(i, j) * Q
    # Block-diagonal H and R_big.
    H_big = np.zeros((dim, dim), dtype=np.float64)
    R_big = np.zeros((dim, dim), dtype=np.float64)
    Z = np.zeros(dim, dtype=np.float64)
    for t in range(T):
        H_big[2 * t : 2 * t + 2, 2 * t : 2 * t + 2] = [[1.0, -r1[t]], [1.0, -rh[t]]]
        R_big[2 * t : 2 * t + 2, 2 * t : 2 * t + 2] = R
        Z[2 * t] = z1[t]
        Z[2 * t + 1] = z2[t]
    # Marginal Z ~ N(H_big mu_X, S_Z)
    mean_Z = H_big @ mu_X
    S_Z = H_big @ Sigma_X @ H_big.T + R_big
    S_Z = 0.5 * (S_Z + S_Z.T)
    L = np.linalg.cholesky(S_Z)
    diff = Z - mean_Z
    alpha = np.linalg.solve(L, diff)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    loglik = -0.5 * (dim * math.log(2.0 * math.pi) + logdet + float(alpha @ alpha))
    # Exact joint posterior X | Z via dense Schur complement
    K_big = np.linalg.solve(S_Z, H_big @ Sigma_X).T  # Sigma_X H^T S_Z^{-1}
    mu_post = mu_X + K_big @ diff
    Sigma_post = Sigma_X - K_big @ H_big @ Sigma_X
    Sigma_post = 0.5 * (Sigma_post + Sigma_post.T)
    return mu_post, Sigma_post, loglik


def _synthetic_trajectory(seed=7, T=14):
    rng = np.random.default_rng(seed)
    Q = np.diag([0.03, 0.05])
    R = np.array([[0.06, 0.048], [0.048, 0.055]], dtype=np.float64)
    mu0 = np.array([1.05, 0.45], dtype=np.float64)
    P0 = np.array([[0.30, 0.05], [0.05, 0.80]], dtype=np.float64)
    r1 = rng.uniform(0.15, 0.70, size=T)
    rh = r1 * rng.uniform(0.45, 0.55, size=T)
    x = np.zeros((T, 2), dtype=np.float64)
    x[0] = rng.multivariate_normal(mu0, P0)
    for t in range(1, T):
        x[t] = x[t - 1] + rng.multivariate_normal(np.zeros(2), Q)
    xi = rng.multivariate_normal(np.zeros(2), R, size=T)
    z1 = x[:, 0] - r1 * x[:, 1] + xi[:, 0]
    z2 = x[:, 0] - rh * x[:, 1] + xi[:, 1]
    return z1, z2, r1, rh, Q, R, mu0, P0


# ---------------------------------------------------------------------------
# Test 1: 2D Probe-Space Kalman Filter & RTS Smoother vs Dense Joint Gaussian
# ---------------------------------------------------------------------------
def test_probe_kalman_rts_matches_dense_joint_gaussian(mod):
    z1, z2, r1, rh, Q, R, mu0, P0 = _synthetic_trajectory(seed=11, T=12)
    out = mod.probe_kalman_rts(z1, z2, r1, rh, Q, R, mu0, P0)

    # Full-sequence dense reference checks smoothed posterior, cross-covs, and exact loglik.
    mu_post, Sigma_post, ref_loglik = _dense_joint_reference(z1, z2, r1, rh, Q, R, mu0, P0)
    assert math.isclose(float(out["loglik"]), ref_loglik, rel_tol=1e-11, abs_tol=1e-11)

    T = len(z1)
    for t in range(T):
        sl = slice(2 * t, 2 * t + 2)
        np.testing.assert_allclose(out["mu_smooth"][t], mu_post[sl], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(out["P_smooth"][t], Sigma_post[sl, sl], rtol=1e-11, atol=1e-11)
        # Symmetry and PSD checks on filtered & smoothed covariances
        for key in ("P_pred", "P_filt", "P_smooth"):
            P = out[key][t]
            np.testing.assert_allclose(P, P.T, rtol=0, atol=1e-13)
            assert np.linalg.eigvalsh(P).min() > 0.0
        if t >= 1:
            sl_prev = slice(2 * (t - 1), 2 * (t - 1) + 2)
            np.testing.assert_allclose(out["P_cross"][t], Sigma_post[sl, sl_prev], rtol=1e-11, atol=1e-11)

    # Prefix dense references check filtered means/covs and predictive steps independently.
    for t in (0, 1, 5, T - 1):
        mu_p, Sig_p, _ = _dense_joint_reference(z1[: t + 1], z2[: t + 1], r1[: t + 1], rh[: t + 1], Q, R, mu0, P0)
        sl = slice(2 * t, 2 * t + 2)
        np.testing.assert_allclose(out["mu_filt"][t], mu_p[sl], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(out["P_filt"][t], Sig_p[sl, sl], rtol=1e-11, atol=1e-11)

    # Also test degenerate near-collinear probe (rh -> r1): must stay finite and PSD with no inversion blowup!
    rh_deg = r1.copy()
    rh_deg[4] = r1[4] * 0.999999
    out_deg = mod.probe_kalman_rts(z1, z2, r1, rh_deg, Q, R, mu0, P0)
    _, _, ref_deg_ll = _dense_joint_reference(z1, z2, r1, rh_deg, Q, R, mu0, P0)
    assert math.isfinite(out_deg["loglik"])
    assert math.isclose(float(out_deg["loglik"]), ref_deg_ll, rel_tol=1e-10, abs_tol=1e-10)
    assert np.all(np.isfinite(out_deg["mu_filt"]))
    assert np.all(out_deg["nis"] >= 0.0)


# ---------------------------------------------------------------------------
# Test 2: Shumway-Stoffer EM Step — Exact M-Step & Monotone Log-Likelihood
# ---------------------------------------------------------------------------
def test_probe_em_step_exact_and_monotone_loglik(mod):
    z1, z2, r1, rh, _, _, mu0, P0 = _synthetic_trajectory(seed=23, T=25)

    # Exact M-step pin against dense joint posterior (unconstrained floor=0.0).
    Q_init = np.diag([0.08, 0.12])
    R_init = np.array([[0.10, 0.03], [0.03, 0.09]], dtype=np.float64)
    Q_new, R_new, ll_before = mod.probe_em_step(z1, z2, r1, rh, Q_init, R_init, mu0, P0, floor=0.0)

    mu_post, Sigma_post, ref_ll = _dense_joint_reference(z1, z2, r1, rh, Q_init, R_init, mu0, P0)
    assert math.isclose(float(ll_before), ref_ll, rel_tol=1e-11, abs_tol=1e-11)

    T = len(z1)
    R_ref = np.zeros((2, 2), dtype=np.float64)
    Q_ref = np.zeros((2, 2), dtype=np.float64)
    for t in range(T):
        sl = slice(2 * t, 2 * t + 2)
        Ht = np.array([[1.0, -r1[t]], [1.0, -rh[t]]], dtype=np.float64)
        zt = np.array([z1[t], z2[t]], dtype=np.float64)
        res = zt - Ht @ mu_post[sl]
        R_ref += np.outer(res, res) + Ht @ Sigma_post[sl, sl] @ Ht.T
        if t >= 1:
            slp = slice(2 * (t - 1), 2 * (t - 1) + 2)
            dx = mu_post[sl] - mu_post[slp]
            Q_ref += (
                np.outer(dx, dx)
                + Sigma_post[sl, sl]
                + Sigma_post[slp, slp]
                - Sigma_post[sl, slp]
                - Sigma_post[slp, sl]
            )
    R_ref /= T
    Q_ref = np.diag(np.diag(Q_ref) / (T - 1))
    np.testing.assert_allclose(R_new, R_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(Q_new, Q_ref, rtol=1e-11, atol=1e-11)

    # Monotone log-likelihood ascent over 15 EM iterations from both over- and under-dispersed starts.
    starts = [
        (np.diag([0.20, 0.30]), np.array([[0.25, 0.05], [0.05, 0.25]])),
        (np.diag([0.002, 0.002]), np.array([[0.005, 0.002], [0.002, 0.005]])),
    ]
    for Q_cur, R_cur in starts:
        lls = []
        for _ in range(15):
            Q_cur, R_cur, ll_b = mod.probe_em_step(z1, z2, r1, rh, Q_cur, R_cur, mu0, P0, floor=1e-8)
            lls.append(float(ll_b))
            # Check structure: Q diagonal > 0, R symmetric PD
            assert np.allclose(Q_cur, np.diag(np.diag(Q_cur)), atol=1e-14)
            assert np.all(np.diag(Q_cur) >= 1e-8)
            np.testing.assert_allclose(R_cur, R_cur.T, atol=1e-14)
            assert np.linalg.eigvalsh(R_cur).min() > 0.0
        ll_final = float(mod.probe_kalman_rts(z1, z2, r1, rh, Q_cur, R_cur, mu0, P0)["loglik"])
        lls.append(ll_final)
        diffs = np.diff(lls)
        assert np.all(diffs >= -1e-10), f"EM decreased loglik: min diff = {diffs.min()}"
        assert lls[-1] > lls[0] + 0.5, f"EM failed to improve loglik meaningfully: {lls[0]} -> {lls[-1]}"


# ---------------------------------------------------------------------------
# Test 3: Inverse Mills Ratio Stability Across z in [-40, 40] vs mpmath
# ---------------------------------------------------------------------------
def test_inverse_mills_ratio_stability_against_mpmath(mod):
    mp.mp.dps = 50
    grid = [
        -40.0, -30.0, -20.0, -12.0, -8.0, -6.0, -4.0, -2.0, -1.0, -0.5,
        0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0, 40.0,
    ]
    for z in grid:
        got = float(mod.inverse_mills_ratio(z))
        assert math.isfinite(got) and got >= 0.0, f"bad Mills ratio at z={z}: {got}"
        z_mp = mp.mpf(z)
        phi_mp = mp.exp(-z_mp * z_mp / 2) / mp.sqrt(2 * mp.pi)
        Phi_mp = mp.erfc(-z_mp / mp.sqrt(2)) / 2
        ref = float(phi_mp / Phi_mp)
        assert math.isclose(got, ref, rel_tol=1e-10, abs_tol=1e-12), f"z={z}: got={got}, ref={ref}"
    # Exact value at z = 0 is sqrt(2 / pi), and strict monotonicity: lambda(z) decreases in z.
    assert math.isclose(float(mod.inverse_mills_ratio(0.0)), math.sqrt(2.0 / math.pi), rel_tol=1e-14)
    vals = [float(mod.inverse_mills_ratio(z)) for z in np.linspace(-40.0, 10.0, 200)]
    assert np.all(np.diff(vals) < 0.0)


# ---------------------------------------------------------------------------
# Test 4: Truncated-Gaussian Bayes Radius vs Independent Monte Carlo (B >= 0)
# ---------------------------------------------------------------------------
def test_bayes_trust_radius_matches_monte_carlo_and_maximizes_expected_gain(mod):
    rng = np.random.default_rng(37)
    cases = [
        # (mu, P, label) — well-resolved, uncertain B~0, negative B_hat, pos & neg correlation
        (np.array([0.90, 0.80]), np.array([[0.09, 0.04], [0.04, 0.16]]), "positive_corr_moderate"),
        (np.array([1.10, 0.00]), np.array([[0.10, 0.06], [0.06, 0.25]]), "zero_B_uncertain"),
        (np.array([0.85, -0.35]), np.array([[0.08, 0.05], [0.05, 0.20]]), "negative_B_pos_corr"),
        (np.array([0.95, 0.30]), np.array([[0.09, -0.05], [-0.05, 0.16]]), "negative_corr"),
    ]
    n_mc = 1_500_000
    for mu, P, label in cases:
        eps_star, a_cond, b_pos = mod.bayes_trust_radius(mu, P, eps_min=1e-6, eps_max=100.0)
        assert b_pos > 0.0 and math.isfinite(eps_star) and math.isfinite(a_cond)

        samples = rng.multivariate_normal(mu, P, size=n_mc)
        kept = samples[samples[:, 1] >= 0.0]
        assert len(kept) > 100_000, f"too few kept MC samples for {label}"
        mc_a = float(kept[:, 0].mean())
        mc_b = float(kept[:, 1].mean())
        se_a = float(kept[:, 0].std(ddof=1) / math.sqrt(len(kept)))
        se_b = float(kept[:, 1].std(ddof=1) / math.sqrt(len(kept)))
        assert abs(a_cond - mc_a) < 4.5 * se_a + 1e-4, f"{label}: a_cond={a_cond}, mc_a={mc_a}"
        assert abs(b_pos - mc_b) < 4.5 * se_b + 1e-4, f"{label}: b_pos={b_pos}, mc_b={mc_b}"

        # Verify r* = sqrt(eps_star) actually maximizes E[A*r - B*r^2 | B >= 0] on the MC samples!
        r_star = math.sqrt(eps_star)
        r_grid = np.linspace(0.0, max(2.0 * r_star, 1.0), 401)
        mc_gains = mc_a * r_grid - mc_b * (r_grid**2)
        r_mc_opt = float(r_grid[int(np.argmax(mc_gains))])
        gain_at_star = mc_a * r_star - mc_b * (r_star**2)
        gain_at_opt = float(mc_gains.max())
        assert abs(gain_at_star - gain_at_opt) < 1e-4 * max(1.0, abs(gain_at_opt)), (
            f"{label}: r_star={r_star:.4f} vs r_mc_opt={r_mc_opt:.4f}"
        )

    # Edge cases: B_hat = 0 gives exact sqrt(2/pi) * s_B; deeply negative B_hat stays finite; A_cond <= 0 -> eps_min.
    eps0, a0, b0 = mod.bayes_trust_radius(np.array([1.0, 0.0]), np.diag([0.04, 0.25]), eps_min=0.005, eps_max=0.5)
    assert math.isclose(b0, math.sqrt(2.0 / math.pi) * 0.5, rel_tol=1e-12)
    assert math.isclose(a0, 1.0, rel_tol=1e-12)
    assert 0.005 <= eps0 <= 0.5

    eps_neg, a_neg, b_neg = mod.bayes_trust_radius(
        np.array([0.8, -10.0]), np.diag([0.04, 0.25]), eps_min=0.005, eps_max=0.5
    )
    assert math.isfinite(eps_neg) and b_neg > 0.0 and eps_neg == 0.5

    eps_bad, a_bad, _ = mod.bayes_trust_radius(
        np.array([-0.5, 1.0]), np.diag([0.04, 0.04]), eps_min=0.005, eps_max=0.5
    )
    assert a_bad < 0.0 and eps_bad == 0.005


# ---------------------------------------------------------------------------
# Test 5: Asymptotic Reduction to (A / 2B)^2 as z_B -> +inf
# ---------------------------------------------------------------------------
def test_bayes_trust_radius_reduces_to_certainty_equivalence_large_zB(mod):
    a_hat, b_hat = 0.88, 1.25
    ce_eps = (a_hat / (2.0 * b_hat)) ** 2
    for s_b in (1e-1, 1e-2, 1e-4):
        P = np.array([[0.05, 0.5 * s_b * 0.2], [0.5 * s_b * 0.2, s_b * s_b]], dtype=np.float64)
        eps_star, a_cond, b_pos = mod.bayes_trust_radius(np.array([a_hat, b_hat]), P, eps_min=1e-6, eps_max=10.0)
        z_b = b_hat / s_b
        if z_b >= 12.0:
            assert math.isclose(b_pos, b_hat, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(a_cond, a_hat, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(eps_star, ce_eps, rel_tol=1e-12, abs_tol=1e-12)
        else:
            # Strict conservatism: b_pos > b_hat always for finite z_B
            assert b_pos > b_hat


# ---------------------------------------------------------------------------
# Test 6: Synthetic Regime-Shift Replay — Zero Early Chatter, Earlier Unpin vs EMA
# ---------------------------------------------------------------------------
def test_probe_trust_step_regression_replay_unpins_earlier_without_chatter(mod):
    rng = np.random.default_rng(7)
    T_flat, T_shift = 20, 20
    T = T_flat + T_shift

    # Regime 1 (t=0..19): A=1.10, B=0.30 (true eps* = 3.36 >> 0.50, pinned).
    # Regime 2 (t=20..39): A=0.80, B=0.95 (true eps* = 0.177 < 0.50, must unpin).
    A_true = np.concatenate([np.full(T_flat, 1.10), np.full(T_shift, 0.80)])
    B_true = np.concatenate([np.full(T_flat, 0.30), np.full(T_shift, 0.95)])
    R_true = np.array([[0.035, 0.0315], [0.0315, 0.035]], dtype=np.float64)  # corr = 0.90
    xi = rng.multivariate_normal(np.zeros(2), R_true, size=T)

    # Fixed probe radii matching a typical pinned -> adapted trajectory (r1 ~ 0.60 -> 0.42, rh = r1 / 2)
    r1 = np.concatenate([np.linspace(0.25, 0.60, 4), np.full(T_flat - 4, 0.60), np.full(T_shift, 0.55)])
    rh = 0.5 * r1
    z1 = A_true - r1 * B_true + xi[:, 0]
    z2 = A_true - rh * B_true + xi[:, 1]

    # Run EMA(0.9) baseline (exact HindsightTrust logic) and causal probe_trust_step side-by-side.
    eps_min, eps_max, growth = 0.005, 0.5, 2.0
    ema_slope = ema_pen = 0.0
    ema_eps_cur = 0.03
    ema_eps = np.zeros(T)

    kf_state = None
    kf_eps = np.zeros(T)
    for t in range(T):
        # Inverted two-point estimates for EMA(0.9)
        denom = r1[t] * rh[t] * (r1[t] - rh[t])
        g1 = z1[t]
        gh = (rh[t] / r1[t]) * z2[t]
        yA = (r1[t] ** 2 * gh - rh[t] ** 2 * g1) / denom * r1[t]
        yB = (r1[t] * gh - rh[t] * g1) / denom * r1[t]
        ema_slope = 0.9 * ema_slope + 0.1 * yA
        ema_pen = 0.9 * ema_pen + 0.1 * yB
        if ema_slope <= 0:
            tgt = ema_eps_cur / growth
        elif ema_pen <= 0:
            tgt = ema_eps_cur * growth
        else:
            tgt = min(max((ema_slope / (2.0 * ema_pen)) ** 2, ema_eps_cur / growth), ema_eps_cur * growth)
        ema_eps_cur = min(max(tgt, eps_min), eps_max)
        ema_eps[t] = ema_eps_cur

        # Causal probe_trust_step on prefix 0..t ONLY
        eps_next, kf_state = mod.probe_trust_step(
            z1[: t + 1], z2[: t + 1], r1[: t + 1], rh[: t + 1], kf_state,
            eps_min=eps_min, eps_max=eps_max, growth=growth,
        )
        assert math.isfinite(eps_next) and eps_min <= eps_next <= eps_max
        assert np.all(np.isfinite(kf_state["mu"])) and np.linalg.eigvalsh(kf_state["P"]).min() > 0.0
        kf_eps[t] = eps_next

    # 1. Zero chatter during flat pinned regime (after initial ramp t=0..4).
    assert np.all(kf_eps[5:T_flat] >= 0.499), f"KF chattered in flat regime: {kf_eps[5:T_flat]}"

    # 2. Filter unpins strictly earlier than EMA(0.9) after the shift at t=20.
    ema_unpin = next((t for t in range(T_flat, T) if ema_eps[t] < 0.49), T)
    kf_unpin = next((t for t in range(T_flat, T) if kf_eps[t] < 0.49), T)
    assert kf_unpin < T, "KF never unpinned after regime shift"
    assert kf_unpin <= ema_unpin - 3, f"expected KF ({kf_unpin}) to unpin >=3 rollouts before EMA ({ema_unpin})"

    # 3. Better tracking of true Regime-2 target eps* = (0.80 / 1.90)^2 = 0.1773.
    true_eps2 = (0.80 / (2.0 * 0.95)) ** 2
    kf_mae = float(np.mean(np.abs(kf_eps[T_flat:] - true_eps2)))
    ema_mae = float(np.mean(np.abs(ema_eps[T_flat:] - true_eps2)))
    assert kf_mae < ema_mae, f"KF Regime-2 MAE ({kf_mae:.4f}) should beat EMA ({ema_mae:.4f})"

    # 4. Strict causality check: mutating future observations beyond t=25 cannot affect t=25 output.
    z1_alt = z1.copy()
    z1_alt[26:] += 5.0
    st_a = st_b = None
    for t in range(26):
        ea, st_a = mod.probe_trust_step(z1[: t + 1], z2[: t + 1], r1[: t + 1], rh[: t + 1], st_a)
        eb, st_b = mod.probe_trust_step(z1_alt[: t + 1], z2[: t + 1], r1[: t + 1], rh[: t + 1], st_b)
        assert ea == eb
