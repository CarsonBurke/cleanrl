"""Honest-leverage reward scale (tau) on saved HalfCheetah lives:
raw pay vs act-contrast pay (OnlyContrasts.lean), fixed last-layer MLP vs
unsure features (2-layer wide ReLU arc-cosine + linear kernel, exact unit-diagonal
softmax/sigmoid gauge), across 5 shift- and scale-invariant REML/leverage estimators.

Strictly causal fitting at every checkpoint; saved rows only.
"""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import WorthNet  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

HOME = "/var/tmp/oab/lead"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LAM_FIXED = 1e-2

STUCK_LIVES = [
    "one_life_neural_v5_lives_v5_g99_nudge2_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry0_n0_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry0_n1_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry0_n2_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry0_n3_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry1_n0_s1_std0.1",
    "one_life_windows_v5_windows_v5_carry1_n3_s1_std0.1",
]
DONOR_LIFE = "one_life_neural_v5_lives_v5_g99_nudge0_s1_std0.1"


# ---------------------------------------------------------------------------
# Unit-gauge unsure-features kernel (2-layer wide ReLU arc-cosine + linear)
# ---------------------------------------------------------------------------
def arc_layer(k: torch.Tensor, da: torch.Tensor, db: torch.Tensor) -> torch.Tensor:
    r = (da[:, None] * db[None, :]).clamp(min=1e-18).sqrt()
    c = (k / r).clamp(-1.0 + 1e-12, 1.0 - 1e-12)
    return r * ((1.0 - c * c).clamp(min=0.0).sqrt() + (math.pi - c.acos()) * c) / math.pi


def arc_kernel_dim(h: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Unit-gauge kernel for arbitrary input dim D:
    - h[0:D+1]: softmax logits for D inputs + 1 bias term (sum = 1 -> E[diag(K)] = 1)
    - h[D+1]: sigmoid logit mixing linear part and 2-layer arc-cosine part.
    No free global scale parameter in K -> all reward scale lives uniquely in tau.
    """
    d = a.shape[1]
    w = torch.softmax(h[: d + 1], dim=0).sqrt()
    mix = torch.sigmoid(h[d + 1])
    a1 = torch.cat((a * w[:d], w[d].expand(len(a), 1)), dim=1)
    b1 = torch.cat((b * w[:d], w[d].expand(len(b), 1)), dim=1)
    k = a1 @ b1.mT
    da = a1.square().sum(1)
    db = b1.square().sum(1)
    k_arc = arc_layer(arc_layer(k, da, db), da, db)
    return mix * k + (1.0 - mix) * k_arc


def arc_kernel_batched(h: torch.Tensor, a: torch.Tensor, b: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    if len(a) <= chunk:
        return arc_kernel_dim(h, a, b)
    return torch.cat([arc_kernel_dim(h, t, b) for t in a.split(chunk)], dim=0)


# ---------------------------------------------------------------------------
# Exact Harville REML & 5 shift-/scale-invariant tau estimators
# ---------------------------------------------------------------------------
def reml_loss_from_K(K: torch.Tensor, y: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Exact profile REML negative log-likelihood (flat constant intercept 1).
    Invariant up to an additive constant under y -> c*y + d (c > 0).
    """
    n = len(y)
    A = K + lam * torch.eye(n, device=K.device, dtype=K.dtype)
    L = torch.linalg.cholesky(A)
    ones = torch.ones((n, 1), device=K.device, dtype=K.dtype)
    B = torch.cat((y[:, None], ones), dim=1)
    W = torch.linalg.solve_triangular(L, B, upper=False)
    wy, w1 = W[:, 0], W[:, 1]
    s11 = w1.square().sum()
    sy1 = (wy * w1).sum()
    q_reml = (wy.square().sum() - sy1 * sy1 / s11).clamp(min=1e-30)
    logdet_A = 2.0 * L.diagonal().log().sum()
    return 0.5 * (n - 1) * (q_reml / (n - 1)).log() + 0.5 * logdet_A + 0.5 * s11.log()


def fit_arc_reml(z: torch.Tensor, y: torch.Tensor, h_init: torch.Tensor | None = None, steps: int = 60) -> torch.Tensor:
    """Maximize exact REML evidence on (z, y) using raw y (works for any dim D)."""
    d = z.shape[1]
    with torch.enable_grad():
        if h_init is None:
            h = torch.cat((
                torch.zeros(d + 1, device=z.device, dtype=torch.double),
                torch.tensor([0.0, -2.0], device=z.device, dtype=torch.double),
            ))
        else:
            h = h_init.clone()
        h = h.requires_grad_(True)
        opt = torch.optim.Adam([h], lr=0.08)
        for _ in range(steps):
            lam = (2.0 * h[d + 2]).exp().clamp(min=1e-6, max=1e4)
            K = arc_kernel_dim(h, z, z)
            loss = reml_loss_from_K(K, y, lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return h.detach()


def fit_lambda_reml(K: torch.Tensor, y: torch.Tensor, steps: int = 30) -> float:
    """Fit scalar noise-to-signal ratio lam = sigma^2 / tau^2 for a fixed kernel K via exact REML."""
    best_lam, best_loss = 1e-2, float("inf")
    with torch.no_grad():
        for log_lam in np.linspace(-10.0, 4.0, 29):
            lam = torch.tensor(math.exp(log_lam), device=K.device, dtype=K.dtype)
            try:
                loss = reml_loss_from_K(K, y, lam).item()
                if loss < best_loss:
                    best_loss = loss
                    best_lam = float(lam.item())
            except RuntimeError:
                pass
    with torch.enable_grad():
        log_l = torch.tensor(math.log(best_lam), device=K.device, dtype=K.dtype, requires_grad=True)
        opt = torch.optim.Adam([log_l], lr=0.1)
        for _ in range(steps):
            lam = log_l.exp().clamp(min=1e-6, max=1e6)
            loss = reml_loss_from_K(K, y, lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return float(log_l.detach().exp().clamp(min=1e-6, max=1e6).item())


@torch.no_grad()
def loo_state_residual(K_s: torch.Tensor, y: torch.Tensor, lam_s: float) -> tuple[torch.Tensor, dict]:
    """Compute exact closed-form LOO state-only residual r_act = r - v_hat_LOO(s) (OnlyContrasts).
    Under r(s, a) -> c*r(s, a) + f(s) for any state-only function f(s) in the RKHS + constant,
    v_hat_LOO(s) strips out the shared state level before tau is estimated.
    """
    n = len(y)
    eye = torch.eye(n, device=K_s.device, dtype=K_s.dtype)
    ones = torch.ones((n, 1), device=K_s.device, dtype=K_s.dtype)
    A = K_s + lam_s * eye
    L = torch.linalg.cholesky(A)
    B = torch.cat((y[:, None], ones), dim=1)
    W = torch.linalg.solve_triangular(L, B, upper=False)
    wy, w1 = W[:, 0], W[:, 1]
    s11 = w1.square().sum()
    sy1 = (wy * w1).sum()
    d_hat = sy1 / s11
    t_alpha = torch.linalg.solve_triangular(L.mT, (wy - d_hat * w1)[:, None], upper=True)[:, 0]
    # Exact diagonal of P_REML = A^{-1} - u u^T / s11:
    # A^{-1}_{ii} = ||L^{-1}_{:, i}||^2
    Linv = torch.linalg.solve_triangular(L, eye, upper=False)
    u = torch.linalg.solve_triangular(L.mT, w1[:, None], upper=True)[:, 0]
    p_diag = (Linv.square().sum(0) - u.square() / s11).clamp(min=1e-12)
    # Exact LOO residual: (P_REML y)_i / (P_REML)_{ii}
    r_loo = t_alpha / p_diag
    return r_loo, {"d_hat": d_hat.item(), "t_alpha": t_alpha, "lam_s": lam_s}


@torch.no_grad()
def compute_tau_estimators(K: torch.Tensor, y: torch.Tensor, lam_fixed: float = LAM_FIXED, lam_reml: float | None = None) -> dict:
    """Compute all 5 shift-/scale-invariant tau estimators from kernel matrix K and raw y."""
    n = len(y)
    eye = torch.eye(n, device=K.device, dtype=K.dtype)
    ones = torch.ones((n, 1), device=K.device, dtype=K.dtype)

    def _reml_and_mackay(lam_val: float):
        A = K + lam_val * eye
        L = torch.linalg.cholesky(A)
        B = torch.cat((y[:, None], ones), dim=1)
        W = torch.linalg.solve_triangular(L, B, upper=False)
        wy, w1 = W[:, 0], W[:, 1]
        s11 = w1.square().sum()
        sy1 = (wy * w1).sum()
        d_hat = sy1 / s11
        q_reml = (wy.square().sum() - sy1 * sy1 / s11).clamp(min=0.0)
        tau_unw = (q_reml / (n - 1)).sqrt().item()

        w_res = (wy - d_hat * w1)[:, None]
        t_alpha = torch.linalg.solve_triangular(L.mT, w_res, upper=True)[:, 0]
        f_norm2 = (t_alpha @ (y - d_hat - lam_val * t_alpha)).clamp(min=0.0)

        Linv = torch.linalg.solve_triangular(L, eye, upper=False)
        tr_Ainv = Linv.square().sum()
        u = torch.linalg.solve_triangular(L.mT, w1[:, None], upper=True)[:, 0]
        tr_Preml = (tr_Ainv - u.square().sum() / s11).clamp(min=0.0)
        df_eff = ((n - 1.0) - lam_val * tr_Preml).clamp(min=1e-9)
        tau_mk = (f_norm2 / df_eff).sqrt().item()
        sigma_mk = ((lam_val * lam_val * t_alpha.square().sum()) / ((n - 1.0) - df_eff).clamp(min=1e-9)).sqrt().item()
        return {
            "tau_unw": tau_unw,
            "tau_mk": tau_mk,
            "sigma_mk": sigma_mk,
            "df_eff": df_eff.item(),
            "d_hat": d_hat.item(),
            "L": L,
            "w1": w1,
            "s11": s11,
            "t_alpha": t_alpha,
            "lam": lam_val,
        }

    res_fix = _reml_and_mackay(lam_fixed)

    # Exact chronological sequential leverage via Schur-complement contrast Cholesky (flat intercept)
    K0 = K[1:, 0]
    tilde_K = K[1:, 1:] - K0[:, None] - K0[None, :] + K[0, 0]
    m = n - 1
    tilde_A = tilde_K + lam_fixed * (torch.eye(m, device=K.device, dtype=K.dtype) + torch.ones((m, m), device=K.device, dtype=K.dtype))
    L_seq = torch.linalg.cholesky(tilde_A)
    tilde_y = y[1:] - y[0]
    z_seq = torch.linalg.solve_triangular(L_seq, tilde_y[:, None], upper=False)[:, 0]
    s_seq = L_seq.diagonal().square()
    v_seq = (s_seq - lam_fixed).clamp(min=0.0)
    w_seq = v_seq / s_seq
    sum_w = w_seq.sum().clamp(min=1e-12)
    sum_w2 = w_seq.square().sum().clamp(min=1e-12)
    num_w = (w_seq * z_seq.square()).sum()
    tau_seq_lev = (num_w / sum_w).sqrt().item()
    tau_seq_lev2 = (num_w / sum_w2).sqrt().item()

    if lam_reml is None:
        lam_reml = fit_lambda_reml(K, y)
    res_sep = _reml_and_mackay(lam_reml)

    return {
        "unw_fixed": res_fix["tau_unw"],
        "seq_lev": tau_seq_lev,
        "seq_lev2": tau_seq_lev2,
        "mackay_fixed": res_fix["tau_mk"],
        "reml_sep": res_sep["tau_unw"],
        "reml_mk": res_sep["tau_mk"],
        "lam_reml": lam_reml,
        "df_fixed": res_fix["df_eff"],
        "df_reml": res_sep["df_eff"],
        "sum_w": sum_w.item(),
        "sum_w2": sum_w2.item(),
        "fit_sep": res_sep,
        "fit_fix": res_fix,
    }


@torch.no_grad()
def eval_calibration(K_test_train: torch.Tensor, K_test_test: torch.Tensor, y_test: torch.Tensor, fit: dict, tau: float) -> dict:
    """Evaluate turn-by-turn and episode-summed calibration under flat-intercept REML GP."""
    L, w1, s11 = fit["L"], fit["w1"], fit["s11"]
    d_hat, t_alpha, lam = fit["d_hat"], fit["t_alpha"], fit["lam"]
    tau2 = max(tau * tau, 1e-18)

    pred = d_hat + K_test_train @ t_alpha
    miss = pred - y_test

    V = torch.linalg.solve_triangular(L, K_test_train.mT, upper=False)
    r_flat = 1.0 - (w1 @ V)
    var_turn = (K_test_test.diagonal() - V.square().sum(0) + r_flat.square() / s11 + lam).clamp(min=1e-12) * tau2
    q_turn = (miss.square() / var_turn).mean().item()

    n_ep = len(y_test) // 1000
    q_eps, std_eps, abs_eps = [], [], []
    for e in range(n_ep):
        sl = slice(e * 1000, (e + 1) * 1000)
        v_sum = V[:, sl].sum(1)
        r_sum = r_flat[sl].sum()
        own_sum = K_test_test[sl, sl].sum()
        var_ep = (own_sum - v_sum.square().sum() + r_sum.square() / s11 + 1000.0 * lam).clamp(min=1e-12) * tau2
        ep_miss = miss[sl].sum()
        q_eps.append((ep_miss.square() / var_ep).item())
        std_eps.append(var_ep.sqrt().item())
        abs_eps.append(ep_miss.abs().item())
    return {
        "q_turn": q_turn,
        "q_ep": float(np.mean(q_eps)),
        "std_ep": float(np.mean(std_eps)),
        "abs_ep": float(np.mean(abs_eps)),
        "rmse_turn": miss.square().mean().sqrt().item(),
    }


# ---------------------------------------------------------------------------
# Fail-fast Unit Tests (UT1 - UT5)
# ---------------------------------------------------------------------------
def run_unit_tests():
    torch.manual_seed(42)
    print("=== Running Unit Tests (UT1-UT5) ===", flush=True)

    # UT1: Harville REML identity vs explicit orthonormal Helmert contrast matrix Q
    n = 40
    X = torch.randn(n, 6, device=DEV, dtype=torch.double)
    K = X @ X.mT + 0.3 * torch.exp(-0.5 * torch.cdist(X, X).square())
    # Draw y with real K signal + noise so REML optimum lambda* is strictly interior
    Lk_syn = torch.linalg.cholesky(K + 1e-10 * torch.eye(n, device=DEV, dtype=torch.double))
    y = 2.0 * (Lk_syn @ torch.randn(n, device=DEV, dtype=torch.double)) + 0.6 * torch.randn(n, device=DEV, dtype=torch.double) + 7.5
    lam = torch.tensor(0.05, device=DEV, dtype=torch.double)
    loss_harv = reml_loss_from_K(K, y, lam).item()

    ones = torch.ones((n, 1), device=DEV, dtype=torch.double)
    Q_full, _ = torch.linalg.qr(torch.cat((ones, torch.eye(n, device=DEV, dtype=torch.double)), dim=1), mode="reduced")
    Q = Q_full[:, 1:].mT
    assert (Q @ ones).abs().max().item() < 1e-12
    assert (Q @ Q.mT - torch.eye(n - 1, device=DEV, dtype=torch.double)).abs().max().item() < 1e-12
    A = K + lam * torch.eye(n, device=DEV, dtype=torch.double)
    QAQ = Q @ A @ Q.mT
    Lq = torch.linalg.cholesky(QAQ)
    qy = Q @ y
    wq = torch.linalg.solve_triangular(Lq, qy[:, None], upper=False)[:, 0]
    q_explicit = wq.square().sum()
    loss_explicit = (0.5 * (n - 1) * (q_explicit / (n - 1)).log() + Lq.diagonal().log().sum() + 0.5 * math.log(n)).item()
    err_ut1 = abs(loss_harv - loss_explicit)
    assert err_ut1 < 1e-10, f"UT1 failed: err={err_ut1}"
    print(f"  UT1_reml_identity PASS (err={err_ut1:.2e})", flush=True)

    # UT2: Exact affine equivariance y -> c*y + d (c = 3.7, d = -123.45)
    c, d = 3.7, -123.45
    est1 = compute_tau_estimators(K, y, lam_fixed=0.05)
    est2 = compute_tau_estimators(K, c * y + d, lam_fixed=0.05)
    for k in ("unw_fixed", "seq_lev", "seq_lev2", "mackay_fixed", "reml_sep", "reml_mk"):
        rel = abs(est2[k] / est1[k] - c) / c
        assert rel < (1e-5 if k.startswith("reml") else 1e-10), f"UT2 failed on {k}: rel={rel}"
    mk_reml_gap = abs(est1["reml_mk"] - est1["reml_sep"]) / est1["reml_sep"]
    assert mk_reml_gap < 2e-3, f"UT2 MacKay!=REML at optimum: gap={mk_reml_gap}"
    Z23 = torch.randn(64, 23, device=DEV, dtype=torch.double)
    y64 = torch.randn(64, device=DEV, dtype=torch.double) * 2.0 + 1.0
    h1 = fit_arc_reml(Z23, y64, steps=15)
    h2 = fit_arc_reml(Z23, c * y64 + d, steps=15)
    h_diff = (h1 - h2).abs().max().item()
    assert h_diff < 1e-9, f"UT2 arc_kernel h not affine-invariant: diff={h_diff}"
    print(f"  UT2_affine_equivariance PASS (est rel < 1e-10, h_arc diff={h_diff:.2e}, MK-REML gap={mk_reml_gap:.2e})", flush=True)

    # UT3: Repeat immunity (20 distinct points + 1000 exact repeats of points 0..1)
    X20 = torch.randn(20, 5, device=DEV, dtype=torch.double)
    K20 = torch.exp(-0.5 * torch.cdist(X20, X20).square())
    L20 = torch.linalg.cholesky(K20 + 1e-10 * torch.eye(20, device=DEV, dtype=torch.double))
    y20 = 3.0 * (L20 @ torch.randn(20, device=DEV, dtype=torch.double)) + 50.0
    rep_idx = torch.cat([torch.arange(20, device=DEV), torch.arange(1000, device=DEV) % 2])
    X_rep, y_rep = X20[rep_idx], y20[rep_idx]
    K_rep = torch.exp(-0.5 * torch.cdist(X_rep, X_rep).square())
    e_base = compute_tau_estimators(K20, y20, lam_fixed=0.01)
    e_rep = compute_tau_estimators(K_rep, y_rep, lam_fixed=0.01)
    r_unw = e_rep["unw_fixed"] / e_base["unw_fixed"]
    r_lev = e_rep["seq_lev"] / e_base["seq_lev"]
    r_lev2 = e_rep["seq_lev2"] / e_base["seq_lev2"]
    r_mk = e_rep["mackay_fixed"] / e_base["mackay_fixed"]
    r_runw = e_rep["reml_sep"] / e_base["reml_sep"]
    r_rmk = e_rep["reml_mk"] / e_base["reml_mk"]
    print(f"  UT3_repeat_immunity (+1000 repeats ratios): unw={r_unw:.3f}, seq_lev={r_lev:.3f}, seq_lev2={r_lev2:.3f}, mackay_fix={r_mk:.3f}, reml_unw={r_runw:.3f}, reml_mk={r_rmk:.3f}", flush=True)
    assert r_unw < 0.25, f"Expected unw_fixed collapse, got {r_unw}"
    assert abs(r_mk - 1.0) < 0.02, f"Expected mackay_fixed repeat immunity, got {r_mk}"
    assert abs(r_rmk - 1.0) < 0.02, f"Expected reml_mk repeat immunity, got {r_rmk}"
    assert r_lev2 > 0.70, f"Expected seq_lev2 bounded, got {r_lev2}"

    # UT4: Well-specified GP calibration (tau=4.2, sigma=0.42 -> lam=0.01)
    n_tr, n_te = 400, 2000
    X_all = torch.randn(n_tr + n_te, 4, device=DEV, dtype=torch.double)
    K_all = torch.exp(-0.5 * torch.cdist(X_all, X_all).square())
    L_all = torch.linalg.cholesky(K_all + 1e-10 * torch.eye(n_tr + n_te, device=DEV, dtype=torch.double))
    tau_true, sig_true = 4.2, 0.42
    y_all = tau_true * (L_all @ torch.randn(n_tr + n_te, device=DEV, dtype=torch.double)) + sig_true * torch.randn(n_tr + n_te, device=DEV, dtype=torch.double) + 12.0
    e_syn = compute_tau_estimators(K_all[:n_tr, :n_tr], y_all[:n_tr], lam_fixed=0.01)
    cal_syn = eval_calibration(K_all[n_tr:, :n_tr], K_all[n_tr:, n_tr:], y_all[n_tr:], e_syn["fit_sep"], e_syn["reml_sep"])
    print(f"  UT4_calibration_wellspec (true tau=4.20): reml_sep={e_syn['reml_sep']:.2f}, mackay_fix={e_syn['mackay_fixed']:.2f}, q_turn={cal_syn['q_turn']:.2f}, q_ep={cal_syn['q_ep']:.2f}", flush=True)
    assert 3.2 < e_syn["reml_sep"] < 5.2, f"UT4 tau off: {e_syn['reml_sep']}"
    assert 0.5 < cal_syn["q_turn"] < 1.8, f"UT4 q_turn off: {cal_syn['q_turn']}"

    # UT5: OnlyContrasts state-level invariance (adding +50*s_0 blows up raw tau, leaves act-contrast tau intact)
    n5 = 300
    S5 = torch.randn(n5, 3, device=DEV, dtype=torch.double)
    A5 = torch.randn(n5, 2, device=DEV, dtype=torch.double)
    Z5 = torch.cat((S5, A5), dim=1)
    r_act_true = 1.5 * A5[:, 0] - 0.8 * A5[:, 1]
    r_raw_clean = 0.5 * S5[:, 0] + r_act_true
    r_raw_shifted = r_raw_clean + 50.0 * S5[:, 0]
    K_s5 = (S5 @ S5.mT) / 3.0
    K_z5 = (Z5 @ Z5.mT) / 5.0
    lam_s_clean = fit_lambda_reml(K_s5, r_raw_clean)
    lam_s_shift = fit_lambda_reml(K_s5, r_raw_shifted)
    res_clean, _ = loo_state_residual(K_s5, r_raw_clean, lam_s_clean)
    res_shift, _ = loo_state_residual(K_s5, r_raw_shifted, lam_s_shift)
    tau_raw_1 = compute_tau_estimators(K_z5, r_raw_clean, lam_fixed=0.01)["reml_sep"]
    tau_raw_2 = compute_tau_estimators(K_z5, r_raw_shifted, lam_fixed=0.01)["reml_sep"]
    tau_act_1 = compute_tau_estimators(K_z5, res_clean, lam_fixed=0.01)["reml_sep"]
    tau_act_2 = compute_tau_estimators(K_z5, res_shift, lam_fixed=0.01)["reml_sep"]
    print(f"  UT5_only_contrasts (+50*s_0): raw tau {tau_raw_1:.2f} -> {tau_raw_2:.2f} ({tau_raw_2/tau_raw_1:.1f}x), act-contrast tau {tau_act_1:.2f} -> {tau_act_2:.2f} ({tau_act_2/tau_act_1:.3f}x)", flush=True)
    assert tau_raw_2 / tau_raw_1 > 10.0, "Expected raw tau to blow up under +50*s_0"
    assert abs(tau_act_2 / tau_act_1 - 1.0) < 0.05, f"Expected act-contrast tau invariant under +50*s_0, got {tau_act_2/tau_act_1}"
    print("=== All Unit Tests PASSED ===\n", flush=True)


# ---------------------------------------------------------------------------
# Strictly causal feature extractors
# ---------------------------------------------------------------------------
@torch.no_grad()
def get_last_layer_features(ckpt: dict, S: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    worth = WorthNet(17, 6, ckpt["args"]["q_width"]).to(DEV)
    worth.load_state_dict(ckpt["worth"])
    obs_mean = ckpt["obs_mean"].to(DEV)
    obs_std = ckpt["obs_std"].to(DEV)
    z_in = torch.cat((((S - obs_mean) / obs_std).clamp(-10.0, 10.0), A), dim=1)
    phi = worth.net[:-1](z_in).double()
    return phi / math.sqrt(phi.shape[1])


@torch.no_grad()
def causal_obs_z(S: torch.Tensor, A: torch.Tensor, seen: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mu = S[:seen].mean(0)
    sd = S[:seen].std(0).clamp(min=1e-4)
    s_norm = ((S - mu) / sd).clamp(-10.0, 10.0).double()
    z = torch.cat((s_norm, A.double()), dim=1)
    return z, s_norm, mu, sd


def sample_chrono(total_rows: int, n_pick: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(total_rows, generator=g)[:n_pick]
    idx, _ = idx.sort()
    return idx.to(DEV)


def main():
    t_start = time.time()
    configure_runtime()
    run_unit_tests()

    r_don = torch.load(f"{HOME}/{DONOR_LIFE}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
    S_don = r_don["S"].float().to(DEV)
    A_don = r_don["A"].float().to(DEV)
    R_don = r_don["R"].double().to(DEV)

    # =======================================================================
    # PART 1: 7 Stuck Back-Crawl Lives — Repeat Immunity, Raw vs Act-Contrast, OOD
    # =======================================================================
    print("=== PART 1: 7 Stuck Lives (Strictly Causal Repeat Immunity, Raw vs Act-Contrast, OOD) ===", flush=True)
    STUCK_SCHEDULE = [(5, 300), (10, 550), (19, 1000), (49, 2500), (99, 3500)]
    EST_NAMES = ("unw_fixed", "seq_lev", "seq_lev2", "mackay_fixed", "reml_sep", "reml_mk")
    FAMS = ("last_layer", "unsure_raw", "unsure_act")

    stuck_tau = {fam: {ep: {e: [] for e in EST_NAMES} for ep, _ in STUCK_SCHEDULE} for fam in FAMS}
    stuck_df = {fam: {ep: [] for ep, _ in STUCK_SCHEDULE} for fam in FAMS}
    stuck_ood = {fam: {sp: {"q_turn": [], "q_ep": [], "std_ep": [], "abs_ep": []} for sp in ("own_back+10", "own_back+40", "clumsy_ep5", "mature_ep49")} for fam in ("last_layer", "unsure_raw", "unsure_act")}

    for j, name in enumerate(STUCK_LIVES):
        t0 = time.time()
        r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R = r["S"].float().to(DEV), r["A"].float().to(DEV), r["R"].double().to(DEV)
        h_raw, h_state, h_act = None, None, None

        for ep, n_pick in STUCK_SCHEDULE:
            seen = (ep + 1) * 1000
            ckpt_ep = min(ep, 49)
            c = torch.load(f"{HOME}/{name}/ckpt_ep{ckpt_ep:02d}.pt", map_location=DEV, weights_only=False)
            z_all, s_all, mu_s, sd_s = causal_obs_z(S, A, seen)
            idx = sample_chrono(seen, n_pick, seed=1 + ep)
            y_tr = R[idx]

            ev_idx = sample_chrono(seen, min(1024, seen), seed=101 + j * 10 + ep)
            h_raw = fit_arc_reml(z_all[ev_idx], R[ev_idx], h_init=h_raw, steps=55 if h_raw is None else 20)
            lam_raw = float((2.0 * h_raw[25]).exp().clamp(min=1e-6, max=1e4).item())

            # State-only REML to strip shared state level (OnlyContrasts.lean)
            h_state = fit_arc_reml(s_all[ev_idx], R[ev_idx], h_init=h_state, steps=55 if h_state is None else 20)
            lam_state = float((2.0 * h_state[19]).exp().clamp(min=1e-6, max=1e4).item())

            # Family 1: last_layer (raw pay)
            phi_tr = get_last_layer_features(c, S[idx], A[idx])
            K_ll = phi_tr @ phi_tr.mT
            est_ll = compute_tau_estimators(K_ll, y_tr, lam_fixed=LAM_FIXED)
            for e in EST_NAMES:
                stuck_tau["last_layer"][ep][e].append(est_ll[e])
            stuck_df["last_layer"][ep].append(est_ll["df_reml"])

            # Family 2: unsure_raw (raw pay)
            Z_tr, S_tr = z_all[idx], s_all[idx]
            K_raw = arc_kernel_batched(h_raw, Z_tr, Z_tr)
            est_raw = compute_tau_estimators(K_raw, y_tr, lam_fixed=LAM_FIXED, lam_reml=lam_raw)
            for e in EST_NAMES:
                stuck_tau["unsure_raw"][ep][e].append(est_raw[e])
            stuck_df["unsure_raw"][ep].append(est_raw["df_reml"])

            # Family 3: unsure_act (act-contrast pay = r - v_hat_LOO(s))
            K_st = arc_kernel_batched(h_state, S_tr, S_tr)
            y_act_tr, st_fit = loo_state_residual(K_st, y_tr, lam_state)
            ev_sub = slice(0, min(1024, len(y_act_tr)))
            h_act = fit_arc_reml(Z_tr[ev_sub], y_act_tr[ev_sub], h_init=h_act, steps=55 if h_act is None else 20)
            lam_act = float((2.0 * h_act[25]).exp().clamp(min=1e-6, max=1e4).item())
            K_act = arc_kernel_batched(h_act, Z_tr, Z_tr)
            est_act = compute_tau_estimators(K_act, y_act_tr, lam_fixed=LAM_FIXED, lam_reml=lam_act)
            for e in EST_NAMES:
                stuck_tau["unsure_act"][ep][e].append(est_act[e])
            stuck_df["unsure_act"][ep].append(est_act["df_reml"])

            if ep == 49:
                s_don = ((S_don - mu_s) / sd_s).clamp(-10.0, 10.0).double()
                z_don = torch.cat((s_don, A_don.double()), dim=1)
                eval_sets = {
                    "own_back+10": (z_all[58000:61000], s_all[58000:61000], get_last_layer_features(c, S[58000:61000], A[58000:61000]), R[58000:61000]),
                    "own_back+40": (z_all[87000:91000], s_all[87000:91000], get_last_layer_features(c, S[87000:91000], A[87000:91000]), R[87000:91000]),
                    "clumsy_ep5": (z_don[5000:6000], s_don[5000:6000], get_last_layer_features(c, S_don[5000:6000], A_don[5000:6000]), R_don[5000:6000]),
                    "mature_ep49": (z_don[49000:50000], s_don[49000:50000], get_last_layer_features(c, S_don[49000:50000], A_don[49000:50000]), R_don[49000:50000]),
                }
                for sp, (z_te, s_te, p_te, y_te) in eval_sets.items():
                    cal_ll = eval_calibration(p_te @ phi_tr.mT, p_te @ p_te.mT, y_te, est_ll["fit_sep"], est_ll["reml_mk"])
                    cal_raw = eval_calibration(arc_kernel_batched(h_raw, z_te, Z_tr), arc_kernel_batched(h_raw, z_te, z_te), y_te, est_raw["fit_sep"], est_raw["reml_mk"])
                    # State-only prediction on test rows -> act-contrast test target y_act_te = y_te - v_hat(s_te)
                    v_hat_te = st_fit["d_hat"] + arc_kernel_batched(h_state, s_te, S_tr) @ st_fit["t_alpha"]
                    y_act_te = y_te - v_hat_te
                    cal_act = eval_calibration(arc_kernel_batched(h_act, z_te, Z_tr), arc_kernel_batched(h_act, z_te, z_te), y_act_te, est_act["fit_sep"], est_act["reml_mk"])
                    for fam, cal in (("last_layer", cal_ll), ("unsure_raw", cal_raw), ("unsure_act", cal_act)):
                        for mk in ("q_turn", "q_ep", "std_ep", "abs_ep"):
                            stuck_ood[fam][sp][mk].append(cal[mk])
            del K_ll, K_raw, K_st, K_act
        print(f"  stuck {j + 1}/7 ({time.time() - t0:.1f}s) | raw reml_mk ep5/49/99={stuck_tau['unsure_raw'][5]['reml_mk'][-1]:.2f}/{stuck_tau['unsure_raw'][49]['reml_mk'][-1]:.2f}/{stuck_tau['unsure_raw'][99]['reml_mk'][-1]:.2f} | act={stuck_tau['unsure_act'][5]['reml_mk'][-1]:.2f}/{stuck_tau['unsure_act'][49]['reml_mk'][-1]:.2f}/{stuck_tau['unsure_act'][99]['reml_mk'][-1]:.2f} | clumsy q_ep: ll={stuck_ood['last_layer']['clumsy_ep5']['q_ep'][-1]:.1f} raw={stuck_ood['unsure_raw']['clumsy_ep5']['q_ep'][-1]:.1f}", flush=True)

    print("\n--- Stuck Lives Summary (medians across 7 lives) ---")
    for fam in FAMS:
        print(f"  [{fam}]")
        for ep, n_pick in STUCK_SCHEDULE:
            vals = " ".join(f"{e}={np.median(stuck_tau[fam][ep][e]):.3f}" for e in EST_NAMES)
            print(f"    ep {ep:2d} (n={n_pick:4d}, df={np.median(stuck_df[fam][ep]):5.1f}): {vals}")
        ratios10 = " ".join(f"{e}={np.median(np.array(stuck_tau[fam][99][e]) / np.array(stuck_tau[fam][10][e])):.3f}" for e in EST_NAMES)
        ratios5 = " ".join(f"{e}={np.median(np.array(stuck_tau[fam][99][e]) / np.array(stuck_tau[fam][5][e])):.3f}" for e in EST_NAMES)
        print(f"    ratio ep99/ep10: {ratios10}")
        print(f"    ratio ep99/ep05: {ratios5}")
        for sp in ("own_back+10", "own_back+40", "clumsy_ep5", "mature_ep49"):
            d = stuck_ood[fam][sp]
            print(f"    ep49 -> {sp:12s}: q_turn={np.median(d['q_turn']):6.2f}, q_ep={np.median(d['q_ep']):8.1f} (mean {np.mean(d['q_ep']):8.1f}), abs_ep={np.median(d['abs_ep']):6.0f}, std_ep={np.median(d['std_ep']):6.0f}")

    # =======================================================================
    # PART 2: 16 Natural Rising Lives — Strictly Causal Calibration & Raw vs Act-Contrast Tau
    # =======================================================================
    print("\n=== PART 2: 16 Natural Rising Lives (Strictly Causal ep 5/19/49; ep 49 -> learnt/+10/+40, n=2500) ===", flush=True)
    K_nat = torch.load(f"{HOME}/how_unsure/natural.pt", map_location="cpu", weights_only=False)
    nat_lives = K_nat["lives"]
    SPANS = {"learnt_47-49": (47, 50), "+10_58-60": (58, 61), "+40_87-91": (87, 92)}
    nat_df = {fam: [] for fam in FAMS}
    nat_cal = {fam: {sp: {"q_turn": [], "q_ep": [], "std_ep": [], "abs_ep": []} for sp in SPANS} for fam in FAMS}
    nat_tau_ep = {fam: {ep: {e: [] for e in EST_NAMES} for ep in (5, 19, 49)} for fam in FAMS}

    for j, name in enumerate(nat_lives):
        t0 = time.time()
        r = torch.load(f"{HOME}/{name}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)
        S, A, R = r["S"].float().to(DEV), r["A"].float().to(DEV), r["R"].double().to(DEV)
        h_raw, h_state, h_act = None, None, None

        for ep, n_pick in ((5, 600), (19, 1500), (49, 2500)):
            seen = (ep + 1) * 1000
            c = torch.load(f"{HOME}/{name}/ckpt_ep{ep:02d}.pt", map_location=DEV, weights_only=False)
            z_all, s_all, _, _ = causal_obs_z(S, A, seen)
            idx = sample_chrono(seen, n_pick, seed=300 + ep)
            y_tr = R[idx]

            ev_idx = sample_chrono(seen, 1024, seed=201 + j * 10 + ep)
            h_raw = fit_arc_reml(z_all[ev_idx], R[ev_idx], h_init=h_raw, steps=55 if h_raw is None else 20)
            lam_raw = float((2.0 * h_raw[25]).exp().clamp(min=1e-6, max=1e4).item())
            h_state = fit_arc_reml(s_all[ev_idx], R[ev_idx], h_init=h_state, steps=55 if h_state is None else 20)
            lam_state = float((2.0 * h_state[19]).exp().clamp(min=1e-6, max=1e4).item())

            P_tr = get_last_layer_features(c, S[idx], A[idx])
            Z_tr, S_tr = z_all[idx], s_all[idx]
            est_ll = compute_tau_estimators(P_tr @ P_tr.mT, y_tr, lam_fixed=LAM_FIXED)
            est_raw = compute_tau_estimators(arc_kernel_batched(h_raw, Z_tr, Z_tr), y_tr, lam_fixed=LAM_FIXED, lam_reml=lam_raw)

            K_st = arc_kernel_batched(h_state, S_tr, S_tr)
            y_act_tr, st_fit = loo_state_residual(K_st, y_tr, lam_state)
            ev_sub = slice(0, min(1024, len(y_act_tr)))
            h_act = fit_arc_reml(Z_tr[ev_sub], y_act_tr[ev_sub], h_init=h_act, steps=55 if h_act is None else 20)
            lam_act = float((2.0 * h_act[25]).exp().clamp(min=1e-6, max=1e4).item())
            est_act = compute_tau_estimators(arc_kernel_batched(h_act, Z_tr, Z_tr), y_act_tr, lam_fixed=LAM_FIXED, lam_reml=lam_act)

            for e in EST_NAMES:
                nat_tau_ep["last_layer"][ep][e].append(est_ll[e])
                nat_tau_ep["unsure_raw"][ep][e].append(est_raw[e])
                nat_tau_ep["unsure_act"][ep][e].append(est_act[e])
            if ep == 49:
                nat_df["last_layer"].append(est_ll["df_reml"])
                nat_df["unsure_raw"].append(est_raw["df_reml"])
                nat_df["unsure_act"].append(est_act["df_reml"])
                for sp, (a_ep, b_ep) in SPANS.items():
                    sl = slice(a_ep * 1000, b_ep * 1000)
                    p_te = get_last_layer_features(c, S[sl], A[sl])
                    z_te, s_te, y_te = z_all[sl], s_all[sl], R[sl]
                    cal_ll = eval_calibration(p_te @ P_tr.mT, p_te @ p_te.mT, y_te, est_ll["fit_sep"], est_ll["reml_mk"])
                    cal_raw = eval_calibration(arc_kernel_batched(h_raw, z_te, Z_tr), arc_kernel_batched(h_raw, z_te, z_te), y_te, est_raw["fit_sep"], est_raw["reml_mk"])
                    v_hat_te = st_fit["d_hat"] + arc_kernel_batched(h_state, s_te, S_tr) @ st_fit["t_alpha"]
                    cal_act = eval_calibration(arc_kernel_batched(h_act, z_te, Z_tr), arc_kernel_batched(h_act, z_te, z_te), y_te - v_hat_te, est_act["fit_sep"], est_act["reml_mk"])
                    for fam, cal in (("last_layer", cal_ll), ("unsure_raw", cal_raw), ("unsure_act", cal_act)):
                        for mk in ("q_turn", "q_ep", "std_ep", "abs_ep"):
                            nat_cal[fam][sp][mk].append(cal[mk])
        if (j + 1) in (1, 4, 8, 12, 16):
            print(f"  natural {j + 1}/16 ({time.time() - t0:.1f}s) | +40 q_ep: ll={nat_cal['last_layer']['+40_87-91']['q_ep'][-1]:.1f}, raw={nat_cal['unsure_raw']['+40_87-91']['q_ep'][-1]:.2f}, act={nat_cal['unsure_act']['+40_87-91']['q_ep'][-1]:.2f}", flush=True)

    print("\n--- Natural Rising Lives Summary (medians across 16 lives) ---")
    for fam in FAMS:
        print(f"  [{fam}] (ep49 df_reml={np.median(nat_df[fam]):.1f})")
        for ep in (5, 19, 49):
            vals = " ".join(f"{e}={np.median(nat_tau_ep[fam][ep][e]):.3f}" for e in EST_NAMES)
            print(f"    ep {ep:2d}: {vals}")
        for sp in SPANS:
            d = nat_cal[fam][sp]
            print(f"    ep49 -> {sp:12s}: q_turn={np.median(d['q_turn']):6.2f}, q_ep={np.median(d['q_ep']):8.2f} (mean {np.mean(d['q_ep']):8.1f}), abs_ep={np.median(d['abs_ep']):6.0f}, std_ep={np.median(d['std_ep']):6.0f}")

    print(f"\nTotal wall-clock time: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
