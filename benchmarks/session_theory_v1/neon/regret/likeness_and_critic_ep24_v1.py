"""Part (1) Critic slope vs true a_k(s) on frozen ckpt_ep024, and Part (2) State likeness of true a_k(s) (Lead 87627e77).

Measuring only (simulator used strictly to measure true per-state action effects a_k(s) = E[z_0 (G_k - b_k) | s]
under the frozen ckpt_ep024 actor of job 50216 across all 8 lives; never for an agent).

Method:
  - Uses strictly unbiased CRN-antithetic estimator on each state s:
      X_r = 0.5 * z_{0,r} * (G_k(s, +z_{0,r}, xi_r) - G_k(s, -z_{0,r}, xi_r))
    with shared future noise xi_r within each (+z_0, -z_0) pair and strictly independent halves (Half 1, Half 2)
    and strictly independent RNG streams across every state / partner slot. Exact unbiasedness holds for any
    nonlinear, asymmetric, clipped policy (since (-z_0, xi) =_d (+z_0, xi); verified in UT1).
  - Part (1): compares ckpt_ep024 critic slope p_Q(s, k) = E_z[z Q(s, clip(m + 0.1 z), k)] = E_z[0.1 dQ/da * 1_{|u|<1}]
    (both q_P as in Item 256 and q_targ_P as used by the live actor) directly against true a_k(s) on the SAME frozen
    ckpt_ep024 actor and ep 24 states (k in 1, 3, 10, 30, 100). Reports noise-corrected raw score share, hindsight-
    rescaled share (cos^2), cosine, gain, and size ratio ||p_Q|| / ||a_k||.
  - Part (2): measures exact noise-corrected centered Pearson correlation AND uncentered cosine of true a_k(s) vs
    a_k(s') at k in (1, 3, 10, 30, 100) for:
      - Path lags dt in {1, 2, 5, 10, 20} turns on ep 24
      - Same gait phase one stride on (stride1: local ns-nearest match within life's 1-stride autocorrelation window)
      - Nearest neighbour in 25k rows (ep 0..24, excluding |t - t_0| <= 50) in:
          * nn_white: full-covariance ZCA/Mahalanobis whitened state Sigma^{-1/2}(s - mean)
          * nn_std:   per-coordinate standardized state (s - s_mean) / s_std (ckpt_ep024 s_norms)

Pre-registered rival guesses (FIXED BEFORE RUNNING):
  Lead (87627e77):
    L1: Critic explains under .10 at k = 10.
    L2: One turn apart (dt = 1) correlates over .80 at k = 10.
    L3: Nearest neighbours in a 25k-row life (whitened state) correlate under .50 at k = 10.
  Neon (fixed before running):
    N1 (Part 1, critic on frozen ep24):
      - k = 1:  rescaled share (cos^2) in [0.45, 0.70] (cos 0.67-0.84), raw share in [0.40, 0.65].
      - k = 3:  raw share < 0 (||p_Q||^2 > true), rescaled share in [0.05, 0.18].
      - k = 10: raw share < 0 (-0.40 to -0.05), rescaled share in [0.03, 0.09] (cos 0.17-0.30) -> agrees with L1 (<.10);
                Item 256's .03 was NOT caused by the 1-ep-earlier actor mismatch.
      - k = 30: rescaled share in [0.01, 0.06]; k = 100: < 0.04. q_targ_P within +-0.02 cos of q_P.
    N2 (Part 2a, CHALLENGES L2):
      - At k = 10, dt = 1 Pearson correlation is in [0.55, 0.78] (BELOW Lead's .80), because ~10-14 step strides
        rotate ~30 deg/step AND ~20-35% of consecutive steps cross discrete foot-contact boundaries; drops fast at
        dt = 2 ([0.25, 0.55]) and hits near-zero or negative [-0.30, +0.15] at dt = 5 (half-stride opposite phase).
    N3 (Part 2b, stride1):
      - Rebounds cleanly above dt = 5 to [0.30, 0.58] at k = 10 (lower than dt = 1 due to inter-stride contact/pitch
        drift), decaying with k: k=1 [0.45, 0.75], k=3 [0.35, 0.65], k=30 [0.10, 0.35], k=100 < 0.25.
    N4 (Part 2c, nn_white vs nn_std — geometric test):
      - Full-covariance whitened NN (nn_white) at k = 10 is in [0.15, 0.42] (agrees with L3 < .50) because whitening
        blows up ~10 tiny high-frequency noise PCs to unit variance, sparsifying the 17D gait manifold.
      - Per-coordinate standardized NN (nn_std) BEATS nn_white by +0.08 to +0.25 at k = 1, 3, 10 (reaching [0.35, 0.62]
        at k = 10) because it keeps the dominant gait-cycle PCs weighted above transverse jitter.
"""
import argparse
import math
import os
import sys
import time

import mujoco
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_and_bwd_input, mlp_fwd_only  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from grade_live_shared_q_v1 import A, AW, DEV, Dh, O, SIG, feat_h  # noqa: E402

DEFAULT_DIR = "/var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256"
DELAYS = (1, 3, 10, 30, 100)
H_MAX = 100
PARTNER_NAMES = ("dt1", "dt2", "dt5", "dt10", "dt20", "stride1", "nn_white", "nn_std")


# ---------------------------------------------------------------------------
# Unbiased noise-corrected estimators & jackknife SE
# ---------------------------------------------------------------------------
def pair_stats_per_life(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray):
    """Exact unbiased noise-corrected covariance/variance/inner-product sums per life.

    Inputs: (L, M, A) float64 arrays where (a1, a2) are independent unbiased halves of a(s),
    (b1, b2) are independent unbiased halves of a(s'), and (a1, a2) _|_ (b1, b2).
    Returns dict of (L,) arrays:
      - uncentered: num_u = E[a.b], da_u = E[||a||^2], db_u = E[||b||^2]
      - centered:   cov_c = sum_c Cov(a_c, b_c), va_c = sum_c Var(a_c), vb_c = sum_c Var(b_c)
      - self_snr:   SNR of a_full = E[a1.a2] / (0.25 * E[||a1 - a2||^2])
    """
    a = 0.5 * (a1 + a2)
    b = 0.5 * (b1 + b2)
    M = a.shape[1]

    num_u = (a * b).sum(axis=2).mean(axis=1)
    da_u = (a1 * a2).sum(axis=2).mean(axis=1)
    db_u = (b1 * b2).sum(axis=2).mean(axis=1)

    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    a1c = a1 - a1.mean(axis=1, keepdims=True)
    a2c = a2 - a2.mean(axis=1, keepdims=True)
    b1c = b1 - b1.mean(axis=1, keepdims=True)
    b2c = b2 - b2.mean(axis=1, keepdims=True)

    cov_c = (ac * bc).sum(axis=(1, 2)) / float(M - 1)
    va_c = (a1c * a2c).sum(axis=(1, 2)) / float(M - 1)
    vb_c = (b1c * b2c).sum(axis=(1, 2)) / float(M - 1)

    # Full-estimator noise variance: a_full = (a1+a2)/2, e_full = (e1+e2)/2 -> E[||e_full||^2] = 0.25 * E[||a1 - a2||^2]
    noise_a_full = 0.25 * ((a1 - a2) ** 2).sum(axis=2).mean(axis=1)
    return {
        "num_u": num_u,
        "da_u": da_u,
        "db_u": db_u,
        "cov_c": cov_c,
        "va_c": va_c,
        "vb_c": vb_c,
        "noise_a_full": noise_a_full,
    }


def jackknife_ratio(fn, *arrs):
    """Leave-one-life-out jackknife estimate and SE across axis 0 (L lives)."""
    L = len(arrs[0])
    full = float(fn(*(a.mean() for a in arrs)))
    loo = np.empty(L, dtype=np.float64)
    mask = np.ones(L, dtype=bool)
    for i in range(L):
        mask[i] = False
        loo[i] = float(fn(*(a[mask].mean() for a in arrs)))
        mask[i] = True
    if not np.all(np.isfinite(loo)):
        return full, float("nan")
    m_loo = loo.mean()
    se = math.sqrt(((L - 1) / float(L)) * float(((loo - m_loo) ** 2).sum()))
    return full, se


def safe_corr(num, da, db):
    if da <= 0.0 or db <= 0.0:
        return float("nan")
    return float(num / math.sqrt(da * db))


def critic_stats_per_life(p: np.ndarray, a1: np.ndarray, a2: np.ndarray):
    """Exact unbiased Part (1) metrics for critic slope p(s) vs true a(s) halves (a1, a2)."""
    a = 0.5 * (a1 + a2)
    pa = (p * a).sum(axis=2).mean(axis=1)
    pp = (p * p).sum(axis=2).mean(axis=1)
    aa = (a1 * a2).sum(axis=2).mean(axis=1)
    raw = 2.0 * pa - pp
    return {"pa": pa, "pp": pp, "aa": aa, "raw": raw}


# ---------------------------------------------------------------------------
# Unit tests (run BEFORE MuJoCo rollouts)
# ---------------------------------------------------------------------------
def run_unit_tests(run_dir: str):
    print("=== RUNNING UNIT TESTS (UT1-UT3) ===", flush=True)

    # UT1: CRN antithetic exact unbiasedness under heavy asymmetric clipping + variance reduction
    rng = np.random.default_rng(12345)
    m = np.array([0.95, -0.92, 0.30, -0.50, 0.00, 0.80], dtype=np.float64)
    c = np.array([2.5, -1.8, 1.2, -0.7, 3.1, -2.0], dtype=np.float64)

    def toy_G(z, xi):
        act = np.clip(m[None, :] + 0.1 * z, -1.0, 1.0)
        return (
            5.0
            + act @ c
            + 2.0 * (act[:, 0] ** 2)
            - 1.5 * (act[:, 1] ** 3)
            + 3.0 * np.sin(2.0 * xi[:, 0] + 0.4 * act[:, 2])
            + 4.0 * xi[:, 1]
        )

    N_mc = 200_000
    z_p = rng.standard_normal((N_mc, A))
    xi_p = rng.standard_normal((N_mc, 2))
    g_p = toy_G(z_p, xi_p)
    x_plain = z_p * (g_p - g_p.mean())[:, None]
    a_plain = x_plain.mean(axis=0)
    se_plain = x_plain.std(axis=0, ddof=1) / math.sqrt(N_mc)

    N_pair = 100_000  # same 200k function evals!
    z_c = rng.standard_normal((N_pair, A))
    xi_c = rng.standard_normal((N_pair, 2))
    x_crn = 0.5 * z_c * (toy_G(z_c, xi_c) - toy_G(-z_c, xi_c))[:, None]
    a_crn = x_crn.mean(axis=0)
    se_crn = x_crn.std(axis=0, ddof=1) / math.sqrt(N_pair)

    z_diff = np.abs(a_crn - a_plain) / np.sqrt(se_crn ** 2 + se_plain ** 2)
    var_ratio = float(np.mean((se_plain ** 2) / (se_crn ** 2)))
    print(
        f"  UT1 (CRN clipped asymmetric): max |z-diff|={z_diff.max():.2f} (tol < 3.5), "
        f"equal-eval var reduction={var_ratio:.1f}x",
        flush=True,
    )
    assert z_diff.max() < 3.5, f"UT1 bias detected: z_diff={z_diff}"
    assert var_ratio > 10.0, f"UT1 CRN didn't reduce variance: {var_ratio}"

    # UT2: Exact noise-corrected Pearson correlation, uncentered cosine, and Part (1) share under 4x noise
    rng2 = np.random.default_rng(54321)
    for r_true in (0.0, 0.5, 0.85):
        n_rep = 200
        corr_est, corr_raw, cos_est, sh_est = [], [], [], []
        mean_shift = np.array([1.2, -0.8, 0.5, 0.0, -0.4, 0.9])  # nonzero mean -> tests centered vs uncentered!
        sig_std = 1.0
        noise_std = 2.0  # noise variance = 4x signal variance per half!
        for _ in range(n_rep):
            u = rng2.standard_normal((Dh, 32, A)) * sig_std
            v_ind = rng2.standard_normal((Dh, 32, A)) * sig_std
            a_true = mean_shift[None, None, :] + u
            b_true = mean_shift[None, None, :] + r_true * u + math.sqrt(1.0 - r_true ** 2) * v_ind
            a1 = a_true + rng2.standard_normal(a_true.shape) * noise_std
            a2 = a_true + rng2.standard_normal(a_true.shape) * noise_std
            b1 = b_true + rng2.standard_normal(b_true.shape) * noise_std
            b2 = b_true + rng2.standard_normal(b_true.shape) * noise_std
            st = pair_stats_per_life(a1, a2, b1, b2)
            corr_est.append(safe_corr(st["cov_c"].mean(), st["va_c"].mean(), st["vb_c"].mean()))
            cos_est.append(safe_corr(st["num_u"].mean(), st["da_u"].mean(), st["db_u"].mean()))
            # Naive attenuated correlation using a_full and b_full
            af, bf = 0.5 * (a1 + a2), 0.5 * (b1 + b2)
            afc = af - af.mean(axis=1, keepdims=True)
            bfc = bf - bf.mean(axis=1, keepdims=True)
            corr_raw.append(
                float((afc * bfc).sum() / math.sqrt((afc ** 2).sum() * (bfc ** 2).sum()))
            )
            # Part (1) rescaled share for p = 0.6 * a_true + 0.8 * v_ind (centered): true cos^2 = 0.36 at r_true=0.5
            p = 0.6 * u + 0.8 * v_ind
            cs = critic_stats_per_life(p, u + rng2.standard_normal(u.shape) * noise_std, u + rng2.standard_normal(u.shape) * noise_std)
            sh_est.append(float((cs["pa"].mean() ** 2) / (cs["pp"].mean() * cs["aa"].mean())))

        m2 = float((mean_shift ** 2).sum())
        s2 = float(A * sig_std ** 2)
        cos_true = (m2 + r_true * s2) / (m2 + s2)
        err_corr = abs(float(np.mean(corr_est)) - r_true)
        err_cos = abs(float(np.mean(cos_est)) - cos_true)
        err_sh = abs(float(np.mean(sh_est)) - 0.36)
        print(
            f"  UT2 (r_true={r_true:.2f}, 4x noise): corr={np.mean(corr_est):.4f} (naive={np.mean(corr_raw):.4f}), "
            f"cos={np.mean(cos_est):.4f} (true={cos_true:.4f}), p1_cos2={np.mean(sh_est):.4f} (true=0.3600)",
            flush=True,
        )
        assert err_corr < 0.025, f"UT2 corr bias: {err_corr}"
        assert err_cos < 0.025, f"UT2 cos bias: {err_cos}"
        assert err_sh < 0.025, f"UT2 p1 share bias: {err_sh}"
        if r_true == 0.85:
            assert np.mean(corr_raw) < 0.45, "Expected heavy naive attenuation"

    # UT3: ckpt_ep024 Q forward sanity + exact Stein vs direct MC E[z Q] check
    ckpt = torch.load(os.path.join(run_dir, "ckpt_ep024.pt"), map_location="cpu", weights_only=False)
    tr = torch.load(os.path.join(run_dir, "traj_life.pt"), map_location="cpu", weights_only=False)
    s_test = tr["life"][:, 24000 + np.array([100, 300, 500, 700]), :O].to(DEV)  # (8, 4, 17)
    del tr
    sm = torch.from_numpy(ckpt["s_norms"][:, :O]).to(DEV).unsqueeze(1)
    ss = torch.from_numpy(ckpt["s_norms"][:, O : 2 * O]).to(DEV).unsqueeze(1)
    ns = ((s_test - sm) / ss).clamp(-10.0, 10.0)
    act_lay = FlatLayout(O, (AW, AW), A)
    q_lay = FlatLayout(O + 3 + A, (256, 256, 256), 1)
    act_u = act_lay.unpack(ckpt["act_P"].to(DEV))
    q_u = q_lay.unpack(ckpt["q_P"].to(DEV))

    with torch.no_grad():
        mu = mlp_fwd_only(*act_u, ns).clamp(-1.0, 1.0)  # (8, 4, 6)
    gen = torch.Generator(device=DEV).manual_seed(999)
    Mz = 4096  # 2048 antithetic pairs for tight MC match
    half = torch.randn(Dh, 4, Mz // 2, A, device=DEV, generator=gen)
    zd = torch.cat([half, -half], dim=2)  # (8, 4, Mz, 6)
    u = mu.unsqueeze(2) + SIG * zd
    a_cl = u.clamp(-1.0, 1.0)
    for k in (1, 10, 100):
        hf = feat_h(torch.full((Dh, 4 * Mz, 1), float(k), device=DEV), 100.0)
        inp = torch.cat([ns.unsqueeze(2).expand(Dh, 4, Mz, O).reshape(Dh, -1, O), hf, a_cl.reshape(Dh, -1, A)], dim=-1)
        v, g = mlp_fwd_and_bwd_input(*q_u, inp, torch.ones(Dh, 4 * Mz, 1, device=DEV))
        v = v.view(Dh, 4, Mz)
        p_stein = (SIG * g[..., O + 3 :].view(Dh, 4, Mz, A) * (u.abs() < 1.0).float()).mean(dim=2)
        p_mc = (zd * (v - v.mean(dim=2, keepdim=True)).unsqueeze(-1)).mean(dim=2)
        cos_sm = float((p_stein * p_mc).sum() / (p_stein.norm() * p_mc.norm()))
        q_mean = float(v.mean())
        print(
            f"  UT3 (ckpt_ep024 Q, k={k:3d}): mean(Q)={q_mean:7.2f}, "
            f"cos(Stein, MC)={cos_sm:.5f}, ||p_stein||={float(p_stein.square().sum(-1).mean().sqrt()):.4f}",
            flush=True,
        )
        assert math.isfinite(q_mean) and cos_sm > 0.995, f"UT3 failed at k={k}: cos={cos_sm}"
    print("  ALL UNIT TESTS PASSED.\n", flush=True)


# ---------------------------------------------------------------------------
# Partner state selection (purely from states, NEVER touching a_k)
# ---------------------------------------------------------------------------
def select_state_partners(traj_life: torch.Tensor, s_norms: np.ndarray, ep_idx: int = 24, n_base: int = 32):
    """Select base states on ep_idx and their 8 partner states per life.

    Returns:
      t_base: (n_base,) int timestamps within ep_idx
      states: (Dh, 1 + len(PARTNER_NAMES), n_base, O) float64 raw MuJoCo states
      meta:   dict of state-space distances, stride diagnostics, and NN episode histograms
    """
    ep_start = ep_idx * 1000
    t_base = np.linspace(60, 860, n_base, dtype=int)
    n_slots = 1 + len(PARTNER_NAMES)
    states = np.zeros((Dh, n_slots, n_base, O), dtype=np.float64)

    obs_25k = traj_life[:, : (ep_idx + 1) * 1000, :O].numpy().astype(np.float64)  # (8, 25000, 17)
    sm = s_norms[:, :O].astype(np.float64)
    ss = s_norms[:, O : 2 * O].astype(np.float64)

    stride_global = np.zeros(Dh, dtype=int)
    stride_trough = np.zeros(Dh, dtype=int)
    stride_ac_peak = np.zeros(Dh, dtype=np.float64)
    stride_ac_trough = np.zeros(Dh, dtype=np.float64)
    stride_local_med = np.zeros(Dh, dtype=np.float64)
    eig_ratio = np.zeros(Dh, dtype=np.float64)

    d_std = np.zeros((Dh, len(PARTNER_NAMES), n_base), dtype=np.float64)
    d_white = np.zeros((Dh, len(PARTNER_NAMES), n_base), dtype=np.float64)
    s_cos = np.zeros((Dh, len(PARTNER_NAMES), n_base), dtype=np.float64)
    nn_white_ep = np.zeros((Dh, n_base), dtype=int)
    nn_std_ep = np.zeros((Dh, n_base), dtype=int)

    for l in range(Dh):
        x_std = np.clip((obs_25k[l] - sm[l]) / ss[l], -10.0, 10.0)  # (25000, 17)
        x_ep = x_std[ep_start : ep_start + 1000]  # (1000, 17)

        # Full-covariance ZCA whitening on all 25k rows (ep 0..24)
        mu_w = obs_25k[l].mean(axis=0, keepdims=True)
        xc = obs_25k[l] - mu_w
        cov = (xc.T @ xc) / float(len(xc) - 1)
        evals, evecs = np.linalg.eigh(cov)
        eig_floor = 1e-6 * float(evals.max())
        eig_ratio[l] = float(evals.min() / evals.max())
        evals_c = np.maximum(evals, eig_floor)
        W_zca = (evecs / np.sqrt(evals_c)[None, :]) @ evecs.T
        x_white = xc @ W_zca  # (25000, 17), Cov = I_17

        # Global 1-stride period from normalized state autocorrelation on ep 24
        x_ep_n = x_ep / np.maximum(np.linalg.norm(x_ep, axis=1, keepdims=True), 1e-8)
        ac = np.array([(x_ep_n[:-tau] * x_ep_n[tau:]).sum(axis=1).mean() for tau in range(1, 41)])
        # First local minimum (half-stride trough)
        trough = 4
        for tau_i in range(1, 25):  # tau = tau_i + 1 in [2..25]
            if ac[tau_i] < ac[tau_i - 1] and ac[tau_i] <= ac[tau_i + 1]:
                trough = tau_i + 1
                break
        lo_p = min(trough + 2, 30)
        peak = lo_p + int(np.argmax(ac[lo_p - 1 : 40]))  # 1-indexed lag
        stride_trough[l] = trough
        stride_global[l] = peak
        stride_ac_trough[l] = float(ac[trough - 1])
        stride_ac_peak[l] = float(ac[peak - 1])

        # Local phase-matched 1-stride window around global stride peak
        win_lo = max(trough + 2, int(round(0.65 * peak)))
        win_hi = min(45, int(round(1.35 * peak)))
        if win_hi <= win_lo:
            win_hi = min(45, win_lo + 4)

        idx_base_g = ep_start + t_base  # global indices in 0..24999
        states[l, 0] = obs_25k[l, idx_base_g]

        # Path lags dt = 1, 2, 5, 10, 20
        for pi, dt in enumerate((1, 2, 5, 10, 20)):
            states[l, 1 + pi] = obs_25k[l, idx_base_g + dt]

        # Same gait phase one stride on (stride1)
        taus_m = np.zeros(n_base, dtype=int)
        for m_i, tb in enumerate(t_base):
            cand = x_ep[tb + win_lo : tb + win_hi + 1]
            dists = np.sum((cand - x_ep[tb : tb + 1]) ** 2, axis=1)
            taus_m[m_i] = win_lo + int(np.argmin(dists))
        stride_local_med[l] = float(np.median(taus_m))
        states[l, 6] = obs_25k[l, idx_base_g + taus_m]

        # Nearest neighbours in 25k rows (excluding |t - t_global| <= 50)
        xw_t = torch.from_numpy(x_white.astype(np.float32)).to(DEV)
        xs_t = torch.from_numpy(x_std.astype(np.float32)).to(DEV)
        idx_t = torch.from_numpy(idx_base_g).to(DEV)
        all_t = torch.arange(len(x_std), device=DEV)[None, :]  # (1, 25000)
        excl = (all_t - idx_t[:, None]).abs() <= 50  # (n_base, 25000)

        dw = torch.cdist(xw_t[idx_t], xw_t)
        dw.masked_fill_(excl, 1e9)
        nn_w = dw.argmin(dim=1).cpu().numpy()
        nn_white_ep[l] = nn_w // 1000
        states[l, 7] = obs_25k[l, nn_w]

        ds = torch.cdist(xs_t[idx_t], xs_t)
        ds.masked_fill_(excl, 1e9)
        nn_s = ds.argmin(dim=1).cpu().numpy()
        nn_std_ep[l] = nn_s // 1000
        states[l, 8] = obs_25k[l, nn_s]

        # Record state-space distances & cosines for every partner slot
        partner_g = [
            idx_base_g + 1,
            idx_base_g + 2,
            idx_base_g + 5,
            idx_base_g + 10,
            idx_base_g + 20,
            idx_base_g + taus_m,
            nn_w,
            nn_s,
        ]
        b_std = x_std[idx_base_g]
        b_w = x_white[idx_base_g]
        b_n = b_std / np.maximum(np.linalg.norm(b_std, axis=1, keepdims=True), 1e-8)
        for pi, pg in enumerate(partner_g):
            p_std = x_std[pg]
            p_w = x_white[pg]
            p_n = p_std / np.maximum(np.linalg.norm(p_std, axis=1, keepdims=True), 1e-8)
            d_std[l, pi] = np.linalg.norm(p_std - b_std, axis=1) / math.sqrt(O)
            d_white[l, pi] = np.linalg.norm(p_w - b_w, axis=1) / math.sqrt(O)
            s_cos[l, pi] = (b_n * p_n).sum(axis=1)

    meta = {
        "stride_global": stride_global,
        "stride_trough": stride_trough,
        "stride_ac_trough": stride_ac_trough,
        "stride_ac_peak": stride_ac_peak,
        "stride_local_med": stride_local_med,
        "eig_ratio": eig_ratio,
        "d_std": d_std,
        "d_white": d_white,
        "s_cos": s_cos,
        "nn_white_ep": nn_white_ep,
        "nn_std_ep": nn_std_ep,
    }
    return t_base, states, meta


# ---------------------------------------------------------------------------
# Critic slope computation p_Q(s, k) via exact Stein estimator
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_critic_slopes(ckpt: dict, states_base: np.ndarray, q_key: str = "q_P", m_z: int = 256):
    """Compute p_Q(s, k) = E_z[0.1 * dQ/da(s, clip(m + 0.1 z), k) * 1_{|u|<1}] on states_base (Dh, M, O)."""
    n_base = states_base.shape[1]
    sm = torch.from_numpy(ckpt["s_norms"][:, :O]).to(DEV).unsqueeze(1)
    ss = torch.from_numpy(ckpt["s_norms"][:, O : 2 * O]).to(DEV).unsqueeze(1)
    act_lay = FlatLayout(O, (AW, AW), A)
    q_lay = FlatLayout(O + 3 + A, (256, 256, 256), 1)
    act_u = act_lay.unpack(ckpt["act_P"].to(DEV))
    q_u = q_lay.unpack(ckpt[q_key].to(DEV))

    s_t = torch.from_numpy(states_base.astype(np.float32)).to(DEV)
    ns = ((s_t - sm) / ss).clamp(-10.0, 10.0)
    mu = mlp_fwd_only(*act_u, ns).clamp(-1.0, 1.0)  # (Dh, n_base, A)

    gen = torch.Generator(device=DEV).manual_seed(256001)
    half = torch.randn(Dh, n_base, m_z // 2, A, device=DEV, generator=gen)
    zd = torch.cat([half, -half], dim=2)  # (Dh, n_base, m_z, A)
    u = mu.unsqueeze(2) + SIG * zd
    a_cl = u.clamp(-1.0, 1.0)
    unclipped = (u.abs() < 1.0).float()

    slopes = np.zeros((len(DELAYS), Dh, n_base, A), dtype=np.float64)
    chunk_s = 32
    for s0 in range(0, n_base, chunk_s):
        s1 = min(n_base, s0 + chunk_s)
        nc = s1 - s0
        ns_c = ns[:, s0:s1]
        a_c = a_cl[:, s0:s1]
        un_c = unclipped[:, s0:s1]
        for di, k in enumerate(DELAYS):
            hf = feat_h(torch.full((Dh, nc * m_z, 1), float(k), device=DEV), 100.0)
            inp = torch.cat(
                [ns_c.unsqueeze(2).expand(Dh, nc, m_z, O).reshape(Dh, -1, O), hf, a_c.reshape(Dh, -1, A)],
                dim=-1,
            )
            _, g = mlp_fwd_and_bwd_input(*q_u, inp, torch.ones(Dh, nc * m_z, 1, device=DEV))
            p_k = (SIG * g[..., O + 3 :].view(Dh, nc, m_z, A) * un_c).mean(dim=2)
            slopes[di, :, s0:s1] = p_k.double().cpu().numpy()
    return slopes


# ---------------------------------------------------------------------------
# CRN-antithetic simulator rollout of true a_k(s) for all (slot, base) states
# ---------------------------------------------------------------------------
@torch.no_grad()
def roll_true_a_crn(ckpt: dict, states: np.ndarray, n_pairs_half: int = 24, threads: int = 8):
    """Roll strictly independent Half 1 and Half 2 CRN-antithetic estimates of a_k(s).

    states: (Dh, n_slots, n_base, O) float64.
    Each half runs n_pairs_half independent (+z_0, -z_0) pairs with shared future noise xi ->
    r_half = 2 * n_pairs_half trajectories per half, r_total = 4 * n_pairs_half per state.
    Returns A1, A2 of shape (len(DELAYS), Dh, n_slots, n_base, A) float64.
    """
    n_slots, n_base = states.shape[1], states.shape[2]
    r_half = 2 * n_pairs_half
    n_env = Dh * r_half

    act_lay = FlatLayout(O, (AW, AW), A)
    act_u = act_lay.unpack(ckpt["act_P"].to(DEV))
    sm = torch.from_numpy(ckpt["s_norms"][:, :O]).to(DEV).unsqueeze(1)
    ss = torch.from_numpy(ckpt["s_norms"][:, O : 2 * O]).to(DEV).unsqueeze(1)

    env = make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=threads)
    env.reset(seed=[256700 + i for i in range(n_env)])
    gen = torch.Generator(device=DEV).manual_seed(256800)

    A1 = np.zeros((len(DELAYS), Dh, n_slots, n_base, A), dtype=np.float64)
    A2 = np.zeros((len(DELAYS), Dh, n_slots, n_base, A), dtype=np.float64)
    d_idx = np.array([d - 1 for d in DELAYS], dtype=int)

    def roll_one_half(st_batch: np.ndarray):
        """st_batch: (Dh, O) -> a_est (len(DELAYS), Dh, A)."""
        for i, b_env in enumerate(env._bases):
            li = i // r_half
            b_env.data.qpos[0] = 0.0
            b_env.data.qpos[1:] = st_batch[li, :8]
            b_env.data.qvel[:] = st_batch[li, 8:]
            mujoco.mj_forward(b_env.model, b_env.data)
        env._episode_lengths[:] = 0
        obs = np.repeat(st_batch.astype(np.float32), r_half, axis=0)
        R_seq = np.empty((Dh, r_half, H_MAX), dtype=np.float64)
        z0_pair = None
        for t in range(H_MAX):
            s_t = torch.from_numpy(obs.astype(np.float32)).to(DEV).view(Dh, r_half, O)
            ns_t = ((s_t - sm) / ss).clamp(-10.0, 10.0)
            mu_t = mlp_fwd_only(*act_u, ns_t).clamp(-1.0, 1.0)
            z_half = torch.randn(Dh, n_pairs_half, A, generator=gen, device=DEV)
            if t == 0:
                z0_pair = z_half.double().cpu().numpy()  # (Dh, n_pairs_half, A)
                z_t = torch.cat([z_half, -z_half], dim=1)  # antithetic at t=0
            else:
                z_t = torch.cat([z_half, z_half], dim=1)   # common random numbers for t>=1!
            a_t = (mu_t + SIG * z_t).clamp(-1.0, 1.0)
            obs, pay, *_ = env.step(a_t.reshape(n_env, A).cpu().numpy())
            R_seq[:, :, t] = pay.astype(np.float64).reshape(Dh, r_half)
        CS = np.cumsum(R_seq, axis=2)[:, :, d_idx]  # (Dh, 2*P, n_d)
        G_plus = CS[:, :n_pairs_half, :]
        G_minus = CS[:, n_pairs_half:, :]
        dG = 0.5 * (G_plus - G_minus)  # (Dh, P, n_d)
        # a_est[d, l, c] = mean_p [ z0_pair[l, p, c] * dG[l, p, d] ]
        return np.einsum("lpc,lpd->dlc", z0_pair, dG) / float(n_pairs_half)

    t0 = time.time()
    total_calls = n_slots * n_base
    done = 0
    for si in range(n_slots):
        for mi in range(n_base):
            st = states[:, si, mi, :]
            A1[:, :, si, mi, :] = roll_one_half(st)
            A2[:, :, si, mi, :] = roll_one_half(st)
            done += 1
        print(
            f"  rolled slot {si}/{n_slots - 1} ({'base' if si == 0 else PARTNER_NAMES[si - 1]:8s}): "
            f"{done}/{total_calls} states ({time.time() - t0:.1f}s)",
            flush=True,
        )
    env.close()
    return A1, A2


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, default=DEFAULT_DIR)
    ap.add_argument("--n-base", type=int, default=32)
    ap.add_argument("--pairs-half", type=int, default=24, help="CRN pairs per half -> 4*pairs_half rollouts/state")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--exp-name", type=str, default="likeness_and_critic_ep24_v1")
    args = ap.parse_args()

    configure_runtime()
    t0 = time.time()
    run_unit_tests(args.run_dir)

    ckpt = torch.load(os.path.join(args.run_dir, "ckpt_ep024.pt"), map_location="cpu", weights_only=False)
    tr = torch.load(os.path.join(args.run_dir, "traj_life.pt"), map_location="cpu", weights_only=False)
    traj_life = tr["life"]
    del tr

    t_base, states, meta = select_state_partners(traj_life, ckpt["s_norms"], ep_idx=24, n_base=args.n_base)
    del traj_life

    print("=== STATE & STRIDE DIAGNOSTICS (ep 24, 8 lives) ===", flush=True)
    for l in range(Dh):
        print(
            f"  life {l}: global_stride={meta['stride_global'][l]:2d} (ac_peak={meta['stride_ac_peak'][l]:+.3f}, "
            f"trough={meta['stride_trough'][l]:2d} ac={meta['stride_ac_trough'][l]:+.3f}, "
            f"local_med={meta['stride_local_med'][l]:4.1f}) | cov eig_min/max={meta['eig_ratio'][l]:.2e} | "
            f"nn_white_ep24={(meta['nn_white_ep'][l] == 24).mean():.2f}, nn_std_ep24={(meta['nn_std_ep'][l] == 24).mean():.2f}",
            flush=True,
        )
    print("\n  Partner state-space distances (median across states, mean across 8 lives):", flush=True)
    for pi, name in enumerate(PARTNER_NAMES):
        ds = float(np.median(meta["d_std"][:, pi, :], axis=1).mean())
        dw = float(np.median(meta["d_white"][:, pi, :], axis=1).mean())
        sc = float(np.mean(meta["s_cos"][:, pi, :]))
        extra = ""
        if name == "nn_white":
            e = meta["nn_white_ep"]
            extra = f" | ep24={(e == 24).mean():.2f}, ep15-23={((e >= 15) & (e <= 23)).mean():.2f}, ep0-14={(e < 15).mean():.2f}"
        elif name == "nn_std":
            e = meta["nn_std_ep"]
            extra = f" | ep24={(e == 24).mean():.2f}, ep15-23={((e >= 15) & (e <= 23)).mean():.2f}, ep0-14={(e < 15).mean():.2f}"
        print(f"    {name:8s}: d_std/sqrt(17)={ds:.3f} | d_white/sqrt(17)={dw:.3f} | state_cos={sc:+.3f}{extra}", flush=True)

    # Part (1) critic slopes on base states (and also on all 6 ep24 slots = 192 states/life for tighter SE check!)
    p_q_base = compute_critic_slopes(ckpt, states[:, 0], q_key="q_P", m_z=256)
    p_qt_base = compute_critic_slopes(ckpt, states[:, 0], q_key="q_targ_P", m_z=256)
    states_ep24_all = states[:, :6].reshape(Dh, 6 * args.n_base, O)
    p_q_all = compute_critic_slopes(ckpt, states_ep24_all, q_key="q_P", m_z=256)

    # Simulator CRN rollouts for all (1 + 8) slots
    print(
        f"\n=== ROLLING TRUE a_k(s) (frozen ckpt_ep024 actor, {args.n_base} base x 9 slots, "
        f"r_total={4 * args.pairs_half} CRN rollouts/state) ===",
        flush=True,
    )
    A1, A2 = roll_true_a_crn(ckpt, states, n_pairs_half=args.pairs_half, threads=args.threads)

    tag = int(time.time())
    w = SummaryWriter(f"runs/HalfCheetah-v4__{args.exp_name}__1__{tag}")

    # -----------------------------------------------------------------------
    # Report Part (1): Critic slope vs true a_k(s) on same frozen ckpt_ep024
    # -----------------------------------------------------------------------
    print("\n" + "=" * 96, flush=True)
    print("PART (1): ckpt_ep024 CRITIC SLOPE p_Q(s,k) vs TRUE a_k(s) — SAME FROZEN ACTOR & ep 24 STATES", flush=True)
    print("  Pooled over 8 lives (jackknife SE over lives); also equal-life mean +- SE where all 8 lives aa > 0.", flush=True)
    print("=" * 96, flush=True)
    p1_results = {}
    for q_label, p_arr, a1_in, a2_in in (
        ("q_P (32 base)", p_q_base, A1[:, :, 0], A2[:, :, 0]),
        ("q_targ_P (32 base)", p_qt_base, A1[:, :, 0], A2[:, :, 0]),
        ("q_P (192 ep24)", p_q_all, A1[:, :, :6].reshape(len(DELAYS), Dh, -1, A), A2[:, :, :6].reshape(len(DELAYS), Dh, -1, A)),
    ):
        print(f"\n--- {q_label} ---", flush=True)
        p1_results[q_label] = {}
        for di, k in enumerate(DELAYS):
            cs = critic_stats_per_life(p_arr[di], a1_in[di], a2_in[di])
            aa_m, aa_se = float(cs["aa"].mean()), float(cs["aa"].std(ddof=1) / math.sqrt(Dh))
            pp_m = float(cs["pp"].mean())
            raw_sh, raw_se = jackknife_ratio(lambda r, a: r / a if a > 0 else float("nan"), cs["raw"], cs["aa"])
            cos_p, cos_se = jackknife_ratio(lambda pa, pp, a: pa / math.sqrt(pp * a) if (pp > 0 and a > 0) else float("nan"), cs["pa"], cs["pp"], cs["aa"])
            cos2_p, cos2_se = jackknife_ratio(lambda pa, pp, a: (pa ** 2) / (pp * a) if (pp > 0 and a > 0) else float("nan"), cs["pa"], cs["pp"], cs["aa"])
            gain_p, gain_se = jackknife_ratio(lambda pa, pp: pa / pp if pp > 0 else float("nan"), cs["pa"], cs["pp"])
            sz_ratio = math.sqrt(pp_m / max(aa_m, 1e-12)) if aa_m > 0 else float("nan")
            # Equal-life mean cosine
            valid = (cs["aa"] > 0) & (cs["pp"] > 0)
            if valid.all():
                c_l = cs["pa"] / np.sqrt(cs["pp"] * cs["aa"])
                r2_l = c_l ** 2
                eq_str = f"eq_cos={c_l.mean():+.3f}±{c_l.std(ddof=1)/math.sqrt(Dh):.3f} eq_cos2={r2_l.mean():.3f}±{r2_l.std(ddof=1)/math.sqrt(Dh):.3f}"
            else:
                bad = [int(i) for i in range(Dh) if not valid[i]]
                eq_str = f"eq_cos=UNDEF(aa<=0 lives {bad})"
            print(
                f"  k={k:3d} | true_aa={aa_m:7.4f}±{aa_se:.4f} pp={pp_m:7.4f} (||p||/||a||={sz_ratio:.2f}) "
                f"| raw_sh={raw_sh:+.3f}±{raw_se:.3f} | rescaled_cos2={cos2_p:.3f}±{cos2_se:.3f} "
                f"| cos={cos_p:+.3f}±{cos_se:.3f} | gain={gain_p:+.2f}±{gain_se:.2f} | {eq_str}",
                flush=True,
            )
            p1_results[q_label][k] = {
                "cs": cs, "raw_sh": raw_sh, "raw_se": raw_se,
                "cos": cos_p, "cos_se": cos_se, "cos2": cos2_p, "cos2_se": cos2_se,
                "gain": gain_p, "gain_se": gain_se,
            }
            if q_label == "q_P (32 base)":
                w.add_scalar("part1_qP/cos", cos_p, k)
                w.add_scalar("part1_qP/rescaled_cos2", cos2_p, k)
                w.add_scalar("part1_qP/raw_share", raw_sh, k)

    # -----------------------------------------------------------------------
    # Report Part (2): State likeness of true a_k(s) across partners
    # -----------------------------------------------------------------------
    print("\n" + "=" * 96, flush=True)
    print("PART (2): STATE LIKENESS OF TRUE a_k(s) ON FROZEN ckpt_ep024 (noise-corrected, jackknife SE over 8 lives)", flush=True)
    print("  Primary: centered Pearson corr (unbiased); beside it: uncentered cosine and naive attenuated Pearson.", flush=True)
    print("=" * 96, flush=True)

    # First print estimator SNR of base a_full at each k
    print("\n--- Base estimator sharpness (a_full SNR = E[a1.a2] / (0.25 E[||a1-a2||^2])) ---", flush=True)
    for di, k in enumerate(DELAYS):
        st0 = pair_stats_per_life(A1[di, :, 0], A2[di, :, 0], A1[di, :, 1], A2[di, :, 1])
        snr = float(st0["da_u"].mean() / max(st0["noise_a_full"].mean(), 1e-12))
        snr_c = float(st0["va_c"].mean() / max(st0["noise_a_full"].mean(), 1e-12))
        print(
            f"  k={k:3d} | E[||a||^2]={st0['da_u'].mean():7.4f} | Var(a)={st0['va_c'].mean():7.4f} "
            f"(mean_share={1.0 - st0['va_c'].mean()/max(st0['da_u'].mean(),1e-12):+.3f}) "
            f"| noise_full={st0['noise_a_full'].mean():7.4f} | SNR_uncent={snr:6.2f} SNR_cent={snr_c:6.2f}",
            flush=True,
        )

    p2_results = {}
    for di, k in enumerate(DELAYS):
        print(f"\n--- Reach k = {k:3d} ---", flush=True)
        p2_results[k] = {}
        a1_b, a2_b = A1[di, :, 0], A2[di, :, 0]
        af_b = 0.5 * (a1_b + a2_b)
        af_bc = af_b - af_b.mean(axis=1, keepdims=True)
        for pi, name in enumerate(PARTNER_NAMES):
            b1_p, b2_p = A1[di, :, 1 + pi], A2[di, :, 1 + pi]
            st = pair_stats_per_life(a1_b, a2_b, b1_p, b2_p)
            corr_p, corr_se = jackknife_ratio(safe_corr, st["cov_c"], st["va_c"], st["vb_c"])
            cos_p, cos_se = jackknife_ratio(safe_corr, st["num_u"], st["da_u"], st["db_u"])

            # Naive attenuated Pearson (for transparency!)
            bf_p = 0.5 * (b1_p + b2_p)
            bf_pc = bf_p - bf_p.mean(axis=1, keepdims=True)
            naive_r = float((af_bc * bf_pc).sum() / math.sqrt((af_bc ** 2).sum() * (bf_pc ** 2).sum()))

            # Equal-life mean Pearson if all 8 lives have va_c > 0 and vb_c > 0
            valid = (st["va_c"] > 0) & (st["vb_c"] > 0)
            if valid.all():
                rl = st["cov_c"] / np.sqrt(st["va_c"] * st["vb_c"])
                eq_s = f"eq_corr={rl.mean():+.3f}±{rl.std(ddof=1)/math.sqrt(Dh):.3f} (med={np.median(rl):+.3f})"
            else:
                bad = [int(i) for i in range(Dh) if not valid[i]]
                eq_s = f"eq_corr=UNDEF(var<=0 lives {bad})"
            print(
                f"  {name:8s} | corr={corr_p:+.3f}±{corr_se:.3f} | cos={cos_p:+.3f}±{cos_se:.3f} "
                f"| naive_r={naive_r:+.3f} | {eq_s}",
                flush=True,
            )
            p2_results[k][name] = {
                "st": st, "corr": corr_p, "corr_se": corr_se,
                "cos": cos_p, "cos_se": cos_se, "naive_r": naive_r,
            }
            w.add_scalar(f"part2_k{k}/{name}_corr", corr_p, k)

        # Direct paired comparison: nn_std - nn_white (jackknife SE over 8 lives)
        st_w = p2_results[k]["nn_white"]["st"]
        st_s = p2_results[k]["nn_std"]["st"]
        diff_sw, diff_se = jackknife_ratio(
            lambda cs, vas, vbs, cw, vaw, vbw: safe_corr(cs, vas, vbs) - safe_corr(cw, vaw, vbw),
            st_s["cov_c"], st_s["va_c"], st_s["vb_c"],
            st_w["cov_c"], st_w["va_c"], st_w["vb_c"],
        )
        print(f"  [nn_std - nn_white] corr diff = {diff_sw:+.3f} ± {diff_se:.3f}", flush=True)

    w.close()

    out_path = os.path.join(args.run_dir, f"{args.exp_name}.pt")
    torch.save(
        {
            "t_base": t_base,
            "delays": DELAYS,
            "partner_names": PARTNER_NAMES,
            "meta": meta,
            "A1": A1,
            "A2": A2,
            "p_q_base": p_q_base,
            "p_qt_base": p_qt_base,
            "p1_results": p1_results,
            "p2_results": p2_results,
            "args": vars(args),
        },
        out_path,
    )
    print(f"\nSaved {out_path} | total wall {time.time() - t0:.1f}s | vram {torch.cuda.max_memory_allocated() / 2**30:.2f}G", flush=True)


if __name__ == "__main__":
    main()
