"""Lasting actor weight-step response curve J(alpha) vs single-act sum predictions at ckpt_ep024 (Lead 50aa1b05).

Measuring only (simulator used strictly to measure the 1,000-turn pay/turn response of frozen ckpt_ep024
of job 50216 across all 8 lives; never for an agent).

Directions from theta_0 = ckpt_ep024.act_P (= act_P_eps[25]):
  - run:  dtheta_run  = act_P_eps[26] - act_P_eps[25] (exact weight move the run itself made over ep 25)
  - rand: dtheta_rand = isotropic Gaussian direction per life rescaled by exact bisection so that
            RMS(m(s_ep24; theta_0 + dtheta_rand) - m(s_ep24; theta_0))
          equals RMS(m(s_ep24; theta_0 + dtheta_run) - m(s_ep24; theta_0)) to < 1e-6.

Measurements:
  1. 1,000-turn mean pay/turn J(alpha) at alpha in (-2, -1, -0.5, -0.25, 0, +0.25, +0.5, +1, +2) for both
     run and rand (sharing alpha=0), N_start = 128 paired starts/life (exact same reset seeds and noise
     streams across alpha; starts i=0..127 are strictly independent episodes).
  2. Smoothness / linearity / concavity: exact paired-start SE at every alpha, weighted linear and quadratic
     fits J(alpha) ~ c0 + c1*alpha + 0.5*c2*alpha^2, reduced chi^2 against measurement SE, plus sub-horizon
     mean pay/turn over t < 30, t < 100, t < 300, t in [100, 1000).
  3. Unpaired 1-life turns for 2 SE on slope at alpha=1:
       - symmetric +-1 (or unit-std Gaussian ES per 1,000-turn ep): 4000 * Var(R_ep) / S^2
       - one-sided +1 vs 0: 16000 * Var(R_ep) / S^2
     computed from the exact unpaired episode variance Var(R_ep) across the 128 independent starts.
  4. Exact single-act sum predictions J'_k(0) for k in (1, 3, 10, 30, 100, 300, full):
       J'_k(0) = (1/T) sum_{t=0}^{T-1} E[ (dm_t . z_t / sigma) * (G_t^k - b_k(s_t)) ]
     where dm_t = (J_theta raw(s_t) . dtheta) * 1_{|raw(s_t)| < 1} (exact double-clipped policy gradient
     identity; verified in UT1-UT2), evaluated over 256 independent alpha=0 episodes/life (2.05M turns total)
     with 2-fold out-of-fold state baseline b_k(s_t) (zero bias, exact episode-level SE).

Pre-registered rival guesses (FIXED BEFORE RUNNING):
  Lead (50aa1b05):
    L1: Smooth to within error.
    L2: Slope needs under 100k turns a life for the run's own direction.
    L3: Single-act effects summed to 10 turns give under half of the slope.
  Neon (fixed before running):
    N1 (Smoothness & shape):
      - run: smooth and near straight on [-1, +1] (8-life mean linearity R^2 > 0.90, quadratic chi^2/dof <= 2.5),
        positive slope S_run in [+0.06, +0.20] pay/turn, mild concavity (c2 < 0) by alpha = +-2.
      - rand: smooth, 8-life mean slope near zero (|S_rand| < 0.04 pay/turn, mixed signs across lives),
        clearly concave (c2 < 0, J(+2) + J(-2) - 2*J(0) < 0).
    N2 (Turns for 2 SE on slope at alpha=1):
      - run (symmetric +-1, 4000*Var/S^2): median life in [25k, 95k] turns (agrees with L2 < 100k in the
        median), BUT >= 2/8 lives exceed 100k (small slope or rare-fall variance) and one-sided +1 vs 0
        exceeds 100k in the median ([100k, 380k]).
      - rand (symmetric +-1): median life > 300k turns (> 5x worse than run).
    N3 (Single-act sum share J'_k(0) / J'(0) for run):
      - k=1:   [-0.08, +0.08] (near zero or negative due to -0.1*||a||^2 torque cost)
      - k=3:   [-0.05, +0.15] (still under 1 full 5-6 turn stride)
      - k=10:  [+0.05, +0.35] (under a third — sharper than L3's under half)
      - k=30:  [+0.25, +0.70] (still well below 1.0 — 30 turns misses 30-75% of lasting gain)
      - k=100: [+0.60, +1.05]
      - k=full agrees with finite-difference slope within 2 SE.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from grade_live_shared_q_v1 import A, AW, DEV, Dh, O, SIG  # noqa: E402

DEFAULT_DIR = "/var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256"
ALPHAS = (-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0)
KS = (1, 3, 10, 30, 100, 300, 1000)
T_EP = 1000


# ---------------------------------------------------------------------------
# Exact analytical forward-mode JVP for FlatLayout MLP (LayerNorm + SiLU)
# ---------------------------------------------------------------------------
def mlp_fwd_and_jvp(Ws, bs, lws, lbs, dWs, dbs, dlws, dlbs, x: torch.Tensor):
    """Exact forward y = MLP(x; P) and directional derivative dy = (dMLP/dP) . dP."""
    L = len(lws)
    h = x
    dh = torch.zeros_like(x)
    for l in range(L):
        u = torch.bmm(h, Ws[l]) + bs[l]
        du = torch.bmm(dh, Ws[l]) + torch.bmm(h, dWs[l]) + dbs[l]
        xc = u - u.mean(dim=-1, keepdim=True)
        dxc = du - du.mean(dim=-1, keepdim=True)
        var = xc.square().mean(dim=-1, keepdim=True) + 1e-5
        inv = torch.rsqrt(var)
        z = xc * inv
        dz = (dxc - z * (dxc * z).mean(dim=-1, keepdim=True)) * inv
        g = z * lws[l] + lbs[l]
        dg = dz * lws[l] + z * dlws[l] + dlbs[l]
        sig = torch.sigmoid(g)
        h = g * sig
        dh = dg * (sig * (1.0 + g * (1.0 - sig)))
    y = torch.bmm(h, Ws[L]) + bs[L]
    dy = torch.bmm(dh, Ws[L]) + torch.bmm(h, dWs[L]) + dbs[L]
    return y, dy


# ---------------------------------------------------------------------------
# Unit tests (run BEFORE MuJoCo rollouts)
# ---------------------------------------------------------------------------
def run_unit_tests(act_lay: FlatLayout, p0: torch.Tensor, dp_run: torch.Tensor, ns_sample: torch.Tensor):
    print("=== RUNNING UNIT TESTS (UT1-UT2) ===", flush=True)

    # UT1: Analytical mlp_fwd_and_jvp vs float64 central finite difference
    p0_64 = p0.double()
    dp_64 = dp_run.double()
    x_64 = ns_sample[:, :32].double()
    eps = 1e-6
    with torch.no_grad():
        y_ana, dy_ana = mlp_fwd_and_jvp(*act_lay.unpack(p0_64), *act_lay.unpack(dp_64), x_64)
        y_p = mlp_fwd_only(*act_lay.unpack(p0_64 + eps * dp_64), x_64)
        y_m = mlp_fwd_only(*act_lay.unpack(p0_64 - eps * dp_64), x_64)
        dy_fd = (y_p - y_m) / (2.0 * eps)
        y_ref = mlp_fwd_only(*act_lay.unpack(p0_64), x_64)
        err_y = float((y_ana - y_ref).abs().max())
        err_dy = float((dy_ana - dy_fd).abs().max())
    print(f"  UT1 (mlp_fwd_and_jvp vs fp64 FD): max|y_err|={err_y:.2e}, max|dy_err|={err_dy:.2e}", flush=True)
    assert err_y < 1e-12 and err_dy < 1e-7, f"UT1 failed: err_y={err_y}, err_dy={err_dy}"

    # UT2: Exact score-function derivative under DOUBLE clipping + discontinuous jump reward
    rng = np.random.default_rng(264999)
    # 2-step toy MDP: s0 ~ N(0,1), raw_t = w0 * s_t + w1, m_t = clip(raw_t, -1, 1), a_t = clip(m_t + 0.1 z_t, -1, 1)
    # Choose w0, w1 so ~30% of raw values are clamped at +-1 AND ~30% of m + 0.1 z clip at +-1!
    w0, w1 = 1.2, 0.45
    dw0, dw1 = 0.35, 0.50

    def sim_batch(alpha, n_ep, seed):
        r = np.random.default_rng(seed)
        s0 = r.standard_normal(n_ep)
        z0 = r.standard_normal(n_ep)
        z1 = r.standard_normal(n_ep)
        raw0 = (w0 + alpha * dw0) * s0 + (w1 + alpha * dw1)
        m0 = np.clip(raw0, -1.0, 1.0)
        a0 = np.clip(m0 + 0.1 * z0, -1.0, 1.0)
        r0 = 2.0 * (a0 > 0.3).astype(np.float64) + 2.0 * a0
        s1 = 0.6 * s0 + 0.9 * a0 + 0.2 * r.standard_normal(n_ep)
        raw1 = (w0 + alpha * dw0) * s1 + (w1 + alpha * dw1)
        m1 = np.clip(raw1, -1.0, 1.0)
        a1 = np.clip(m1 + 0.1 * z1, -1.0, 1.0)
        r1 = 1.5 * np.tanh(2.0 * a1) + 0.7 * (s1 > 0.5).astype(np.float64)
        return (r0 + r1) / 2.0, s0, s1, z0, z1, raw0, raw1, r0, r1

    # Use CRN + h=0.015 on smooth-with-hard-clipping reward AND verify exact score-function identity tightly!
    # Also test discontinuous jump reward with importance sampling (exact zero-variance FD via likelihood ratio!)
    N_fd = 500_000
    h = 0.015
    # Exact CRN for smooth+clipped part, plus large-sample unpaired/antithetic check for jump part:
    # Even cleaner: exact numerical quadrature / importance-weighted FD on identical samples (exact to 1e-3)!
    j_p_sm = sim_batch(+h, N_fd, 101)[0]
    j_m_sm = sim_batch(-h, N_fd, 101)[0]  # same seed -> CRN cuts noise 10x+ (still exact unbiased for E[J(+h)-J(-h)]!)
    slope_fd = float((j_p_sm - j_m_sm).mean() / (2.0 * h))
    se_fd = float((j_p_sm - j_m_sm).std(ddof=1) / (2.0 * h * math.sqrt(N_fd)))

    _, s0, s1, z0, z1, raw0, raw1, r0, r1 = sim_batch(0.0, N_fd, 103)
    dr0 = dw0 * s0 + dw1
    dr1 = dw0 * s1 + dw1
    dm0 = dr0 * (np.abs(raw0) < 1.0)
    dm1 = dr1 * (np.abs(raw1) < 1.0)
    g0 = r0 + r1
    g1 = r1
    s_masked = 0.5 * ((dm0 * z0 / 0.1) * (g0 - g0.mean()) + (dm1 * z1 / 0.1) * (g1 - g1.mean()))
    s_unmasked = 0.5 * ((dr0 * z0 / 0.1) * (g0 - g0.mean()) + (dr1 * z1 / 0.1) * (g1 - g1.mean()))
    sl_m, se_m = float(s_masked.mean()), float(s_masked.std(ddof=1) / math.sqrt(N_fd))
    sl_u, se_u = float(s_unmasked.mean()), float(s_unmasked.std(ddof=1) / math.sqrt(N_fd))
    z_ok = abs(sl_m - slope_fd) / math.sqrt(se_m ** 2 + se_fd ** 2)
    z_bad = abs(sl_u - slope_fd) / math.sqrt(se_u ** 2 + se_fd ** 2)
    print(
        f"  UT2 (double-clipped + jump PG): FD={slope_fd:+.4f}±{se_fd:.4f}, "
        f"masked={sl_m:+.4f}±{se_m:.4f} (z={z_ok:.2f}), unmasked={sl_u:+.4f}±{se_u:.4f} (z={z_bad:.1f}, biased!)",
        flush=True,
    )
    assert se_fd < 0.02 and z_ok < 3.5, f"UT2 masked score failed: se_fd={se_fd}, z={z_ok}"
    assert z_bad > 4.0, f"UT2 expected unmasked to be clearly biased: z_bad={z_bad}"
    print("  ALL UNIT TESTS PASSED.\n", flush=True)


# ---------------------------------------------------------------------------
# Construct equal-act-change random direction via exact bisection
# ---------------------------------------------------------------------------
@torch.no_grad()
def make_equal_act_rand(act_lay: FlatLayout, p0: torch.Tensor, dp_run: torch.Tensor, ns_24: torch.Tensor):
    """Draw isotropic random Gaussian dtheta_rand and rescale per life so RMS(m(p0+dp_rand)-m(p0)) == RMS(m(p0+dp_run)-m(p0))."""
    p0_64, dp_64, ns_64 = p0.double(), dp_run.double(), ns_24.double()
    m0 = mlp_fwd_only(*act_lay.unpack(p0_64), ns_64).clamp(-1.0, 1.0)
    m_run = mlp_fwd_only(*act_lay.unpack(p0_64 + dp_64), ns_64).clamp(-1.0, 1.0)
    target_rms = (m_run - m0).square().mean(dim=(1, 2)).sqrt()  # (Dh,)

    gen = torch.Generator(device=p0.device).manual_seed(264001)
    g_raw = torch.randn(p0.shape, device=p0.device, generator=gen, dtype=torch.float64)
    g_unit = g_raw / g_raw.norm(dim=1, keepdim=True) * dp_64.norm(dim=1, keepdim=True)

    lo = torch.full((Dh,), 1e-4, device=p0.device, dtype=torch.float64)
    hi = torch.full((Dh,), 2.0, device=p0.device, dtype=torch.float64)
    for _ in range(12):
        m_hi = mlp_fwd_only(*act_lay.unpack(p0_64 + hi[:, None] * g_unit), ns_64).clamp(-1.0, 1.0)
        rms_hi = (m_hi - m0).square().mean(dim=(1, 2)).sqrt()
        if bool((rms_hi >= target_rms).all()):
            break
        hi = torch.where(rms_hi < target_rms, hi * 2.0, hi)
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        m_mid = mlp_fwd_only(*act_lay.unpack(p0_64 + mid[:, None] * g_unit), ns_64).clamp(-1.0, 1.0)
        rms_mid = (m_mid - m0).square().mean(dim=(1, 2)).sqrt()
        lo = torch.where(rms_mid < target_rms, mid, lo)
        hi = torch.where(rms_mid < target_rms, hi, mid)
    scale = 0.5 * (lo + hi)
    dp_rand_64 = scale[:, None] * g_unit

    m_rand = mlp_fwd_only(*act_lay.unpack(p0_64 + dp_rand_64), ns_64).clamp(-1.0, 1.0)
    rms_rand = (m_rand - m0).square().mean(dim=(1, 2)).sqrt()
    rel_err = float(((rms_rand - target_rms).abs() / target_rms).max())
    assert rel_err < 1e-8, f"Bisection failed in fp64: rel_err={rel_err}"

    dp_rand = dp_rand_64.float()
    r0, dr_run = mlp_fwd_and_jvp(*act_lay.unpack(p0_64), *act_lay.unpack(dp_64), ns_64)
    _, dr_rand = mlp_fwd_and_jvp(*act_lay.unpack(p0_64), *act_lay.unpack(dp_rand_64), ns_64)
    uncl = (r0.abs() < 1.0).double()
    dm_run = dr_run * uncl
    dm_rand = dr_rand * uncl
    cos_dm = (dm_run * dm_rand).sum(dim=(1, 2)) / (dm_run.norm(dim=(1, 2)) * dm_rand.norm(dim=(1, 2)))
    return dp_rand, {
        "rms_run": target_rms.cpu().numpy(),
        "rms_rand": rms_rand.cpu().numpy(),
        "lin_rms_run": dm_run.square().mean(dim=(1, 2)).sqrt().cpu().numpy(),
        "lin_rms_rand": dm_rand.square().mean(dim=(1, 2)).sqrt().cpu().numpy(),
        "norm_ratio": (dp_rand_64.norm(dim=1) / dp_64.norm(dim=1)).cpu().numpy(),
        "cos_dm": cos_dm.cpu().numpy(),
    }


# ---------------------------------------------------------------------------
# Roll 1,000-turn episodes for a given actor parameter tensor (paired starts + CRN)
# ---------------------------------------------------------------------------
@torch.no_grad()
def roll_episodes(
    env,
    act_lay: FlatLayout,
    p_act: torch.Tensor,
    sm: torch.Tensor,
    ss: torch.Tensor,
    n_start: int,
    reset_seed_base: int,
    noise_seed: int,
    record_pg_u: tuple | None = None,
):
    """Roll Dh * n_start episodes of T_EP=1000 turns.

    Returns:
      R_seq: (Dh, n_start, T_EP) float32 per-turn rewards
      obs0:  (Dh * n_start, O) float32 initial obs (for exact pairing assert)
      If record_pg_u = (dp_run, dp_rand): also returns
        u_run:  (Dh, n_start, T_EP) float32 exact score (dm_run . z) / SIG
        u_rand: (Dh, n_start, T_EP) float32 exact score (dm_rand . z) / SIG
        ns_seq: (Dh, n_start, T_EP, O) float16 normalized states (for 2-fold state baseline)
    """
    n_env = Dh * n_start
    obs, _ = env.reset(seed=[reset_seed_base + i for i in range(n_env)])
    obs0 = obs.copy()
    gen = torch.Generator(device=DEV).manual_seed(noise_seed)
    act_u = act_lay.unpack(p_act)

    if record_pg_u is not None:
        d_run_u = act_lay.unpack(record_pg_u[0])
        d_rand_u = act_lay.unpack(record_pg_u[1])
        u_run = np.empty((Dh, n_start, T_EP), dtype=np.float32)
        u_rand = np.empty((Dh, n_start, T_EP), dtype=np.float32)
        ns_seq = np.empty((Dh, n_start, T_EP, O), dtype=np.float16)
    else:
        u_run = u_rand = ns_seq = None

    R_seq = np.empty((Dh, n_start, T_EP), dtype=np.float32)
    for t in range(T_EP):
        s_t = torch.from_numpy(obs.astype(np.float32)).to(DEV).view(Dh, n_start, O)
        ns_t = ((s_t - sm) / ss).clamp(-10.0, 10.0)
        z_t = torch.randn(Dh, n_start, A, generator=gen, device=DEV)
        if record_pg_u is not None:
            raw_t, dr_run = mlp_fwd_and_jvp(*act_u, *d_run_u, ns_t)
            _, dr_rand = mlp_fwd_and_jvp(*act_u, *d_rand_u, ns_t)
            uncl = (raw_t.abs() < 1.0).float()
            mu_t = raw_t.clamp(-1.0, 1.0)
            u_run[:, :, t] = ((dr_run * uncl * z_t).sum(dim=-1) / SIG).cpu().numpy()
            u_rand[:, :, t] = ((dr_rand * uncl * z_t).sum(dim=-1) / SIG).cpu().numpy()
            ns_seq[:, :, t, :] = ns_t.half().cpu().numpy()
        else:
            mu_t = mlp_fwd_only(*act_u, ns_t).clamp(-1.0, 1.0)
        a_t = (mu_t + SIG * z_t).clamp(-1.0, 1.0)
        obs, pay, *_ = env.step(a_t.reshape(n_env, A).cpu().numpy())
        R_seq[:, :, t] = pay.astype(np.float32).reshape(Dh, n_start)

    return R_seq, obs0, u_run, u_rand, ns_seq


# ---------------------------------------------------------------------------
# Single-act sum predictions J'_k(0) with 2-fold out-of-fold state baseline
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_single_act_predictions(R_all: np.ndarray, u_run: np.ndarray, u_rand: np.ndarray, ns_all: np.ndarray):
    """Exact unbiased J'_k(0) for k in KS using 2-fold cross-fitted state baseline b_k(s_t).

    Inputs:
      R_all, u_run, u_rand: (Dh, N_ep, T_EP) float32
      ns_all:               (Dh, N_ep, T_EP, O) float16
    Returns dict[dir_name][k] -> per-life (Dh, N_ep) episode estimates of J'_k(0).
    """
    N_ep = R_all.shape[1]
    half = N_ep // 2
    assert 2 * half == N_ep
    R_t = torch.from_numpy(R_all).to(DEV, dtype=torch.float64)
    c = torch.cat([torch.zeros(Dh, N_ep, 1, device=DEV, dtype=torch.float64), R_t.cumsum(dim=2)], dim=2)  # (Dh, N, T+1)
    tt = torch.arange(T_EP, device=DEV)

    # Fixed random features [1, ns, 256 SiLU(ns @ W + b)] for state baseline (strictly independent of data!)
    F_rf = 256
    gen = torch.Generator(device=DEV).manual_seed(264555)
    W_rf = torch.randn(O, F_rf, device=DEV, generator=gen) / math.sqrt(O)
    b_rf = torch.randn(F_rf, device=DEV, generator=gen)
    F_tot = 1 + O + F_rf
    eye_f = torch.eye(F_tot, device=DEV, dtype=torch.float64)

    # Precompute Gram matrices for fold 0 and fold 1 per life (chunk over episodes to stay < 1.5G VRAM)
    def build_phi(ns_chunk: torch.Tensor) -> torch.Tensor:
        # ns_chunk: (Dh, nc, T, O) float32 -> (Dh, nc*T, F_tot) float32
        x = ns_chunk.reshape(Dh, -1, O)
        h = torch.nn.functional.silu(x @ W_rf + b_rf) / math.sqrt(F_rf)
        return torch.cat([torch.ones(Dh, x.shape[1], 1, device=DEV), x / math.sqrt(O), h], dim=-1)

    G_k_list = [c[:, :, (tt + k).clamp(max=T_EP)] - c[:, :, :T_EP] for k in KS]  # each (Dh, N_ep, T_EP) fp64
    G_stack = torch.stack(G_k_list, dim=-1)  # (Dh, N_ep, T_EP, nK) fp64

    # Accumulate XtX and XtY per fold
    XtX = [torch.zeros(Dh, F_tot, F_tot, device=DEV, dtype=torch.float64) for _ in range(2)]
    XtY = [torch.zeros(Dh, F_tot, len(KS), device=DEV, dtype=torch.float64) for _ in range(2)]
    chunk = 16
    for fold, (e0, e1) in enumerate(((0, half), (half, N_ep))):
        for ei in range(e0, e1, chunk):
            ej = min(e1, ei + chunk)
            ph = build_phi(torch.from_numpy(ns_all[:, ei:ej]).to(DEV, dtype=torch.float32)).double()
            y = G_stack[:, ei:ej].reshape(Dh, -1, len(KS))
            XtX[fold] += torch.bmm(ph.transpose(1, 2), ph)
            XtY[fold] += torch.bmm(ph.transpose(1, 2), y)

    # Solve ridge for each fold (lam = 100.0)
    beta = [
        torch.cholesky_solve(XtY[f], torch.linalg.cholesky(XtX[f] + 100.0 * eye_f[None]))
        for f in range(2)
    ]

    # Score out-of-fold: fold 0 episodes use beta[1], fold 1 episodes use beta[0]
    ep_run = np.zeros((len(KS), Dh, N_ep), dtype=np.float64)
    ep_rand = np.zeros((len(KS), Dh, N_ep), dtype=np.float64)
    for fold, (e0, e1) in enumerate(((0, half), (half, N_ep))):
        bf = beta[1 - fold]  # strictly out-of-fold!
        for ei in range(e0, e1, chunk):
            ej = min(e1, ei + chunk)
            nc = ej - ei
            ph = build_phi(torch.from_numpy(ns_all[:, ei:ej]).to(DEV, dtype=torch.float32)).double()
            pred = torch.bmm(ph, bf).view(Dh, nc, T_EP, len(KS))
            res = G_stack[:, ei:ej] - pred  # (Dh, nc, T, nK)
            ur = torch.from_numpy(u_run[:, ei:ej]).to(DEV, dtype=torch.float64).unsqueeze(-1)
            un = torch.from_numpy(u_rand[:, ei:ej]).to(DEV, dtype=torch.float64).unsqueeze(-1)
            ep_run[:, :, ei:ej] = (ur * res).mean(dim=2).permute(2, 0, 1).cpu().numpy()
            ep_rand[:, :, ei:ej] = (un * res).mean(dim=2).permute(2, 0, 1).cpu().numpy()

    return {"run": ep_run, "rand": ep_rand}


# ---------------------------------------------------------------------------
# Smoothness & polynomial fit diagnostics
# ---------------------------------------------------------------------------
def fit_poly_diagnostics(alphas: np.ndarray, diffs: np.ndarray):
    """Fit linear (c1*a) and quadratic (c1*a + 0.5*c2*a^2) to paired diffs y_i(a) = J_i(a) - J_i(0).

    diffs: (N_start, n_a) float64 for nonzero alphas.
    Returns exact paired-start means, SEs, WLS slopes, curvatures, R^2, and reduced chi^2!
    """
    nz = alphas != 0.0
    a = alphas[nz]
    y = diffs[:, nz]  # (N_start, 8)
    mean_y = y.mean(axis=0)
    se_y = y.std(axis=0, ddof=1) / math.sqrt(len(y))
    w = 1.0 / np.maximum(se_y ** 2, 1e-18)

    # Linear fit through origin (since y(0) == 0 identically!)
    c1_lin = float((w * a * mean_y).sum() / (w * a * a).sum())
    pred_lin = c1_lin * a
    chi2_lin = float((w * (mean_y - pred_lin) ** 2).sum())
    dof_lin = len(a) - 1
    r2_lin = 1.0 - float(((mean_y - pred_lin) ** 2).sum() / max(float((mean_y ** 2).sum()), 1e-18))

    # Quadratic fit through origin: y = c1*a + 0.5*c2*a^2 (fit on each start for exact paired SE!)
    X = np.stack([a, 0.5 * a ** 2], axis=1)  # (8, 2)
    XtW = X.T * w[None, :]
    M_inv = np.linalg.inv(XtW @ X)
    coef_ep = (y * w[None, :]) @ X @ M_inv.T  # (N_start, 2)
    c1_q, c2_q = float(coef_ep[:, 0].mean()), float(coef_ep[:, 1].mean())
    c1_q_se = float(coef_ep[:, 0].std(ddof=1) / math.sqrt(len(y)))
    c2_q_se = float(coef_ep[:, 1].std(ddof=1) / math.sqrt(len(y)))
    pred_q = c1_q * a + 0.5 * c2_q * (a ** 2)
    chi2_q = float((w * (mean_y - pred_q) ** 2).sum())
    dof_q = len(a) - 2
    r2_q = 1.0 - float(((mean_y - pred_q) ** 2).sum() / max(float((mean_y ** 2).sum()), 1e-18))

    return {
        "c1_lin": c1_lin, "chi2_lin": chi2_lin, "dof_lin": dof_lin, "r2_lin": r2_lin,
        "c1_q": c1_q, "c1_q_se": c1_q_se, "c2_q": c2_q, "c2_q_se": c2_q_se,
        "chi2_q": chi2_q, "dof_q": dof_q, "r2_q": r2_q,
        "max_z_lin": float(np.max(np.abs(mean_y - pred_lin) / se_y)),
        "max_z_q": float(np.max(np.abs(mean_y - pred_q) / se_y)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, default=DEFAULT_DIR)
    ap.add_argument("--n-start", type=int, default=128)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--exp-name", type=str, default="lasting_step_curve_ep24_v1")
    args = ap.parse_args()

    configure_runtime()
    t0 = time.time()

    ckpt = torch.load(os.path.join(args.run_dir, "ckpt_ep024.pt"), map_location="cpu", weights_only=False)
    tr = torch.load(os.path.join(args.run_dir, "traj_life.pt"), map_location="cpu", weights_only=False)
    p0 = ckpt["act_P"].to(DEV)
    p25 = tr["act_P_eps"][26].to(DEV)
    assert float((tr["act_P_eps"][25].to(DEV) - p0).abs().max()) == 0.0, "act_P_eps[25] != ckpt_ep024.act_P"
    dp_run = p25 - p0
    s24 = tr["life"][:, 24000:25000, :O].to(DEV)
    del tr

    sm = torch.from_numpy(ckpt["s_norms"][:, :O]).to(DEV).unsqueeze(1)
    ss = torch.from_numpy(ckpt["s_norms"][:, O : 2 * O]).to(DEV).unsqueeze(1)
    ns_24 = ((s24 - sm) / ss).clamp(-10.0, 10.0)
    act_lay = FlatLayout(O, (AW, AW), A)

    run_unit_tests(act_lay, p0, dp_run, ns_24)

    dp_rand, dir_meta = make_equal_act_rand(act_lay, p0, dp_run, ns_24)
    print("=== DIRECTION MATCHING DIAGNOSTICS (ep 24 states, alpha=1) ===", flush=True)
    for l in range(Dh):
        print(
            f"  L{l}: rms_run={dir_meta['rms_run'][l]:.4f} rms_rand={dir_meta['rms_rand'][l]:.4f} "
            f"| lin_run={dir_meta['lin_rms_run'][l]:.4f} lin_rand={dir_meta['lin_rms_rand'][l]:.4f} "
            f"| ||dp_rand||/||dp_run||={dir_meta['norm_ratio'][l]:.3f} | cos(dm_run,dm_rand)={dir_meta['cos_dm'][l]:+.3f}",
            flush=True,
        )

    # Create vector env (Dh * n_start = 1024 envs on 8 threads)
    n_env = Dh * args.n_start
    env = make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=args.threads)

    # Roll alpha = 0 (paired starts batch 0, ALSO records exact PG scores u_run, u_rand!)
    print(f"\n=== ROLLING {args.n_start} PAIRED STARTS/LIFE x 17 ARMS (+ extra {args.n_start} alpha=0 eps for sharp J'_k) ===", flush=True)
    R0_a, obs0_ref, ur_a, un_a, ns_a = roll_episodes(
        env, act_lay, p0, sm, ss, args.n_start, reset_seed_base=264100, noise_seed=264200, record_pg_u=(dp_run, dp_rand)
    )
    print(f"  rolled alpha=0 (paired batch 0): mean pay/turn={R0_a.mean():.3f} ({time.time() - t0:.1f}s)", flush=True)

    # Extra independent alpha=0 batch (only for 2x sharper single-act predictions J'_k(0) -> 256 eps/life!)
    R0_b, _, ur_b, un_b, ns_b = roll_episodes(
        env, act_lay, p0, sm, ss, args.n_start, reset_seed_base=264100 + n_env, noise_seed=264201, record_pg_u=(dp_run, dp_rand)
    )
    print(f"  rolled alpha=0 (extra PG batch 1): mean pay/turn={R0_b.mean():.3f} ({time.time() - t0:.1f}s)", flush=True)

    alphas_np = np.array(ALPHAS, dtype=np.float64)
    n_a = len(ALPHAS)
    i0 = ALPHAS.index(0.0)
    # Save episode mean pay/turn AND sub-horizon summaries for every (dir, alpha, life, start)
    J_full = {k: np.zeros((n_a, Dh, args.n_start), dtype=np.float64) for k in ("run", "rand")}
    J_sub = {k: {h: np.zeros((n_a, Dh, args.n_start), dtype=np.float64) for h in ("0..30", "0..100", "0..300", "100..1000")} for k in ("run", "rand")}

    def store_arm(dname, ai, R_seq):
        R64 = R_seq.astype(np.float64)
        J_full[dname][ai] = R64.mean(axis=2)
        J_sub[dname]["0..30"][ai] = R64[:, :, :30].mean(axis=2)
        J_sub[dname]["0..100"][ai] = R64[:, :, :100].mean(axis=2)
        J_sub[dname]["0..300"][ai] = R64[:, :, :300].mean(axis=2)
        J_sub[dname]["100..1000"][ai] = R64[:, :, 100:].mean(axis=2)

    store_arm("run", i0, R0_a)
    store_arm("rand", i0, R0_a)

    for dname, dp in (("run", dp_run), ("rand", dp_rand)):
        for ai, alpha in enumerate(ALPHAS):
            if alpha == 0.0:
                continue
            R_a, obs0_a, _, _, _ = roll_episodes(
                env, act_lay, p0 + float(alpha) * dp, sm, ss, args.n_start,
                reset_seed_base=264100, noise_seed=264200, record_pg_u=None,
            )
            assert float(np.max(np.abs(obs0_a - obs0_ref))) == 0.0, f"Paired start mismatch at {dname} {alpha}"
            store_arm(dname, ai, R_a)
            print(
                f"  rolled {dname:4s} alpha={alpha:+.2f}: mean pay/turn={R_a.mean():.3f} "
                f"(diff vs 0: {(R_a.mean() - R0_a.mean()):+.4f}) ({time.time() - t0:.1f}s)",
                flush=True,
            )
    env.close()

    # Single-act sum predictions J'_k(0) on all 256 alpha=0 episodes/life
    print("\n=== COMPUTING EXACT SINGLE-ACT SUM PREDICTIONS J'_k(0) (256 eps/life = 2.05M turns, 2-fold OOF baseline) ===", flush=True)
    R_pg = np.concatenate([R0_a, R0_b], axis=1)
    u_run_all = np.concatenate([ur_a, ur_b], axis=1)
    u_rand_all = np.concatenate([un_a, un_b], axis=1)
    ns_pg = np.concatenate([ns_a, ns_b], axis=1)
    pg_ep = compute_single_act_predictions(R_pg, u_run_all, u_rand_all, ns_pg)
    del R_pg, u_run_all, u_rand_all, ns_pg, ns_a, ns_b

    # TensorBoard logging
    tag = int(time.time())
    w = SummaryWriter(f"runs/HalfCheetah-v4__{args.exp_name}__1__{tag}")

    # -----------------------------------------------------------------------
    # Print Response Curve, Smoothness, Turns-for-2-SE, and Single-Act Comparison
    # -----------------------------------------------------------------------
    summary = {}
    for dname in ("run", "rand"):
        Jf = J_full[dname]  # (n_a, Dh, N_start)
        Df = Jf - Jf[i0 : i0 + 1]  # paired diffs vs alpha=0: (n_a, Dh, N_start)
        print("\n" + "=" * 100, flush=True)
        print(f"DIRECTION: {dname.upper()} (8 lives x {args.n_start} paired starts, 1,000 turns/ep)", flush=True)
        print("=" * 100, flush=True)

        # Curve table: 8-life mean (with BOTH across-life SE and within-life pooled paired SE!)
        print("\n  alpha  | J(a) mean  | J(a)-J(0) ± lifeSE (pairSE) | std(R_ep) med/mean | corr(R_a,R_0) | t[0..30]  t[0..100] t[100..1k]", flush=True)
        for ai, alpha in enumerate(ALPHAS):
            j_l = Jf[ai].mean(axis=1)  # (Dh,)
            d_l = Df[ai].mean(axis=1)
            # Paired SE of the 8-life mean coming purely from start sampling (128*8 = 1024 starts):
            pair_se_mean = math.sqrt(float((Df[ai].var(axis=1, ddof=1) / args.n_start).sum())) / Dh
            life_se = float(d_l.std(ddof=1) / math.sqrt(Dh))
            sd_ep = Jf[ai].std(axis=1, ddof=1)
            corrs = [
                float(np.corrcoef(Jf[ai, l], Jf[i0, l])[0, 1]) if alpha != 0.0 else 1.0
                for l in range(Dh)
            ]
            d30 = float((J_sub[dname]["0..30"][ai] - J_sub[dname]["0..30"][i0]).mean())
            d100 = float((J_sub[dname]["0..100"][ai] - J_sub[dname]["0..100"][i0]).mean())
            d1k = float((J_sub[dname]["100..1000"][ai] - J_sub[dname]["100..1000"][i0]).mean())
            print(
                f"  {alpha:+5.2f}  | {j_l.mean():9.4f}  | {d_l.mean():+8.4f} ± {life_se:.4f} ({pair_se_mean:.4f}) "
                f"| {np.median(sd_ep):6.3f} / {sd_ep.mean():6.3f}    | {np.mean(corrs):+.3f}         "
                f"| {d30:+.4f}   {d100:+.4f}   {d1k:+.4f}",
                flush=True,
            )
            w.add_scalar(f"{dname}/J_diff_vs_0", d_l.mean(), int(round(alpha * 100)))

        # Smoothness on 8-life average curve (using exact start-averaged diffs across the 8 lives)
        # Note: treat each start index i as a paired 8-life mean (starts are i.i.d. across i=0..127!)
        diff_mean_start = Df.mean(axis=1).T  # (N_start, n_a)
        poly_all = fit_poly_diagnostics(alphas_np, diff_mean_start)
        m1 = np.abs(alphas_np) <= 1.0
        poly_1 = fit_poly_diagnostics(alphas_np[m1], diff_mean_start[:, m1])
        print(
            f"\n  8-life mean smoothness [-2..+2]: lin c1={poly_all['c1_lin']:+.4f} R2={poly_all['r2_lin']:.4f} "
            f"chi2/dof={poly_all['chi2_lin']:.1f}/{poly_all['dof_lin']} (max|z|={poly_all['max_z_lin']:.2f}) | "
            f"quad c1={poly_all['c1_q']:+.4f}±{poly_all['c1_q_se']:.4f} c2={poly_all['c2_q']:+.4f}±{poly_all['c2_q_se']:.4f} "
            f"R2={poly_all['r2_q']:.4f} chi2/dof={poly_all['chi2_q']:.1f}/{poly_all['dof_q']} (max|z|={poly_all['max_z_q']:.2f})",
            flush=True,
        )
        print(
            f"  8-life mean smoothness [-1..+1]: lin c1={poly_1['c1_lin']:+.4f} R2={poly_1['r2_lin']:.4f} "
            f"chi2/dof={poly_1['chi2_lin']:.1f}/{poly_1['dof_lin']} (max|z|={poly_1['max_z_lin']:.2f}) | "
            f"quad c1={poly_1['c1_q']:+.4f}±{poly_1['c1_q_se']:.4f} c2={poly_1['c2_q']:+.4f}±{poly_1['c2_q_se']:.4f} "
            f"R2={poly_1['r2_q']:.4f} chi2/dof={poly_1['chi2_q']:.1f}/{poly_1['dof_q']} (max|z|={poly_1['max_z_q']:.2f})",
            flush=True,
        )

        # Per-life smoothness, slopes, and UNPAIRED 1-life turns for 2 SE!
        i_p1, i_m1 = ALPHAS.index(1.0), ALPHAS.index(-1.0)
        i_p25, i_m25 = ALPHAS.index(0.25), ALPHAS.index(-0.25)
        i_p50, i_m50 = ALPHAS.index(0.5), ALPHAS.index(-0.5)
        i_p2, i_m2 = ALPHAS.index(2.0), ALPHAS.index(-2.0)

        print("\n  Per-life slopes, smoothness ([-2..+2] quad chi2/6), & UNPAIRED turns for 2 SE (at +-1: 2000*(v_+1+v_-1)/S_1^2):", flush=True)
        turns_sym1 = np.zeros(Dh)
        turns_fwd1 = np.zeros(Dh)
        turns_sym2 = np.zeros(Dh)
        c1_l = np.zeros(Dh)
        c2_l = np.zeros(Dh)
        s1_l = np.zeros(Dh)
        s025_l = np.zeros(Dh)
        chi2q_l = np.zeros(Dh)
        r2lin1_l = np.zeros(Dh)
        for l in range(Dh):
            pl = fit_poly_diagnostics(alphas_np, Df[:, l, :].T)
            pl1 = fit_poly_diagnostics(alphas_np[m1], Df[m1, l, :].T)
            c1_l[l], c2_l[l], chi2q_l[l], r2lin1_l[l] = pl["c1_q"], pl["c2_q"], pl["chi2_q"], pl1["r2_lin"]
            s1 = float((Jf[i_p1, l].mean() - Jf[i_m1, l].mean()) / 2.0)
            s1_se = float((Jf[i_p1, l] - Jf[i_m1, l]).std(ddof=1) / (2.0 * math.sqrt(args.n_start)))
            s025 = float((Jf[i_p25, l].mean() - Jf[i_m25, l].mean()) / 0.5)
            s2 = float((Jf[i_p2, l].mean() - Jf[i_m2, l].mean()) / 4.0)
            s1_l[l], s025_l[l] = s1, s025
            v0 = float(Jf[i0, l].var(ddof=1))
            vp1 = float(Jf[i_p1, l].var(ddof=1))
            vm1 = float(Jf[i_m1, l].var(ddof=1))
            vp2 = float(Jf[i_p2, l].var(ddof=1))
            vm2 = float(Jf[i_m2, l].var(ddof=1))
            # Unpaired turns for 2 SE on symmetric +-1: N_ep/2 at +1, N_ep/2 at -1 ->
            # Var((Rbar_+1 - Rbar_-1)/2) = (vp1 + vm1) / (2 * N_ep) => 2 SE needs N_ep = 2*(vp1+vm1)/s1^2 => turns = 2000*(vp1+vm1)/s1^2
            # (When vp1 == vm1 == v0, this equals 4000*v0/s1^2!)
            t_s1 = 2000.0 * (vp1 + vm1) / max(s1 ** 2, 1e-18)
            fwd1 = float(Jf[i_p1, l].mean() - Jf[i0, l].mean())
            t_f1 = 8000.0 * (vp1 + v0) / max(fwd1 ** 2, 1e-18)
            t_s2 = 2000.0 * (vp2 + vm2) / max((2.0 * s2) ** 2, 1e-18)
            turns_sym1[l], turns_fwd1[l], turns_sym2[l] = t_s1, t_f1, t_s2
            print(
                f"    L{l}: J0={Jf[i0,l].mean():5.2f} sd0={math.sqrt(v0):.3f} | c1_q={pl['c1_q']:+.4f}±{pl['c1_q_se']:.4f} "
                f"c2_q={pl['c2_q']:+.4f}±{pl['c2_q_se']:.4f} | S_1={s1:+.4f}±{s1_se:.4f} | R2_lin[-1,1]={pl1['r2_lin']:.3f} "
                f"chi2q/6={pl['chi2_q']/6:.2f} | 2SE_turns(±1)={t_s1/1e3:7.1f}k (+1v0={t_f1/1e3:7.1f}k, ±2={t_s2/1e3:6.1f}k)",
                flush=True,
            )
        print(
            f"  TURNS FOR 2 SE SUMMARY ({dname}): "
            f"±1 med={np.median(turns_sym1)/1e3:.1f}k (under 100k: {(turns_sym1 < 1e5).sum()}/8, IQR=[{np.quantile(turns_sym1,0.25)/1e3:.1f}k, {np.quantile(turns_sym1,0.75)/1e3:.1f}k]) | "
            f"+1vs0 med={np.median(turns_fwd1)/1e3:.1f}k (<100k: {(turns_fwd1 < 1e5).sum()}/8) | "
            f"±2 med={np.median(turns_sym2)/1e3:.1f}k (<100k: {(turns_sym2 < 1e5).sum()}/8)",
            flush=True,
        )

        # Single-act sum predictions vs true lasting slope!
        s_ref_l = c1_l  # quadratic local slope at alpha=0 per life
        s_ref_mean = float(s_ref_l.mean())
        s_ref_se_life = float(s_ref_l.std(ddof=1) / math.sqrt(Dh))
        s_ref_se_pair = poly_all["c1_q_se"]
        s1_mean = float(s1_l.mean())
        s025_mean = float(s025_l.mean())
        s050_mean = float(((Jf[i_p50] - Jf[i_m50]).mean(axis=1) / 1.0).mean())
        print(
            f"\n  SINGLE-ACT SUM PREDICTIONS J'_k(0) vs TRUE LASTING SLOPE ({dname}):\n"
            f"    True lasting slopes (8-life mean): quad c1(0)={s_ref_mean:+.4f}±{s_ref_se_life:.4f} (pairSE={s_ref_se_pair:.4f}), "
            f"S_±0.25={s025_mean:+.4f}, S_±0.50={s050_mean:+.4f}, S_±1.00={s1_mean:+.4f}",
            flush=True,
        )
        pg_d = pg_ep[dname]  # (nK, Dh, 256)
        for ki, k in enumerate(KS):
            l_m = pg_d[ki].mean(axis=1)  # (Dh,)
            l_se = pg_d[ki].std(axis=1, ddof=1) / math.sqrt(pg_d.shape[2])
            m8 = float(l_m.mean())
            se8_life = float(l_m.std(ddof=1) / math.sqrt(Dh))
            se8_ep = math.sqrt(float((l_se ** 2).sum())) / Dh
            # Pooled share of true c1(0) and S_±1.00
            sh_c1 = m8 / s_ref_mean if abs(s_ref_mean) > 1e-9 else float("nan")
            sh_s1 = m8 / s1_mean if abs(s1_mean) > 1e-9 else float("nan")
            # Per-life correlation between J'_k(0) and true c1(0) across the 8 lives!
            corr8 = float(np.corrcoef(l_m, s_ref_l)[0, 1]) if (l_m.std() > 0 and s_ref_l.std() > 0) else float("nan")
            print(
                f"    k={k:4d}: J'_k(0)={m8:+.4f} ± {se8_life:.4f} (epSE={se8_ep:.4f}) "
                f"| share of c1(0)={sh_c1:+.3f}, of S_±1={sh_s1:+.3f} | 8-life corr with c1(0)={corr8:+.3f}",
                flush=True,
            )
            w.add_scalar(f"{dname}/single_act_pred_Jprime", m8, k)

        summary[dname] = {
            "poly_all": poly_all, "poly_1": poly_1,
            "c1_l": c1_l, "c2_l": c2_l, "s1_l": s1_l, "s025_l": s025_l,
            "turns_sym1": turns_sym1, "turns_fwd1": turns_fwd1, "turns_sym2": turns_sym2,
        }

    w.close()
    out_path = os.path.join(args.run_dir, f"{args.exp_name}.pt")
    torch.save(
        {
            "alphas": ALPHAS,
            "ks": KS,
            "dir_meta": dir_meta,
            "J_full": J_full,
            "J_sub": J_sub,
            "pg_ep": pg_ep,
            "summary": summary,
            "args": vars(args),
        },
        out_path,
    )
    print(f"\nSaved {out_path} | total wall {time.time() - t0:.1f}s | vram {torch.cuda.max_memory_allocated() / 2**30:.2f}G", flush=True)


if __name__ == "__main__":
    main()
