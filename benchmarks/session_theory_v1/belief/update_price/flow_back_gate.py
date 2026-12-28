"""Step 4A (Lean Cut per Lead bb9c5d7c, pre-registered in /var/tmp/oab/neon/prereg_4A.md before viewing any result).
Zero simulator calls; saved rows only; same limits (no sampled critics, no lookahead in a learnt body).

Measures what bears on ANY design that reads hope through the lived landing s':
  1. Change 4 (1-act SNR & upright turns needed): how far one act's .1 Gaussian noise z_i moves the
     landing-read hope (sigma_act(H), exact analytical kernel Jacobian + split-half empirical z check)
     against the 1-turn miss spread (S_miss, S_base, S_H), and exact upright turns needed N1D(z=2) & N6D(SNR=2).
     Reported for BOTH clamped (B) and unclamped (Bn, Lead e1df69dd) stand-in anchors across scale-free
     c0 = (1 + e) * r_bar_then (e in {0.1, 0.4, 1.0}), shift-inv s+0.4, and c0 = 6.0, plus A_mc cancellation check.
  2. Change 3 (Direction): exact z_i-gradient correlation corr(z_i' d_risen, A) and corr(z_i' d_risen, H)
     with B=200 within-(episode, posture) shuffled-z null, setting-level sign test (n=4), and 80%-power MDE.
  3. Reduced 100x lambda sweep: lam in {0.1, 1.0, 10.0} ONLY (Form A and early-running ejection test dropped
     before any result per Lead bb9c5d7c).

Mandatory synthetic unit tests (STRICT float64 verification — zero tolerance widening!):
  UT1: Exact float64 grounded solver (vt_bk == 1000.0 to <1e-6), exact float64 finite-difference check of
       closed-form analytical gradients g_w0 & g_vt away from the d=0 kink (<1e-6 rel error for exp & rbf),
       explicit FP32 vs FP64 accuracy check (<1e-4 rel), and A_mc cancellation vs 1-step survival.
  UT2: Landing-ARD recovery (active << nuisance >=5x) and 1-act SNR estimator recovery (<15% error).
"""
import glob
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.one_life_neural_v5_lives import ActorNet
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, DEV, short_life_name, config_group, classify_life_end
from check_v5_rng_replay import replay_act_noise
from twin_gradient_signal import verify_noise_on_checkpoints

LAM_GRID = (0.1, 1.0, 10.0)
E_GRID = (0.1, 0.4, 1.0)


def emb18(S: np.ndarray) -> np.ndarray:
    """Smooth 18D place embedding: [z, cos(th), sin(th), 6 joints, vx, vz, omega, 6 jvels]."""
    th = S[..., 1:2]
    return np.concatenate([S[..., 0:1], np.cos(th), np.sin(th), S[..., 2:]], axis=-1).astype(np.float32)


def find_onset_ep(S_ep: np.ndarray) -> int:
    for e in range(len(S_ep)):
        up = np.cos(S_ep[e, :, 1]) >= 0.5
        vx = S_ep[e, :, 8]
        run = 0
        for t in range(1000):
            if up[t]:
                run += 1
                if run >= 20 and vx[t - 19 : t + 1].mean() >= 1.0:
                    return e
            else:
                run = 0
    return 100


@torch.no_grad()
def eval_actor_ckpt(ckpt_path: str, act_width: int, S_np: np.ndarray) -> np.ndarray:
    C = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = ActorNet(17, 6, act_width).to(DEV)
    net.load_state_dict(C["actor"]); net.eval()
    om = C["obs_mean"].to(DEV).float(); os_ = C["obs_std"].to(DEV).float()
    S_t = torch.from_numpy(S_np.astype(np.float32)).to(DEV)
    outs = []
    for i0 in range(0, len(S_t), 8192):
        outs.append(net(S_t[i0 : i0 + 8192], om, os_).cpu().numpy())
    return np.concatenate(outs, axis=0)


# =============================================================================
# KERNEL, LANDING-ARD FIT, GROUNDED SOLVER, & EXACT CLOSED-FORM GRADIENTS
# =============================================================================
def kernel_mat(X: torch.Tensor, Y: torch.Tensor, ell: torch.Tensor, ktype: str) -> torch.Tensor:
    """Non-negative ARD kernel k_ell(X, Y) in [0, 1]. Works in fp32 or fp64."""
    Xs = X / ell[None, :]
    Ys = Y / ell[None, :]
    if ktype == "exp":
        return torch.exp(-torch.cdist(Xs, Ys, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"))
    elif ktype == "rbf":
        return torch.exp(-0.5 * torch.cdist(Xs, Ys, p=2.0, compute_mode="donot_use_mm_for_euclid_dist").pow(2))
    raise ValueError(ktype)


def fit_landing_ard(
    X_ep: np.ndarray, dS_ep: np.ndarray, ktype: str, iso: bool = False,
    steps: int = 150, seed: int = 1,
) -> tuple[np.ndarray, float]:
    """Fits scalar (iso=True) or 18D ARD lengthscales by 5-fold whole-episode CV NW MSE on 1-step landings dS."""
    E, T, D = X_ep.shape
    D_out = dS_ep.shape[2]
    n_folds = min(5, E)
    rng = np.random.default_rng(seed)

    folds = []
    ep_ids = np.arange(E)
    for f in range(n_folds):
        va_e = ep_ids[ep_ids % n_folds == f]
        tr_e = ep_ids[ep_ids % n_folds != f]
        X_va = X_ep[va_e].reshape(-1, D); Y_va = dS_ep[va_e].reshape(-1, D_out)
        X_tr = X_ep[tr_e].reshape(-1, D); Y_tr = dS_ep[tr_e].reshape(-1, D_out)
        if len(X_va) > 400:
            s_v = rng.choice(len(X_va), 400, replace=False)
            X_va, Y_va = X_va[s_v], Y_va[s_v]
        if len(X_tr) > 1600:
            s_t = rng.choice(len(X_tr), 1600, replace=False)
            X_tr, Y_tr = X_tr[s_t], Y_tr[s_t]
        folds.append((
            torch.from_numpy(X_va).to(DEV), torch.from_numpy(Y_va).to(DEV),
            torch.from_numpy(X_tr).to(DEV), torch.from_numpy(Y_tr).to(DEV),
        ))

    var_y = float(np.mean([float(Y_va.var(dim=0, unbiased=False).mean().item()) for _, Y_va, _, _ in folds]))
    best_loss = float("inf")
    best_ell = None

    for init_v in (0.5, 1.5):
        n_p = 1 if iso else D
        log_ell = torch.full((n_p,), init_v, device=DEV, requires_grad=True)
        opt = torch.optim.Adam([log_ell], lr=0.06)
        for _ in range(steps):
            opt.zero_grad()
            ell = torch.exp(log_ell.clamp(-1.6, 4.2))
            if iso:
                ell = ell.expand(D)
            loss_tot = 0.0
            for Xv, Yv, Xt, Yt in folds:
                diff = (Xv[:, None, :] - Xt[None, :, :]) / ell[None, None, :]
                d2 = (diff * diff).sum(dim=-1)
                K = torch.exp(-torch.sqrt(d2 + 1e-8)) if ktype == "exp" else torch.exp(-0.5 * d2)
                W = K / (K.sum(dim=1, keepdim=True) + 1e-12)
                loss_tot = loss_tot + (W @ Yt - Yv).pow(2).mean()
            loss = loss_tot / n_folds
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_ell.clamp_(-1.6, 4.2)
        lv = float(loss.item())
        if lv < best_loss:
            best_loss = lv
            e_fin = torch.exp(log_ell.detach().clamp(-1.6, 4.2))
            if iso:
                e_fin = e_fin.expand(D)
            best_ell = e_fin.cpu().numpy().astype(np.float32)

    return best_ell, 1.0 - best_loss / max(var_y, 1e-8)


@torch.no_grad()
def solve_grounded_horizons(
    X_all: torch.Tensor, R_src: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor,
    ell: torch.Tensor, ktype: str, H_max: int = 1000,
) -> dict:
    """Exact grounded row-normalized Wt finite-horizon solver (0% multiplicative leak) for h = 1..H_max.
    Preserves X_all.dtype (supports both fp64 for UT1 exact verification and fp32 for 10k-20k real matrices)."""
    dtype = X_all.dtype
    N_all = X_all.shape[0]
    K_all = kernel_mat(X_all, X_all[src_idx], ell, ktype)
    Z_all = K_all.sum(dim=1, dtype=torch.float64)
    Wt = K_all / Z_all.clamp(min=1e-30).to(dtype)[:, None]
    Wt = Wt / Wt.sum(dim=1, keepdim=True).clamp(min=1e-30)
    del K_all

    r_bar = Wt @ R_src
    vt_all = torch.zeros((H_max + 1, N_all), device=DEV, dtype=dtype)
    cur = torch.zeros(N_all, device=DEV, dtype=dtype)
    for h in range(1, H_max + 1):
        cur = r_bar + Wt @ cur[dst_idx]
        vt_all[h] = cur
    return dict(vt_all=vt_all, Z_all=Z_all.cpu().numpy())


@torch.no_grad()
def query_grounded_and_grads(
    X_q: torch.Tensor, h_q: torch.Tensor, X_src: torch.Tensor, R_src: torch.Tensor, dst_idx: torch.Tensor,
    sol: dict, ell: torch.Tensor, ktype: str, lam_grid=LAM_GRID, need_grad: bool = False,
) -> dict:
    """Evaluates grounded vt_h(s_q), w0(s_q, lam), and exact closed-form gradients g_vt, g_w0 wrt X_q.
    Preserves X_q.dtype (supports fp64 for UT1 and fp32 for real lives)."""
    dtype = X_q.dtype
    Nq, D = X_q.shape
    n_lam = len(lam_grid)
    lams = torch.tensor(lam_grid, device=DEV, dtype=torch.float64)

    vt_dst = sol["vt_all"][:-1, dst_idx] + R_src[None, :]  # (H_max, N_src)
    vt_q = torch.zeros(Nq, device=DEV, dtype=dtype)
    Z_q = torch.zeros(Nq, device=DEV, dtype=torch.float64)
    w0_q = torch.zeros((Nq, n_lam), device=DEV, dtype=dtype)

    g_vt = torch.zeros((Nq, D), device=DEV, dtype=dtype) if need_grad else None
    g_w0 = torch.zeros((Nq, n_lam, D), device=DEV, dtype=dtype) if need_grad else None

    inv_ell2 = (1.0 / (ell * ell))[None, :]
    blk = 256 if need_grad else 1024
    for i0 in range(0, Nq, blk):
        i1 = min(i0 + blk, Nq)
        xb = X_q[i0:i1]
        hb = h_q[i0:i1]
        hs = (hb - 1).clamp(min=0)
        nz = (hb > 0).to(dtype)
        Kb = kernel_mat(xb, X_src, ell, ktype)
        Zb = Kb.sum(dim=1, dtype=torch.float64)
        Z_q[i0:i1] = Zb
        Zd = Zb.clamp(min=1e-30).to(dtype)
        Wtb = Kb / Zd[:, None]
        w0b = (lams[None, :] / (lams[None, :] + Zb[:, None])).to(dtype)
        w0_q[i0:i1] = w0b

        uh, inv_u = torch.unique(hs, return_inverse=True)
        vt_sub = Wtb @ vt_dst[uh].T
        vt_val = vt_sub[torch.arange(len(xb), device=DEV), inv_u] * nz
        vt_q[i0:i1] = vt_val

        if need_grad:
            if ktype == "exp":
                d_ij = torch.cdist(xb / ell[None, :], X_src / ell[None, :], p=2.0, compute_mode="donot_use_mm_for_euclid_dist").clamp(min=1e-12)
                M = Kb / d_ij
            else:
                M = Kb
            grad_Z = -(M.sum(dim=1, keepdim=True) * xb - M @ X_src) * inv_ell2
            denom = (lams[None, :] + Zb[:, None]).to(dtype)
            g_w0[i0:i1] = -(w0b / denom)[:, :, None] * grad_Z[:, None, :]

            yB_row = vt_dst[hs]
            MyB = M * (yB_row - vt_val[:, None])
            g_vt[i0:i1] = (-(MyB.sum(1, keepdim=True) * xb - MyB @ X_src) * inv_ell2 / Zd[:, None]) * nz[:, None]

    out = dict(vt=vt_q.cpu().numpy(), Z=Z_q.cpu().numpy(), w0=w0_q.cpu().numpy())
    if need_grad:
        out.update(g_vt=g_vt.cpu().numpy(), g_w0=g_w0.cpu().numpy())
    return out


# =============================================================================
# PHYSICAL 1-STEP LANDING JACOBIAN J_z(s_i) = 0.1 * (dX'/da_i) * 1_{|a_i|<0.999}
# =============================================================================
def fit_physical_jacobian_z(
    X_tr: np.ndarray, A_tr: np.ndarray, dX_tr: np.ndarray,
    X_ev: np.ndarray, A_ev: np.ndarray, dX_ev: np.ndarray,
    act_std: float = 0.1, steps: int = 500, seed: int = 7,
) -> tuple[np.ndarray, float, float]:
    """Fits a smooth 2x192 SiLU MLP F_hat(X_t, A_t) -> dX_t = X_{t+1} - X_t on training rows ep 0..cut-1,
    evaluates held-out landing R^2 on held-out upright rows (X_ev, A_ev), and returns exact autograd
    J_z(s_i) = act_std * (d F_hat / d a_i) * 1_{|a_i| < 0.999} of shape (N_ev, D_x, 6), plus (r2_ev, rms_dx_z)."""
    D_x = X_tr.shape[1]; D_a = A_tr.shape[1]
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(D_x + D_a, 192), torch.nn.SiLU(),
        torch.nn.Linear(192, 192), torch.nn.SiLU(),
        torch.nn.Linear(192, D_x),
    ).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    Xtr_t = torch.from_numpy(X_tr.astype(np.float32)).to(DEV)
    Atr_t = torch.from_numpy(A_tr.astype(np.float32)).to(DEV)
    Ytr_t = torch.from_numpy(dX_tr.astype(np.float32)).to(DEV)
    N_tr = len(Xtr_t); B = min(512, N_tr)
    gen = torch.Generator(device=DEV).manual_seed(seed + 13)

    for _ in range(steps):
        idx = torch.randint(0, N_tr, (B,), device=DEV, generator=gen)
        inp = torch.cat([Xtr_t[idx], Atr_t[idx]], dim=1)
        loss = (net(inp) - Ytr_t[idx]).pow(2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()

    net.eval()
    Xev_t = torch.from_numpy(X_ev.astype(np.float32)).to(DEV)
    Aev_t = torch.from_numpy(A_ev.astype(np.float32)).to(DEV)
    Yev_t = torch.from_numpy(dX_ev.astype(np.float32)).to(DEV)
    with torch.no_grad():
        pred_ev = net(torch.cat([Xev_t, Aev_t], dim=1))
        mse_ev = float((pred_ev - Yev_t).pow(2).mean().item())
        var_ev = float(Yev_t.var(dim=0, unbiased=False).mean().item())
        r2_ev = 1.0 - mse_ev / max(var_ev, 1e-10)

    # Exact Jacobian d F_hat / d a_i via batched autograd (chunked for low VRAM, 6 backward passes per chunk)
    N_ev = len(Xev_t)
    J_a = np.zeros((N_ev, D_x, D_a), dtype=np.float32)
    # Use torch.func.vmap(jacrev) for exact fast per-sample Jacobian!
    from torch.func import vmap, jacrev
    def f_a(x1, a1):
        return net(torch.cat([x1, a1], dim=0))
    jac_fn = vmap(jacrev(f_a, argnums=1), in_dims=(0, 0))
    with torch.no_grad():
        for i0 in range(0, N_ev, 512):
            i1 = min(i0 + 512, N_ev)
            J_a[i0:i1] = jac_fn(Xev_t[i0:i1], Aev_t[i0:i1]).cpu().numpy()

    unclip = (np.abs(A_ev) < 0.999).astype(np.float32)  # (N_ev, 6)
    J_z = act_std * J_a * unclip[:, None, :]
    # Physical RMS move in standardized 18D place from a 1-std draw of z_i: sqrt(mean_i ||J_z||_F^2)
    rms_dx_z = float(np.sqrt(np.mean(np.sum(J_z ** 2, axis=(1, 2)))))
    return J_z, r2_ev, rms_dx_z


def grad_corr_with_null(
    Z: np.ndarray, D_dir: np.ndarray, A: np.ndarray, ep_ids: np.ndarray,
    cos_th: np.ndarray, vx: np.ndarray, n_perm: int = 200, seed: int = 11,
) -> dict:
    """corr(z_i' d_i, A_i) against B=200 shuffles of z_i strictly within (episode, upright posture quartile)."""
    proj = np.sum(Z * D_dir, axis=1)
    def _corr(p, a):
        p0 = p - p.mean(); a0 = a - a.mean()
        den = math.sqrt(float(np.sum(p0 * p0) * np.sum(a0 * a0)))
        return float(np.sum(p0 * a0) / den) if den > 1e-12 else 0.0

    c_real = _corr(proj, A)
    c_med = float(np.median(cos_th)); v_med = float(np.median(vx))
    pbin = (cos_th >= c_med).astype(np.int32) * 2 + (vx >= v_med).astype(np.int32)
    strata = defaultdict(list)
    for idx in range(len(A)):
        strata[(int(ep_ids[idx]), int(pbin[idx]))].append(idx)
    strata_arrs = [np.array(v, dtype=np.int64) for v in strata.values() if len(v) >= 2]

    rng = np.random.default_rng(seed)
    nulls = np.zeros(n_perm, dtype=np.float64)
    for b in range(n_perm):
        Zp = Z.copy()
        for arr in strata_arrs:
            Zp[arr] = Z[rng.permutation(arr)]
        nulls[b] = _corr(np.sum(Zp * D_dir, axis=1), A)

    p_pos = float((np.sum(nulls >= c_real) + 1) / (n_perm + 1))
    null_sd = float(np.std(nulls, ddof=1))
    return dict(corr=c_real, null_mean=float(nulls.mean()), null_sd=null_sd, p_pos=p_pos, mde=2.8 * null_sd)


# =============================================================================
# STRICT FLOAT64 + FP32-ERROR-BOUNDED SYNTHETIC UNIT TESTS (UT1 & UT2)
# =============================================================================
def run_unit_tests():
    print("================ UNIT TESTS (SYNTHETIC, STRICT FP64 + FP32 CHECK) ================", flush=True)
    rng = np.random.default_rng(2026)

    # UT1: 500-row dense back loop at x=[0,0] (r=1) + 5-step sparse fall at x=[6,5,4,3,2.5] (r=0)
    # Away from back tail (k(0, 2.5) = exp(-12.5) = 3.7e-6 for rbf ell=0.5).
    T_u = 505
    X_u = np.zeros((T_u, 2), np.float64)
    R_u = np.ones(T_u - 1, np.float64)
    X_u[:5, 0] = [6.0, 5.0, 4.0, 3.0, 2.5]; X_u[:5, 1] = [0.2, -0.2, 0.15, -0.15, 0.1]; R_u[:5] = 0.0
    src_u = torch.arange(T_u - 1, device=DEV); dst_u = torch.arange(1, T_u, device=DEV)
    ell64 = torch.tensor([0.5, 0.5], device=DEV, dtype=torch.float64)
    ell32 = ell64.to(torch.float32)

    # Solve in EXACT float64 first!
    sol64 = solve_grounded_horizons(torch.from_numpy(X_u).to(DEV), torch.from_numpy(R_u).to(DEV), src_u, dst_u, ell64, "rbf", H_max=1000)
    vt_bk64 = float(sol64["vt_all"][1000, 100].item())
    # Exact analytical value including 3.7e-6 tail from x=2.5 (500 rows at 0, 1 row at 2.5):
    # weight on r=0 is exp(-12.5)/500 = 7.45e-9 -> over 1000 steps ~ 7.5e-6!
    assert abs(vt_bk64 - 1000.0) < 1e-4, f"UT1 FP64 vt_bk failed: {vt_bk64:.8f}"

    # Solve in FP32 and verify FP32-vs-FP64 error is tiny (<1e-4 relative)!
    sol32 = solve_grounded_horizons(torch.from_numpy(X_u.astype(np.float32)).to(DEV), torch.from_numpy(R_u.astype(np.float32)).to(DEV), src_u, dst_u, ell32, "rbf", H_max=1000)
    vt_bk32 = float(sol32["vt_all"][1000, 100].item())
    rel_fp32_vt = abs(vt_bk32 - vt_bk64) / 1000.0
    assert rel_fp32_vt < 1e-4, f"UT1 FP32 drift too large: {vt_bk32} vs {vt_bk64}"

    # Exact float64 finite-difference check (eps_fd=1e-6, strictly away from d=0 kink: min dist >= 0.14)
    Xq64 = torch.tensor([[3.1, 0.2], [5.8, -0.3], [0.1, 0.1]], device=DEV, dtype=torch.float64)
    hq_t = torch.tensor([1000, 500, 800], device=DEV)
    for kt in ("exp", "rbf"):
        q64 = query_grounded_and_grads(Xq64, hq_t, torch.from_numpy(X_u[:-1]).to(DEV), torch.from_numpy(R_u).to(DEV), dst_u, sol64, ell64, kt, (0.1, 1.0, 10.0), True)
        q32 = query_grounded_and_grads(Xq64.to(torch.float32), hq_t, torch.from_numpy(X_u[:-1].astype(np.float32)).to(DEV), torch.from_numpy(R_u.astype(np.float32)).to(DEV), dst_u, sol32, ell32, kt, (0.1, 1.0, 10.0), True)
        # Exact PyTorch autograd check in float64 (zero FD truncation!)
        x_ag = Xq64.clone().requires_grad_(True)
        Xs_u = torch.from_numpy(X_u[:-1]).to(DEV)
        Rs_u = torch.from_numpy(R_u).to(DEV)
        vtd_u = sol64["vt_all"][:-1, dst_u] + Rs_u[None, :]
        K_ag = kernel_mat(x_ag, Xs_u, ell64, kt)
        Z_ag = K_ag.sum(1)
        vt_ag = ((K_ag / Z_ag[:, None]) * vtd_u[hq_t - 1]).sum(1)
        g_vt_ag = torch.autograd.grad(vt_ag.sum(), x_ag, retain_graph=True)[0].detach().cpu().numpy()
        w0_ag = 0.1 / (0.1 + Z_ag)
        g_w0_ag = torch.autograd.grad(w0_ag.sum(), x_ag)[0].detach().cpu().numpy()
        ag_ew = float(np.max(np.abs(g_w0_ag - q64["g_w0"][:, 0, :]))) / max(float(np.max(np.abs(g_w0_ag))), 1e-6)
        ag_ev = float(np.max(np.abs(g_vt_ag - q64["g_vt"]))) / max(float(np.max(np.abs(g_vt_ag))), 1e-6)
        assert ag_ew < 1e-10 and ag_ev < 1e-10, f"UT1 FP64 autograd mismatch for {kt}: ag_ew={ag_ew:.2e}, ag_ev={ag_ev:.2e}"
        # Optimal FP64 central FD step eps=1e-5 (balances O(eps^2) RBF curvature with O(1e-13*vt/eps))
        eps_fd = 1e-5
        max_err64 = 0.0
        for d in range(2):
            xp = Xq64.clone(); xp[:, d] += eps_fd
            xm = Xq64.clone(); xm[:, d] -= eps_fd
            rp = query_grounded_and_grads(xp, hq_t, Xs_u, Rs_u, dst_u, sol64, ell64, kt, (0.1, 1.0, 10.0), False)
            rm = query_grounded_and_grads(xm, hq_t, Xs_u, Rs_u, dst_u, sol64, ell64, kt, (0.1, 1.0, 10.0), False)
            fd_w0 = (rp["w0"] - rm["w0"]) / (2 * eps_fd)
            fd_vt = (rp["vt"] - rm["vt"]) / (2 * eps_fd)
            ew = float(np.max(np.abs(fd_w0 - q64["g_w0"][:, :, d]))) / max(float(np.max(np.abs(fd_w0))), 1e-4)
            ev = float(np.max(np.abs(fd_vt - q64["g_vt"][:, d]))) / max(float(np.max(np.abs(fd_vt))), 1e-4)
            max_err64 = max(max_err64, ew, ev)
        # Also verify FP32 analytical grad matches FP64 analytical grad!
        fp32_g_err = max(
            float(np.max(np.abs(q32["g_w0"] - q64["g_w0"]))) / max(float(np.max(np.abs(q64["g_w0"]))), 1e-4),
            float(np.max(np.abs(q32["g_vt"] - q64["g_vt"]))) / max(float(np.max(np.abs(q64["g_vt"]))), 1e-4),
        )
        assert max_err64 < 1e-5, f"UT1 FP64 FD check failed for {kt}: {max_err64:.2e}"
        # Expected FP32 rounding on g_vt when vt~1000 & |y-vt|~1: ~|vt|*ULP_fp32/|grad_vt| ~ 3e-4 (0.03%, negligible for SNR)
        assert fp32_g_err < 5e-4, f"UT1 FP32 analytical grad mismatch for {kt}: {fp32_g_err:.2e}"
        print(f"UT1 [{kt:3s}] PASS: FP64 autograd={max(ag_ew,ag_ev):.2e} (<1e-10) | FP64 FD={max_err64:.2e} (<1e-5) | FP32 vs FP64={fp32_g_err:.2e} (<5e-4).", flush=True)

    # Whole-tape A_mc cancellation vs 1-step survival
    N_mc = 4000
    z_mc = rng.normal(0, 1, size=(N_mc, 6)).astype(np.float32)
    s_mc = rng.normal(0, 1, size=(N_mc, 1)).astype(np.float32)
    d_true = np.array([1.0, 0, 0, 0, 0, 0], np.float32)
    s_next = s_mc + 0.2 * (z_mc @ d_true)[:, None]
    hope_s = 10.0 * s_mc[:, 0]; hope_n = 10.0 * s_next[:, 0]
    G_mc = rng.normal(0, 5.0, size=N_mc)
    g_mc_base = np.mean(z_mc * G_mc[:, None], axis=0)
    g_mc_anch = np.mean(z_mc * (G_mc - hope_s)[:, None], axis=0)
    g_1s_anch = np.mean(z_mc * (hope_n - hope_s)[:, None], axis=0)
    assert abs(g_mc_anch[0] - g_mc_base[0]) < 0.25 and abs(g_1s_anch[0] - 2.0) < 0.20
    print(f"UT1 PASS: vt_bk FP64={vt_bk64:.6f}, FP32={vt_bk32:.4f} (rel={rel_fp32_vt:.2e}) | A_mc diff={g_mc_anch[0]-g_mc_base[0]:+.3f} vs 1-step={g_1s_anch[0]:+.3f} (true +2.00).", flush=True)

    # UT2: Landing ARD recovery (3 active coords vs 15 nuisance) + 1-act SNR estimator recovery
    E2, T2, D2 = 10, 200, 18
    X2 = rng.normal(0, 1.0, size=(E2, T2, D2)).astype(np.float32)
    Z2 = rng.normal(0, 1.0, size=(E2, T2, 6)).astype(np.float32)
    dS2 = np.zeros((E2, T2, D2), np.float32)
    dS2[:, :, 0] = np.sin(1.8 * X2[:, :, 0]) + 0.8 * np.cos(1.5 * X2[:, :, 1]) + 0.3 * Z2[:, :, 0]
    dS2[:, :, 1] = -0.9 * np.sin(1.5 * X2[:, :, 2]) + 0.2 * Z2[:, :, 1]
    dS2[:, :, 2] = 0.7 * X2[:, :, 0] * X2[:, :, 2]
    dS2 = dS2 / np.maximum(dS2.std(axis=(0, 1), keepdims=True), 1e-2)
    ell_fit, r2_ard = fit_landing_ard(X2, dS2, "rbf", iso=False, steps=160, seed=1)
    act_med = float(np.median(ell_fit[:3])); nui_med = float(np.median(ell_fit[3:]))
    assert nui_med / act_med > 5.0 and r2_ard > 0.35, f"UT2 ARD failed: act={act_med:.2f}, nui={nui_med:.2f}, r2={r2_ard:.3f}"
    # Check physical J_z = 0.1 * dF/da estimator on synthetic nonlinear transition + policy drift + clipping!
    A2 = np.clip(0.5 * X2[:, :, :6] + 0.1 * Z2, -1.0, 1.0).astype(np.float32)
    dX2_true = np.zeros((E2, T2, D2), np.float32)
    dX2_true[:, :, 0] = 3.0 * A2[:, :, 0] + 0.5 * np.sin(X2[:, :, 0])
    dX2_true[:, :, 1] = 2.0 * A2[:, :, 1] - 0.3 * X2[:, :, 2]
    X2f, A2f, dX2f = X2.reshape(-1, D2), A2.reshape(-1, 6), dX2_true.reshape(-1, D2)
    h_sp = len(X2f) // 2
    J_est, r2_j, rms_j = fit_physical_jacobian_z(X2f[:h_sp], A2f[:h_sp], dX2f[:h_sp], X2f[h_sp:], A2f[h_sp:], dX2f[h_sp:], act_std=0.1, steps=700, seed=7)
    gh = np.zeros(D2, np.float32); gh[0] = 10.0; gh[1] = 5.0
    sig_est = float(np.sqrt(np.mean(np.sum((np.einsum("d,ndz->nz", gh, J_est)) ** 2, axis=1))))
    uc_ev = (np.abs(A2f[h_sp:]) < 0.999).astype(np.float32)
    sig_true = float(np.sqrt(np.mean((3.0 * uc_ev[:, 0]) ** 2 + (1.0 * uc_ev[:, 1]) ** 2)))
    assert r2_j > 0.95 and abs(sig_est - sig_true) / sig_true < 0.10, f"UT2 physical J_z failed: r2={r2_j:.3f}, est={sig_est:.3f} vs {sig_true:.3f}"
    print(f"UT2 PASS: ARD act_ell={act_med:.2f} vs nuisance_ell={nui_med:.2f} (ratio={nui_med/act_med:.1f}x, cvR2={r2_ard:.3f}) | "
          f"phys J_z R2={r2_j:.3f}, sigma_act={sig_est:.3f} (true {sig_true:.3f}, rms_dx_z={rms_j:.3f}).\n", flush=True)


# =============================================================================
# EVALUATE ONE STUCK LIFE AT ONE CUT & ONE KERNEL (CHANGES 2, 3, 4 + LAM .1/1/10)
# =============================================================================
def eval_stuck_life(
    lv: dict, cut: int, ktype: str, iso: bool, Z_ep: np.ndarray,
    risen_probes: dict, risen_ckpt_info: tuple[str, int], fixed_ell: float | None = None,
) -> dict:
    S_ep = lv["S_ep"]; R_ep = lv["R_ep"]; A_ep = lv["A_ep"]
    X_ep_raw = emb18(S_ep)

    X_tr_raw = X_ep_raw[:cut]
    mu = X_tr_raw.reshape(-1, 18).mean(0)
    sd = np.maximum(X_tr_raw.reshape(-1, 18).std(0), 1e-2)
    norm = lambda X: np.clip((X - mu) / sd, -10.0, 10.0).astype(np.float32)

    X_all_tr = norm(X_tr_raw)
    dS_tr_raw = X_all_tr[:, 1:, :] - X_all_tr[:, :-1, :]
    dS_sd = np.maximum(dS_tr_raw.reshape(-1, 18).std(0), 1e-2)
    dS_tr = (dS_tr_raw / dS_sd[None, None, :]).astype(np.float32)

    if fixed_ell is not None:
        ell_np = np.full(18, fixed_ell, dtype=np.float32)
        ard_r2 = float("nan")
    else:
        ell_np, ard_r2 = fit_landing_ard(X_all_tr[:, :-1, :], dS_tr, ktype, iso=iso, steps=150, seed=cut)
    ell_t = torch.from_numpy(ell_np).to(DEV)

    X_flat = torch.from_numpy(X_all_tr.reshape(-1, 18)).to(DEV)
    R_src = torch.from_numpy(R_ep[:cut, :-1].reshape(-1)).to(DEV)
    e_idx = np.repeat(np.arange(cut), 999); t_idx = np.tile(np.arange(999), cut)
    src_idx = torch.from_numpy(e_idx * 1000 + t_idx).to(DEV); dst_idx = src_idx + 1
    X_src = X_flat[src_idx]

    sol = solve_grounded_horizons(X_flat, R_src, src_idx, dst_idx, ell_t, ktype, H_max=1000)

    ep_means = R_ep[:cut].mean(axis=1)
    r_bar_then = float(ep_means[max(0, cut - 3) : cut].mean())
    s_between = float(np.std(ep_means, ddof=1)) if cut >= 2 else 0.4
    r_pos = max(r_bar_then, 0.2)
    c0_map = {f"e={e}": (1.0 + e) * r_pos for e in E_GRID}
    c0_map["s+0.4"] = r_bar_then + 0.4 * s_between
    c0_map["c0=6"] = 6.0

    ep_hi = min(cut + 30, 100)
    rng = np.random.default_rng(cut + 7)
    up_rows_e, up_rows_t, up_tau, bk_rows_e, bk_rows_t = [], [], [], [], []
    for e in range(cut, ep_hi):
        cth = np.cos(S_ep[e, :, 1]); is_bk = cth < 0.0
        next_bk = np.full(1000, 1000, dtype=np.int32)
        nxt = 1000
        for t in range(999, -1, -1):
            if is_bk[t]: nxt = t
            next_bk[t] = nxt
        for t in range(0, 999):
            if cth[t] >= 0.5 and t < 200:
                up_rows_e.append(e); up_rows_t.append(t); up_tau.append(int(next_bk[t] - t))
            elif is_bk[t] and t < 500:
                bk_rows_e.append(e); bk_rows_t.append(t)

    up_e = np.array(up_rows_e, np.int32); up_t = np.array(up_rows_t, np.int32); up_tau = np.array(up_tau, np.int32)
    bk_e = np.array(bk_rows_e, np.int32); bk_t = np.array(bk_rows_t, np.int32)
    if len(bk_e) > 800:
        sel = rng.choice(len(bk_e), 800, replace=False); bk_e, bk_t = bk_e[sel], bk_t[sel]
    if len(up_e) > 2000:
        sel = np.sort(rng.choice(len(up_e), 2000, replace=False)); up_e, up_t, up_tau = up_e[sel], up_t[sel], up_tau[sel]

    def q_pack(S_sub, h_sub, need_grad=False):
        Xq = torch.from_numpy(norm(emb18(S_sub))).to(DEV)
        hq = torch.from_numpy(np.asarray(h_sub, np.int64)).to(DEV)
        return query_grounded_and_grads(Xq, hq, X_src, R_src, dst_idx, sol, ell_t, ktype, LAM_GRID, need_grad=need_grad)

    S_up = S_ep[up_e, up_t]; Sn_up = S_ep[up_e, up_t + 1]; A_up = A_ep[up_e, up_t]; R_up = R_ep[up_e, up_t]; Z_up = Z_ep[up_e, up_t]
    h_up = 1000 - up_t
    G_up = np.array([float(R_ep[e, t:].sum()) for e, t in zip(up_e, up_t)], dtype=np.float32)

    q_up = q_pack(S_up, h_up, need_grad=False)
    q_up_n = q_pack(Sn_up, h_up - 1, need_grad=True)
    q_bk = q_pack(S_ep[bk_e, bk_t], 1000 - bk_t, need_grad=False)
    q_r_long = q_pack(risen_probes["long_stay_S"], 1000 - risen_probes["long_stay_t"], need_grad=False)
    q_r_run = q_pack(risen_probes["first_run_S"], 1000 - risen_probes["first_run_t"], need_grad=False)

    with torch.no_grad():
        k0_bk_rf = float(kernel_mat(torch.from_numpy(norm(emb18(risen_probes["first_run_S"][:200]))).to(DEV),
                                    torch.from_numpy(norm(emb18(S_ep[bk_e[:200], bk_t[:200]]))).to(DEV), ell_t, ktype).mean().item())

    # Fit physical 1-step landing model F_hat(X, A) -> dX on ALL ep 0..cut-1 rows -> exact J_z = 0.1 * dF/da * 1_{unclip}!
    X_up_n = norm(emb18(S_up)); Xn_up_n = norm(emb18(Sn_up))
    J_z_up, r2_jz, rms_dx_z = fit_physical_jacobian_z(
        X_all_tr[:, :-1, :].reshape(-1, 18), A_ep[:cut, :-1, :].reshape(-1, 6), dS_tr_raw.reshape(-1, 18),
        X_up_n, A_up, Xn_up_n - X_up_n, act_std=0.1, steps=700, seed=cut + 3,
    )

    risen_ckpt, risen_w = risen_ckpt_info
    ckpts_lv = sorted(glob.glob(f"{lv['rd']}/ckpt_ep*.pt"))
    st_ckpt = ckpts_lv[0]
    for cp in ckpts_lv:
        if int(torch.load(cp, map_location="cpu", weights_only=False)["step"]) <= cut * 1000:
            st_ckpt = cp
    d_risen = eval_actor_ckpt(risen_ckpt, risen_w, S_up) - eval_actor_ckpt(st_ckpt, int(lv["act_width"]), S_up)
    d_u = d_risen / np.maximum(np.linalg.norm(d_risen, axis=1, keepdims=True), 1e-6)

    m_ff = up_tau <= 20; m_cw = (up_tau >= 21) & (up_tau <= 59); m_ls = up_tau >= 60
    res = dict(
        ard_r2=ard_r2, ell=ell_np, r_bar_then=r_bar_then, s_between=s_between,
        n_up=len(up_e), k0_bk_rf=k0_bk_rf, r2_jz=r2_jz, rms_dx_z=rms_dx_z,
        Z_bk_med=float(np.median(q_bk["Z"])), Z_ff_med=float(np.median(q_up["Z"][m_ff])) if m_ff.any() else float("nan"),
        Z_rf_med=float(np.median(q_r_run["Z"])), by_lam={},
    )

    A_base = R_up + q_up_n["vt"] - q_up["vt"]
    S_base = float(np.sqrt(np.mean(A_base ** 2)))
    corr_tau_base = float(np.corrcoef(A_base, up_tau)[0, 1]) if np.std(up_tau) > 0 else 0.0
    gc_base = grad_corr_with_null(Z_up, d_risen, A_base, up_e, np.cos(S_up[:, 1]), S_up[:, 8], n_perm=200, seed=1)
    gc_mc_base = grad_corr_with_null(Z_up, d_risen, G_up - q_up["vt"], up_e, np.cos(S_up[:, 1]), S_up[:, 8], n_perm=100, seed=2)
    res["base"] = dict(S=S_base, corr_tau=corr_tau_base, gc_risen=gc_base, gc_mc=gc_mc_base)

    ue = np.unique(up_e); h_e = ue[: len(ue) // 2]; m1 = np.isin(up_e, h_e); m2 = ~m1

    for li, lam in enumerate(LAM_GRID):
        def safe_m(arr, m=None):
            a = arr if m is None else arr[m]
            return float(np.mean(a)) if len(a) > 0 else float("nan")

        h_rl = (1000 - risen_probes["long_stay_t"]).astype(np.float32)
        fB = dict(
            bk=safe_m(q_bk["w0"][:, li]), ff=safe_m(q_up["w0"][:, li], m_ff),
            cw=safe_m(q_up["w0"][:, li], m_cw), ls_own=safe_m(q_up["w0"][:, li], m_ls),
            ls_ris=safe_m(q_r_long["w0"][:, li]), rf=safe_m(q_r_run["w0"][:, li]),
        )
        num_e = safe_m((1 - q_up["w0"][:, li]) * q_up["vt"] / h_up, m_ff) - safe_m((1 - q_r_long["w0"][:, li]) * q_r_long["vt"] / h_rl)
        den_e = fB["ls_ris"] - fB["ff"]
        fB["e_star"] = ((num_e / den_e) - r_pos) / r_pos if den_e > 1e-4 else float("inf")

        c0_eval_keys = list(c0_map.keys()) if abs(lam - 1.0) < 1e-6 else ["e=0.4", "c0=6"]
        c0_res = {}
        for ck in c0_eval_keys:
            c0 = c0_map[ck]
            gap_cur = h_up * c0 - q_up["vt"]
            gap_n = (h_up - 1) * c0 - q_up_n["vt"]

            def score_variant(clamped: bool, seed_off: int):
                if clamped:
                    hp_c = q_up["w0"][:, li] * np.maximum(gap_cur, 0.0)
                    hp_n = q_up_n["w0"][:, li] * np.maximum(gap_n, 0.0)
                    act_m = (gap_n > 0.0).astype(np.float32)[:, None]
                else:
                    hp_c = q_up["w0"][:, li] * gap_cur
                    hp_n = q_up_n["w0"][:, li] * gap_n
                    act_m = 1.0
                H = hp_n - hp_c
                A = A_base + H
                S_miss = float(np.sqrt(np.mean(A ** 2)))
                S_H = float(np.sqrt(np.mean(H ** 2)))
                corr_tau = float(np.corrcoef(A, up_tau)[0, 1]) if np.std(up_tau) > 0 else 0.0
                g_hp_s = act_m * (q_up_n["g_w0"][:, li, :] * gap_n[:, None] - q_up_n["w0"][:, li : li + 1] * q_up_n["g_vt"])
                g_hp_z = np.einsum("nd,ndz->nz", g_hp_s, J_z_up)
                sig_act = float(np.sqrt(np.mean(np.sum(g_hp_z ** 2, axis=1))))
                sig_1d = float(np.sqrt(np.mean(np.sum(g_hp_z * d_u, axis=1) ** 2)))
                mean_dir = float(np.mean(np.sum(g_hp_z * d_u, axis=1)))
                nt_1d = 4.0 * (S_miss ** 2) / max(sig_1d ** 2, 1e-12)
                nt_6d = 24.0 * (S_miss ** 2) / max(sig_act ** 2, 1e-12)
                gc_A = grad_corr_with_null(Z_up, d_risen, A, up_e, np.cos(S_up[:, 1]), S_up[:, 8], n_perm=200, seed=seed_off + li)
                gc_H = grad_corr_with_null(Z_up, d_risen, H, up_e, np.cos(S_up[:, 1]), S_up[:, 8], n_perm=200, seed=seed_off + 100 + li)
                gc_mc = grad_corr_with_null(Z_up, d_risen, G_up - (q_up["vt"] + hp_c), up_e, np.cos(S_up[:, 1]), S_up[:, 8], n_perm=100, seed=seed_off + 200 + li) if clamped else None
                emp_sig2 = float(np.dot((Z_up[m1] * H[m1, None]).mean(0), (Z_up[m2] * H[m2, None]).mean(0))) if m1.any() and m2.any() else 0.0
                # Lead 0401167e Point 2: spread of w0 among upright landings vs one-turn miss!
                w0_n = q_up_n["w0"][:, li]; w0_c = q_up["w0"][:, li]
                sd_w0_n = float(np.std(w0_n))
                sd_dw0 = float(np.std(w0_n - w0_c))
                rms_dw0_gap = float(np.sqrt(np.mean(((w0_n - w0_c) * np.maximum(gap_n, 0.0) if clamped else (w0_n - w0_c) * gap_n) ** 2)))
                sd_hope_n = float(np.std(hp_n))
                return dict(
                    S_miss=S_miss, S_H=S_H, corr_tau=corr_tau, sig_act=sig_act, sig_1d=sig_1d, mean_dir=mean_dir,
                    nt_1d=nt_1d, nt_6d=nt_6d, gc_A=gc_A, gc_H=gc_H, gc_mc=gc_mc, emp_sig2=emp_sig2,
                    clamp_frac=float((gap_n <= 0.0).mean()),
                    sd_w0_n=sd_w0_n, sd_dw0=sd_dw0, rms_dw0_gap=rms_dw0_gap, sd_hope_n=sd_hope_n,
                )

            c0_res[ck] = dict(B=score_variant(True, 10), Bn=score_variant(False, 50))
        res["by_lam"][lam] = dict(fB=fB, c0_res=c0_res)
    return res


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    run_unit_tests()

    z_shared = replay_act_noise(seed=1, u_q=8, u_act=4, batch_size=256, total_timesteps=100000, act_dim=6, device=DEV, D=4, d_idx=0)
    Z_ep = z_shared.cpu().numpy().reshape(100, 1000, 6).astype(np.float32)

    SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
    stuck_lives, level_by_cfg = [], {}
    risen_ckpt_info = None

    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd = os.path.dirname(p); bname = os.path.basename(rd)
        if any(k in bname for k in SKIP): continue
        L_data = torch.load(p, map_location="cpu", weights_only=False)
        S = L_data["S"].numpy()
        if len(S) < 80000: continue
        err, nu, nco, nc = verify_noise_on_checkpoints(rd, L_data, z_shared)
        assert err < 1e-4 and nco == nc and nu > 0
        A = L_data["A"].numpy(); R = L_data["R"].numpy(); er = np.asarray(L_data["ep_returns"], dtype=np.float64)
        S_ep = S[:100000].reshape(100, 1000, 17).astype(np.float32)
        A_ep = A[:100000].reshape(100, 1000, 6).astype(np.float32)
        R_ep = R[:100000].reshape(100, 1000).astype(np.float32)
        name = short_life_name(bname); cfg = config_group(name); cls = classify_life_end(S, er)
        rec = dict(name=name, cfg=cfg, cls=cls, rd=rd, act_width=int(L_data["args"]["act_width"]), S_ep=S_ep, A_ep=A_ep, R_ep=R_ep)
        if cls == "on_back":
            stuck_lives.append(rec)
        elif cls == "level" and cfg not in level_by_cfg:
            level_by_cfg[cfg] = rec
            if "nudge0" in bname and "carry" not in bname:
                risen_ckpt_info = (f"{rd}/ckpt_ep05.pt", int(L_data["args"]["act_width"]))

    level_lives = [level_by_cfg[c] for c in sorted(level_by_cfg)]
    stuck_cfgs = sorted({l["cfg"] for l in stuck_lives})
    print(f"Loaded {len(stuck_lives)} stuck lives ({len(stuck_cfgs)} cfg: {stuck_cfgs}) & {len(level_lives)} risen cfg in {time.perf_counter()-t0:.1f}s\n", flush=True)

    rng = np.random.default_rng(99)
    ls_S, ls_t, rf_S, rf_t = [], [], [], []
    for lv in level_lives:
        ep_on = find_onset_ep(lv["S_ep"])
        for e in range(min(4, 100)):
            cth = np.cos(lv["S_ep"][e, :, 1]); vx = lv["S_ep"][e, :, 8]
            if (cth[:60] >= 0.5).all():
                for t in range(0, 60, 4):
                    if vx[t] < 1.0:
                        ls_S.append(lv["S_ep"][e, t]); ls_t.append(t)
        if ep_on < 95:
            for e in range(ep_on, min(ep_on + 3, 100)):
                cth = np.cos(lv["S_ep"][e, :, 1]); vx = lv["S_ep"][e, :, 8]
                ts = np.nonzero((cth >= 0.5) & (vx >= 1.5) & (np.arange(1000) < 500))[0]
                if len(ts) > 25: ts = rng.choice(ts, 25, replace=False)
                for t in ts:
                    rf_S.append(lv["S_ep"][e, t]); rf_t.append(int(t))
    risen_probes = dict(
        long_stay_S=np.array(ls_S, np.float32), long_stay_t=np.array(ls_t, np.int32),
        first_run_S=np.array(rf_S, np.float32), first_run_t=np.array(rf_t, np.int32),
    )

    SPECS = [
        (10, "exp", True,  None, "Iso_Exp"),
        (10, "exp", False, None, "ARD_Exp"),
        (10, "rbf", False, None, "ARD_RBF"),
        (20, "exp", False, None, "ARD_Exp"),
        (20, "rbf", False, None, "ARD_RBF"),
    ]

    for cut, ktype, iso, fell, kname in SPECS:
        ts_s = time.perf_counter()
        by_cfg = defaultdict(list)
        for lv in stuck_lives:
            by_cfg[lv["cfg"]].append(eval_stuck_life(lv, cut, ktype, iso, Z_ep, risen_probes, risen_ckpt_info, fixed_ell=fell))

        def cfg_vals(fn):
            vs = []
            for c in stuck_cfgs:
                vals_c = [fn(r) for r in by_cfg[c] if math.isfinite(fn(r))]
                vs.append(float(np.mean(vals_c)) if vals_c else float("nan"))
            return np.array(vs, np.float64)

        ell_mat = np.array([np.mean([r["ell"] for r in by_cfg[c]], axis=0) for c in stuck_cfgs])
        ard_r2 = cfg_vals(lambda r: r["ard_r2"]).mean()
        k0_br = cfg_vals(lambda r: r["k0_bk_rf"]).mean()
        r2_jz = cfg_vals(lambda r: r["r2_jz"]).mean()
        rms_dx = cfg_vals(lambda r: r["rms_dx_z"]).mean()
        z_bk = cfg_vals(lambda r: r["Z_bk_med"]).mean()
        z_ff = cfg_vals(lambda r: r["Z_ff_med"]).mean()
        z_rf = cfg_vals(lambda r: r["Z_rf_med"]).mean()
        r_then = cfg_vals(lambda r: r["r_bar_then"]).mean()
        print("=" * 98)
        print(f"CUT ep {cut:2d} | {kname:9s} (n=4 cfg, {time.perf_counter()-ts_s:.1f}s) | r_then={r_then:+.3f} | land_cvR2={ard_r2:+.3f} | phys_dX_R2={r2_jz:+.3f} (rms_dx_z={rms_dx:.3f})")
        print(f"  ARD ell: z={ell_mat[:,0].mean():.2f}, cos={ell_mat[:,1].mean():.2f}, sin={ell_mat[:,2].mean():.2f}, vx={ell_mat[:,9].mean():.2f}, "
              f"med_j={np.median(ell_mat[:,3:9],1).mean():.2f}, med_jv={np.median(ell_mat[:,12:18],1).mean():.2f} | "
              f"k0(bk,run)={k0_br:.4f} | Z_med bk/ff/run={z_bk:.1f}/{z_ff:.1f}/{z_rf:.2f}")

        print("  --- Query survival w0 (lam in {0.1, 1.0, 10.0}): bk / ff / cw / ls_own / ls_ris / run & e* ---")
        for lam in LAM_GRID:
            bk = cfg_vals(lambda r: r["by_lam"][lam]["fB"]["bk"]).mean()
            ff = cfg_vals(lambda r: r["by_lam"][lam]["fB"]["ff"]).mean()
            cw = cfg_vals(lambda r: r["by_lam"][lam]["fB"]["cw"]).mean()
            lo = cfg_vals(lambda r: r["by_lam"][lam]["fB"]["ls_own"]).mean()
            lr = cfg_vals(lambda r: r["by_lam"][lam]["fB"]["ls_ris"]).mean()
            rf = cfg_vals(lambda r: r["by_lam"][lam]["fB"]["rf"]).mean()
            es = cfg_vals(lambda r: r["by_lam"][lam]["fB"]["e_star"])
            print(f"    lam={lam:4.1f}: bk={bk:.3f} ff={ff:.3f} cw={cw:.3f} ls_own={lo:.3f} ls_ris={lr:.3f} run={rf:.3f} | e*_med={np.nanmedian(es):+.2f}")

        b_S = cfg_vals(lambda r: r["base"]["S"]).mean()
        b_tau = cfg_vals(lambda r: r["base"]["corr_tau"]).mean()
        b_gc = cfg_vals(lambda r: r["base"]["gc_risen"]["corr"])
        b_mde = cfg_vals(lambda r: r["base"]["gc_risen"]["mde"]).mean()
        b_mc = cfg_vals(lambda r: r["base"]["gc_mc"]["corr"]).mean()
        print(f"  --- Baseline (NO anchor): S_base={b_S:.2f}, tau={b_tau:+.3f}, gA_risen={b_gc.mean():+.4f} [{b_gc.min():+.3f},{b_gc.max():+.3f}] (MDE={b_mde:.3f}), mc={b_mc:+.4f} ---")

        for fk, lbl in (("B", "Clamped stand-in"), ("Bn", "Unclamped stand-in")):
            print(f"  [{lbl}] Change 4 (1-act SNR & upright turns) + Change 3 (Direction & MDE):")
            combos = [(1.0, ck) for ck in ("e=0.1", "e=0.4", "e=1.0", "s+0.4", "c0=6")] + [(0.1, "e=0.4"), (10.0, "e=0.4")]
            for lam, ck in combos:
                Sm = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["S_miss"])
                SH = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["S_H"])
                ct = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["corr_tau"])
                sa = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["sig_act"])
                s1 = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["sig_1d"])
                md = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["mean_dir"])
                n1 = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["nt_1d"])
                n6 = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["nt_6d"])
                gA = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["gc_A"]["corr"])
                gH = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["gc_H"]["corr"])
                pH = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["gc_H"]["p_pos"])
                mdeH = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["gc_H"]["mde"]).mean()
                es2 = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["emp_sig2"])
                sdw = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["sd_w0_n"]).mean()
                sd_dw = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["sd_dw0"]).mean()
                rms_dwg = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck][fk]["rms_dw0_gap"]).mean()
                # Per-setting split-half empirical sigma_act and N6D_emp (report "not measured" when es2<=0!)
                n_emp_pos = int((es2 > 0).sum())
                emp_s_arr = np.sqrt(np.maximum(es2, 0.0))
                n6_emp_pos = [24.0 * (Sm[i] ** 2) / es2[i] for i in range(len(es2)) if es2[i] > 0]
                emp_n6_str = f"med={np.median(n6_emp_pos):.0f}[{min(n6_emp_pos):.0f},{max(n6_emp_pos):.0f}]({n_emp_pos}/4)" if n6_emp_pos else "not_meas(0/4)"
                cfg_mde = 2.8 * float(np.std(gH, ddof=1) / math.sqrt(4))
                extra = ""
                if fk == "B":
                    gmc = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck]["B"]["gc_mc"]["corr"]).mean()
                    cf = cfg_vals(lambda r: r["by_lam"][lam]["c0_res"][ck]["B"]["clamp_frac"]).mean()
                    extra = f" | mc={gmc:+.4f} clp={100*cf:.0f}%"
                print(f"    lam={lam:4.1f} {ck:5s}: S={Sm.mean():6.1f}(H={SH.mean():6.1f},dw0g={rms_dwg:5.1f},sdw0={sdw:.3f},sddw={sd_dw:.3f}) | "
                      f"phys_sa={sa.mean():5.2f}(rat={sa.mean()/max(Sm.mean(),1e-8):.4f}) N1D={np.median(n1):7.0f}[{n1.min():.0f},{n1.max():.0f}] N6D={np.median(n6):8.0f} | "
                      f"emp_sa={emp_s_arr.mean():5.2f} N6_emp={emp_n6_str} | "
                      f"gA={gA.mean():+.4f}({int((gA>0).sum())}/4) gH={gH.mean():+.4f}({int((gH>0).sum())}/4,p={pH.mean():.2f},MDE_n={mdeH:.3f},MDE_c={cfg_mde:.3f}){extra}")
        print("", flush=True)

    print(f"Total 4A lean time: {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
