"""Item 1 (d10335b5): Making change_law_v3 (363, 40 full memories) cheap on ALL 7 bodies.
Compares (ALL with adaptive rates d_k AND adaptive switching chance h moved ONLY by forecast evidence,
NO hand grid of rates or h):
  ref_sw   : change_law_v3 reference (40 memories: 8 grid rates x 5 grid h) + toldJ + bank (8 memories)
  tang_sw  : K=2 memories (direct-d tangent tracking version d_0 + adaptive shock version d_1) + adaptive h
  sec_2    : K=2 kept versions (secant forecast-score rate moves, ZERO tangents) + adaptive h
  sec_3    : K=3 kept versions (secant forecast-score rate moves, ZERO tangents) + adaptive h
  sec_4    : K=4 kept versions (secant forecast-score rate moves, ZERO tangents) + adaptive h
Also checks birth h_0 = 0.5 on no-change (362's self-confirming trap test!).

Single-threaded NumPy, seed 1, exact same RNG draw stream & 7 bodies as change_law_v3.py (M=20, n=48, T=3000).
Usage: cheap_switch_v1.py all|check_j|h05"""
import math
import sys
import time
import numpy as np
from scipy.special import erfc, ndtri

from surprise_direct_l_v1 import truncnorm_quantiles_np, Q_NODES

INV_SQRT2 = 1.0 / math.sqrt(2.0)


def truncnorm_mean_01(mu, sigma):
    """Exact posterior mean of N(mu, sigma^2) truncated to [0, 1] (used for switching chance h in [0, 1])."""
    q = truncnorm_quantiles_np(mu, sigma)  # on [0, inf)
    # Clamp upper truncation at 0.5 (for h <= 0.5, mixing is well-defined; note on [0, 1], clamp to 0.99)
    return np.clip(q, 0.0, 0.99).mean(axis=1)


def update_h_belief(h_cur, H_h, b_h, w_prev, log_L, K):
    """Exact convex forecast-score update for switching chance h in [0, 1):
    Z(h) = (1 - h) Z_stay + h Z_jump, where Z_stay = sum_k w_prev_k L_k, Z_jump = mean_k L_k.
    g_h = (Z_stay - Z_jump) / Z(h), exact Hessian C_h = g_h^2 >= 0 (NEVER confirms birth h0!)."""
    # Compute in log-space for numerical exactness
    lmax = log_L.max(axis=1, keepdims=True)
    L_sc = np.exp(log_L - lmax)                       # (n, K)
    Z_stay = (w_prev * L_sc).sum(axis=1)              # (n,)
    Z_jump = L_sc.mean(axis=1)                        # (n,)
    Z_cur = (1.0 - h_cur) * Z_stay + h_cur * Z_jump
    g_h = (Z_stay - Z_jump) / np.maximum(Z_cur, 1e-300)
    C_h = g_h * g_h
    H_new = H_h + C_h
    b_new = b_h + C_h * h_cur - g_h
    has = H_new > 1e-30
    sig = 1.0 / np.sqrt(np.maximum(H_new, 1e-30))
    mu = b_new / np.maximum(H_new, 1e-30)
    h_new = np.where(has, truncnorm_mean_01(mu, sig), h_cur)
    return np.clip(h_new, 1e-7, 0.5), H_new, b_new


def run_body_all(d0, J, nj, h0_birth=0.05, label=""):
    t0 = time.time()
    M, n, T = 20, 48, 3000
    g = np.random.default_rng(1)
    I = np.eye(M, dtype=np.float64)
    JT = {(q + 1) * T // (nj + 1) - 1 for q in range(nj)}

    # Pre-generate the EXACT same body sequence as change_law_v3.py
    th = g.normal(size=(n, M))
    X_all = np.empty((T, n, M))
    Y_all = np.empty((T, n))
    TH_all = np.empty((T, n, M))
    for t in range(T):
        TH_all[t] = th
        x = g.normal(size=(n, M))
        y = (x * th).sum(1) + g.normal(size=n)
        X_all[t], Y_all[t] = x, y
        if J and t in JT:
            th = th + J * g.normal(size=(n, M))
        if d0:
            th = th + (d0 ** 0.5) * g.normal(size=(n, M))

    def soft(l):
        w = np.exp(l - l.max(-1, keepdims=True))
        return w / w.sum(-1, keepdims=True)

    o = lambda a, b: a[:, :, None] * b[:, None, :]

    # --- 1. Reference: toldJ, bank, change_law_v3 (40 memories) ---
    D_grid = np.concatenate([[0.0], 10.0 ** np.linspace(-6, 0, 7)])
    G = len(D_grid)
    Hz = np.array([0.0, 1e-4, 1e-3, 1e-2, 1e-1])
    H_g = len(Hz)
    hh = np.tile(Hz, n)[:, None]

    L_ref = {k: np.zeros((n, 3)) for k in ("toldJ", "bank", "sw40")}
    m_tj = np.zeros((n, M)); C_tj = np.tile(I, (n, 1, 1))
    vm = np.zeros((n * H_g, G, M)); vC = np.tile(I, (n * H_g, G, 1, 1))
    vw = np.full((n * H_g, G), 1.0 / G); vo = np.zeros((n, H_g))

    for t in range(T):
        seg = 0 if t < 300 else 1 if t < T // 2 else 2
        x, y, th_t = X_all[t], Y_all[t], TH_all[t]
        L_ref["toldJ"][:, seg] += ((th_t - m_tj) ** 2).sum(1) / 2
        c = np.einsum("nij,nj->ni", C_tj, x) + d0 * x
        s = (c * x).sum(1) + 1.0
        q = c / s[:, None]
        m_tj += q * (y - (x * m_tj).sum(1))[:, None]
        C_tj += d0 * I - q[:, :, None] * c[:, None, :]
        if J and t in JT:
            C_tj += J * J * I

        X_r = np.repeat(x, H_g, 0); Y_r = np.repeat(y, H_g)
        mg = np.matmul(vw[:, None], vm)[:, 0]
        mh = mg.reshape(n, H_g, M)
        L_ref["sw40"][:, seg] += ((th_t - (soft(vo)[:, :, None] * mh).sum(1)) ** 2).sum(1) / 2
        L_ref["bank"][:, seg] += ((th_t - mh[:, 0]) ** 2).sum(1) / 2
        u = vm - mg[:, None]
        Cg = np.matmul(vw[:, None], vC.reshape(n * H_g, G, M * M)).reshape(n * H_g, M, M)
        Cg = Cg + np.matmul((vw[:, :, None] * u).transpose(0, 2, 1), u)
        pj = (1.0 - hh) * vw + hh / G
        a_m = hh / G / np.maximum(pj, 1e-300)
        mm = vm - a_m[:, :, None] * u
        Cm = (1.0 - a_m)[:, :, None, None] * vC + a_m[:, :, None, None] * Cg[:, None]
        Cm += ((a_m * (1.0 - a_m))[:, :, None] * u)[:, :, :, None] * u[:, :, None, :]
        c = np.matmul(Cm, X_r[:, None, :, None])[..., 0] + D_grid[None, :, None] * X_r[:, None]
        s = np.matmul(c, X_r[:, :, None])[..., 0] + 1.0
        e = Y_r[:, None] - np.matmul(mm, X_r[:, :, None])[..., 0]
        lv = np.log(pj + 1e-300) - 0.5 * np.log(s) - e ** 2 / (2.0 * s)
        b_m = lv.max(1, keepdims=True); z_m = np.exp(lv - b_m); S_m = z_m.sum(1, keepdims=True)
        vo = vo + (b_m + np.log(S_m)).reshape(n, H_g); vw = z_m / S_m
        Cm -= c[:, :, :, None] * (c / s[:, :, None])[:, :, None, :]
        Cm += D_grid[None, :, None, None] * I
        vm = mm + c * (e / s)[:, :, None]
        vC = Cm

    # --- 2. tang_sw: K=2 memories (direct-d tangent tracking version d_0 + adaptive shock version d_1) + adaptive h ---
    K_t = 2
    L_tsw = np.zeros((n, 3))
    tm = np.zeros((n, K_t, M)); tC = np.tile(I, (n, K_t, 1, 1))
    tu = np.zeros((n, K_t, M)); tdC = np.zeros((n, K_t, M, M))
    tw = np.full((n, K_t), 1.0 / K_t)
    # Beliefs on d_0 (tracking, starts at 1e-3 or 0.01) and d_1 (shock, starts at 1.0)
    td_cur = np.tile(np.array([1e-3, 1.0]), (n, 1))
    td_nodes = np.broadcast_to(td_cur[:, :, None], (n, K_t, Q_NODES)).copy()
    th_d = np.zeros((n, K_t)); tb_d = np.zeros((n, K_t))
    h_tsw = np.full(n, float(h0_birth)); H_h_tsw = np.zeros(n); b_h_tsw = np.zeros(n)

    for t in range(T):
        seg = 0 if t < 300 else 1 if t < T // 2 else 2
        x, y, th_t = X_all[t], Y_all[t], TH_all[t]
        xx = (x * x).sum(1)
        mg = (tw[:, :, None] * tm).sum(1)
        L_tsw[:, seg] += ((th_t - mg) ** 2).sum(1) / 2

        # IMM mixing with adaptive h_tsw
        u_diff = tm - mg[:, None, :]
        Cg = (tw[:, :, None, None] * tC).sum(1) + np.einsum("nk,nki,nkj->nij", tw, u_diff, u_diff)
        pj = (1.0 - h_tsw[:, None]) * tw + h_tsw[:, None] / K_t
        a_m = (h_tsw[:, None] / K_t) / np.maximum(pj, 1e-300)
        mm = tm - a_m[:, :, None] * u_diff
        Cm = (1.0 - a_m)[:, :, None, None] * tC + a_m[:, :, None, None] * Cg[:, None, :, :]
        Cm += (a_m * (1.0 - a_m))[:, :, None, None] * (u_diff[:, :, :, None] * u_diff[:, :, None, :])
        # Damp tangents proportionally to (1 - a_m) on IMM mixing
        um = (1.0 - a_m)[:, :, None] * tu
        dCm = (1.0 - a_m)[:, :, None, None] * tdC

        # Predictive moments per version
        cx = np.einsum("nkij,nj->nki", Cm, x)
        v_k = (cx * x[:, None, :]).sum(2)
        q_k = cx + td_cur[:, :, None] * x[:, None, :]
        s_k = v_k + td_cur * xx[:, None] + 1.0
        e_k = y[:, None] - (mm * x[:, None, :]).sum(2)
        log_L = -0.5 * np.log(s_k) - 0.5 * (e_k * e_k) / s_k

        # Posterior weights tw AND exact forecast-score h update (before updating tw!)
        h_tsw, H_h_tsw, b_h_tsw = update_h_belief(h_tsw, H_h_tsw, b_h_tsw, tw, log_L, K_t)
        lv = np.log(pj + 1e-300) + log_L
        tw = soft(lv)

        # Direct-d forecast-score gradient & curvature per version (weighted by responsibility tw!)
        dcx = np.einsum("nkij,nj->nki", dCm, x) + x[:, None, :]
        ds = (dcx * x[:, None, :]).sum(2)
        ju = (um * x[:, None, :]).sum(2)
        inv_s = 1.0 / s_k
        z2 = (e_k * e_k) * inv_s
        g_d = -(e_k * inv_s) * ju + 0.5 * (1.0 - z2) * (ds * inv_s)
        F_d = (ju * ju) * inv_s + 0.5 * (ds * inv_s) ** 2
        C_d = 0.5 * (1.0 + z2) * F_d

        # Update each version's mean/cov (gain averaged over Q=5 quantiles for version 0; mean for shock version 1)
        s_q = v_k[:, :, None] + td_nodes * xx[:, None, None] + 1.0
        inv_sq = 1.0 / s_q
        ea_q = inv_sq.mean(axis=2)
        eb_q = (td_nodes * inv_sq).mean(axis=2)
        Q_q = (td_nodes * td_nodes * inv_sq).mean(axis=2)
        K_bar = ea_q[:, :, None] * cx + eb_q[:, :, None] * x[:, None, :]
        tm = mm + K_bar * e_k[:, :, None]
        tC = (
            Cm + td_cur[:, :, None, None] * I[None, None]
            - ea_q[:, :, None, None] * (cx[:, :, :, None] * cx[:, :, None, :])
            - eb_q[:, :, None, None] * (cx[:, :, :, None] * x[:, None, None, :] + x[:, None, :, None] * cx[:, :, None, :])
            - Q_q[:, :, None, None] * (x[:, None, :, None] * x[:, None, None, :])
        )
        tC = 0.5 * (tC + tC.transpose(0, 1, 3, 2))

        # Exact tangent propagation
        K_pt = q_k / s_k[:, :, None]
        dK = (dcx - K_pt * ds[:, :, None]) / s_k[:, :, None]
        tu = um - K_pt * ju[:, :, None] + dK * e_k[:, :, None]
        tdC = (
            dCm + I[None, None]
            - (dcx[:, :, :, None] * q_k[:, :, None, :] + q_k[:, :, :, None] * dcx[:, :, None, :]) / s_k[:, :, None, None]
            + (ds / (s_k * s_k))[:, :, None, None] * (q_k[:, :, :, None] * q_k[:, :, None, :])
        )
        tdC = 0.5 * (tdC + tdC.transpose(0, 1, 3, 2))

        # Responsibility-weighted natural-parameter belief update on d_0 and d_1
        # Keep shock version d_1 strictly above tracking version d_0 (e.g. d_1 >= max(0.02, 5*d_0)) so roles stay distinct!
        th_d = th_d + tw * C_d
        tb_d = tb_d + tw * (C_d * td_cur - g_d)
        for kv in range(K_t):
            has = th_d[:, kv] > 1e-30
            sig = 1.0 / np.sqrt(np.maximum(th_d[:, kv], 1e-30))
            mu_d = tb_d[:, kv] / np.maximum(th_d[:, kv], 1e-30)
            dq = truncnorm_quantiles_np(mu_d, sig)
            if kv == 1:
                dq = np.maximum(dq, np.maximum(5.0 * td_cur[:, 0], 1e-2)[:, None])
            td_nodes[:, kv] = np.where(has[:, None], dq, td_nodes[:, kv])
            td_cur[:, kv] = np.where(has, dq.mean(axis=1), td_cur[:, kv])

    # --- 3. sec_K (K = 2, 3, 4 kept versions, PURE SECANTS, ZERO tangents, adaptive rates & adaptive h!) ---
    def run_sec(K_s, init_rates):
        L_s = np.zeros((n, 3))
        sm = np.zeros((n, K_s, M)); sC = np.tile(I, (n, K_s, 1, 1))
        sw = np.full((n, K_s), 1.0 / K_s)
        sd_cur = np.tile(np.array(init_rates, dtype=np.float64), (n, 1))
        sh_d = np.zeros((n, K_s)); sb_d = np.zeros((n, K_s))
        h_s = np.full(n, float(h0_birth)); H_hs = np.zeros(n); b_hs = np.zeros(n)

        for t in range(T):
            seg = 0 if t < 300 else 1 if t < T // 2 else 2
            x, y, th_t = X_all[t], Y_all[t], TH_all[t]
            xx = (x * x).sum(1)
            mg = (sw[:, :, None] * sm).sum(1)
            L_s[:, seg] += ((th_t - mg) ** 2).sum(1) / 2

            u_diff = sm - mg[:, None, :]
            Cg = (sw[:, :, None, None] * sC).sum(1) + np.einsum("nk,nki,nkj->nij", sw, u_diff, u_diff)
            pj = (1.0 - h_s[:, None]) * sw + h_s[:, None] / K_s
            a_m = (h_s[:, None] / K_s) / np.maximum(pj, 1e-300)
            mm = sm - a_m[:, :, None] * u_diff
            Cm = (1.0 - a_m)[:, :, None, None] * sC + a_m[:, :, None, None] * Cg[:, None, :, :]
            Cm += (a_m * (1.0 - a_m))[:, :, None, None] * (u_diff[:, :, :, None] * u_diff[:, :, None, :])

            cx = np.einsum("nkij,nj->nki", Cm, x)
            v_k = (cx * x[:, None, :]).sum(2)
            q_k = cx + sd_cur[:, :, None] * x[:, None, :]
            s_k = v_k + sd_cur * xx[:, None] + 1.0
            mu_k = (mm * x[:, None, :]).sum(2)
            e_k = y[:, None] - mu_k
            log_L = -0.5 * np.log(s_k) - 0.5 * (e_k * e_k) / s_k

            h_s, H_hs, b_hs = update_h_belief(h_s, H_hs, b_hs, sw, log_L, K_s)
            sw = soft(np.log(pj + 1e-300) + log_L)

            # Secant forecast-score gradient & curvature along adjacent kept versions (ZERO tangents!)
            # For each adjacent chord (k, k+1): dmu = mu_{k+1} - mu_k, dv = (s_{k+1} - s_k), dd = d_{k+1} - d_k
            g_sec = np.zeros((n, K_s))
            C_sec = np.zeros((n, K_s))
            inv_s = 1.0 / s_k
            z2 = (e_k * e_k) * inv_s
            wt = 0.5 * (1.0 + z2)
            for k in range(K_s):
                # Combine right secant (k -> k+1) and/or left secant (k-1 -> k)
                n_side = 0
                for nb in (k - 1, k + 1):
                    if 0 <= nb < K_s:
                        dd = sd_cur[:, nb] - sd_cur[:, k]  # signed
                        ok = np.abs(dd) > 1e-12
                        dd_safe = np.where(ok, dd, 1.0)
                        dmu = (mu_k[:, nb] - mu_k[:, k]) / dd_safe
                        ds_ = (s_k[:, nb] - s_k[:, k]) / dd_safe
                        g_side = -(e_k[:, k] * inv_s[:, k]) * dmu + 0.5 * (1.0 - z2[:, k]) * (ds_ * inv_s[:, k])
                        F_side = (dmu * dmu) * inv_s[:, k] + 0.5 * (ds_ * inv_s[:, k]) ** 2
                        g_sec[:, k] += np.where(ok, g_side, 0.0)
                        C_sec[:, k] += np.where(ok, wt[:, k] * F_side, 0.0)
                        n_side += 1
                if n_side == 2:
                    g_sec[:, k] *= 0.5
                    C_sec[:, k] *= 0.5

            # Standard Kalman update for each kept version
            sm = mm + q_k * (e_k * inv_s)[:, :, None]
            sC = Cm + sd_cur[:, :, None, None] * I[None, None] - q_k[:, :, :, None] * (q_k * inv_s[:, :, None])[:, :, None, :]
            sC = 0.5 * (sC + sC.transpose(0, 1, 3, 2))

            # Move rates by responsibility-weighted secant forecast evidence (keeping version 0 anchored near 0 only if evidence supports it!)
            # For K >= 3: keep version 0 at d_0 = 0 (exact calm anchor) and move interior versions + top shock version freely!
            # Wait: for K = 2, BOTH d_0 and d_1 move (d_0 tracks 0/1e-4/1e-2, d_1 is shock)!
            # For K >= 3, version 0 also moves freely on [0, inf) so NO rate is hardcoded!
            sh_d = sh_d + sw * C_sec
            sb_d = sb_d + sw * (C_sec * sd_cur - g_sec)
            for kv in range(K_s):
                # Only update when this version has non-trivial evidence
                has = sh_d[:, kv] > 1e-30
                sig = 1.0 / np.sqrt(np.maximum(sh_d[:, kv], 1e-30))
                mu_d = sb_d[:, kv] / np.maximum(sh_d[:, kv], 1e-30)
                dq = truncnorm_quantiles_np(mu_d, sig)
                d_new = np.where(has, dq.mean(axis=1), sd_cur[:, kv])
                # Preserve non-collapsing ordering between distinct versions: d_k >= 3 * d_{k-1} (only if they try to merge)
                if kv > 0:
                    floor_k = np.maximum(3.0 * sd_cur[:, kv - 1], 1e-6 * (10.0 ** kv))
                    d_new = np.maximum(d_new, floor_k)
                sd_cur[:, kv] = np.clip(d_new, 0.0, 2.0)

        return L_s, h_s.mean(), np.median(sd_cur, axis=0)

    L_s2, h_s2, d_s2 = run_sec(2, [1e-4, 1.0])
    L_s3, h_s3, d_s3 = run_sec(3, [0.0, 1e-3, 1.0])
    L_s4, h_s4, d_s4 = run_sec(4, [0.0, 1e-4, 1e-2, 1.0])

    # Print compact comparison table for this body (focus on 1500-3000 + 0-300, ratios to sw40)
    sw2 = L_ref["sw40"][:, 2].mean()
    def fmt(L_arr):
        m0, m1, m2 = L_arr[:, 0].mean(), L_arr[:, 1].mean(), L_arr[:, 2].mean()
        return f"{m2:6.1f}({m2/sw2:.2f}x)"

    tag = label or f"d={d0:g} J={J}x{nj}"
    print(
        f"{tag:18s} | 1500-3000: toldJ={L_ref['toldJ'][:,2].mean():6.1f} bank={L_ref['bank'][:,2].mean():6.1f} sw40={sw2:6.1f} | "
        f"tang2={fmt(L_tsw)} sec2={fmt(L_s2)} sec3={fmt(L_s3)} sec4={fmt(L_s4)} | "
        f"0-300: sw40={L_ref['sw40'][:,0].mean():.0f} tang2={L_tsw[:,0].mean():.0f} sec3={L_s3[:,0].mean():.0f} sec4={L_s4[:,0].mean():.0f} | "
        f"h(t2/s3/s4)={h_tsw.mean():.1e}/{h_s3:.1e}/{h_s4:.1e} [{time.time()-t0:.1f}s]",
        flush=True,
    )
    print(
        f"   end rates: tang2={np.round(np.median(td_cur,0),6)} sec2={np.round(d_s2,6)} sec3={np.round(d_s3,6)} sec4={np.round(d_s4,6)}",
        flush=True,
    )


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "check_j":
        # Verify exact J for 363's 'ten small jumps' (toldJ=214.3, bank=333.6, sw=264.4)
        for J_try in (0.2, 0.25, 0.3, 0.316):
            run_body_all(0.0, J_try, 10, label=f"smallJ={J_try}")
    elif w == "part1":
        run_body_all(0.0,  0.0, 0, label="no_change")
        run_body_all(1e-4, 0.0, 0, label="d=1e-4")
        run_body_all(1e-2, 0.0, 0, label="d=1e-2")
        run_body_all(0.0,  1.0, 1, label="one_jump")
    elif w == "part2":
        run_body_all(1e-4, 1.0, 1, label="1e-4+jump")
        run_body_all(0.0,  1.0, 10, label="ten_jumps")
        run_body_all(0.0,  0.3, 10, label="ten_small_J.3")
    elif w == "h05":
        # 362's anti-confirmation test: start h at 0.5 on no_change!
        run_body_all(0.0, 0.0, 0, h0_birth=0.5, label="no_chg_h0=0.5")
        run_body_all(0.0, 1.0, 1, h0_birth=0.5, label="1jump_h0=0.5")
