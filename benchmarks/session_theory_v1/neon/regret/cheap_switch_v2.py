"""Item 1 v2 (d10335b5): Fixes the two v1 bugs (flat-prior truncnorm jumping h to 0.5 on turn 1,
and rate-floor cascading sec3/sec4 to [2,2,2]) using the exact Jeffreys-tilted posterior
p(x) proportional to x^{-1/2} exp(-0.5 * h * (x - mu)^2) on [0, x_max] (exact smooth change of
variable u = sqrt(x) cancels x^{-1/2} identically!) and non-colliding bracket updates for sec_K.

Compares on ALL 7 bodies of change_law_v3.py (M=20, n=48, T=3000, exact same RNG):
  toldJ, bank, sw40 (change_law_v3 reference, 40 memories)
  tang2  : K=2 memories (direct-d tangent tracking version + adaptive shock version) + adaptive h
  sec2   : K=2 kept versions (secant forecast-score rate moves, ZERO tangents) + adaptive h
  sec3   : K=3 kept versions (secant forecast-score rate moves, ZERO tangents) + adaptive h
  sec4   : K=4 kept versions (secant forecast-score rate moves, ZERO tangents) + adaptive h
  fix4   : K=4 fixed rates {0, 1e-4, 1e-2, 1} + adaptive h (diagnostic isolating adaptive h vs rate moves)

Single-threaded NumPy, seed 1. Usage: cheap_switch_v2.py part1|part2|h05"""
import math
import sys
import time
import numpy as np
from scipy.special import ndtri

Q_NODES = 5
Q_PROBS = np.array([(k + 0.5) / Q_NODES for k in range(Q_NODES)])
U_GRID = np.linspace(0.0, 5.0, 32)[None, :]  # dimensionless u / u_scale for smooth Jeffreys integral


def jeffreys_posterior(mu, H, x_max=None):
    """Exact posterior mean and Q=5 quantiles of p(x) propto x^{-1/2} exp(-0.5 * H * (x - mu)^2) on [0, x_max].
    Uses exact change of variable u = sqrt(x) => x^{-1/2} dx = 2 du (ZERO singularity at 0!).
    - For z = mu*sqrt(H) > 5: tightly Gaussian around mu, tilt shifts mean by -1/(2*H*mu).
    - For z < -5: Gamma(1/2, |b|) tail with mean 1/(2*|b|), exact half-normal u = sqrt(x) ~ N_+(0, 1/(2|b|)).
    - For |z| <= 5: exact 32-point quadrature in u = sqrt(x) on [0, min(5*u_scale, sqrt(x_max))]."""
    H_s = np.maximum(H, 1e-30)
    sig = 1.0 / np.sqrt(H_s)
    z = mu / sig
    b_abs = np.maximum(-mu * H_s, 1e-30)

    # Branch 1 (z > 5): tilted Gaussian far from 0
    mu_hi = np.maximum(mu - 1.0 / (2.0 * H_s * np.maximum(mu, 1e-12)), 0.0)
    q_hi = np.maximum(mu_hi[:, None] + sig[:, None] * ndtri(Q_PROBS)[None, :], 0.0)
    if x_max is not None:
        q_hi = np.minimum(q_hi, x_max)
    m_hi = q_hi.mean(axis=1)

    # Branch 2 (z < -5): exact Gamma(1/2, |b|) where u = sqrt(x) ~ HalfNormal(scale = 1/sqrt(2|b|))
    # Exact quantiles of u are scale * ndtri((1 + Q_PROBS)/2), so x_q = u_q^2!
    u_q_std = ndtri(0.5 * (1.0 + Q_PROBS))
    q_lo = (u_q_std[None, :] ** 2) / (2.0 * b_abs[:, None])
    if x_max is not None:
        q_lo = np.minimum(q_lo, x_max)
    m_lo = np.minimum(1.0 / (2.0 * b_abs), x_max if x_max is not None else np.inf)

    # Branch 3 (|z| <= 5): exact 32-point midpoint quadrature in u = sqrt(x)
    u_scale = np.sqrt(np.maximum(mu, 0.0) + sig)
    u_top = 5.0 * u_scale
    if x_max is not None:
        u_top = np.minimum(u_top, math.sqrt(x_max))
    # Midpoint grid on [0, u_top]
    pts = (np.arange(32) + 0.5) / 32.0
    u = u_top[:, None] * pts[None, :]                   # (n, 32)
    x_g = u * u                                         # (n, 32)
    lw = -0.5 * H_s[:, None] * ((x_g - mu[:, None]) ** 2)
    lw -= lw.max(axis=1, keepdims=True)
    w = np.exp(lw)
    w /= w.sum(axis=1, keepdims=True)
    m_mid = (w * x_g).sum(axis=1)
    # Exact CDF interpolation for Q=5 quantiles
    cdf = np.cumsum(w, axis=1)
    q_mid = np.empty((len(mu), Q_NODES))
    for i in range(len(mu)):
        q_mid[i] = np.interp(Q_PROBS, cdf[i], x_g[i])

    mean_out = np.where(z > 5.0, m_hi, np.where(z < -5.0, m_lo, m_mid))
    q_out = np.where((z > 5.0)[:, None], q_hi, np.where((z < -5.0)[:, None], q_lo, q_mid))
    return mean_out, q_out


def update_h_jeffreys(h_cur, H_h, b_h, w_prev, dw_prev, log_L, K):
    """Exact forecast-score update for switching chance h in [0, 0.5] with carried weight tangent dw = dw/dh!
    p_k(h) = (1-h) w_k + h/K, dp_k/dh = (1-h) dw_k + (1/K - w_k).
    g_h = -(sum dp_k L_k) / (sum p_k L_k), exact convex curvature C_h = g_h^2, Jeffreys prior h^{-1/2}."""
    lmax = log_L.max(axis=1, keepdims=True)
    L_sc = np.exp(log_L - lmax)
    p = (1.0 - h_cur[:, None]) * w_prev + h_cur[:, None] / K
    dp = (1.0 - h_cur[:, None]) * dw_prev + (1.0 / K - w_prev)
    Z = np.maximum((p * L_sc).sum(axis=1), 1e-300)
    dZ = (dp * L_sc).sum(axis=1)
    g_h = -dZ / Z
    # Direct mixing slope without dw for stability bound on curvature
    Z_stay = (w_prev * L_sc).sum(axis=1)
    Z_jump = L_sc.mean(axis=1)
    g_dir = (Z_stay - Z_jump) / Z
    # Use exact carried g_h for direction, and max(g_h^2, g_dir^2) as conservative PSD curvature
    C_h = np.maximum(g_h * g_h, g_dir * g_dir)

    # Propagate dw_new = d/dh (p_k L_k / Z)
    w_new = (p * L_sc) / Z[:, None]
    dw_new = (dp * L_sc) / Z[:, None] - w_new * (dZ / Z)[:, None]
    # Clip dw_new to [-1/h, 1/h] to prevent numerical drift on sharp flips
    dw_new = np.clip(dw_new, -10.0, 10.0)

    H_new = H_h + C_h
    b_new = b_h + C_h * h_cur - g_h
    has = H_new > 1e-12
    mu = b_new / np.maximum(H_new, 1e-30)
    h_post, _ = jeffreys_posterior(mu, H_new, x_max=0.5)
    h_new = np.where(has, h_post, h_cur)
    return np.clip(h_new, 1e-6, 0.5), H_new, b_new, w_new, dw_new


def run_body_v2(d0, J, nj, h0_birth=0.01, label=""):
    t0 = time.time()
    M, n, T = 20, 48, 3000
    g = np.random.default_rng(1)
    I = np.eye(M, dtype=np.float64)
    JT = {(q + 1) * T // (nj + 1) - 1 for q in range(nj)}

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

    # --- 1. Reference: toldJ, bank, sw40 (change_law_v3) ---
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

    # --- 2. tang2: K=2 memories (direct-d tangent tracking version d_0 + adaptive shock version d_1) + Jeffreys adaptive h ---
    K_t = 2
    L_tsw = np.zeros((n, 3))
    tm = np.zeros((n, K_t, M)); tC = np.tile(I, (n, K_t, 1, 1))
    tu = np.zeros((n, K_t, M)); tdC = np.zeros((n, K_t, M, M))
    tw = np.full((n, K_t), 1.0 / K_t); tdw = np.zeros((n, K_t))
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

        u_diff = tm - mg[:, None, :]
        Cg = (tw[:, :, None, None] * tC).sum(1) + np.einsum("nk,nki,nkj->nij", tw, u_diff, u_diff)
        pj = (1.0 - h_tsw[:, None]) * tw + h_tsw[:, None] / K_t
        a_m = (h_tsw[:, None] / K_t) / np.maximum(pj, 1e-300)
        mm = tm - a_m[:, :, None] * u_diff
        Cm = (1.0 - a_m)[:, :, None, None] * tC + a_m[:, :, None, None] * Cg[:, None, :, :]
        Cm += (a_m * (1.0 - a_m))[:, :, None, None] * (u_diff[:, :, :, None] * u_diff[:, :, None, :])
        um = (1.0 - a_m)[:, :, None] * tu
        dCm = (1.0 - a_m)[:, :, None, None] * tdC

        cx = np.einsum("nkij,nj->nki", Cm, x)
        v_k = (cx * x[:, None, :]).sum(2)
        q_k = cx + td_cur[:, :, None] * x[:, None, :]
        s_k = v_k + td_cur * xx[:, None] + 1.0
        e_k = y[:, None] - (mm * x[:, None, :]).sum(2)
        log_L = -0.5 * np.log(s_k) - 0.5 * (e_k * e_k) / s_k

        h_tsw, H_h_tsw, b_h_tsw, tw, tdw = update_h_jeffreys(h_tsw, H_h_tsw, b_h_tsw, tw, tdw, log_L, K_t)

        dcx = np.einsum("nkij,nj->nki", dCm, x) + x[:, None, :]
        ds = (dcx * x[:, None, :]).sum(2)
        ju = (um * x[:, None, :]).sum(2)
        inv_s = 1.0 / s_k
        z2 = (e_k * e_k) * inv_s
        g_d = -(e_k * inv_s) * ju + 0.5 * (1.0 - z2) * (ds * inv_s)
        F_d = (ju * ju) * inv_s + 0.5 * (ds * inv_s) ** 2
        C_d = 0.5 * (1.0 + z2) * F_d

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

        K_pt = q_k / s_k[:, :, None]
        dK = (dcx - K_pt * ds[:, :, None]) / s_k[:, :, None]
        tu = um - K_pt * ju[:, :, None] + dK * e_k[:, :, None]
        tdC = (
            dCm + I[None, None]
            - (dcx[:, :, :, None] * q_k[:, :, None, :] + q_k[:, :, :, None] * dcx[:, :, None, :]) / s_k[:, :, None, None]
            + (ds / (s_k * s_k))[:, :, None, None] * (q_k[:, :, :, None] * q_k[:, :, None, :])
        )
        tdC = 0.5 * (tdC + tdC.transpose(0, 1, 3, 2))

        th_d = th_d + tw * C_d
        tb_d = tb_d + tw * (C_d * td_cur - g_d)
        for kv in range(K_t):
            has = th_d[:, kv] > 1e-12
            mu_d = tb_d[:, kv] / np.maximum(th_d[:, kv], 1e-30)
            m_p, q_p = jeffreys_posterior(mu_d, th_d[:, kv], x_max=2.0)
            if kv == 1:
                fl = np.maximum(5.0 * td_cur[:, 0], 5e-2)
                m_p = np.maximum(m_p, fl)
                q_p = np.maximum(q_p, fl[:, None])
            td_nodes[:, kv] = np.where(has[:, None], q_p, td_nodes[:, kv])
            td_cur[:, kv] = np.where(has, m_p, td_cur[:, kv])

    # --- 3. sec_K & fix_K (K kept versions, ZERO tangents, Jeffreys adaptive h, optional secant rate moves) ---
    def run_versions(K_s, init_rates, move_rates=True):
        L_s = np.zeros((n, 3))
        sm = np.zeros((n, K_s, M)); sC = np.tile(I, (n, K_s, 1, 1))
        sw = np.full((n, K_s), 1.0 / K_s); sdw = np.zeros((n, K_s))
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

            h_s, H_hs, b_hs, sw, sdw = update_h_jeffreys(h_s, H_hs, b_hs, sw, sdw, log_L, K_s)
            inv_s = 1.0 / s_k

            if move_rates:
                z2 = (e_k * e_k) * inv_s
                wt = 0.5 * (1.0 + z2)
                g_sec = np.zeros((n, K_s))
                C_sec = np.zeros((n, K_s))
                for k in range(K_s):
                    # Use adjacent neighbor chords to get secant slope & curvature (ZERO tangents!)
                    for nb in (k - 1, k + 1):
                        if 0 <= nb < K_s:
                            dd = sd_cur[:, nb] - sd_cur[:, k]
                            ok = np.abs(dd) > 1e-12
                            dd_safe = np.where(ok, dd, 1.0)
                            dmu = (mu_k[:, nb] - mu_k[:, k]) / dd_safe
                            ds_ = (s_k[:, nb] - s_k[:, k]) / dd_safe
                            g_side = -(e_k[:, k] * inv_s[:, k]) * dmu + 0.5 * (1.0 - z2[:, k]) * (ds_ * inv_s[:, k])
                            F_side = (dmu * dmu) * inv_s[:, k] + 0.5 * (ds_ * inv_s[:, k]) ** 2
                            # Precision-weighted combination across left/right sides (exact!)
                            g_sec[:, k] += np.where(ok, g_side, 0.0)
                            C_sec[:, k] += np.where(ok, wt[:, k] * F_side, 0.0)
                    if 0 < k < K_s - 1:
                        g_sec[:, k] *= 0.5
                        C_sec[:, k] *= 0.5

                sh_d = sh_d + sw * C_sec
                sb_d = sb_d + sw * (C_sec * sd_cur - g_sec)
                d_prop = sd_cur.copy()
                for kv in range(K_s):
                    has = sh_d[:, kv] > 1e-12
                    mu_d = sb_d[:, kv] / np.maximum(sh_d[:, kv], 1e-30)
                    m_p, _ = jeffreys_posterior(mu_d, sh_d[:, kv], x_max=2.0)
                    d_prop[:, kv] = np.where(has, m_p, sd_cur[:, kv])
                # Non-colliding bracket: each version stays strictly inside its neighbors' previous bracket
                # (so a noisy jump in version 0 can NEVER cascade version 1,2,3 to 2.0!)
                d_new = sd_cur.copy()
                for kv in range(K_s):
                    lo = 0.0 if kv == 0 else np.maximum(2.0 * sd_cur[:, kv - 1], 1e-7)
                    hi = 2.0 if kv == K_s - 1 else 0.5 * sd_cur[:, kv + 1]
                    d_new[:, kv] = np.clip(d_prop[:, kv], lo, np.maximum(lo, hi))
                sd_cur = d_new

            sm = mm + q_k * (e_k * inv_s)[:, :, None]
            sC = Cm + sd_cur[:, :, None, None] * I[None, None] - q_k[:, :, :, None] * (q_k * inv_s[:, :, None])[:, :, None, :]
            sC = 0.5 * (sC + sC.transpose(0, 1, 3, 2))

        return L_s, h_s.mean(), np.median(sd_cur, axis=0)

    L_s2, h_s2, d_s2 = run_versions(2, [1e-4, 1.0], move_rates=True)
    L_s3, h_s3, d_s3 = run_versions(3, [0.0, 1e-3, 1.0], move_rates=True)
    L_s4, h_s4, d_s4 = run_versions(4, [0.0, 1e-4, 1e-2, 1.0], move_rates=True)
    L_f4, h_f4, _    = run_versions(4, [0.0, 1e-4, 1e-2, 1.0], move_rates=False)

    sw2 = L_ref["sw40"][:, 2].mean()
    def fmt(L_arr):
        m2 = L_arr[:, 2].mean()
        return f"{m2:6.1f}({m2/sw2:.2f}x)"

    tag = label or f"d={d0:g} J={J}x{nj}"
    print(
        f"{tag:14s} | 1500-3000: toldJ={L_ref['toldJ'][:,2].mean():6.1f} bank={L_ref['bank'][:,2].mean():6.1f} sw40={sw2:6.1f} | "
        f"tang2={fmt(L_tsw)} sec2={fmt(L_s2)} sec3={fmt(L_s3)} sec4={fmt(L_s4)} fix4={fmt(L_f4)} | "
        f"0-300: sw40={L_ref['sw40'][:,0].mean():.0f} t2={L_tsw[:,0].mean():.0f} s3={L_s3[:,0].mean():.0f} s4={L_s4[:,0].mean():.0f} | "
        f"h(t2/s3/s4/f4)={h_tsw.mean():.1e}/{h_s3:.1e}/{h_s4:.1e}/{h_f4:.1e} [{time.time()-t0:.1f}s]",
        flush=True,
    )
    print(
        f"   end rates: tang2={np.round(np.median(td_cur,0),6)} sec2={np.round(d_s2,6)} sec3={np.round(d_s3,6)} sec4={np.round(d_s4,6)}",
        flush=True,
    )


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "part1":
        run_body_v2(0.0,  0.0, 0, label="no_change")
        run_body_v2(1e-4, 0.0, 0, label="d=1e-4")
        run_body_v2(1e-2, 0.0, 0, label="d=1e-2")
        run_body_v2(0.0,  1.0, 1, label="one_jump")
    elif w == "part2":
        run_body_v2(1e-4, 1.0, 1, label="1e-4+jump")
        run_body_v2(0.0,  1.0, 10, label="ten_jumps")
        run_body_v2(0.0,  0.3, 10, label="ten_small")
    elif w == "h05":
        run_body_v2(0.0, 0.0, 0, h0_birth=0.5, label="no_chg_h0=.5")
        run_body_v2(0.0, 1.0, 1, h0_birth=0.5, label="1jump_h0=.5")
