"""Scoring our direct-l tangent rule (and + Var(d) u_d u_d' covariance term) on 358's exact test bodies
(surprise_write_v1.py: M=20, n=100, T=3000, luck=1 told, full C, d0 in {0, 1e-4, 1e-2}, jump J in {0, 1} at T/2)
against told, bank (exact Bayes over G=19 grid), and one (single merged memory without tangents).

Columns:
  told     : exact filter told true d0 (jump not told)
  bank     : exact Bayes bank of G memories (from surprise_write_v1.py)
  one      : single merged memory with odds over d, no tangents (from surprise_write_v1.py)
  dir_l    : direct-d tangent rule, belief p_t(d) = N_+(mu, h^-1) on [0, inf), gain averaged over Q=5 quantiles
  dir_l+v  : same + Var(d) u_d u_d' added to effective predictive covariance (law of total covariance)

Single-threaded NumPy, seed 1, exact same RNG draw stream as surprise_write_v1.py.
Usage: surprise_direct_l_v1.py d0 J [fine=3] [l0=1.0]"""
import math
import sys
import time
import numpy as np
from scipy.special import erfc, ndtri

Q_NODES = 5
Q_PROBS = np.array([(k + 0.5) / Q_NODES for k in range(Q_NODES)])
INV_SQRT2 = 1.0 / math.sqrt(2.0)


def truncnorm_quantiles_np(mu, sigma, q_probs=Q_PROBS):
    """Exact quantiles of N(mu, sigma^2) truncated to [0, inf) for all z = mu/sigma in (-inf, +inf)."""
    sig = np.maximum(sigma, 1e-30)
    z = mu / sig
    phi_z = 0.5 * erfc(-z * INV_SQRT2)
    phi_mz = 0.5 * erfc(z * INV_SQRT2)
    u = q_probs[None, :]
    p_mid = np.clip(phi_mz[:, None] + u * phi_z[:, None], 1e-15, 1.0 - 1e-15)
    l_mid = np.maximum(mu[:, None] + sig[:, None] * ndtri(p_mid), 0.0)
    l_hi = np.maximum(mu[:, None] + sig[:, None] * ndtri(u), 0.0)
    az = np.maximum(-z, 1.0)
    eff_scale = sig * (1.0 / az - 2.0 / (az ** 3) + 10.0 / (az ** 5))
    l_lo = eff_scale[:, None] * (-np.log(1.0 - u))
    l_q = np.where((z > 6.0)[:, None], l_hi, np.where((z < -6.0)[:, None], l_lo, l_mid))
    return np.maximum(l_q, 0.0)


def run_body(d0, J, fine=3, l0_birth=1.0):
    t0 = time.time()
    M, n, T = 20, 100, 3000
    g = np.random.default_rng(1)
    I = np.eye(M)
    D_grid = np.concatenate([[0.0], 10.0 ** np.linspace(-6, 0, 6 * fine + 1)])
    G = len(D_grid)
    lp0 = np.full(G, -np.log(G))

    th = g.normal(size=(n, M))
    ks = ("told", "bank", "one", "dir_l", "dir_l+v")
    L = {k: np.zeros((n, 3)) for k in ks}

    # Exact bank & one & told from surprise_write_v1.py
    bm = np.zeros((n, G, M))
    bC = np.tile(I, (n, G, 1, 1))
    bl = np.tile(lp0, (n, 1))

    tm = np.zeros((n, M))
    tC = np.tile(I, (n, 1, 1))

    om = np.zeros((n, M))
    oC = np.tile(I, (n, 1, 1))
    ol = np.tile(lp0, (n, 1))

    # Direct-l tangent state: plain (dir_l) and with + Var(d) u_d u_d' (dir_l+v)
    dl_state = {}
    for k in ("dir_l", "dir_l+v"):
        dl_state[k] = {
            "m": np.zeros((n, M)),
            "C": np.tile(I, (n, 1, 1)),
            "u": np.zeros((n, M)),
            "dC": np.zeros((n, M, M)),
            "h": np.zeros(n),
            "b": np.zeros(n),
            "d_cur": np.full(n, float(l0_birth)),
            "d_nodes": np.full((n, Q_NODES), float(l0_birth)),
            "d_var": np.zeros(n),
        }

    def soft(l):
        w = np.exp(l - l.max(1, keepdims=True))
        return w / w.sum(1, keepdims=True)

    o = lambda a, b: a[:, :, None] * b[:, None, :]

    for t in range(T):
        seg = 0 if t < 300 else 1 if t < T // 2 else 2
        m_bank = (soft(bl)[:, :, None] * bm).sum(1)
        L["told"][:, seg] += ((th - tm) ** 2).sum(1) / 2
        L["bank"][:, seg] += ((th - m_bank) ** 2).sum(1) / 2
        L["one"][:, seg] += ((th - om) ** 2).sum(1) / 2
        L["dir_l"][:, seg] += ((th - dl_state["dir_l"]["m"]) ** 2).sum(1) / 2
        L["dir_l+v"][:, seg] += ((th - dl_state["dir_l+v"]["m"]) ** 2).sum(1) / 2

        x = g.normal(size=(n, M))
        y = (x * th).sum(1) + g.normal(size=n)
        xx = (x * x).sum(1)

        # bank (exact)
        c = np.einsum("ngij,nj->ngi", bC, x) + D_grid[None, :, None] * x[:, None, :]
        s = np.einsum("ngi,ni->ng", c, x) + 1.0
        e_b = y[:, None] - np.einsum("ngi,ni->ng", bm, x)
        bl += -0.5 * np.log(s) - e_b ** 2 / (2.0 * s)
        bm += c * (e_b / s)[:, :, None]
        bC += D_grid[None, :, None, None] * I - c[:, :, :, None] * (c / s[:, :, None])[:, :, None, :]

        # told (exact)
        cx = np.einsum("nij,nj->ni", tC, x)
        v = (cx * x).sum(1)
        q = cx + d0 * x
        ss = v + d0 * xx + 1.0
        e_t = y - (tm * x).sum(1)
        tm += q * (e_t / ss)[:, None]
        tC += d0 * I - o(q, q / ss[:, None])

        # one (from surprise_write_v1.py)
        cx = np.einsum("nij,nj->ni", oC, x)
        v = (cx * x).sum(1)
        e_o = y - (om * x).sum(1)
        so = v[:, None] + D_grid[None, :] * xx[:, None] + 1.0
        ol += -0.5 * np.log(so) - e_o[:, None] ** 2 / (2.0 * so)
        wo = soft(ol)
        ddo = (wo * D_grid[None, :]).sum(1)
        a_, b_ = 1.0 / so, D_grid[None, :] / so
        ea, eb = (wo * a_).sum(1), (wo * b_).sum(1)
        om += (e_o * ea)[:, None] * cx + (e_o * eb)[:, None] * x
        A_, B_, Q_ = (wo * a_).sum(1), (wo * b_).sum(1), (wo * b_ * D_grid[None, :]).sum(1)
        caa = (wo * a_ * a_).sum(1) - ea ** 2
        cab = (wo * a_ * b_).sum(1) - ea * eb
        cbb = (wo * b_ * b_).sum(1) - eb ** 2
        p_, q_, r_ = -A_ + (e_o ** 2) * caa, -B_ + (e_o ** 2) * cab, -Q_ + (e_o ** 2) * cbb
        oC += ddo[:, None, None] * I + p_[:, None, None] * o(cx, cx) + q_[:, None, None] * (o(cx, x) + o(x, cx)) + r_[:, None, None] * o(x, x)

        # Direct-l tangent rule (exact full-C tangents, gain averaged over Q=5 quantiles)
        for k in ("dir_l", "dir_l+v"):
            st = dl_state[k]
            m_k, C_k, u_k, dC_k = st["m"], st["C"], st["u"], st["dC"]
            d_nodes = st["d_nodes"]      # (n, Q)
            d_cur = st["d_cur"]          # (n,)
            d_var = st["d_var"]          # (n,)

            cx = np.einsum("nij,nj->ni", C_k, x)   # (n, M)
            v_k = (cx * x).sum(1)                  # (n,)
            e_k = y - (m_k * x).sum(1)             # (n,)

            # Exact direct-d pre-update tangent: C_pre = C_k + d I => dC_pre/dd = dC_k + I
            dcx = np.einsum("nij,nj->ni", dC_k, x) + x  # (n, M) = (dC_k + I) x
            ds = (dcx * x).sum(1)                       # (n,)   = x' (dC_k + I) x
            ju = (u_k * x).sum(1)                       # (n,)

            # Predictive variance at mean d_cur (plus Var(d) * ju^2 for dir_l+v)
            s_base = v_k + d_cur * xx + 1.0
            if k == "dir_l+v":
                s_score = s_base + d_var * (ju * ju)
            else:
                s_score = s_base

            inv_s = 1.0 / s_score
            z2 = (e_k * e_k) * inv_s
            g_d = -(e_k * inv_s) * ju + 0.5 * (1.0 - z2) * (ds * inv_s)
            F_d = (ju * ju) * inv_s + 0.5 * (ds * inv_s) ** 2
            C_d = 0.5 * (1.0 + z2) * F_d

            # Gain averaged over Q=5 belief quantiles of d on [0, inf):
            # K(d) = (cx + d*x) / (v_k + d*xx + 1)
            s_q = v_k[:, None] + d_nodes * xx[:, None] + 1.0  # (n, Q)
            inv_sq = 1.0 / s_q
            ea_q = inv_sq.mean(axis=1)                        # E[1/s(d)]
            eb_q = (d_nodes * inv_sq).mean(axis=1)            # E[d/s(d)]
            K_bar = ea_q[:, None] * cx + eb_q[:, None] * x    # (n, M) = E[K(d)]

            if k == "dir_l+v":
                # Add exact law-of-total-covariance term Var(d) u_d u_d' to the mean Kalman gain:
                # C_eff = C_pre + V_d u u' => K_eff = (C_pre x + V_d ju u) / (1 + x' C_pre x + V_d ju^2)
                # Using belief-averaged base: s_eff = s_base + V_d ju^2, wait: exact Schur update on top of K_bar!
                # K_tot = (q_bar + V_d ju u) / (s_base + V_d ju^2) = (s_base * K_bar + V_d ju u) / (s_base + V_d ju^2)
                s_eff = s_base + d_var * (ju * ju)
                K_mean = (s_base[:, None] * K_bar + (d_var * ju)[:, None] * u_k) / s_eff[:, None]
            else:
                K_mean = K_bar

            # Exact tangent propagation for u = dm/dd and dC = dC/dd (at mean d_cur, matching averaged gain):
            # K = q / s_base where q = cx + d_cur * x
            q_k = cx + d_cur[:, None] * x
            K_pt = q_k / s_base[:, None]
            # dK/dd = (dcx - K_pt * ds) / s_base
            dK = (dcx - K_pt * ds[:, None]) / s_base[:, None]
            u_new = u_k - K_pt * ju[:, None] + dK * e_k[:, None]

            # Covariance update (averaged over Q=5 quantiles, no e^2 Cov K per 359):
            # E[C + d I - (cx + d x)(cx + d x)' / s(d)]
            A_q = ea_q
            B_q = eb_q
            Q_q = (d_nodes * d_nodes * inv_sq).mean(axis=1)
            C_new = (
                C_k + d_cur[:, None, None] * I
                - A_q[:, None, None] * o(cx, cx)
                - B_q[:, None, None] * (o(cx, x) + o(x, cx))
                - Q_q[:, None, None] * o(x, x)
            )
            # Exact dC_new/dd = dC_pre - d(q q' / s)/dd = dC_pre - (dcx q' + q dcx')/s + (ds/s^2) q q'
            dC_new = (
                dC_k + I
                - (o(dcx, q_k) + o(q_k, dcx)) / s_base[:, None, None]
                + (ds / (s_base * s_base))[:, None, None] * o(q_k, q_k)
            )

            st["m"] = m_k + K_mean * e_k[:, None]
            st["C"] = 0.5 * (C_new + C_new.transpose(0, 2, 1))
            st["u"] = u_new
            st["dC"] = 0.5 * (dC_new + dC_new.transpose(0, 2, 1))

            # Pure Bayesian natural-parameter belief update on d in [0, inf)
            st["h"] = st["h"] + C_d
            st["b"] = st["b"] + C_d * d_cur - g_d
            has = st["h"] > 1e-30
            sig = 1.0 / np.sqrt(np.maximum(st["h"], 1e-30))
            mu_d = st["b"] / np.maximum(st["h"], 1e-30)
            dq = truncnorm_quantiles_np(mu_d, sig)
            st["d_nodes"] = np.where(has[:, None], dq, st["d_nodes"])
            st["d_cur"] = np.where(has, dq.mean(axis=1), st["d_cur"])
            st["d_var"] = np.where(has, dq.var(axis=1), 0.0)

        if J and t == T // 2 - 1:
            th = th + J * g.normal(size=(n, M))
        if d0:
            th = th + (d0 ** 0.5) * g.normal(size=(n, M))

    def rate_l(l):
        return (soft(l) * D_grid[None, :]).sum(1).mean()

    segs = ("0-300", "300-1500", "1500-3000")
    seg_str = " | ".join(
        f"{nm} " + "  ".join(f"{k} {L[k][:, i].mean():.1f}" for k in ks)
        for i, nm in enumerate(segs)
    )
    se_dir = (L["dir_l"][:, 2] - L["bank"][:, 2]).std() / math.sqrt(n)
    se_var = (L["dir_l+v"][:, 2] - L["dir_l"][:, 2]).std() / math.sqrt(n)
    print(
        f"d={d0:6.1g} J={J:3.1f} l0={l0_birth:4.0g}: {seg_str} | "
        f"se2(dir-bank)={se_dir:.1f} se2(+v-dir)={se_var:.1f} | "
        f"end rate: bank={rate_l(bl):.1e} one={rate_l(ol):.1e} dir_l={dl_state['dir_l']['d_cur'].mean():.1e} "
        f"dir_l+v={dl_state['dir_l+v']['d_cur'].mean():.1e} [{time.time()-t0:.1f}s]",
        flush=True,
    )


if __name__ == "__main__":
    w = sys.argv[1]
    if w == "suite":
        for d0, J in ((0.0, 0.0), (1e-4, 0.0), (1e-2, 0.0), (0.0, 1.0), (1e-4, 1.0)):
            run_body(d0, J, fine=3, l0_birth=1.0)
    else:
        d0 = float(sys.argv[1])
        J = float(sys.argv[2])
        fine = int(sys.argv[3]) if len(sys.argv) > 3 else 3
        l0 = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
        run_body(d0, J, fine=fine, l0_birth=l0)
