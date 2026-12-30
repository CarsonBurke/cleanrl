"""Diagnostic for why lin_shared:h_u_scram got +23% on NARROW_LAND (whole_agent_v3.py, job 51313):
Decomposes per-life returns into (a) fraction of lives that woke a dormant arm (arm_tries > 0),
(b) mean return on awake lives vs dormant lives (.375), and (c) replaces u_scram with pure i.i.d.
random noise of the same mean/std (zero relation to any life's uncertainty) to verify whether +23%
is pure random deadlock-breaking noise. Single-threaded NumPy, seed 1, ~10s."""
import numpy as np
from whole_agent_v1 import step_354_np, gen_body
from whole_agent_v3 import run_whole_agent_v3


def run_diag():
    X, TH, SAFE, EPS, UR = gen_body(n=100, T=5000, D=3, K_arm=2, d_true=0.015, sd=0.5, rho_x=0.5, k_lo=0.2, k_hi=0.55)
    z0 = run_whole_agent_v3(X, TH, SAFE, EPS, UR, "pay_only")[2]
    zu = run_whole_agent_v3(X, TH, SAFE, EPS, UR, "ucb_best", beta_ucb=0.3)[2]
    gap = (zu - z0).mean()

    for fm in ("h_u", "h_u_scram"):
        _, _, pT, tsub, _, _ = run_whole_agent_v3(X, TH, SAFE, EPS, UR, fm, arch="lin_shared")
        awake = pT > 0.40
        dormant = ~awake
        print(
            f"lin_shared:{fm:9s} | mean={pT.mean():.4f} (gap={(pT-z0).mean()/gap:+.2f}) sub={tsub:.3f} | "
            f"awake={awake.sum():3d}/100 (mean={pT[awake].mean() if awake.any() else 0:.4f}) | "
            f"dormant={dormant.sum():3d}/100 (mean={pT[dormant].mean() if dormant.any() else 0:.4f})",
            flush=True,
        )

    # Pure i.i.d. noise control: replace u with N(0.5, 0.3^2) noise independent of everything!
    rng = np.random.default_rng(7)
    T, n, D = X.shape
    K_arm, K = 2, 3
    N = np.arange(n)
    I_D, I_2 = np.eye(D), np.eye(2)
    m_arm = np.zeros((n, K_arm, D))
    C_arm = np.broadcast_to(I_D, (n, K_arm, D, D)).copy()
    u_d = np.zeros_like(m_arm); u_s = np.zeros_like(m_arm)
    dC_d = np.zeros_like(C_arm); dC_s = np.zeros_like(C_arm)
    psi = np.zeros((n, 2)); H_data = np.zeros((n, 2, 2))
    F, db, dz = 5, 2, 3
    A_h = np.zeros((n, 1 + F, 1 + F)); A_h[:, 1:, 1:] = np.eye(F); b_h = np.zeros((n, 1 + F)); w_h = np.zeros((n, F))
    X_sh = np.broadcast_to(np.eye(dz), (n, 2, dz, dz)).copy(); Y_sh = np.zeros((n, 2, dz, db)); B_sh_diff = np.zeros((n, dz, db))
    arm_idx = np.array([[1, 3], [2, 4]])
    tot_pay = np.zeros(n); try_sub = np.zeros(n)

    def mk(k_s, mx):
        u_iid = np.abs(0.5 + 0.3 * rng.normal(size=(n, K_arm)))
        f = np.concatenate([k_s[:, None], mx, u_iid], axis=1)
        b = np.stack([mx, u_iid], axis=2)
        z = np.concatenate([np.ones((n, K_arm, 1)), b], axis=2)
        return f, b, z

    x_cur, k_cur = X[0], SAFE[0]
    mx_cur = np.einsum("nkd,nd->nk", m_arm, x_cur)
    f_cur, b_cur, z_cur = mk(k_cur, mx_cur)
    for t in range(T):
        rhat = np.concatenate([k_cur[:, None], mx_cur], axis=1)
        if t < 2:
            act = rhat.argmax(axis=1)
        else:
            db_diff = np.einsum("nkz,nzb->nkb", z_cur, B_sh_diff)
            dh = np.concatenate([np.zeros((n, 1)), (db_diff * w_h[:, arm_idx]).sum(2)], axis=1)
            act = (rhat + dh).argmax(axis=1)
        if t >= T // 2:
            try_sub += (rhat[N, act] < rhat.max(axis=1) - 1e-12)
        true_all = np.concatenate([k_cur[:, None], np.einsum("nkd,nd->nk", TH[t], x_cur)], axis=1)
        mu_p = true_all[N, act]; is_arm = act > 0; obs_p = mu_p + is_arm * EPS[t]; tot_pay += mu_p
        d_c, s2_c = np.exp(psi[:, 0]), np.exp(psi[:, 1])
        gp_s = np.zeros((n, 2)); Cp_s = np.zeros((n, 2, 2))
        for ka in range(K_arm):
            ch = act == (ka + 1)
            if np.any(ch):
                m_u, C_u, ud_u, us_u, dCd_u, dCs_u, gp, Cp = step_354_np(
                    m_arm[:, ka], C_arm[:, ka], u_d[:, ka], u_s[:, ka], dC_d[:, ka], dC_s[:, ka], x_cur, obs_p, d_c, s2_c
                )
                m_arm[:, ka] = np.where(ch[:, None], m_u, m_arm[:, ka])
                C_arm[:, ka] = np.where(ch[:, None, None], C_u, C_arm[:, ka] + d_c[:, None, None] * I_D[None])
                u_d[:, ka] = np.where(ch[:, None], ud_u, u_d[:, ka]); u_s[:, ka] = np.where(ch[:, None], us_u, u_s[:, ka])
                dC_d[:, ka] = np.where(ch[:, None, None], dCd_u, dC_d[:, ka] + d_c[:, None, None] * I_D[None])
                dC_s[:, ka] = np.where(ch[:, None, None], dCs_u, dC_s[:, ka])
                if t >= 1:
                    gp_s += np.where(ch[:, None], gp, 0.0); Cp_s += np.where(ch[:, None, None], Cp, 0.0)
            else:
                C_arm[:, ka] += d_c[:, None, None] * I_D[None]; dC_d[:, ka] += d_c[:, None, None] * I_D[None]
        if t >= 1 and np.any(is_arm):
            H_data += Cp_s; dp = np.linalg.solve(I_2[None] + H_data, gp_s[..., None])[..., 0]
            pn = np.clip(psi - dp, -30, 30); j = np.exp(0.25 * ((pn[:, 0] - psi[:, 0]) - (pn[:, 1] - psi[:, 1])))
            H_data[:, 0, 0] *= j * j; H_data[:, 0, 1] *= j; H_data[:, 1, 0] *= j; psi = pn
        if t + 1 < T:
            x_n, k_n = X[t + 1], SAFE[t + 1]; mx_n = np.einsum("nkd,nd->nk", m_arm, x_n)
            f_n, b_n, z_n = mk(k_n, mx_n)
            one = np.concatenate([np.ones((n, 1)), f_cur], axis=1); df = f_n - f_cur
            A_h += one[:, :, None] * np.concatenate([np.ones((n, 1)), -df], axis=1)[:, None, :]
            b_h += one * obs_p[:, None]
            for ka in range(K_arm):
                m1 = (act == (ka + 1)).astype(float); m0 = 1.0 - m1
                zk, dbk = z_cur[:, ka], b_n[:, ka] - b_cur[:, ka]
                zz = zk[:, :, None] * zk[:, None, :]; zy = zk[:, :, None] * dbk[:, None, :]
                X_sh[:, 1] += m1[:, None, None] * zz; Y_sh[:, 1] += m1[:, None, None] * zy
                X_sh[:, 0] += m0[:, None, None] * zz; Y_sh[:, 0] += m0[:, None, None] * zy
            if t >= 1 and (t < 150 or t % 10 == 0):
                w_h = np.linalg.solve(A_h, b_h[..., None])[..., 0][:, 1:]
                B_sh = np.linalg.solve(X_sh, Y_sh); B_sh_diff = B_sh[:, 1] - B_sh[:, 0]
            x_cur, k_cur, mx_cur, f_cur, b_cur, z_cur = x_n, k_n, mx_n, f_n, b_n, z_n

    pT = tot_pay / T; awake = pT > 0.40; dormant = ~awake
    print(
        f"lin_shared:u_iid     | mean={pT.mean():.4f} (gap={(pT-z0).mean()/gap:+.2f}) sub={(try_sub/(T-T//2)).mean():.3f} | "
        f"awake={awake.sum():3d}/100 (mean={pT[awake].mean() if awake.any() else 0:.4f}) | "
        f"dormant={dormant.sum():3d}/100 (mean={pT[dormant].mean() if dormant.any() else 0:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    run_diag()
