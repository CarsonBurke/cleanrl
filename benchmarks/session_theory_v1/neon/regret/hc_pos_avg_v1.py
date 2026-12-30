"""Astra's Positive Averaging Read arm (32bce578; PositiveRead.lean, NOTES_RULE (184)-(191))
+ Signed-arm whitened feedback diagnostics on the exact same frozen 100k HalfCheetah-v4 rows.

Transform (recorded explicitly, no uniqueness claimed):
  Raw psi(o, a) = [arcsinh(o) (17), a (6), tanh(W_o arcsinh(o) + W_a a + b) (d - 23)]  (exact PlaceholderQFeatures)
  b(o, a)       = softmax(psi(o, a))  (nonnegative unit-sum shares, NO added temperature/scale!)

Solve (zero ridge; constant gauge u_0 = 0):
  n = X' 1,  D = diag(n)^{-1} X',  r_D = D r,  K = D Y
  rho 1 + u = r_D + K u  (u_0 = 0),  Q(o, a) = b(o, a)' u.

Reports:
  - Positive arm: lambda = sum_i min_j D_{ji}, tau(DY) = max pairwise TV of rows of DY,
    mean mapping bias price E_i[Var_{j~b_i}(u_j)], min_sigma(M_pos), span(u), span(Q), rho,
    exact 100k-row Bellman residual, and 5-episode frozen greedy rollouts (direct Q, learnt K=1, true 1-step body).
  - Signed arm (centered X_c, Y_c separately, A_c = X_c' X_c + lambda0 I):
    measured feedback norm ||A_c^{-1/2} X_c' Y_c A_c^{-1/2}||_2 and sigma_min(I - whitened).
"""
from dataclasses import dataclass
import math
import sys
import time
import gymnasium as gym
import numpy as np
import torch
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

sys.path.insert(0, "benchmarks/session_theory_v1/neon/regret")
from hc_act_v1 import (
    DEV, F32, F64,
    PlaceholderQFeatures, build_deterministic_starts_flat, make_fact_input,
    solve_best_action_Q,
)
from hc_frozen_worth_v1 import DATA_PATH, BEL_PATH, fmt_ret, true_step_from_state


@dataclass
class Args:
    dim: int = 128
    n_pi: int = 20
    n_eval_eps: int = 5
    lambda0: float = 1.0
    seed: int = 1
    varq_only: bool = False     # fast exact Var(Q), Cov(Q,e), span(Q_greedy) audit (no rollouts/signed SVD)


@torch.no_grad()
def softmax_val_and_grad_a(
    u_obs: torch.Tensor,     # (E, M, 17) precomputed arcsinh(o)
    zu: torch.Tensor,        # (E, M, n_rf) precomputed u_obs @ W_o.T + b
    a: torch.Tensor,         # (E, M, S, 6) candidate actions
    u_val: torch.Tensor,     # (E, d) content values u
    feats_q: PlaceholderQFeatures,
):
    """Exact Q(o, a) = softmax(psi(o, a))' u_val and exact dQ/da differentiating through softmax!"""
    E, M, S, _ = a.shape
    z = zu[:, :, None, :] + torch.matmul(a, feats_q.W_a.T)             # (E, M, S, n_rf)
    th = torch.tanh(z)
    u_exp = u_obs[:, :, None, :].expand(E, M, S, 17)
    psi = torch.cat([u_exp, a, th], dim=-1)                            # (E, M, S, d)
    b = torch.softmax(psi, dim=-1)                                     # (E, M, S, d)
    uv = u_val[:, None, None, :]                                       # (E, 1, 1, d)
    Q = (b * uv).sum(dim=-1)                                           # (E, M, S)
    # Exact softmax Jacobian: dQ/dpsi = b * (u_val - Q)
    dQ_dpsi = b * (uv - Q[..., None])                                  # (E, M, S, d)
    dQ_da_lin = dQ_dpsi[..., 17:23]                                    # (E, M, S, 6)
    dQ_dth = dQ_dpsi[..., 23:] * (1.0 - th * th)                       # (E, M, S, n_rf)
    dQ_da = dQ_da_lin + torch.matmul(dQ_dth, feats_q.W_a)              # (E, M, S, 6)
    return Q, dQ_da


@torch.no_grad()
def solve_best_action_pos(
    o: torch.Tensor,         # (E, M, 17) F32
    a_hint: torch.Tensor,    # (E, M, 6) F32
    u_val: torch.Tensor,     # (E, d) F32
    feats_q: PlaceholderQFeatures,
    n_starts: int,
    n_steps: int,
    base_starts: torch.Tensor,
):
    """Batched deterministic multi-start projected BB/backtracking ascent on Q = softmax(psi)' u."""
    E, M, _ = o.shape
    u_obs = torch.asinh(o)
    zu = torch.matmul(u_obs, feats_q.W_o.T) + feats_q.b
    a = base_starts[None, None, :, :].expand(E, M, n_starts, 6).clone()
    if n_starts >= 2:
        a[:, :, 1, :] = a_hint
    Q, g = softmax_val_and_grad_a(u_obs, zu, a, u_val, feats_q)
    gn = g.abs().amax(dim=-1).clamp(min=1e-6)
    alpha = 0.5 / gn

    for _ in range(n_steps):
        a_cand = (a + alpha[..., None] * g).clamp(-1.0, 1.0)
        Q_c, g_c = softmax_val_and_grad_a(u_obs, zu, a_cand, u_val, feats_q)
        imp = Q_c > Q
        da = a_cand - a
        dg = g_c - g
        da2 = (da * da).sum(dim=-1)
        dadg = -(da * dg).sum(dim=-1)
        bb = torch.where(dadg > 1e-12, da2 / dadg.clamp(min=1e-12), alpha * 1.5)
        bb = bb.clamp(min=1e-5, max=1e3)
        alpha = torch.where(imp, bb, alpha * 0.25)
        a = torch.where(imp[..., None], a_cand, a)
        Q = torch.where(imp, Q_c, Q)
        g = torch.where(imp[..., None], g_c, g)

    best_idx = Q.argmax(dim=2)
    a_best = a.gather(2, best_idx[:, :, None, None].expand(E, M, 1, 6))[:, :, 0, :]
    Q_best = Q.gather(2, best_idx[:, :, None])[:, :, 0]
    return a_best, Q_best


@torch.no_grad()
def dobrushin_tau(K: torch.Tensor) -> float:
    """Exact tau(K) = max_{j,k} 0.5 * ||K[j] - K[k]||_1 for row-stochastic K (d, d) on GPU."""
    d = K.shape[0]
    K32 = K.to(device=DEV, dtype=F32)
    # Chunked pairwise L1 to fit easily in VRAM even at d=2048!
    blk = 128
    max_tv = 0.0
    for j0 in range(0, d, blk):
        j1 = min(d, j0 + blk)
        # (j1-j0, d, d) can be 128*2048*2048*4 = 2GB -> chunk k too!
        for k0 in range(j0, d, blk):
            k1 = min(d, k0 + blk)
            diff = (K32[j0:j1, None, :] - K32[None, k0:k1, :]).abs().sum(dim=-1) * 0.5
            mv = float(diff.max().item())
            if mv > max_tv:
                max_tv = mv
    return max_tv


@torch.no_grad()
def eval_pos_learnt(n_eps: int, bel_ckpt: dict, u_val32: torch.Tensor, feats_q: PlaceholderQFeatures, mode_act: str):
    E = n_eps
    envs = make_mujoco_vector_env("HalfCheetah-v4", E, num_threads=2)
    obs_np, _ = envs.reset(seed=[101 + i for i in range(E)])
    o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
    a_prev = torch.zeros(E, 6, device=DEV, dtype=F32)
    m_e = bel_ckpt["m"][:E].to(DEV)
    s_e = torch.sqrt(bel_ckpt["v_obs"][:E].to(DEV)).to(F32)
    bs14 = build_deterministic_starts_flat(14)
    bs8 = build_deterministic_starts_flat(8)
    rng = np.random.default_rng(777)
    probe_base = np.vstack([np.zeros((1, 6), np.float32), np.eye(6, dtype=np.float32), -np.eye(6, dtype=np.float32)])
    probe_t = torch.as_tensor(probe_base, device=DEV, dtype=F32)

    ret = np.zeros(E, dtype=np.float64)
    bnd = 0.0
    acts_rec = np.empty((1000, E, 6), dtype=np.float32)
    for t in range(1000):
        if mode_act == "pos_direct":
            ab, _ = solve_best_action_pos(o_cur[:, None, :], a_prev[:, None, :], u_val32.expand(E, -1), feats_q, 14, 10, bs14)
            a_t = ab[:, 0, :]
        else:
            ra = torch.as_tensor(rng.uniform(-1.0, 1.0, size=(E, 64, 6)).astype(np.float32), device=DEV, dtype=F32)
            cands = torch.cat([a_prev[:, None, :], probe_t[None].expand(E, 13, 6), ra], dim=1)
            S = cands.shape[1]
            o_exp = o_cur[:, None, :].expand(E, S, 17)
            x = make_fact_input(o_exp, cands, "arcsinh")
            W0 = m_e[:, :18 * 24].view(E, 18, 24)
            W1 = m_e[:, 18 * 24:18 * 24 + 64 * 24].view(E, 64, 24)
            W2 = m_e[:, 18 * 24 + 64 * 24:].view(E, 18, 64)
            y = (torch.bmm(x, W0.transpose(1, 2)) + torch.bmm(torch.tanh(torch.bmm(x, W1.transpose(1, 2))), W2.transpose(1, 2)) / 8.0) * s_e[:, None, :]
            o_hat_n = o_exp + y[:, :, :17]
            r_hat = y[:, :, 17]
            _, v_hat = solve_best_action_pos(o_hat_n, cands, u_val32.expand(E, -1), feats_q, 8, 5, bs8)
            bk = (r_hat + v_hat).argmax(dim=1)
            a_t = cands[torch.arange(E, device=DEV), bk]
        a_np = a_t.cpu().numpy()
        acts_rec[t] = a_np
        bnd += float((np.abs(a_np) > 0.99).mean())
        obs_np, rew_np, _, _, _ = envs.step(a_np)
        ret += rew_np
        o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
        a_prev = a_t
    envs.close()
    return ret, bnd / 1000.0, float(acts_rec.std(axis=0).mean())


@torch.no_grad()
def eval_pos_true(n_eps: int, u_val32: torch.Tensor, feats_q: PlaceholderQFeatures):
    raw_env = gym.make("HalfCheetah-v4").unwrapped
    rng = np.random.default_rng(777)
    probe_base = np.vstack([np.zeros((1, 6), np.float32), np.eye(6, dtype=np.float32), -np.eye(6, dtype=np.float32)])
    bs8 = build_deterministic_starts_flat(8)
    rets, bnds, sprs = [], [], []
    for i in range(n_eps):
        raw_env.reset(seed=101 + i)
        a_prev = np.zeros(6, dtype=np.float32)
        tot = 0.0
        acts_ep = np.empty((1000, 6), dtype=np.float32)
        for t in range(1000):
            qp, qv = raw_env.data.qpos.copy(), raw_env.data.qvel.copy()
            cands = np.vstack([a_prev[None, :], probe_base, rng.uniform(-1.0, 1.0, size=(32, 6)).astype(np.float32)])
            nA = len(cands)
            o_ns = np.empty((nA, 17), np.float32)
            rs = np.empty(nA, np.float32)
            for k in range(nA):
                o_ns[k], rs[k] = true_step_from_state(raw_env, qp, qv, cands[k])
            on_t = torch.as_tensor(o_ns, device=DEV, dtype=F32)[None, :, :]
            ah_t = torch.as_tensor(cands, device=DEV, dtype=F32)[None, :, :]
            _, v_n = solve_best_action_pos(on_t, ah_t, u_val32, feats_q, 8, 5, bs8)
            bk = int(np.argmax(rs + v_n[0].cpu().numpy()))
            a_ch = cands[bk]
            raw_env.set_state(qp, qv)
            _, r_real, _, _, _ = raw_env.step(a_ch)
            tot += float(r_real)
            a_prev = a_ch
            acts_ep[t] = a_ch
        rets.append(tot)
        bnds.append(float((np.abs(acts_ep) > 0.99).mean()))
        sprs.append(float(acts_ep.std(axis=0).mean()))
    raw_env.close()
    return np.array(rets), float(np.mean(bnds)), float(np.mean(sprs))


@torch.no_grad()
def main(args: Args):
    t_all = time.perf_counter()
    d = args.dim
    dat = np.load(DATA_PATH)
    O = torch.as_tensor(dat["O"], device=DEV, dtype=F32)
    A = torch.as_tensor(dat["A"], device=DEV, dtype=F32)
    R = torch.as_tensor(dat["R"], device=DEV, dtype=F64)
    ON = torch.as_tensor(dat["ON"], device=DEV, dtype=F32)
    N = O.shape[0]
    std_r = float(R.std().item())
    bel_ckpt = torch.load(BEL_PATH, map_location="cpu", weights_only=True)
    feats_q = PlaceholderQFeatures(d, seed=args.seed)
    bs8 = build_deterministic_starts_flat(8)
    chunk = 4096

    print(f"=== ASTRA POSITIVE AVERAGING ARM + SIGNED FEEDBACK AUDIT dim={d} (N={N}, b=softmax(psi), zero ridge) ===", flush=True)

    # 1. Precompute n = X' 1, r_D = (X' r)/n, and exact lambda = sum_i min_j D_{ji}
    t0 = time.perf_counter()
    n_vec = torch.zeros(d, device=DEV, dtype=F64)
    xr_vec = torch.zeros(d, device=DEV, dtype=F64)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        b_i = torch.softmax(feats_q.psi(O[s0:s1], A[s0:s1]), dim=-1).to(F64)
        n_vec += b_i.sum(dim=0)
        xr_vec += b_i.T @ R[s0:s1]
    r_D = (xr_vec / n_vec).cpu()                                       # (d,) F64
    inv_n = 1.0 / n_vec
    lam_sum = 0.0
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        b_i = torch.softmax(feats_q.psi(O[s0:s1], A[s0:s1]), dim=-1).to(F64)
        D_col = b_i * inv_n[None, :]                                   # D_{ji} for i in [s0,s1)
        lam_sum += float(D_col.min(dim=1).values.sum().item())
    print(
        f"  Setup ({time.perf_counter()-t0:.1f}s): n_min={n_vec.min().item():.2f} n_max={n_vec.max().item():.2f} | "
        f"lambda = sum_i min_j D_ji = {lam_sum:.6f} (>0 certifies monotone contraction!)",
        flush=True,
    )

    # 2. Positive-averaging Policy Iteration (exact full 100k re-read each iter, zero ridge, gauge u_0=0)
    a_star = torch.zeros(N, 6, device=DEV, dtype=F32)
    u_val32 = torch.zeros(1, d, device=DEV, dtype=F32)
    u_val64 = torch.zeros(d, device=DEV, dtype=F64)
    rho_p = 0.0
    eye_d = torch.eye(d, dtype=F64)

    for it in range(args.n_pi):
        ti = time.perf_counter()
        XY = torch.zeros(d, d, device=DEV, dtype=F64)
        da_sum = 0.0
        a_new_all = torch.empty_like(a_star)
        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            if it == 0:
                a_n = a_star[s0:s1]
            else:
                a_n, _ = solve_best_action_pos(ON[None, s0:s1, :], a_star[None, s0:s1, :], u_val32, feats_q, 8, 5, bs8)
                a_n = a_n[0]
            a_new_all[s0:s1] = a_n
            da_sum += float((a_n - a_star[s0:s1]).norm(dim=1).sum().item())
            X_b = torch.softmax(feats_q.psi(O[s0:s1], A[s0:s1]), dim=-1).to(F64)
            Y_b = torch.softmax(feats_q.psi(ON[s0:s1], a_n), dim=-1).to(F64)
            XY += X_b.T @ Y_b

        a_star = a_new_all
        mean_da = da_sum / N
        K_mat = (XY * inv_n[:, None]).cpu()                            # exact row-stochastic DY (d, d)
        # Solve rho 1 + u = r_D + K u with u_0 = 0 -> M_pos [rho, u_1..u_{d-1}]' = r_D
        M_pos = eye_d - K_mat
        M_pos[:, 0] = 1.0
        sol = torch.linalg.solve(M_pos, r_D)
        rho_p = float(sol[0].item())
        u_cpu = sol.clone(); u_cpu[0] = 0.0
        u_val64 = u_cpu.to(DEV)
        u_val32 = u_val64.to(F32)[None, :]

        if it in (0, 1, 2, 4, 9, 14, args.n_pi - 1) or mean_da < 1e-3:
            # Exact Bellman residual, Var(Q), Cov(Q, e), span(Q_src), span(Q_greedy), mapping bias over all 100k rows
            sq_res = 0.0
            var_u_sum = 0.0
            q_sum = 0.0; q2_sum = 0.0; qe_sum = 0.0; e_sum = 0.0
            qn_min, qn_max = 1e30, -1e30
            q_min, q_max = 1e30, -1e30
            u2_64 = u_val64 * u_val64
            for s0 in range(0, N, chunk):
                s1 = min(N, s0 + chunk)
                X_b = torch.softmax(feats_q.psi(O[s0:s1], A[s0:s1]), dim=-1).to(F64)
                Y_b = torch.softmax(feats_q.psi(ON[s0:s1], a_star[s0:s1]), dim=-1).to(F64)
                q_c = X_b @ u_val64
                q_n = Y_b @ u_val64
                e_i = R[s0:s1] + q_n - rho_p - q_c
                sq_res += float((e_i * e_i).sum().item())
                e_sum += float(e_i.sum().item())
                q_sum += float(q_c.sum().item())
                q2_sum += float((q_c * q_c).sum().item())
                qe_sum += float((q_c * e_i).sum().item())
                var_i = (X_b @ u2_64) - q_c * q_c
                var_u_sum += float(var_i.clamp(min=0.0).sum().item())
                q_min = min(q_min, float(q_c.min().item()))
                q_max = max(q_max, float(q_c.max().item()))
                qn_min = min(qn_min, float(q_n.min().item()))
                qn_max = max(qn_max, float(q_n.max().item()))
            res_p = math.sqrt(sq_res / N)
            bias_price = var_u_sum / N
            q_mean = q_sum / N
            e_mean = e_sum / N
            var_q = max(0.0, q2_sum / N - q_mean * q_mean)
            cov_qe = qe_sum / N - q_mean * e_mean
            slope_tq = 1.0 + bias_price / max(var_q, 1e-30)
            tau_val = dobrushin_tau(K_mat)
            smin_p = float(torch.linalg.svdvals(M_pos)[-1].item())
            span_u = float((u_val64.max() - u_val64.min()).item())
            span_q = q_max - q_min
            span_qn = qn_max - qn_min
            print(
                f"    POS PI {it+1:2d} ({time.perf_counter()-ti:4.1f}s): rho={rho_p:+.4f} span(u)={span_u:6.2f} "
                f"span(Qsrc/Qgry)={span_q:.4f}/{span_qn:.4f} da={mean_da:.3f} res={res_p:.4f}({res_p/std_r:.2f}sr) | "
                f"tau={tau_val:.4f} min_s={smin_p:.3e} | Var(Q)={var_q:.3e} map_bias={bias_price:.3e} "
                f"Cov(Q,e)={cov_qe:.3e} E[e]={e_mean:+.2e} ratio={bias_price/max(var_q,1e-30):.1f}x slope={slope_tq:.1f}",
                flush=True,
            )
            if mean_da < 1e-3 and it >= 2:
                break

    if args.varq_only:
        return

    # 3. Frozen greedy rollouts for Positive Averaging arm (same 5 seeds 101..105!)
    print(f"  --- POS_AVG FROZEN GREEDY ROLLOUTS dim={d} (5 eps, seeds 101..105) ---", flush=True)
    r_pd, b_pd, s_pd = eval_pos_learnt(args.n_eval_eps, bel_ckpt, u_val32, feats_q, "pos_direct")
    print(f"    (c) pos_avg direct argmaxQ: {fmt_ret(r_pd)} | bnd={100*b_pd:4.1f}% spr={s_pd:.3f}", flush=True)
    r_pl, b_pl, s_pl = eval_pos_learnt(args.n_eval_eps, bel_ckpt, u_val32, feats_q, "pos_learnt")
    print(f"    (c) pos_avg + learnt K=1  : {fmt_ret(r_pl)} | bnd={100*b_pl:4.1f}% spr={s_pl:.3f}", flush=True)
    r_pt, b_pt, s_pt = eval_pos_true(args.n_eval_eps, u_val32, feats_q)
    print(f"    (c) pos_avg + TRUE 1-step : {fmt_ret(r_pt)} | bnd={100*b_pt:4.1f}% spr={s_pt:.3f}", flush=True)

    # 4. Signed-arm centered whitened feedback norm ||A_c^{-1/2} X_c' Y_c A_c^{-1/2}||_2 & sigma_min(I - W)
    print(f"  --- SIGNED ARM WHITENED FEEDBACK AUDIT dim={d} (centered X_c, Y_c separately, ridge={args.lambda0}) ---", flush=True)
    D_m = d + 1
    idx_f = torch.arange(1, D_m, device=DEV)
    A_s = torch.zeros(D_m, D_m, device=DEV, dtype=F64); A_s[idx_f, idx_f] = float(args.lambda0)
    b_s = torch.zeros(D_m, device=DEV, dtype=F64)
    mean_X = torch.zeros(d, device=DEV, dtype=F64)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        X_raw = feats_q.psi(O[s0:s1], A[s0:s1]).to(F64)
        mean_X += X_raw.sum(dim=0)
        p = torch.cat([torch.ones(s1 - s0, 1, device=DEV, dtype=F64), X_raw], dim=1)
        A_s += p.T @ p; b_s += p.T @ R[s0:s1]
    mean_X /= N
    A_s_cpu = A_s.cpu(); b_s_cpu = b_s.cpu()
    # Re-run signed PI quickly to exact fixed point, then compute whitened W!
    a_s = torch.zeros(N, 6, device=DEV, dtype=F32)
    w_s32 = torch.zeros(1, d, device=DEV, dtype=F32)
    for it in range(args.n_pi):
        B_s = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
        da_s = 0.0
        a_ns = torch.empty_like(a_s)
        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            an = a_s[s0:s1] if it == 0 else solve_best_action_Q(ON[None, s0:s1, :], a_s[None, s0:s1, :], w_s32, feats_q, 8, 5, bs8)[0][0]
            a_ns[s0:s1] = an; da_s += float((an - a_s[s0:s1]).norm(dim=1).sum().item())
            p = torch.cat([torch.ones(s1 - s0, 1, device=DEV, dtype=F64), feats_q.psi(O[s0:s1], A[s0:s1]).to(F64)], dim=1)
            q = torch.cat([torch.zeros(s1 - s0, 1, device=DEV, dtype=F64), feats_q.psi(ON[s0:s1], an).to(F64)], dim=1)
            B_s += p.T @ q
        a_s = a_ns
        th_s, info = torch.linalg.solve_ex(A_s_cpu - B_s.cpu(), b_s_cpu[:, None])
        th_s = th_s[:, 0] if int(info.item()) == 0 else torch.linalg.lstsq(A_s_cpu - B_s.cpu(), b_s_cpu[:, None]).solution[:, 0]
        w_s32 = th_s[1:].to(DEV, dtype=F32)[None, :]
        if da_s / N < 1e-3 and it >= 2:
            break
    # Now compute mean_Y, X_c' X_c + lambda0 I, X_c' Y_c!
    mean_Y = torch.zeros(d, device=DEV, dtype=F64)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        mean_Y += feats_q.psi(ON[s0:s1], a_s[s0:s1]).to(F64).sum(dim=0)
    mean_Y /= N
    XcXc = torch.zeros(d, d, device=DEV, dtype=F64)
    XcYc = torch.zeros(d, d, device=DEV, dtype=F64)
    for s0 in range(0, N, chunk):
        s1 = min(N, s0 + chunk)
        Xc = feats_q.psi(O[s0:s1], A[s0:s1]).to(F64) - mean_X[None, :]
        Yc = feats_q.psi(ON[s0:s1], a_s[s0:s1]).to(F64) - mean_Y[None, :]
        XcXc += Xc.T @ Xc
        XcYc += Xc.T @ Yc
    Ac_cpu = XcXc.cpu() + float(args.lambda0) * eye_d
    ev_a, U_a = torch.linalg.eigh(0.5 * (Ac_cpu + Ac_cpu.T))
    inv_sqrt_A = (U_a * ev_a.clamp(min=1e-12).rsqrt()[None, :]) @ U_a.T
    W_white = inv_sqrt_A @ XcYc.cpu() @ inv_sqrt_A
    s_W = torch.linalg.svdvals(W_white)
    s_ImW = torch.linalg.svdvals(eye_d - W_white)
    eig_W_max = float(torch.linalg.eigvals(W_white).abs().max().item())
    print(
        f"    SIGNED d={d:4d} (after {it+1} PI iters): ||W_white||_2 = {s_W[0].item():.4f} (rho_spec={eig_W_max:.4f}) | "
        f"sigma_min(I - W_white) = {s_ImW[-1].item():.4e}",
        flush=True,
    )
    print(f"  DONE pos_avg dim={d} in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False, cpu_threads=1)
    main(tyro.cli(Args))
