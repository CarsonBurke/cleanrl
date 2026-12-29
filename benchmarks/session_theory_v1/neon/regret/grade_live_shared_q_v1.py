"""Fresh-episode critic & cut-tail grader for live Shared-Q Q(s, a, h) vs Plain (Lead e955c635, de637d55, 5f2f4758).

Fixes two numerical issues from grade_live_direct_q_v1.py:
  1. Plain live query (rb_body + V(s2_body, 500)) now subtracts rb_body(s, mu) + V(s2_body(s, mu), 500)
     (pure function of state s -> exact zero bias, removes ~1000x state-drift MC variance that drove
     split-half ip(q, q) negative on Plain c0/c1 in 50161). Plain real query (r + V(s_real, 500)) and
     Shared-Q real-landing query (r + Q_targ(s_real, H-1, mu_next)) use 2-fold strictly OOF state-only baselines.
  2. Cut-tail cos(H, tail) is NEVER divided by a clamped 1e-9 denominator when |g_tail|^2 <= 0;
     instead we report beta_tail = ip(g_H, g_tail) / |g_H|^2 (always well-defined), cos(H, tail_end), and
     cos(H, tail) only on resolved lives where |g_tail|^2 > 2 * SE.

For H = 100: grades at k = 30 and k = 100 (both sq_targ100, sq_live100, sq_targ30, sq_real99),
and measures what the cut at H = 100 leaves out: turns 101..200 vs turns 1..100 (T_VALID = 800).
For H < 100 (e.g. H = 30): measures turns H+1..100 vs turns 1..H.

Also exports `grade_shared_q_lives(...)` for in-process ep-25 diagnostic and ep-50 early-drop gating.

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/grade_live_shared_q_v1.py --ep 49
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/grade_live_shared_q_v1.py --ep 99
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/grade_live_shared_q_v1.py --ep both
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v1 import BatchMLP  # noqa: E402
from cleanrl.one_life_sobolev_v2 import FlatLayout, adam_flat_1, mlp_fwd_only  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

DEV = torch.device("cuda")
O, A, W, AW = 17, 6, 256, 128
SIG = 0.1
H_EP = 1000
T_VALID = 800   # Allows exact 1..200 sums for cut-tail beyond H=100!
Dh = 8
R_COL = 64
N_CHUNKS = 8
E_FRESH = R_COL * N_CHUNKS  # 512 brand-new fresh eps/life
EP_BLK = 32
N_BLK = E_FRESH // EP_BLK   # 16 blocks of 32 eps (16+16 split halves)

PLAIN_DIR = "/var/tmp/oab/neon/one_life_sobolev_v2/one_life_sobolev_v2"
SQ_DIR = "/var/tmp/oab/neon/one_life_shared_q_v1/one_life_shared_q_v1"


def feat_h(h: torch.Tensor, hmax: float) -> torch.Tensor:
    hp = h.clamp(min=1.0)
    denom = math.log(max(hmax, 2.0))
    return torch.cat((h / hmax, torch.log(hp) / denom, 1.0 / hp), dim=-1)


def clipped_gauss_rb_score(a: torch.Tensor, mu: torch.Tensor, sig: float) -> torch.Tensor:
    """Exact Rao-Blackwellized score E[z / sig | a, mu] for a = clip(mu + sig * z, -1, 1)."""
    inv_s = 1.0 / sig
    z_int = (a - mu) * inv_s
    u = (1.0 - mu) * inv_s
    l = (-1.0 - mu) * inv_s
    inv_sqrt2 = 0.7071067811865475
    inv_sqrt2pi = 0.3989422804014327
    phi_u = inv_sqrt2pi * torch.exp(-0.5 * u * u)
    phi_l = inv_sqrt2pi * torch.exp(-0.5 * l * l)
    sf_u = 0.5 * torch.erfc(u * inv_sqrt2).clamp(min=1e-12)
    cdf_l = 0.5 * torch.erfc(-l * inv_sqrt2).clamp(min=1e-12)
    z_hi = torch.where(u > 6.0, u + 1.0 / u.clamp(min=1.0), phi_u / sf_u)
    z_lo = torch.where(l < -6.0, l + 1.0 / l.clamp(max=-1.0), -phi_l / cdf_l)
    z_rb = torch.where(a >= 1.0 - 1e-6, z_hi, torch.where(a <= -1.0 + 1e-6, z_lo, z_int))
    return z_rb * inv_s


def ip(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return 0.5 * ((u[..., 0, :, :] * v[..., 1, :, :]).sum(-1) + (u[..., 1, :, :] * v[..., 0, :, :]).sum(-1))


def fit_oof_baseline(
    S_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    sm: torch.Tensor,
    ss: torch.Tensor,
    seed: int,
):
    """Fit fast 2x128 MLP V(ns) -> Y_tr (D, N, K_out) strictly on one 256-ep fold."""
    D = S_tr.shape[0]
    K_out = Y_tr.shape[-1]
    ym = Y_tr.mean(dim=1, keepdim=True)
    ys = Y_tr.std(dim=1, keepdim=True).clamp(min=1.0)
    Yn = (Y_tr - ym) / ys
    NS = ((S_tr - sm) / ss).clamp(-10.0, 10.0).contiguous()
    N = NS.shape[1]

    lay = FlatLayout(O, (128, 128), K_out)
    m = BatchMLP(D, O, (128, 128), K_out, [seed + i for i in range(D)], zero_last=True, device=DEV)
    P = lay.pack_from_batch_mlp(m).detach().clone().requires_grad_(True)
    m1, m2, pw = torch.zeros_like(P), torch.zeros_like(P), torch.ones(2, device=DEV)
    gen = torch.Generator(device=DEV).manual_seed(seed + 999)
    li = torch.arange(D, device=DEV)[:, None]
    for _ in range(2500):
        ix = torch.randint(0, N, (D, 512), generator=gen, device=DEV)
        pred = mlp_fwd_only(*lay.unpack(P), NS[li, ix])
        (g,) = torch.autograd.grad(0.5 * (pred - Yn[li, ix]).square().mean(dim=(1, 2)).sum(), (P,))
        with torch.no_grad():
            pw[0].mul_(0.9); pw[1].mul_(0.999)
            adam_flat_1(P, g, m1, m2, 1.0 / (1.0 - pw[0]), torch.rsqrt(1.0 - pw[1]), 1e-3, 10.0)
    return lay, P.detach(), ym.detach(), ys.detach()


def _summarize_cut_tail(blk_truth: torch.Tensor, arm_label: str, sl: slice, H: int, tail_end: int, idx_H: int):
    """blk_truth[:, idx_H] = g_H, blk_truth[:, 2] = g_{H+1..tail_end}, blk_truth[:, 3] = g_{1..tail_end}."""
    tot_t = blk_truth.sum(0)

    def cut_stats(t_avg):
        gH, gtl, gF = t_avg[idx_H], t_avg[2], t_avg[3]
        nH, ntl, nF = ip(gH, gH), ip(gtl, gtl), ip(gF, gF)
        beta_tl = ip(gH, gtl) / nH.clamp(min=1e-9)
        rat = (ntl.clamp(min=0.0) / nH.clamp(min=1e-9)).sqrt()
        c_H_F = ip(gH, gF) / (nH.clamp(min=1e-9) * nF.clamp(min=1e-9)).sqrt()
        c_H_tl = ip(gH, gtl) / (nH.clamp(min=1e-9) * ntl.clamp(min=1e-9)).sqrt()
        return torch.stack((nH, ntl, nF, beta_tl, rat, c_H_F, c_H_tl))

    cv = cut_stats(tot_t / N_BLK)
    c_jk = torch.stack([cut_stats((tot_t - blk_truth[b]) / (N_BLK - 1)) for b in range(N_BLK)])
    c_se = ((N_BLK - 1) / N_BLK * (c_jk - c_jk.mean(0)).square().sum(0)).sqrt()

    print(f"  [{arm_label}] (lives c0..c7, cut at H={H} vs turns {H+1}..{tail_end}):", flush=True)
    print(f"    |g_{H:3d}|^2        :", " ".join(f"{a:6.1f}±{b:4.1f}" for a, b in zip(cv[0, sl].tolist(), c_se[0, sl].tolist())), flush=True)
    print(f"    |g_{H+1}..{tail_end}|^2   :", " ".join(f"{a:6.1f}±{b:4.1f}" for a, b in zip(cv[1, sl].tolist(), c_se[1, sl].tolist())), flush=True)
    print(f"    |g_{tail_end:3d}|^2        :", " ".join(f"{a:6.1f}±{b:4.1f}" for a, b in zip(cv[2, sl].tolist(), c_se[2, sl].tolist())), flush=True)
    eq_b = float(cv[3, sl].mean())
    eq_b_se = float(((N_BLK - 1) / N_BLK * (c_jk[:, 3, sl].mean(1) - c_jk[:, 3, sl].mean(1).mean()).square().sum()).sqrt())
    print(f"    beta(tail|g{H:3d}) :", " ".join(f"{a:+5.2f}±{b:4.2f}" for a, b in zip(cv[3, sl].tolist(), c_se[3, sl].tolist())), f"| eq={eq_b:+.3f}±{eq_b_se:.3f}", flush=True)
    eq_r = float(cv[4, sl].mean())
    eq_r_se = float(((N_BLK - 1) / N_BLK * (c_jk[:, 4, sl].mean(1) - c_jk[:, 4, sl].mean(1).mean()).square().sum()).sqrt())
    print(f"    |tail|/|g_{H:3d}|   :", " ".join(f"{a:5.2f}±{b:4.2f}" for a, b in zip(cv[4, sl].tolist(), c_se[4, sl].tolist())), f"| eq={eq_r:.2f}±{eq_r_se:.2f}", flush=True)
    eq_c = float(cv[5, sl].mean())
    eq_c_se = float(((N_BLK - 1) / N_BLK * (c_jk[:, 5, sl].mean(1) - c_jk[:, 5, sl].mean(1).mean()).square().sum()).sqrt())
    print(f"    cos({H:3d}, {tail_end:3d})   :", " ".join(f"{a:+5.2f}±{b:4.2f}" for a, b in zip(cv[5, sl].tolist(), c_se[5, sl].tolist())), f"| eq={eq_c:+.3f}±{eq_c_se:.3f}", flush=True)
    res_mask = (cv[1, sl] > 2.0 * c_se[1, sl]) & (cv[1, sl] > 0.0)
    parts = [f"{a:+5.2f}±{b:4.2f}" if ok else "    n/a   " for a, b, ok in zip(cv[6, sl].tolist(), c_se[6, sl].tolist(), res_mask.tolist())]
    n_res = int(res_mask.sum())
    if n_res > 0:
        res_c = float(cv[6, sl][res_mask].mean())
        print(f"    cos({H:3d}, tail)  :", " ".join(parts), f"| resolved {n_res}/8 mean={res_c:+.3f}", flush=True)
    else:
        print(f"    cos({H:3d}, tail)  :", " ".join(parts), "| resolved 0/8", flush=True)
    return cv, c_se


def _summarize_critics(blk_truth: torch.Tensor, blk_claim: torch.Tensor, arm_cfgs, ki: int, kh: int):
    tot_t = blk_truth.sum(0)
    tot_c = blk_claim.sum(0)
    n_c = tot_c.shape[0]

    def crit_grade(t_avg, c_avg):
        g, h = t_avg[ki], c_avg[0]
        gg, dgdg = ip(g, g).clamp(min=1e-9), ip(g - h, g - h).clamp(min=1e-9)
        rows = []
        for ci in range(n_c):
            q = c_avg[ci]
            qq = ip(q, q)
            valid = qq > 1e-6
            c = torch.where(valid, ip(g, q) / (gg * qq.clamp(min=1e-6)).sqrt(), torch.full_like(qq, float("nan")))
            sz = (qq.clamp(min=0.0) / gg).sqrt()
            m = (2 * ip(g - h, q - h) - ip(q - h, q - h)) / dgdg
            rows.append(torch.stack((c, sz, m)))
        return torch.stack(rows)

    gv = crit_grade(tot_t / N_BLK, tot_c / N_BLK)
    g_jk = torch.stack([crit_grade((tot_t - blk_truth[b]) / (N_BLK - 1), (tot_c - blk_claim[b]) / (N_BLK - 1)) for b in range(N_BLK)])

    print(f"\n=== CRITIC SLOPE GRADE AT k={kh} (fresh {E_FRESH} eps/life, T_VALID={T_VALID}, mends vs 1-turn real pay) ===", flush=True)
    summary = {}
    for arm_lbl, sl, q_nms in arm_cfgs:
        print(f"  [{arm_lbl}]:", flush=True)
        for ci, qn in enumerate(q_nms):
            c_l, sz_l, m_l = gv[ci, 0, sl], gv[ci, 1, sl], gv[ci, 2, sl]
            ok = torch.isfinite(c_l)
            c_eq = float(c_l[ok].mean()) if ok.any() else float("nan")
            jk_c = g_jk[:, ci, 0, sl][:, ok].mean(1) if ok.any() else torch.zeros(N_BLK)
            c_eq_se = float(((N_BLK - 1) / N_BLK * (jk_c - jk_c.mean()).square().sum()).sqrt())
            m_eq = float(m_l.mean())
            jk_m = g_jk[:, ci, 2, sl].mean(1)
            m_eq_se = float(((N_BLK - 1) / N_BLK * (jk_m - jk_m.mean()).square().sum()).sqrt())
            c_str = " ".join(f"{x:+.2f}" if math.isfinite(x) else " n/a " for x in c_l.tolist())
            m_str = " ".join(f"{x:+.2f}" for x in m_l.tolist())
            print(
                f"    {qn:18s} cos [{c_str}] eq={c_eq:+.3f}±{c_eq_se:.3f} | "
                f"sz_med={float(sz_l.median()):.2f} | mends [{m_str}] eq={m_eq:+.3f}±{m_eq_se:.3f}",
                flush=True,
            )
            summary[(arm_lbl, qn, kh)] = dict(
                cos=c_l.tolist(), eq_cos=c_eq, eq_cos_se=c_eq_se,
                mends=m_l.tolist(), eq_mends=m_eq, eq_mends_se=m_eq_se,
                sz_med=float(sz_l.median()),
            )
    return summary


def grade_shared_q_lives(
    act_P: torch.Tensor,
    q_targ_P: torch.Tensor,
    q_live_P: torch.Tensor,
    s_norms_np: np.ndarray,
    H: int,
    ep_label: int,
    num_threads: int = 4,
    seed_base: int = 180000,
    out_pt: str | None = None,
):
    """Fast (~26s) in-process fresh-episode grade of the Dh=8 Shared-Q lives (ep 24 diag & ep 49 gate)."""
    t0 = time.time()
    tail_end = 200 if H >= 100 else 100
    idx_H = 1 if H >= 100 else 0
    act_lay = FlatLayout(O, (AW, AW), A)
    q_lay = FlatLayout(O + 3 + A, (W, W, W), 1)
    act_th = act_P.detach().to(DEV).clone().requires_grad_(True)
    qt_u = q_lay.unpack(q_targ_P.detach().to(DEV).contiguous())
    ql_u = q_lay.unpack(q_live_P.detach().to(DEV).contiguous())
    sm = torch.from_numpy(s_norms_np[:, :O]).to(DEV).unsqueeze(1)
    ss = torch.from_numpy(s_norms_np[:, O : 2 * O]).to(DEV).unsqueeze(1)

    def norm_s(s):
        return ((s - sm) / ss).clamp(-10.0, 10.0)

    def mean_act(th, s):
        return mlp_fwd_only(*act_lay.unpack(th), norm_s(s)).clamp(-1.0, 1.0)

    n_env = Dh * R_COL
    env = make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=num_threads)
    gen_col = torch.Generator(device=DEV).manual_seed(seed_base + 1000 * ep_label)
    S_cpu = torch.empty(Dh, E_FRESH, H_EP, O, dtype=torch.float32)
    A_cpu = torch.empty(Dh, E_FRESH, H_EP, A, dtype=torch.float32)
    R_cpu = torch.empty(Dh, E_FRESH, H_EP, dtype=torch.float32)
    for ch in range(N_CHUNKS):
        obs, _ = env.reset(seed=[seed_base + 10000 * ep_label + ch * n_env + i for i in range(n_env)])
        env._episode_lengths[:] = 0
        e0, e1 = ch * R_COL, (ch + 1) * R_COL
        with torch.no_grad():
            for t in range(H_EP):
                s_np = obs.astype(np.float32).reshape(Dh, R_COL, O)
                s_t = torch.from_numpy(s_np).to(DEV)
                a_t = (mean_act(act_th, s_t) + SIG * torch.randn(Dh, R_COL, A, generator=gen_col, device=DEV)).clamp(-1.0, 1.0)
                a_np = a_t.cpu().numpy()
                obs, pay, term, trunc, _ = env.step(a_np.reshape(n_env, A))
                if t < H_EP - 1:
                    assert not np.any(term) and not np.any(trunc)
                S_cpu[:, e0:e1, t] = torch.from_numpy(s_np)
                A_cpu[:, e0:e1, t] = torch.from_numpy(a_np)
                R_cpu[:, e0:e1, t] = torch.from_numpy(pay.astype(np.float32).reshape(Dh, R_COL))
    env.close()
    fresh_rets = R_cpu.double().sum(dim=2).mean(dim=1).numpy()

    # 2-fold strictly OOF state-only baseline: [G_30, G_100, G_{H+1..tail_end}, G_{1..tail_end}, r + Q_targ(H-1, s', mu')]
    half_e = E_FRESH // 2
    bases = []
    hf_Hm1_ch = feat_h(torch.full((Dh, EP_BLK * T_VALID, 1), float(max(H - 1, 1)), device=DEV), float(H))
    for f_idx, (e0, e1) in enumerate(((0, half_e), (half_e, E_FRESH))):
        Sf = S_cpu[:, e0:e1].to(DEV)
        Rf = R_cpu[:, e0:e1].to(DEV)
        pr = torch.zeros(Dh, half_e, H_EP + 1, device=DEV, dtype=torch.float64)
        pr[:, :, 1:] = Rf.double().cumsum(-1)
        y30 = (pr[:, :, 30 : T_VALID + 30] - pr[:, :, :T_VALID]).float().reshape(Dh, -1)
        y100 = (pr[:, :, 100 : T_VALID + 100] - pr[:, :, :T_VALID]).float().reshape(Dh, -1)
        ytl = (pr[:, :, tail_end : T_VALID + tail_end] - pr[:, :, H : T_VALID + H]).float().reshape(Dh, -1)
        yF = (pr[:, :, tail_end : T_VALID + tail_end] - pr[:, :, :T_VALID]).float().reshape(Dh, -1)
        y_aux = torch.empty(Dh, half_e * T_VALID, device=DEV, dtype=torch.float32)
        with torch.no_grad():
            for c0 in range(0, half_e, EP_BLK):
                c1 = c0 + EP_BLK
                s_nx_c = Sf[:, c0:c1, 1 : T_VALID + 1].reshape(Dh, -1, O)
                r_v_c = Rf[:, c0:c1, :T_VALID].reshape(Dh, -1)
                ns_nx_c = norm_s(s_nx_c)
                mu_nx_c = mean_act(act_th, s_nx_c)
                y_aux[:, c0 * T_VALID : c1 * T_VALID] = r_v_c + mlp_fwd_only(*qt_u, torch.cat((ns_nx_c, hf_Hm1_ch, mu_nx_c), -1)).squeeze(-1)
        s_v_f = Sf[:, :, :T_VALID].reshape(Dh, -1, O)
        Y_f = torch.stack((y30, y100, ytl, yF, y_aux), dim=-1)
        bases.append(fit_oof_baseline(s_v_f, Y_f, sm, ss, seed=seed_base + 100 * ep_label + 10 * f_idx))
        del Sf, Rf, pr, Y_f, y_aux, s_v_f

    W_act = act_th.shape[1]
    blk_truth = torch.zeros(N_BLK, 4, 2, Dh, W_act, dtype=torch.float64)
    blk_claim = torch.zeros(N_BLK, 5, 2, Dh, W_act, dtype=torch.float64)
    lvl_err = torch.zeros(2, Dh, dtype=torch.float64)
    lvl_sum = torch.zeros(2, Dh, dtype=torch.float64)
    lvl_sq = torch.zeros(2, Dh, dtype=torch.float64)
    lvl_n = 0
    half_n = (EP_BLK // 2) * T_VALID
    hf_30 = feat_h(torch.full((Dh, EP_BLK * T_VALID, 1), min(30.0, float(H)), device=DEV), float(H))
    hf_H = feat_h(torch.full((Dh, EP_BLK * T_VALID, 1), float(H), device=DEV), float(H))
    hf_Hm1 = feat_h(torch.full((Dh, EP_BLK * T_VALID, 1), float(max(H - 1, 1)), device=DEV), float(H))

    for bi in range(N_BLK):
        e0, e1 = bi * EP_BLK, (bi + 1) * EP_BLK
        s_ep, a_ep, r_ep = S_cpu[:, e0:e1].to(DEV), A_cpu[:, e0:e1].to(DEV), R_cpu[:, e0:e1].to(DEV)
        pr = torch.zeros(Dh, EP_BLK, H_EP + 1, device=DEV, dtype=torch.float64)
        pr[:, :, 1:] = r_ep.double().cumsum(-1)
        s_v = s_ep[:, :, :T_VALID].reshape(Dh, -1, O)
        s_nx = s_ep[:, :, 1 : T_VALID + 1].reshape(Dh, -1, O)
        a_v = a_ep[:, :, :T_VALID].reshape(Dh, -1, A)
        r_v = r_ep[:, :, :T_VALID].reshape(Dh, -1)
        ns_v, ns_nx = norm_s(s_v), norm_s(s_nx)

        with torch.no_grad():
            mu_v, mu_nx = mean_act(act_th, s_v), mean_act(act_th, s_nx)
            sc = clipped_gauss_rb_score(a_v, mu_v, SIG)
            b_lay, b_P, b_ym, b_ys = bases[1] if bi < N_BLK // 2 else bases[0]
            b_pred = mlp_fwd_only(*b_lay.unpack(b_P), ns_v) * b_ys + b_ym

            g30_raw = (pr[:, :, 30 : T_VALID + 30] - pr[:, :, :T_VALID]).float().reshape(Dh, -1)
            g100_raw = (pr[:, :, 100 : T_VALID + 100] - pr[:, :, :T_VALID]).float().reshape(Dh, -1)
            g30_y = g30_raw - b_pred[:, :, 0]
            g100_y = g100_raw - b_pred[:, :, 1]
            gtl_y = (pr[:, :, tail_end : T_VALID + tail_end] - pr[:, :, H : T_VALID + H]).float().reshape(Dh, -1) - b_pred[:, :, 2]
            gF_y = (pr[:, :, tail_end : T_VALID + tail_end] - pr[:, :, :T_VALID]).float().reshape(Dh, -1) - b_pred[:, :, 3]

            qt_H_a = mlp_fwd_only(*qt_u, torch.cat((ns_v, hf_H, a_v), -1)).squeeze(-1)
            qt_H_m = mlp_fwd_only(*qt_u, torch.cat((ns_v, hf_H, mu_v), -1)).squeeze(-1)
            ql_H_a = mlp_fwd_only(*ql_u, torch.cat((ns_v, hf_H, a_v), -1)).squeeze(-1)
            ql_H_m = mlp_fwd_only(*ql_u, torch.cat((ns_v, hf_H, mu_v), -1)).squeeze(-1)
            qt_30_a = mlp_fwd_only(*qt_u, torch.cat((ns_v, hf_30, a_v), -1)).squeeze(-1)
            qt_30_m = mlp_fwd_only(*qt_u, torch.cat((ns_v, hf_30, mu_v), -1)).squeeze(-1)
            qt_nx = mlp_fwd_only(*qt_u, torch.cat((ns_nx, hf_Hm1, mu_nx), -1)).squeeze(-1)

            for idx_l, (raw_y, pred_y) in enumerate(((g30_raw, qt_30_a), (g100_raw if H >= 100 else g30_raw, qt_H_a))):
                lvl_err[idx_l] += (raw_y.double() - pred_y.double()).square().sum(dim=1).cpu()
                lvl_sum[idx_l] += raw_y.double().sum(dim=1).cpu()
                lvl_sq[idx_l] += raw_y.double().square().sum(dim=1).cpu()
            lvl_n += g30_raw.shape[1]

            c_list = [
                r_v - r_v.mean(dim=1, keepdim=True),
                (qt_H_a - qt_H_m) - (qt_H_a - qt_H_m).mean(dim=1, keepdim=True),
                (ql_H_a - ql_H_m) - (ql_H_a - ql_H_m).mean(dim=1, keepdim=True),
                (qt_30_a - qt_30_m) - (qt_30_a - qt_30_m).mean(dim=1, keepdim=True),
                (r_v + qt_nx - b_pred[:, :, 4]) - (r_v + qt_nx - b_pred[:, :, 4]).mean(dim=1, keepdim=True),
            ]
            t_list = [g30_y, g100_y, gtl_y, gF_y]

        for hi, sl in enumerate((slice(0, half_n), slice(half_n, EP_BLK * T_VALID))):
            mu_h, sc_h = mean_act(act_th, s_v[:, sl]), sc[:, sl]
            for ki in range(4):
                blk_truth[bi, ki, hi] = torch.autograd.grad((mu_h * sc_h * t_list[ki][:, sl, None]).sum(), act_th, retain_graph=True)[0].detach().double().cpu() / half_n
            for ci in range(5):
                blk_claim[bi, ci, hi] = torch.autograd.grad((mu_h * sc_h * c_list[ci][:, sl, None]).sum(), act_th, retain_graph=(ci < 4))[0].detach().double().cpu() / half_n

    lvl_r2 = []
    for idx_l in range(2):
        v = lvl_sq[idx_l] / lvl_n - (lvl_sum[idx_l] / lvl_n).square()
        lvl_r2.append((1.0 - (lvl_err[idx_l] / lvl_n) / v.clamp(min=1e-9)).tolist())

    print(f"\n=== IN-PROCESS FRESH GRADE AT EP {ep_label} (SHARED-Q H={H}, {E_FRESH} eps/life, {time.time()-t0:.1f}s) ===", flush=True)
    print(f"  fresh ep ret: {[round(float(x), 0) for x in fresh_rets]} (mean {fresh_rets.mean():.0f})", flush=True)
    print(f"  level R2@30 : [" + " ".join(f"{x:+.2f}" for x in lvl_r2[0]) + f"] (eq={np.mean(lvl_r2[0]):+.3f})", flush=True)
    print(f"  level R2@{H:<3d}: [" + " ".join(f"{x:+.2f}" for x in lvl_r2[1]) + f"] (eq={np.mean(lvl_r2[1]):+.3f})", flush=True)
    cv, c_se = _summarize_cut_tail(blk_truth, f"SHARED-Q H={H} ep{ep_label}", slice(0, Dh), H, tail_end, idx_H)
    arm_cfgs = [(
        f"SHARED-Q H={H} ep{ep_label}",
        slice(0, Dh),
        ("r_real", f"sq_targ{H}(live)", f"sq_live{H}", "sq_targ30", f"sq_real{H-1}"),
    )]
    s30 = _summarize_critics(blk_truth, blk_claim, arm_cfgs, 0, 30)
    s100 = _summarize_critics(blk_truth, blk_claim, arm_cfgs, 1, 100)
    res = dict(
        ep=ep_label, H=H, tail_end=tail_end, fresh_rets=fresh_rets, lvl_r2_30=lvl_r2[0], lvl_r2_H=lvl_r2[1],
        blk_truth=blk_truth.float(), blk_claim=blk_claim.float(), cut_val=cv, cut_se=c_se,
        summary_30=s30, summary_100=s100,
    )
    if out_pt is not None:
        torch.save(res, out_pt)
        print(f"  Saved {out_pt}", flush=True)
    del S_cpu, A_cpu, R_cpu, bases, act_th
    torch.cuda.empty_cache()
    return res


def grade_both_arms(ep: int, sq_dir: str, plain_dir: str, num_threads: int = 8):
    t0 = time.time()
    pl_path = os.path.join(plain_dir, f"ckpt_ep{ep:03d}.pt")
    sq_path = os.path.join(sq_dir, f"ckpt_ep{ep:03d}.pt")
    if not os.path.exists(sq_path):
        print(f"[SKIP] {sq_path} does not exist (run may have been dropped early at ep 49).", flush=True)
        return
    pl = torch.load(pl_path, map_location=DEV, weights_only=False)
    sq = torch.load(sq_path, map_location=DEV, weights_only=False)
    H = int(sq["args"]["reach_h"])
    tail_end = 200 if H >= 100 else 100
    idx_H = 1 if H >= 100 else 0
    D = 2 * Dh

    act_lay = FlatLayout(O, (AW, AW), A)
    body_lay = FlatLayout(O + A, (W, W, W), O + 1)
    tr_lay = FlatLayout(O + 1, (W, W, W), None)
    q_lay = FlatLayout(O + 3 + A, (W, W, W), 1)

    act_P_all = torch.cat((pl["act_P"][:Dh].to(DEV), sq["act_P"][:Dh].to(DEV)), dim=0).detach().clone().requires_grad_(True)
    sm_all = torch.cat((
        torch.from_numpy(pl["norms"][:Dh, :O]).to(DEV),
        torch.from_numpy(sq["s_norms"][:Dh, :O]).to(DEV),
    ), dim=0).unsqueeze(1)
    ss_all = torch.cat((
        torch.from_numpy(pl["norms"][:Dh, O : 2 * O]).to(DEV),
        torch.from_numpy(sq["s_norms"][:Dh, O : 2 * O]).to(DEV),
    ), dim=0).unsqueeze(1)
    ym_pl = torch.from_numpy(pl["norms"][:Dh, 2 * O : 2 * O + O + 1]).to(DEV).unsqueeze(1)
    ys_pl = torch.from_numpy(pl["norms"][:Dh, 2 * O + O + 1 :]).to(DEV).unsqueeze(1)

    body_pl = body_lay.unpack(pl["body_P"][:Dh].to(DEV).contiguous())
    v_tr_pl = tr_lay.unpack(pl["crit_tr_P"][0, 0].to(DEV).contiguous())
    hd_pl = pl["crit_hd_P"][0].to(DEV).contiguous()
    vW_pl = [*v_tr_pl[0], hd_pl[:, :W].reshape(Dh, W, 1)]
    vb_pl = [*v_tr_pl[1], hd_pl[:, W : W + 1].reshape(Dh, 1, 1)]
    vlw_pl, vlb_pl = v_tr_pl[2], v_tr_pl[3]

    qt_u = q_lay.unpack(sq["q_targ_P"].to(DEV).contiguous())
    ql_u = q_lay.unpack(sq["q_P"].to(DEV).contiguous())

    def norm_all(s):
        return ((s - sm_all) / ss_all).clamp(-10.0, 10.0)

    def mean_act_all(th, s):
        return mlp_fwd_only(*act_lay.unpack(th), norm_all(s)).clamp(-1.0, 1.0)

    def v_pl_fn(ns_in, h_val: float):
        hv = torch.full((Dh, ns_in.shape[1], 1), h_val, device=DEV)
        return (hv * mlp_fwd_only(vW_pl, vb_pl, vlw_pl, vlb_pl, torch.cat((ns_in, hv / float(H_EP)), -1))).squeeze(-1)

    seed_base = 185000 + 10000 * (ep == 99)
    t_sim = time.time()
    n_env = D * R_COL
    env = make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=num_threads)
    gen_col = torch.Generator(device=DEV).manual_seed(seed_base)
    S_cpu = torch.empty(D, E_FRESH, H_EP, O, dtype=torch.float32)
    A_cpu = torch.empty(D, E_FRESH, H_EP, A, dtype=torch.float32)
    R_cpu = torch.empty(D, E_FRESH, H_EP, dtype=torch.float32)
    for ch in range(N_CHUNKS):
        obs, _ = env.reset(seed=[seed_base + ch * n_env + i for i in range(n_env)])
        env._episode_lengths[:] = 0
        e0, e1 = ch * R_COL, (ch + 1) * R_COL
        with torch.no_grad():
            for t in range(H_EP):
                s_np = obs.astype(np.float32).reshape(D, R_COL, O)
                s_t = torch.from_numpy(s_np).to(DEV)
                a_t = (mean_act_all(act_P_all, s_t) + SIG * torch.randn(D, R_COL, A, generator=gen_col, device=DEV)).clamp(-1.0, 1.0)
                a_np = a_t.cpu().numpy()
                obs, pay, term, trunc, _ = env.step(a_np.reshape(n_env, A))
                if t < H_EP - 1:
                    assert not np.any(term) and not np.any(trunc)
                S_cpu[:, e0:e1, t] = torch.from_numpy(s_np)
                A_cpu[:, e0:e1, t] = torch.from_numpy(a_np)
                R_cpu[:, e0:e1, t] = torch.from_numpy(pay.astype(np.float32).reshape(D, R_COL))
    env.close()
    fresh_rets = R_cpu.double().sum(dim=2).mean(dim=1).numpy()
    print(f"\n================ SIDE-BY-SIDE FRESH GRADE AT EP {ep} (H={H}, {E_FRESH} eps/life, sim {time.time()-t_sim:.1f}s) ================", flush=True)
    print(f"  PLAIN    fresh ep ret: {[round(float(x), 0) for x in fresh_rets[:Dh]]} (mean {fresh_rets[:Dh].mean():.0f})", flush=True)
    print(f"  SHARED-Q fresh ep ret: {[round(float(x), 0) for x in fresh_rets[Dh:]]} (mean {fresh_rets[Dh:].mean():.0f})", flush=True)

    # 2-fold strictly OOF baselines: [G_30, G_100, G_{H+1..tail_end}, G_{1..tail_end}, real_1step_target]
    t_b = time.time()
    half_e = E_FRESH // 2
    bases = []
    hf_Hm1_ch = feat_h(torch.full((Dh, EP_BLK * T_VALID, 1), float(max(H - 1, 1)), device=DEV), float(H))
    for f_idx, (e0, e1) in enumerate(((0, half_e), (half_e, E_FRESH))):
        Sf = S_cpu[:, e0:e1].to(DEV)
        Rf = R_cpu[:, e0:e1].to(DEV)
        pr = torch.zeros(D, half_e, H_EP + 1, device=DEV, dtype=torch.float64)
        pr[:, :, 1:] = Rf.double().cumsum(-1)
        y30 = (pr[:, :, 30 : T_VALID + 30] - pr[:, :, :T_VALID]).float().reshape(D, -1)
        y100 = (pr[:, :, 100 : T_VALID + 100] - pr[:, :, :T_VALID]).float().reshape(D, -1)
        ytl = (pr[:, :, tail_end : T_VALID + tail_end] - pr[:, :, H : T_VALID + H]).float().reshape(D, -1)
        yF = (pr[:, :, tail_end : T_VALID + tail_end] - pr[:, :, :T_VALID]).float().reshape(D, -1)
        y_aux = torch.empty(D, half_e * T_VALID, device=DEV, dtype=torch.float32)
        with torch.no_grad():
            for c0 in range(0, half_e, EP_BLK):
                c1 = c0 + EP_BLK
                s_v_c = Sf[:, c0:c1, :T_VALID].reshape(D, -1, O)
                s_nx_c = Sf[:, c0:c1, 1 : T_VALID + 1].reshape(D, -1, O)
                r_v_c = Rf[:, c0:c1, :T_VALID].reshape(D, -1)
                ns_v_c, ns_nx_c = norm_all(s_v_c), norm_all(s_nx_c)
                pl_c2_raw = r_v_c[:Dh] + v_pl_fn(ns_nx_c[:Dh], 500.0) - v_pl_fn(ns_v_c[:Dh], 500.0)
                mu_nx_sq = mean_act_all(act_P_all, s_nx_c)[Dh:]
                sq_c4_raw = r_v_c[Dh:] + mlp_fwd_only(*qt_u, torch.cat((ns_nx_c[Dh:], hf_Hm1_ch, mu_nx_sq), -1)).squeeze(-1)
                y_aux[:, c0 * T_VALID : c1 * T_VALID] = torch.cat((pl_c2_raw, sq_c4_raw), dim=0)
        s_v_f = Sf[:, :, :T_VALID].reshape(D, -1, O)
        Y_f = torch.stack((y30, y100, ytl, yF, y_aux), dim=-1)
        bases.append(fit_oof_baseline(s_v_f, Y_f, sm_all, ss_all, seed=seed_base + 10 + 10 * f_idx))
        del Sf, Rf, pr, Y_f, y_aux, s_v_f
    print(f"  Fitted 2-fold OOF state-only baselines (5 targets) in {time.time() - t_b:.1f}s", flush=True)

    W_act = act_P_all.shape[1]
    blk_truth = torch.zeros(N_BLK, 4, 2, D, W_act, dtype=torch.float64)
    blk_claim = torch.zeros(N_BLK, 5, 2, D, W_act, dtype=torch.float64)
    lvl_err = torch.zeros(2, Dh, dtype=torch.float64)
    lvl_sum = torch.zeros(2, Dh, dtype=torch.float64)
    lvl_sq = torch.zeros(2, Dh, dtype=torch.float64)
    lvl_n = 0
    half_n = (EP_BLK // 2) * T_VALID
    hf_30 = feat_h(torch.full((Dh, EP_BLK * T_VALID, 1), min(30.0, float(H)), device=DEV), float(H))
    hf_H = feat_h(torch.full((Dh, EP_BLK * T_VALID, 1), float(H), device=DEV), float(H))
    hf_Hm1 = feat_h(torch.full((Dh, EP_BLK * T_VALID, 1), float(max(H - 1, 1)), device=DEV), float(H))

    for bi in range(N_BLK):
        e0, e1 = bi * EP_BLK, (bi + 1) * EP_BLK
        s_ep, a_ep, r_ep = S_cpu[:, e0:e1].to(DEV), A_cpu[:, e0:e1].to(DEV), R_cpu[:, e0:e1].to(DEV)
        pr = torch.zeros(D, EP_BLK, H_EP + 1, device=DEV, dtype=torch.float64)
        pr[:, :, 1:] = r_ep.double().cumsum(-1)
        s_v = s_ep[:, :, :T_VALID].reshape(D, -1, O)
        s_nx = s_ep[:, :, 1 : T_VALID + 1].reshape(D, -1, O)
        a_v = a_ep[:, :, :T_VALID].reshape(D, -1, A)
        r_v = r_ep[:, :, :T_VALID].reshape(D, -1)
        ns_v, ns_nx = norm_all(s_v), norm_all(s_nx)

        with torch.no_grad():
            mu_v, mu_nx = mean_act_all(act_P_all, s_v), mean_act_all(act_P_all, s_nx)
            sc = clipped_gauss_rb_score(a_v, mu_v, SIG)
            b_lay, b_P, b_ym, b_ys = bases[1] if bi < N_BLK // 2 else bases[0]
            b_pred = mlp_fwd_only(*b_lay.unpack(b_P), ns_v) * b_ys + b_ym

            g30_raw = (pr[:, :, 30 : T_VALID + 30] - pr[:, :, :T_VALID]).float().reshape(D, -1)
            g100_raw = (pr[:, :, 100 : T_VALID + 100] - pr[:, :, :T_VALID]).float().reshape(D, -1)
            g30_y = g30_raw - b_pred[:, :, 0]
            g100_y = g100_raw - b_pred[:, :, 1]
            gtl_y = (pr[:, :, tail_end : T_VALID + tail_end] - pr[:, :, H : T_VALID + H]).float().reshape(D, -1) - b_pred[:, :, 2]
            gF_y = (pr[:, :, tail_end : T_VALID + tail_end] - pr[:, :, :T_VALID]).float().reshape(D, -1) - b_pred[:, :, 3]

            # Plain claims with EXACT zero-bias mu-baseline subtraction (fixes 50161 Plain variance bug!)
            yb_a = mlp_fwd_only(*body_pl, torch.cat((ns_v[:Dh], a_v[:Dh]), -1)) * ys_pl + ym_pl
            yb_m = mlp_fwd_only(*body_pl, torch.cat((ns_v[:Dh], mu_v[:Dh]), -1)) * ys_pl + ym_pl
            ns2_a = ((s_v[:Dh] + yb_a[:, :, :O] - sm_all[:Dh]) / ss_all[:Dh]).clamp(-10.0, 10.0)
            ns2_m = ((s_v[:Dh] + yb_m[:, :, :O] - sm_all[:Dh]) / ss_all[:Dh]).clamp(-10.0, 10.0)
            pl_c1 = (yb_a[:, :, O] + v_pl_fn(ns2_a, 500.0)) - (yb_m[:, :, O] + v_pl_fn(ns2_m, 500.0))
            pl_c2 = (r_v[:Dh] + v_pl_fn(ns_nx[:Dh], 500.0) - v_pl_fn(ns_v[:Dh], 500.0)) - b_pred[:Dh, :, 4]
            pl_c3 = (yb_a[:, :, O] + v_pl_fn(ns2_a, 100.0)) - (yb_m[:, :, O] + v_pl_fn(ns2_m, 100.0))
            pl_c4 = yb_a[:, :, O] - yb_m[:, :, O]

            # Shared-Q claims
            qt_H_a = mlp_fwd_only(*qt_u, torch.cat((ns_v[Dh:], hf_H, a_v[Dh:]), -1)).squeeze(-1)
            qt_H_m = mlp_fwd_only(*qt_u, torch.cat((ns_v[Dh:], hf_H, mu_v[Dh:]), -1)).squeeze(-1)
            ql_H_a = mlp_fwd_only(*ql_u, torch.cat((ns_v[Dh:], hf_H, a_v[Dh:]), -1)).squeeze(-1)
            ql_H_m = mlp_fwd_only(*ql_u, torch.cat((ns_v[Dh:], hf_H, mu_v[Dh:]), -1)).squeeze(-1)
            qt_30_a = mlp_fwd_only(*qt_u, torch.cat((ns_v[Dh:], hf_30, a_v[Dh:]), -1)).squeeze(-1)
            qt_30_m = mlp_fwd_only(*qt_u, torch.cat((ns_v[Dh:], hf_30, mu_v[Dh:]), -1)).squeeze(-1)
            sq_c1 = qt_H_a - qt_H_m
            sq_c2 = ql_H_a - ql_H_m
            sq_c3 = qt_30_a - qt_30_m
            sq_c4 = (r_v[Dh:] + mlp_fwd_only(*qt_u, torch.cat((ns_nx[Dh:], hf_Hm1, mu_nx[Dh:]), -1)).squeeze(-1)) - b_pred[Dh:, :, 4]

            for idx_l, (raw_y, pred_y) in enumerate(((g30_raw[Dh:], qt_30_a), (g100_raw[Dh:] if H >= 100 else g30_raw[Dh:], qt_H_a))):
                lvl_err[idx_l] += (raw_y.double() - pred_y.double()).square().sum(dim=1).cpu()
                lvl_sum[idx_l] += raw_y.double().sum(dim=1).cpu()
                lvl_sq[idx_l] += raw_y.double().square().sum(dim=1).cpu()
            lvl_n += g30_raw.shape[1]

            c_list = [
                r_v - r_v.mean(dim=1, keepdim=True),
                torch.cat((pl_c1, sq_c1), dim=0),
                torch.cat((pl_c2, sq_c2), dim=0),
                torch.cat((pl_c3, sq_c3), dim=0),
                torch.cat((pl_c4, sq_c4), dim=0),
            ]
            c_list = [v - v.mean(dim=1, keepdim=True) for v in c_list]
            t_list = [g30_y, g100_y, gtl_y, gF_y]

        for hi, sl in enumerate((slice(0, half_n), slice(half_n, EP_BLK * T_VALID))):
            mu_h, sc_h = mean_act_all(act_P_all, s_v[:, sl]), sc[:, sl]
            for ki in range(4):
                blk_truth[bi, ki, hi] = torch.autograd.grad((mu_h * sc_h * t_list[ki][:, sl, None]).sum(), act_P_all, retain_graph=True)[0].detach().double().cpu() / half_n
            for ci in range(5):
                blk_claim[bi, ci, hi] = torch.autograd.grad((mu_h * sc_h * c_list[ci][:, sl, None]).sum(), act_P_all, retain_graph=(ci < 4))[0].detach().double().cpu() / half_n

    lvl_r2 = []
    for idx_l in range(2):
        v = lvl_sq[idx_l] / lvl_n - (lvl_sum[idx_l] / lvl_n).square()
        lvl_r2.append((1.0 - (lvl_err[idx_l] / lvl_n) / v.clamp(min=1e-9)).tolist())
    print(f"  SHARED-Q level R2@30 : [" + " ".join(f"{x:+.2f}" for x in lvl_r2[0]) + f"] (eq={np.mean(lvl_r2[0]):+.3f})", flush=True)
    print(f"  SHARED-Q level R2@{H:<3d}: [" + " ".join(f"{x:+.2f}" for x in lvl_r2[1]) + f"] (eq={np.mean(lvl_r2[1]):+.3f})", flush=True)
    print(f"\n=== CUT-TAIL CHECK AT EP {ep} (Lead 5f2f4758, de637d55: turns {H+1}..{tail_end} vs turns 1..{H}) ===", flush=True)
    _summarize_cut_tail(blk_truth, "PLAIN (50076)", slice(0, Dh), H, tail_end, idx_H)
    _summarize_cut_tail(blk_truth, f"SHARED-Q H={H}", slice(Dh, D), H, tail_end, idx_H)

    arm_cfgs = [
        ("PLAIN (50076)", slice(0, Dh), ("r_real", "plain_live(b+V500)", "plain_real(r+V500)", "plain_b+V100", "plain_body")),
        (f"SHARED-Q H={H}", slice(Dh, D), ("r_real", f"sq_targ{H}(live)", f"sq_live{H}", "sq_targ30", f"sq_real{H-1}")),
    ]
    s30 = _summarize_critics(blk_truth, blk_claim, arm_cfgs, 0, 30)
    s100 = _summarize_critics(blk_truth, blk_claim, arm_cfgs, 1, 100)
    out_pt = os.path.join(sq_dir, f"grade_both_ep{ep:03d}.pt")
    torch.save(
        dict(
            ep=ep, H=H, tail_end=tail_end, fresh_rets=fresh_rets, lvl_r2_30=lvl_r2[0], lvl_r2_H=lvl_r2[1],
            blk_truth=blk_truth.float(), blk_claim=blk_claim.float(), s30=s30, s100=s100,
        ),
        out_pt,
    )
    print(f"  Saved {out_pt} | ep {ep} total wall time {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", default="both", choices=("49", "99", "both"))
    ap.add_argument("--sq-dir", default=SQ_DIR)
    ap.add_argument("--plain-dir", default=PLAIN_DIR)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    configure_runtime()
    eps = (49, 99) if args.ep == "both" else (int(args.ep),)
    for ep in eps:
        grade_both_arms(ep, args.sq_dir, args.plain_dir, num_threads=args.threads)


if __name__ == "__main__":
    main()
