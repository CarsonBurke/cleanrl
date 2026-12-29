"""End-of-life fresh-episode critic & 31-100 cut-tail grade for live Direct-Q vs Plain (Lead 37cb8fd2, 5f2f4758).

Loads the 16 final actors & critics at ep 99 (8 Plain from 50076 + 8 Direct-Q from one_life_direct_q_v1),
collects 512 brand-new fresh episodes per life (1,024 parallel envs x 8 chunks, ~25s), fits a strictly
2-fold out-of-fold state-only baseline V_oof(s) -> (G_{1..30}, G_{31..100}, G_{1..100}) (~5s, zero bias),
and evaluates via the all-turns Rao-Blackwellized clipped-Gaussian score ruler (16 blocks x 32 eps = 16+16 halves):
  1. Cut-tail check (Lead 5f2f4758, Item 176): |g_30|^2, |g_{31..100}|^2, |g_100|^2, ||g_{31..100}|| / ||g_30||,
     cos(g_30, g_{31..100}), and cos(g_30, g_100) for EVERY life in both arms.
  2. Final critic slope grades at k=30 and k=100:
       - Plain (8 lives):    rb_body + V(s2_body, 500) [live query], r_real + V(s_real, 500) [body-free diag]
       - Direct-Q (8 lives): Q_targ_30(s, a) [live query], Q_live_30(s, a), r_real + Q_targ_29(s_real, mu)
     Mends is measured against 1-turn real pay r_real (common body-free 1-turn anchor across both arms; plain
     mends vs rb_body also printed).

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/grade_live_direct_q_v1.py
"""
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
import mid_reach_critic_v1 as mr  # noqa: E402

DEV = torch.device("cuda")
O, A, W, AW = 17, 6, 256, 128
SIG = 0.1
H_EP = 1000
T_VALID = 900
Dh = 8
D = 2 * Dh         # 16 lives: 0..7 Plain (50076), 8..15 Direct-Q
R_COL = 64         # 16 x 64 = 1,024 parallel envs
N_CHUNKS = 8       # 8 x 64 = 512 brand-new fresh episodes/life
E_FRESH = R_COL * N_CHUNKS
EP_BLK = 32        # 16 blocks of 32 eps (16 + 16 split halves)
N_BLK = E_FRESH // EP_BLK

PLAIN_CKPT = "/var/tmp/oab/neon/one_life_sobolev_v2/one_life_sobolev_v2/ckpt_ep099.pt"
DQ_CKPT = "/var/tmp/oab/neon/one_life_direct_q_v1/one_life_direct_q_v1/ckpt_ep099.pt"
OUT_PT = "/var/tmp/oab/neon/one_life_direct_q_v1/grade_live_direct_q_v1.pt"


def fit_oof_baseline(S_tr: torch.Tensor, R_tr: torch.Tensor, sm: torch.Tensor, ss: torch.Tensor, seed: int):
    """Fit a fast 2x128 MLP V(ns) -> [G_{1..30}, G_{31..100}, G_{1..100}] strictly on one 256-ep fold (~2.5s)."""
    E_f = S_tr.shape[1]
    pr = torch.zeros(D, E_f, H_EP + 1, device=DEV, dtype=torch.float64)
    pr[:, :, 1:] = R_tr.double().cumsum(-1)
    y30 = (pr[:, :, 30 : T_VALID + 30] - pr[:, :, :T_VALID]).float().reshape(D, -1)
    ytl = (pr[:, :, 100 : T_VALID + 100] - pr[:, :, 30 : T_VALID + 30]).float().reshape(D, -1)
    y100 = (pr[:, :, 100 : T_VALID + 100] - pr[:, :, :T_VALID]).float().reshape(D, -1)
    Y = torch.stack((y30, ytl, y100), dim=-1)  # (D, N, 3)
    ym = Y.mean(dim=1, keepdim=True)
    ys = Y.std(dim=1, keepdim=True).clamp(min=1.0)
    Yn = (Y - ym) / ys
    NS = ((S_tr[:, :, :T_VALID].reshape(D, -1, O) - sm) / ss).clamp(-10.0, 10.0).contiguous()
    N = NS.shape[1]

    lay = FlatLayout(O, (128, 128), 3)
    m = BatchMLP(D, O, (128, 128), 3, [seed + i for i in range(D)], zero_last=True, device=DEV)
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


def ip(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return 0.5 * ((u[..., 0, :, :] * v[..., 1, :, :]).sum(-1) + (u[..., 1, :, :] * v[..., 0, :, :]).sum(-1))


def main():
    t0 = time.time()
    configure_runtime()
    pl = torch.load(PLAIN_CKPT, map_location=DEV, weights_only=False)
    dq = torch.load(DQ_CKPT, map_location=DEV, weights_only=False)
    H = int(dq["args"]["reach_h"])

    act_lay = FlatLayout(O, (AW, AW), A)
    body_lay = FlatLayout(O + A, (W, W, W), O + 1)
    tr_lay = FlatLayout(O + 1, (W, W, W), None)
    q_lay = FlatLayout(O + A, (W, W, W), 1)

    # Combine all 16 final actors [0..7 Plain, 8..15 Direct-Q] and their state normalizers
    act_P_all = torch.cat((pl["act_P"][:Dh].to(DEV), dq["act_P"][:Dh].to(DEV)), dim=0).detach().clone().requires_grad_(True)
    sm_all = torch.cat((
        torch.from_numpy(pl["norms"][:Dh, :O]).to(DEV),
        torch.from_numpy(dq["s_norms"][:Dh, :O]).to(DEV),
    ), dim=0).unsqueeze(1)
    ss_all = torch.cat((
        torch.from_numpy(pl["norms"][:Dh, O : 2 * O]).to(DEV),
        torch.from_numpy(dq["s_norms"][:Dh, O : 2 * O]).to(DEV),
    ), dim=0).unsqueeze(1)
    ym_pl = torch.from_numpy(pl["norms"][:Dh, 2 * O : 2 * O + O + 1]).to(DEV).unsqueeze(1)
    ys_pl = torch.from_numpy(pl["norms"][:Dh, 2 * O + O + 1 :]).to(DEV).unsqueeze(1)

    # Unpack Plain body + V critic
    body_pl = body_lay.unpack(pl["body_P"][:Dh].to(DEV).contiguous())
    v_tr_pl = tr_lay.unpack(pl["crit_tr_P"][0, 0].to(DEV).contiguous())
    hd_pl = pl["crit_hd_P"][0].to(DEV).contiguous()
    vW_pl = [*v_tr_pl[0], hd_pl[:, :W].reshape(Dh, W, 1)]
    vb_pl = [*v_tr_pl[1], hd_pl[:, W : W + 1].reshape(Dh, 1, 1)]
    vlw_pl, vlb_pl = v_tr_pl[2], v_tr_pl[3]

    # Unpack Direct-Q Q_targ_30, Q_live_30, Q_targ_29
    qt_all = dq["q_targ_P"].to(DEV).view(Dh, H, -1)
    ql_all = dq["q_P"].to(DEV).view(Dh, H, -1)
    q30_t = q_lay.unpack(qt_all[:, H - 1].contiguous())
    q30_l = q_lay.unpack(ql_all[:, H - 1].contiguous())
    q29_t = q_lay.unpack(qt_all[:, H - 2].contiguous())

    def norm_all(s):
        return ((s - sm_all) / ss_all).clamp(-10.0, 10.0)

    def mean_act_all(th, s):
        return mlp_fwd_only(*act_lay.unpack(th), norm_all(s)).clamp(-1.0, 1.0)

    # --- 1. Collect 512 brand-new fresh episodes/life across all 16 final actors (~22s) ---
    t_sim = time.time()
    n_env = D * R_COL
    env = make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=8)
    gen_col = torch.Generator(device=DEV).manual_seed(178000)
    S_cpu = torch.empty(D, E_FRESH, H_EP, O, dtype=torch.float32)
    A_cpu = torch.empty(D, E_FRESH, H_EP, A, dtype=torch.float32)
    R_cpu = torch.empty(D, E_FRESH, H_EP, dtype=torch.float32)
    for ch in range(N_CHUNKS):
        obs, _ = env.reset(seed=[178000 + ch * n_env + i for i in range(n_env)])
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
    print(f"Collected {E_FRESH} fresh eps x {D} lives in {time.time() - t_sim:.1f}s:", flush=True)
    print(f"  PLAIN   fresh mean ep ret: {[round(float(x), 0) for x in fresh_rets[:Dh]]} (mean {fresh_rets[:Dh].mean():.0f})", flush=True)
    print(f"  DIRECTQ fresh mean ep ret: {[round(float(x), 0) for x in fresh_rets[Dh:]]} (mean {fresh_rets[Dh:].mean():.0f})", flush=True)

    # --- 2. Fit strictly 2-fold out-of-fold state-only baseline V_oof on Fold A (0..255) and Fold B (256..511) ---
    t_b = time.time()
    half_e = E_FRESH // 2
    base_A = fit_oof_baseline(S_cpu[:, :half_e].to(DEV), R_cpu[:, :half_e].to(DEV), sm_all, ss_all, seed=17810)
    base_B = fit_oof_baseline(S_cpu[:, half_e:].to(DEV), R_cpu[:, half_e:].to(DEV), sm_all, ss_all, seed=17820)
    print(f"Fitted 2-fold OOF state-only baselines in {time.time() - t_b:.1f}s", flush=True)

    # --- 3. All-turns RB gradient accumulation across N_BLK = 16 blocks (32 eps = 16+16 split halves) ---
    # 3 truths [g_30, g_tail(31..100), g_100] + 4 claims per arm (aligned across D=16):
    #   claim 0: r_real (1-turn real pay anchor, body-free)
    #   claim 1: LIVE critic query [Plain: rb_body + V(s2_body, 500); Direct-Q: Q_targ_30(s, a)]
    #   claim 2: ALT  critic query [Plain: r_real + V(s_real, 500);  Direct-Q: Q_live_30(s, a)]
    #   claim 3: AUX  critic query [Plain: rb_body (body alone);     Direct-Q: r_real + Q_targ_29(s_real, mu)]
    W_act = act_P_all.shape[1]
    blk_truth = torch.zeros(N_BLK, 3, 2, D, W_act, dtype=torch.float64)
    blk_claim = torch.zeros(N_BLK, 4, 2, D, W_act, dtype=torch.float64)
    t_g = time.time()
    half_n = (EP_BLK // 2) * T_VALID
    for bi in range(N_BLK):
        e0, e1 = bi * EP_BLK, (bi + 1) * EP_BLK
        s_ep = S_cpu[:, e0:e1].to(DEV)
        a_ep = A_cpu[:, e0:e1].to(DEV)
        r_ep = R_cpu[:, e0:e1].to(DEV)
        pr = torch.zeros(D, EP_BLK, H_EP + 1, device=DEV, dtype=torch.float64)
        pr[:, :, 1:] = r_ep.double().cumsum(-1)

        s_v = s_ep[:, :, :T_VALID].reshape(D, EP_BLK * T_VALID, O)
        s_nx = s_ep[:, :, 1 : T_VALID + 1].reshape(D, EP_BLK * T_VALID, O)
        a_v = a_ep[:, :, :T_VALID].reshape(D, EP_BLK * T_VALID, A)
        r_v = r_ep[:, :, :T_VALID].reshape(D, EP_BLK * T_VALID)
        ns_v = norm_all(s_v)
        ns_nx = norm_all(s_nx)

        with torch.no_grad():
            mu_v = mean_act_all(act_P_all, s_v)
            mu_nx = mean_act_all(act_P_all, s_nx)
            sc = mr.clipped_gauss_rb_score(a_v, mu_v, SIG)

            # Strictly OOF baseline: Fold A blocks (0..7) use base_B; Fold B blocks (8..15) use base_A!
            b_lay, b_P, b_ym, b_ys = base_B if bi < N_BLK // 2 else base_A
            b_pred = mlp_fwd_only(*b_lay.unpack(b_P), ns_v) * b_ys + b_ym  # (D, N, 3)

            g30_y = (pr[:, :, 30 : T_VALID + 30] - pr[:, :, :T_VALID]).float().reshape(D, -1) - b_pred[:, :, 0]
            gtl_y = (pr[:, :, 100 : T_VALID + 100] - pr[:, :, 30 : T_VALID + 30]).float().reshape(D, -1) - b_pred[:, :, 1]
            g100_y = (pr[:, :, 100 : T_VALID + 100] - pr[:, :, :T_VALID]).float().reshape(D, -1) - b_pred[:, :, 2]

            # Plain claims (lanes 0..7)
            yb = mlp_fwd_only(*body_pl, torch.cat((ns_v[:Dh], a_v[:Dh]), -1)) * ys_pl + ym_pl
            s2_b, rb_b = s_v[:Dh] + yb[:, :, :O], yb[:, :, O]
            ns2_b = ((s2_b - sm_all[:Dh]) / ss_all[:Dh]).clamp(-10.0, 10.0)
            h500 = torch.full((Dh, s_v.shape[1], 1), 500.0, device=DEV)
            v500 = lambda ns_in: (h500 * mlp_fwd_only(vW_pl, vb_pl, vlw_pl, vlb_pl, torch.cat((ns_in, h500 / float(H_EP)), -1))).squeeze(-1)
            v500_s = v500(ns_v[:Dh])
            pl_c1 = rb_b + v500(ns2_b) - v500_s
            pl_c2 = r_v[:Dh] + v500(ns_nx[:Dh]) - v500_s
            pl_c3 = rb_b

            # Direct-Q claims (lanes 8..15)
            dq_c1 = mlp_fwd_only(*q30_t, torch.cat((ns_v[Dh:], a_v[Dh:]), -1)).squeeze(-1) - mlp_fwd_only(*q30_t, torch.cat((ns_v[Dh:], mu_v[Dh:]), -1)).squeeze(-1)
            dq_c2 = mlp_fwd_only(*q30_l, torch.cat((ns_v[Dh:], a_v[Dh:]), -1)).squeeze(-1) - mlp_fwd_only(*q30_l, torch.cat((ns_v[Dh:], mu_v[Dh:]), -1)).squeeze(-1)
            dq_c3 = r_v[Dh:] + mlp_fwd_only(*q29_t, torch.cat((ns_nx[Dh:], mu_nx[Dh:]), -1)).squeeze(-1) - mlp_fwd_only(*q29_t, torch.cat((ns_v[Dh:], mu_v[Dh:]), -1)).squeeze(-1)

            c_list = [
                r_v - r_v.mean(dim=1, keepdim=True),
                torch.cat((pl_c1, dq_c1), dim=0),
                torch.cat((pl_c2, dq_c2), dim=0),
                torch.cat((pl_c3, dq_c3), dim=0),
            ]
            c_list = [v - v.mean(dim=1, keepdim=True) for v in c_list]
            t_list = [g30_y, gtl_y, g100_y]

        for hi, sl in enumerate((slice(0, half_n), slice(half_n, EP_BLK * T_VALID))):
            mu_h = mean_act_all(act_P_all, s_v[:, sl])
            sc_h = sc[:, sl]
            for ki in range(3):
                blk_truth[bi, ki, hi] = torch.autograd.grad((mu_h * sc_h * t_list[ki][:, sl, None]).sum(), act_P_all, retain_graph=True)[0].detach().double().cpu() / half_n
            for ci in range(4):
                blk_claim[bi, ci, hi] = torch.autograd.grad((mu_h * sc_h * c_list[ci][:, sl, None]).sum(), act_P_all, retain_graph=(ci < 3))[0].detach().double().cpu() / half_n

    print(f"Computed all-turns RB gradients on {E_FRESH} fresh eps x {D} lives in {time.time() - t_g:.1f}s", flush=True)

    # --- 4. Summarize cut-tail (turns 31..100 vs 1..30) AND final critic steering grades ---
    tot_t = blk_truth.sum(0)
    tot_c = blk_claim.sum(0)

    def cut_stats(t_avg):
        g30, gtl, g100 = t_avg[0], t_avg[1], t_avg[2]
        n30, ntl, n100 = ip(g30, g30), ip(gtl, gtl), ip(g100, g100)
        rat = (ntl.clamp(min=0.0) / n30.clamp(min=1e-9)).sqrt()
        c_30_tl = ip(g30, gtl) / (n30.clamp(min=1e-9) * ntl.clamp(min=1e-9)).sqrt()
        c_30_100 = ip(g30, g100) / (n30.clamp(min=1e-9) * n100.clamp(min=1e-9)).sqrt()
        return torch.stack((n30, ntl, n100, rat, c_30_tl, c_30_100))  # (6, D)

    cv = cut_stats(tot_t / N_BLK)
    c_jk = torch.stack([cut_stats((tot_t - blk_truth[b]) / (N_BLK - 1)) for b in range(N_BLK)])
    c_se = ((N_BLK - 1) / N_BLK * (c_jk - c_jk.mean(0)).square().sum(0)).sqrt()

    print("\n=== CUT-TAIL CHECK AT EP 99 (Lead 5f2f4758, Item 176: turns 31..100 vs turns 1..30) ===", flush=True)
    for arm_lbl, sl in (("PLAIN (50076)", slice(0, Dh)), ("DIRECT-Q H=30", slice(Dh, D))):
        print(f"  [{arm_lbl}] (lives c0..c7):", flush=True)
        print("    |g_30|^2      :", " ".join(f"{a:5.1f}±{b:4.1f}" for a, b in zip(cv[0, sl].tolist(), c_se[0, sl].tolist())), flush=True)
        print("    |g_31..100|^2 :", " ".join(f"{a:5.1f}±{b:4.1f}" for a, b in zip(cv[1, sl].tolist(), c_se[1, sl].tolist())), flush=True)
        print("    |g_100|^2     :", " ".join(f"{a:5.1f}±{b:4.1f}" for a, b in zip(cv[2, sl].tolist(), c_se[2, sl].tolist())), flush=True)
        print("    |tail|/|g_30| :", " ".join(f"{a:5.2f}±{b:4.2f}" for a, b in zip(cv[3, sl].tolist(), c_se[3, sl].tolist())), f"| eq={cv[3, sl].mean():.2f}±{((N_BLK-1)/N_BLK*(c_jk[:,3,sl].mean(1)-c_jk[:,3,sl].mean(1).mean()).square().sum()).sqrt():.2f}", flush=True)
        print("    cos(30, tail) :", " ".join(f"{a:+5.2f}±{b:4.2f}" for a, b in zip(cv[4, sl].tolist(), c_se[4, sl].tolist())), f"| eq={cv[4, sl].mean():+.3f}±{((N_BLK-1)/N_BLK*(c_jk[:,4,sl].mean(1)-c_jk[:,4,sl].mean(1).mean()).square().sum()).sqrt():.3f}", flush=True)
        print("    cos(30, 100)  :", " ".join(f"{a:+5.2f}±{b:4.2f}" for a, b in zip(cv[5, sl].tolist(), c_se[5, sl].tolist())), f"| eq={cv[5, sl].mean():+.3f}±{((N_BLK-1)/N_BLK*(c_jk[:,5,sl].mean(1)-c_jk[:,5,sl].mean(1).mean()).square().sum()).sqrt():.3f}", flush=True)

    def crit_grade(t_avg, c_avg, ki):
        g, h = t_avg[ki], c_avg[0]  # h = 1-turn real pay anchor
        gg, dgdg = ip(g, g).clamp(min=1e-9), ip(g - h, g - h).clamp(min=1e-9)
        rows = []
        for ci in range(4):
            q = c_avg[ci]
            c = ip(g, q) / (gg * ip(q, q).clamp(min=1e-9)).sqrt()
            sz = (ip(q, q).clamp(min=0.0) / gg).sqrt()
            m = (2 * ip(g - h, q - h) - ip(q - h, q - h)) / dgdg
            rows.append(torch.stack((c, sz, m)))
        return torch.stack(rows)  # (4, 3, D)

    for ki, kh in ((0, 30), (2, 100)):
        gv = crit_grade(tot_t / N_BLK, tot_c / N_BLK, ki)
        g_jk = torch.stack([crit_grade((tot_t - blk_truth[b]) / (N_BLK - 1), (tot_c - blk_claim[b]) / (N_BLK - 1), ki) for b in range(N_BLK)])
        g_se = ((N_BLK - 1) / N_BLK * (g_jk - g_jk.mean(0)).square().sum(0)).sqrt()
        print(f"\n=== FINAL CRITIC SLOPE GRADE AT k={kh} (fresh {E_FRESH} eps/life, mends vs 1-turn real pay) ===", flush=True)
        arm_cfgs = [
            ("PLAIN (50076)", slice(0, Dh), ("r_real", "plain_live(b+V500)", "plain_real(r+V500)", "plain_body")),
            ("DIRECT-Q H=30", slice(Dh, D), ("r_real", "dq_targ30(live)", "dq_live30", "dq_real29")),
        ]
        for arm_lbl, sl, q_nms in arm_cfgs:
            print(f"  [{arm_lbl}]:", flush=True)
            for ci, qn in enumerate(q_nms):
                c_l, sz_l, m_l = gv[ci, 0, sl], gv[ci, 1, sl], gv[ci, 2, sl]
                c_eq = float(c_l.mean())
                c_eq_se = float(((N_BLK - 1) / N_BLK * (g_jk[:, ci, 0, sl].mean(1) - g_jk[:, ci, 0, sl].mean(1).mean()).square().sum()).sqrt())
                m_eq = float(m_l.mean())
                m_eq_se = float(((N_BLK - 1) / N_BLK * (g_jk[:, ci, 2, sl].mean(1) - g_jk[:, ci, 2, sl].mean(1).mean()).square().sum()).sqrt())
                print(
                    f"    {qn:18s} cos [" + " ".join(f"{x:+.2f}" for x in c_l.tolist()) + f"] eq={c_eq:+.3f}±{c_eq_se:.3f} | "
                    f"sz_med={float(sz_l.median()):.2f} | mends [" + " ".join(f"{x:+.2f}" for x in m_l.tolist()) + f"] eq={m_eq:+.3f}±{m_eq_se:.3f}",
                    flush=True,
                )

    torch.save(
        dict(fresh_rets=fresh_rets, blk_truth=blk_truth.float(), blk_claim=blk_claim.float(), cut_val=cv, cut_se=c_se),
        OUT_PT,
    )
    print(f"\nSaved {OUT_PT} | total wall time {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
