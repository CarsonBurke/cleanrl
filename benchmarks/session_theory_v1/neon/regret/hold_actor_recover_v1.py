"""Part B (Lead 72e2618f): Hold Part A's ep-99 actor STILL, train the SAME critic on its saved lived rows.

Starting from Part A's (one_life_shared_q_v2_b256) exact ep-99 state (q_P, q_targ_P, q_m1, q_m2, pow_q,
frozen ep-99 act_P & s_norms, and all 100,000 lived rows per life across all 8 lives):
  - Collect 512 brand-new fresh episodes/life ONCE for the 8 frozen ep-99 actors (precomputing 2-fold OOF
    state-only baselines and exact fresh k=30 & k=100 RB truth gradients).
  - Run 37,200 MORE updates of the exact same Shared-Q critic (B_q=256, H=100, lr=3e-4 constant, alpha=0.1,
    unweighted MSE, M_NEXT=1 under frozen ep-99 actor) on A's saved lived rows.
  - Grade sq_targ100, sq_live100, sq_targ30, and sq_real99 (plus level R2@30 and R2@100) at k=30 (primary)
    and k=100 at U = 0, 1,240, 4,960, and 37,200 updates (plus trailing 25% weight average `avg` at 37,200
    as a diagnostic for constant-LR jitter).

SCOPE NOTE (Lead 72e2618f):
  Recovery when holding the actor still does NOT by itself separate "actor exhausted/climbed the head" from
  "critic lags behind a moving actor". Grading at U = 1,240 and 4,960 beside 37,200 tracks recovery speed.

Fixed reading rule (Lead 72e2618f, fixed BEFORE running):
  - Primary: sq_targ100 equal-life cosine at k=30 across all 8 lives at U = 0, 1240, 4960, 37200.
    If it returns from near 0 (U=0) to >= 0.50 at U=37,200, the moving-actor explanations ("exhausted" /
    "lag") survive; if it stays near 0 (< 0.25), BOTH are refuted and the live rows or moving net are to blame.

Pre-registered guesses (Neon, fixed BEFORE running):
  - U = 0     : sq_targ100@30 in [-0.05, +0.20], sq_targ30@30 in [+0.20, +0.45], sq_real99@30 in [+0.35, +0.60].
  - U = 1,240 : sq_targ100@30 in [+0.10, +0.35].
  - U = 4,960 : sq_targ100@30 in [+0.25, +0.55].
  - U = 37,200: sq_targ100@30 in [+0.45, +0.72] (65% >= 0.50, 25% partial 0.25-0.50, 10% < 0.25);
    sq_targ30@30 in [+0.55, +0.80], sq_real99@30 in [+0.60, +0.85].

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/hold_actor_recover_v1.py
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch._dynamo

torch._dynamo.config.trace_autograd_ops = True

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import FlatLayout, adam_flat_1, mlp_fwd_only  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from grade_live_shared_q_v1 import (  # noqa: E402
    A, AW, DEV, Dh, E_FRESH, EP_BLK, H_EP, N_BLK, N_CHUNKS, O, R_COL, SIG, T_VALID, W,
    clipped_gauss_rb_score, feat_h, fit_oof_baseline, ip,
)

DEFAULT_DIR = "/var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=DEFAULT_DIR)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    configure_runtime()
    ckpt = torch.load(os.path.join(args.run_dir, "ckpt_ep099.pt"), map_location=DEV, weights_only=False)
    traj = torch.load(os.path.join(args.run_dir, "traj_life.pt"), map_location="cpu", weights_only=False)
    run_args = ckpt["args"]
    H = int(run_args["reach_h"])
    Bq = int(run_args["batch_size_q"])
    lr_q = float(run_args["lr_q"])
    alpha_copy = float(run_args["alpha_copy"])
    max_gn_q = float(run_args["max_grad_norm_q"])

    act_lay = FlatLayout(O, (AW, AW), A)
    q_lay = FlatLayout(O + 3 + A, (W, W, W), 1)
    act_P = ckpt["act_P"].detach().to(DEV).clone().requires_grad_(True)
    sm = torch.from_numpy(ckpt["s_norms"][:, :O]).to(DEV).unsqueeze(1)
    ss = torch.from_numpy(ckpt["s_norms"][:, O : 2 * O]).to(DEV).unsqueeze(1)

    q_P = ckpt["q_P"].detach().to(DEV).clone().requires_grad_(True)
    q_targ_P = ckpt["q_targ_P"].detach().to(DEV).clone()
    q_avg_P = q_targ_P.detach().clone()
    q_m1 = ckpt["q_m1"].detach().to(DEV).clone()
    q_m2 = ckpt["q_m2"].detach().to(DEV).clone()
    pow_q = ckpt["pow_q"].detach().to(DEV).clone()

    # Load all 100,000 lived rows per life onto GPU once (131 MB) and pre-normalize under frozen ep-99 s_norms
    life = traj["life"].to(DEV)  # (8, 100000, 41)
    N_ROW = life.shape[1]
    NS_life = ((life[:, :, :O] - sm) / ss).clamp(-10.0, 10.0).contiguous()
    A_life = life[:, :, O : O + A].contiguous()
    NSN_life = ((life[:, :, O + A : 2 * O + A] - sm) / ss).clamp(-10.0, 10.0).contiguous()
    R_life = life[:, :, 2 * O + A].contiguous()
    with torch.no_grad():
        MU_nx_life = mlp_fwd_only(*act_lay.unpack(act_P.detach()), NSN_life).clamp(-1.0, 1.0).contiguous()
    del life, traj

    def norm_s(s):
        return ((s - sm) / ss).clamp(-10.0, 10.0)

    def mean_act(th, s):
        return mlp_fwd_only(*act_lay.unpack(th), norm_s(s)).clamp(-1.0, 1.0)

    # --- 1. Collect 512 fresh episodes/life ONCE for the 8 frozen ep-99 actors ---
    t_sim = time.time()
    n_env = Dh * R_COL
    env = make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=args.threads)
    gen_col = torch.Generator(device=DEV).manual_seed(198000)
    S_cpu = torch.empty(Dh, E_FRESH, H_EP, O, dtype=torch.float32)
    A_cpu = torch.empty(Dh, E_FRESH, H_EP, A, dtype=torch.float32)
    R_cpu = torch.empty(Dh, E_FRESH, H_EP, dtype=torch.float32)
    for ch in range(N_CHUNKS):
        obs, _ = env.reset(seed=[198000 + ch * n_env + i for i in range(n_env)])
        env._episode_lengths[:] = 0
        e0, e1 = ch * R_COL, (ch + 1) * R_COL
        with torch.no_grad():
            for t in range(H_EP):
                s_np = obs.astype(np.float32).reshape(Dh, R_COL, O)
                s_t = torch.from_numpy(s_np).to(DEV)
                a_t = (mean_act(act_P, s_t) + SIG * torch.randn(Dh, R_COL, A, generator=gen_col, device=DEV)).clamp(-1.0, 1.0)
                a_np = a_t.cpu().numpy()
                obs, pay, term, trunc, _ = env.step(a_np.reshape(n_env, A))
                if t < H_EP - 1:
                    assert not np.any(term) and not np.any(trunc)
                S_cpu[:, e0:e1, t] = torch.from_numpy(s_np)
                A_cpu[:, e0:e1, t] = torch.from_numpy(a_np)
                R_cpu[:, e0:e1, t] = torch.from_numpy(pay.astype(np.float32).reshape(Dh, R_COL))
    env.close()
    fresh_rets = R_cpu.double().sum(dim=2).mean(dim=1).numpy()
    print(f"Part B: collected {E_FRESH} fresh eps x {Dh} frozen ep-99 actors in {time.time()-t_sim:.1f}s", flush=True)
    print(f"  fresh ep-99 ret: {[round(float(x), 0) for x in fresh_rets]} (mean {fresh_rets.mean():.0f})", flush=True)

    # --- 2. Precompute 2-fold OOF baselines for [G_30, G_100] and exact fresh truth + r_real gradients ONCE ---
    t_b = time.time()
    half_e = E_FRESH // 2
    bases = []
    for f_idx, (e0, e1) in enumerate(((0, half_e), (half_e, E_FRESH))):
        Sf, Rf = S_cpu[:, e0:e1].to(DEV), R_cpu[:, e0:e1].to(DEV)
        pr = torch.zeros(Dh, half_e, H_EP + 1, device=DEV, dtype=torch.float64)
        pr[:, :, 1:] = Rf.double().cumsum(-1)
        y30 = (pr[:, :, 30 : T_VALID + 30] - pr[:, :, :T_VALID]).float().reshape(Dh, -1)
        y100 = (pr[:, :, 100 : T_VALID + 100] - pr[:, :, :T_VALID]).float().reshape(Dh, -1)
        bases.append(fit_oof_baseline(Sf[:, :, :T_VALID].reshape(Dh, -1, O), torch.stack((y30, y100), -1), sm, ss, seed=19810 + 10 * f_idx))
        del Sf, Rf, pr

    W_act = act_P.shape[1]
    blk_truth = torch.zeros(N_BLK, 2, 2, Dh, W_act, dtype=torch.float64)
    blk_rreal = torch.zeros(N_BLK, 2, Dh, W_act, dtype=torch.float64)
    half_n = (EP_BLK // 2) * T_VALID
    for bi in range(N_BLK):
        e0, e1 = bi * EP_BLK, (bi + 1) * EP_BLK
        s_ep, a_ep, r_ep = S_cpu[:, e0:e1].to(DEV), A_cpu[:, e0:e1].to(DEV), R_cpu[:, e0:e1].to(DEV)
        pr = torch.zeros(Dh, EP_BLK, H_EP + 1, device=DEV, dtype=torch.float64)
        pr[:, :, 1:] = r_ep.double().cumsum(-1)
        s_v = s_ep[:, :, :T_VALID].reshape(Dh, -1, O)
        a_v = a_ep[:, :, :T_VALID].reshape(Dh, -1, A)
        r_v = r_ep[:, :, :T_VALID].reshape(Dh, -1)
        ns_v = norm_s(s_v)
        with torch.no_grad():
            mu_v = mean_act(act_P, s_v)
            sc = clipped_gauss_rb_score(a_v, mu_v, SIG)
            b_lay, b_P, b_ym, b_ys = bases[1] if bi < N_BLK // 2 else bases[0]
            b_pred = mlp_fwd_only(*b_lay.unpack(b_P), ns_v) * b_ys + b_ym
            g30_y = (pr[:, :, 30 : T_VALID + 30] - pr[:, :, :T_VALID]).float().reshape(Dh, -1) - b_pred[:, :, 0]
            g100_y = (pr[:, :, 100 : T_VALID + 100] - pr[:, :, :T_VALID]).float().reshape(Dh, -1) - b_pred[:, :, 1]
            rv_c = r_v - r_v.mean(dim=1, keepdim=True)
        for hi, sl in enumerate((slice(0, half_n), slice(half_n, EP_BLK * T_VALID))):
            mu_h, sc_h = mean_act(act_P, s_v[:, sl]), sc[:, sl]
            blk_truth[bi, 0, hi] = torch.autograd.grad((mu_h * sc_h * g30_y[:, sl, None]).sum(), act_P, retain_graph=True)[0].detach().double().cpu() / half_n
            blk_truth[bi, 1, hi] = torch.autograd.grad((mu_h * sc_h * g100_y[:, sl, None]).sum(), act_P, retain_graph=True)[0].detach().double().cpu() / half_n
            blk_rreal[bi, hi] = torch.autograd.grad((mu_h * sc_h * rv_c[:, sl, None]).sum(), act_P)[0].detach().double().cpu() / half_n
    del bases
    print(f"Precomputed fresh k=30 & k=100 truth gradients in {time.time()-t_b:.1f}s", flush=True)

    # Check truth norms & resolved lives
    tot_t = blk_truth.sum(0)
    tot_r = blk_rreal.sum(0)
    for ki, kh in ((0, 30), (1, 100)):
        n_v = ip(tot_t[ki] / N_BLK, tot_t[ki] / N_BLK)
        n_jk = torch.stack([ip((tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1), (tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1)) for b in range(N_BLK)])
        n_se = ((N_BLK - 1) / N_BLK * (n_jk - n_jk.mean(0)).square().sum(0)).sqrt()
        print(f"  |g_{kh:3d}|^2: " + " ".join(f"{float(a):5.1f}±{float(b):4.1f}" for a, b in zip(n_v, n_se)), flush=True)

    hf_30 = feat_h(torch.full((Dh, EP_BLK * T_VALID, 1), 30.0, device=DEV), float(H))
    hf_H = feat_h(torch.full((Dh, EP_BLK * T_VALID, 1), float(H), device=DEV), float(H))
    hf_Hm1 = feat_h(torch.full((Dh, EP_BLK * T_VALID, 1), float(H - 1), device=DEV), float(H))

    def grade_critic(tag: str, qt_P: torch.Tensor, ql_P: torch.Tensor, extra_P: torch.Tensor | None = None):
        t_g = time.time()
        qt_u = q_lay.unpack(qt_P.detach().contiguous())
        ql_u = q_lay.unpack(ql_P.detach().contiguous())
        ex_u = q_lay.unpack(extra_P.detach().contiguous()) if extra_P is not None else None
        # Fit quick 2-fold OOF baseline for sq_real99 (r + Q_targ(s', 99, mu')) so its variance is cleanly stripped
        aux_bases = []
        for f_idx, (e0, e1) in enumerate(((0, half_e), (half_e, E_FRESH))):
            Sf, Rf = S_cpu[:, e0:e1].to(DEV), R_cpu[:, e0:e1].to(DEV)
            y_aux = torch.empty(Dh, half_e * T_VALID, device=DEV, dtype=torch.float32)
            with torch.no_grad():
                for c0 in range(0, half_e, EP_BLK):
                    c1 = c0 + EP_BLK
                    sn_c = Sf[:, c0:c1, 1 : T_VALID + 1].reshape(Dh, -1, O)
                    rv_c = Rf[:, c0:c1, :T_VALID].reshape(Dh, -1)
                    nsn_c = norm_s(sn_c)
                    mun_c = mean_act(act_P, sn_c)
                    y_aux[:, c0 * T_VALID : c1 * T_VALID] = rv_c + mlp_fwd_only(*qt_u, torch.cat((nsn_c, hf_Hm1, mun_c), -1)).squeeze(-1)
            aux_bases.append(fit_oof_baseline(Sf[:, :, :T_VALID].reshape(Dh, -1, O), y_aux.unsqueeze(-1), sm, ss, seed=19900 + 10 * f_idx))
            del Sf, Rf, y_aux

        n_c = 5 if ex_u is not None else 4
        blk_c = torch.zeros(N_BLK, n_c, 2, Dh, W_act, dtype=torch.float64)
        lvl_err = torch.zeros(2, Dh, dtype=torch.float64)
        lvl_sum = torch.zeros(2, Dh, dtype=torch.float64)
        lvl_sq = torch.zeros(2, Dh, dtype=torch.float64)
        lvl_n = 0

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
                mu_v, mu_nx = mean_act(act_P, s_v), mean_act(act_P, s_nx)
                sc = clipped_gauss_rb_score(a_v, mu_v, SIG)
                b_lay, b_P, b_ym, b_ys = aux_bases[1] if bi < N_BLK // 2 else aux_bases[0]
                b_aux = (mlp_fwd_only(*b_lay.unpack(b_P), ns_v) * b_ys + b_ym).squeeze(-1)

                g30_raw = (pr[:, :, 30 : T_VALID + 30] - pr[:, :, :T_VALID]).float().reshape(Dh, -1)
                g100_raw = (pr[:, :, 100 : T_VALID + 100] - pr[:, :, :T_VALID]).float().reshape(Dh, -1)
                qt_H_a = mlp_fwd_only(*qt_u, torch.cat((ns_v, hf_H, a_v), -1)).squeeze(-1)
                qt_H_m = mlp_fwd_only(*qt_u, torch.cat((ns_v, hf_H, mu_v), -1)).squeeze(-1)
                ql_H_a = mlp_fwd_only(*ql_u, torch.cat((ns_v, hf_H, a_v), -1)).squeeze(-1)
                ql_H_m = mlp_fwd_only(*ql_u, torch.cat((ns_v, hf_H, mu_v), -1)).squeeze(-1)
                qt_30_a = mlp_fwd_only(*qt_u, torch.cat((ns_v, hf_30, a_v), -1)).squeeze(-1)
                qt_30_m = mlp_fwd_only(*qt_u, torch.cat((ns_v, hf_30, mu_v), -1)).squeeze(-1)
                qt_nx = mlp_fwd_only(*qt_u, torch.cat((ns_nx, hf_Hm1, mu_nx), -1)).squeeze(-1)

                for idx_l, (raw_y, pred_y) in enumerate(((g30_raw, qt_30_a), (g100_raw, qt_H_a))):
                    lvl_err[idx_l] += (raw_y.double() - pred_y.double()).square().sum(dim=1).cpu()
                    lvl_sum[idx_l] += raw_y.double().sum(dim=1).cpu()
                    lvl_sq[idx_l] += raw_y.double().square().sum(dim=1).cpu()
                lvl_n += g30_raw.shape[1]

                cs = [
                    qt_H_a - qt_H_m,
                    ql_H_a - ql_H_m,
                    qt_30_a - qt_30_m,
                    r_v + qt_nx - b_aux,
                ]
                if ex_u is not None:
                    ex_a = mlp_fwd_only(*ex_u, torch.cat((ns_v, hf_H, a_v), -1)).squeeze(-1)
                    ex_m = mlp_fwd_only(*ex_u, torch.cat((ns_v, hf_H, mu_v), -1)).squeeze(-1)
                    cs.append(ex_a - ex_m)
                cs = [v - v.mean(dim=1, keepdim=True) for v in cs]

            for hi, sl in enumerate((slice(0, half_n), slice(half_n, EP_BLK * T_VALID))):
                mu_h, sc_h = mean_act(act_P, s_v[:, sl]), sc[:, sl]
                for ci in range(n_c):
                    blk_c[bi, ci, hi] = torch.autograd.grad((mu_h * sc_h * cs[ci][:, sl, None]).sum(), act_P, retain_graph=(ci + 1 < n_c))[0].detach().double().cpu() / half_n

        del aux_bases
        r2_30 = (1.0 - (lvl_err[0] / lvl_n) / (lvl_sq[0] / lvl_n - (lvl_sum[0] / lvl_n).square()).clamp(min=1e-9)).tolist()
        r2_100 = (1.0 - (lvl_err[1] / lvl_n) / (lvl_sq[1] / lvl_n - (lvl_sum[1] / lvl_n).square()).clamp(min=1e-9)).tolist()
        tot_c = blk_c.sum(0)
        q_nms = ["sq_targ100", "sq_live100", "sq_targ30", "sq_real99"] + (["sq_avg100"] if ex_u is not None else [])
        print(f"\n=== [{tag}] (grade {time.time()-t_g:.1f}s) | R2@30 eq={np.mean(r2_30):+.3f} | R2@100 eq={np.mean(r2_100):+.3f} ===", flush=True)
        out = dict(tag=tag, r2_30=r2_30, r2_100=r2_100, metrics={})
        for ki, kh in ((0, 30), (1, 100)):
            g, h = tot_t[ki] / N_BLK, tot_r / N_BLK
            gg, dgdg = ip(g, g), ip(g - h, g - h).clamp(min=1e-9)
            n_jk = torch.stack([ip((tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1), (tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1)) for b in range(N_BLK)])
            n_se = ((N_BLK - 1) / N_BLK * (n_jk - n_jk.mean(0)).square().sum(0)).sqrt()
            res = gg > 2.0 * n_se
            print(f"  [k={kh:3d}] (resolved |g|^2 > 2SE: {int(res.sum())}/8):", flush=True)
            for ci, qn in enumerate(q_nms):
                q = tot_c[ci] / N_BLK
                qq, gq = ip(q, q), ip(g, q)
                c_l = torch.where((gg > 1e-6) & (qq > 1e-6), gq / (gg.clamp(min=1e-6) * qq.clamp(min=1e-6)).sqrt(), torch.full_like(gg, float("nan")))
                sz_l = (qq.clamp(min=0.0) / gg.clamp(min=1e-6)).sqrt()
                m_l = (2 * ip(g - h, q - h) - ip(q - h, q - h)) / dgdg
                c_pool = float(gq.sum() / (gg.sum().clamp(min=1e-9) * qq.sum().clamp(min=1e-9)).sqrt())
                # Clean jackknife SE on resolved lives (if all 8 resolved, equals full eq-life SE!)
                ok = res & torch.isfinite(c_l)
                if ok.any():
                    def _eq_c(t_a, c_a):
                        g_, q_ = t_a[ki], c_a[ci]
                        return (ip(g_, q_)[ok] / (ip(g_, g_)[ok].clamp(min=1e-9) * ip(q_, q_)[ok].clamp(min=1e-9)).sqrt()).mean()
                    jk_c = torch.stack([_eq_c((tot_t - blk_truth[b]) / (N_BLK - 1), (tot_c - blk_c[b]) / (N_BLK - 1)) for b in range(N_BLK)])
                    c_eq = float(c_l[ok].mean())
                    c_se = float(((N_BLK - 1) / N_BLK * (jk_c - jk_c.mean()).square().sum()).sqrt())
                else:
                    c_eq, c_se = float("nan"), float("nan")
                jk_m = torch.stack([
                    ((2 * ip((tot_t[ki] - blk_truth[b, ki] - (tot_r - blk_rreal[b])) / (N_BLK - 1), (tot_c[ci] - blk_c[b, ci] - (tot_r - blk_rreal[b])) / (N_BLK - 1))
                      - ip((tot_c[ci] - blk_c[b, ci] - (tot_r - blk_rreal[b])) / (N_BLK - 1), (tot_c[ci] - blk_c[b, ci] - (tot_r - blk_rreal[b])) / (N_BLK - 1)))
                     / ip((tot_t[ki] - blk_truth[b, ki] - (tot_r - blk_rreal[b])) / (N_BLK - 1), (tot_t[ki] - blk_truth[b, ki] - (tot_r - blk_rreal[b])) / (N_BLK - 1)).clamp(min=1e-9)).mean()
                    for b in range(N_BLK)
                ])
                m_eq, m_se = float(m_l.mean()), float(((N_BLK - 1) / N_BLK * (jk_m - jk_m.mean()).square().sum()).sqrt())
                c_str = " ".join(f"{x:+.2f}" if math.isfinite(x) else " n/a " for x in c_l.tolist())
                print(
                    f"    {qn:11s} cos [{c_str}] eq_res={c_eq:+.3f}±{c_se:.3f} pool8={c_pool:+.3f} | "
                    f"sz={float(sz_l.median()):.2f} | mends={m_eq:+.3f}±{m_se:.3f}",
                    flush=True,
                )
                out["metrics"][(kh, qn)] = dict(cos=c_l.tolist(), eq_res=c_eq, eq_se=c_se, pool8=c_pool, mends=m_l.tolist(), m_eq=m_eq)
        return out

    # --- 3. Exact same Shared-Q critic update on A's saved lived rows, frozen ep-99 actor ---
    l2 = torch.arange(Dh, device=DEV)[:, None]

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def one_q_step(ix, h_in, z_n, avg_w):
        ns = NS_life[l2, ix]
        a = A_life[l2, ix]
        nsn = NSN_life[l2, ix]
        r = R_life[l2, ix]
        mun = MU_nx_life[l2, ix]

        pow_q[0].mul_(0.9)
        pow_q[1].mul_(0.999)
        b1_inv = 1.0 / (1.0 - pow_q[0])
        b2_inv_s = torch.rsqrt(1.0 - pow_q[1])

        with torch.no_grad():
            an = (mun + SIG * z_n).clamp(-1.0, 1.0)
            hfn = feat_h((h_in - 1).float().unsqueeze(-1), float(H))
            qn = mlp_fwd_only(*q_lay.unpack(q_targ_P), torch.cat((nsn, hfn, an), dim=-1)).squeeze(-1)
            y = r + (h_in > 1).float() * qn

        hf = feat_h(h_in.float().unsqueeze(-1), float(H))
        pq = mlp_fwd_only(*q_lay.unpack(q_P), torch.cat((ns, hf, a), dim=-1)).squeeze(-1)
        loss = 0.5 * (pq - y).square().mean(dim=1).sum()
        (gq,) = torch.autograd.grad(loss, (q_P,))
        with torch.no_grad():
            adam_flat_1(q_P, gq, q_m1, q_m2, b1_inv, b2_inv_s, lr_q, max_gn_q)
            q_targ_P.lerp_(q_P.detach(), alpha_copy)
            q_avg_P.lerp_(q_P.detach(), avg_w)

    results = []
    results.append(grade_critic("U=0 (live ep-99)", q_targ_P, q_P))

    gen_u = torch.Generator(device=DEV).manual_seed(198500)
    avg_w = torch.zeros((), device=DEV)
    t_tr = time.time()
    n_avg = 0
    for st in range(1, 37201):
        if st >= 27901:
            n_avg += 1
            avg_w.fill_(1.0 / float(n_avg))
        else:
            avg_w.fill_(0.0)
        ix = torch.randint(0, N_ROW, (Dh, Bq), generator=gen_u, device=DEV)
        h_in = torch.randint(1, H + 1, (Dh, Bq), generator=gen_u, device=DEV)
        z_n = torch.randn(Dh, Bq, A, generator=gen_u, device=DEV)
        one_q_step(ix, h_in, z_n, avg_w)
        if st in (1240, 4960, 37200):
            torch.cuda.synchronize()
            extra = q_avg_P if st == 37200 else None
            results.append(grade_critic(f"U={st} (+{time.time()-t_tr:.1f}s)", q_targ_P, q_P, extra_P=extra))

    out_pt = os.path.join(args.run_dir, "hold_actor_recover_v1.pt")
    torch.save(dict(fresh_rets=fresh_rets, results=results), out_pt)
    print(f"\nSaved {out_pt} | total wall time {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
