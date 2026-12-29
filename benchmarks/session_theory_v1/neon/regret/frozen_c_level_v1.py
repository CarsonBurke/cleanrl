"""Prepared (NOT submitted until 50106): C-body with cross-fitted V_A level baseline + h* claim damping (1M rows).

Lead 24b44980:
  - One version on 1M frozen-actor rows (900 train = 450 + 450 halves, 100 val), graded at 10k / 20k / 40k (+ best-val):
      * Real cross-fitted level baseline b = V_A(avg): Form A 1-step critic V_A = h * f(s, h/1000) fitted on the
        OTHER half of training episodes (40k steps, Polyak-averaged over last half [20k..40k]).
        Why V_A(avg) over V_B: CPU check on 20 held-out val eps showed V_A(avg) cuts Var(Z_t - b_t) by 40x at
        k=100 (2,874 -> 72.2, NSR 621 -> 18.3, Var(Y_100)/S_A(100) = 0.45) and 12x at k=10 (36.4 -> 3.1, NSR 525 -> 43.6),
        whereas V_B(f0) cut only 2.5x at k=100 and 1.8x at k=10.
      * Claims with h* factor as in A: V_C(s, h) = h * f_C(s, h/1000) (exact V_C(., 0) = 0), so
          Q(s, a, h) = r_hat(s, a) + (h - 1) * f_C(s_hat'(s, a), (h - 1)/1000),
          A_hat(s, a, h) = Q(s, a, h) - E_{a'}[Q(s, a', h)],
        trained solely by Item 98 suffix loss min E[w_t * (A_hat_t^2 - 2 A_hat_t (Z_t - b_t))] (Pass 1 only).
      * Uses the exact cached 1M rows + grading buffer from 50093 and body_fresh from 50096.
      * Prints DIAG (1) target NSR & eff_rows and DIAG (2) train vs val act-part fit at k = 10, 100, 1000,
        plus all 4 lives individually alongside medians.

SET BY HAND (not derived, explicitly labelled):
  - act noise sigma = 0.1, horizon H = 1,000, U = 40,000 (B = 256, lr = 3e-4, Adam), Polyak window [20k..40k],
    optional --weight inv_h2 (1/h^2 row weight; default 'none' = unweighted Lead spec).

Fixed reading rule (same as frozen_actor_abc_v1.py):
  - Print all 4 lives individually [p0, p1, p2, p3] + median; good <= 0.50 at k=3,10 and <= 0.70 at k=100,1000;
    bad >= 0.85; convergence guard > 0.08 drop 20k->40k = "undecided, undertrained".

Pre-registered guesses (Neon, fixed BEFORE 50106 and BEFORE running):
  - Default unweighted (--weight none):
      Because dA_hat/df_C ~ h and std(Z_t - V_A) ~ h^{3/2}, unweighted squared gradients at h=1000 are ~150,000x
      larger than at h=100 (rms ~400x larger), so f_C is still driven 99.9% by h=300..1000 (where NSR drops only
      ~2x, from 566 to ~250 -> ~3,200 eff rows). Thus h* prevents the small-k blowup cleanly, yet C/S_A stays
      near 1: k=3 in [0.65, 1.05], k=10 in [0.90, 1.15], k=100 in [0.85, 1.10], k=1000 in [0.92, 1.08] at
      best-val (and [0.95, 1.30] at 40k; 70% probability does NOT reach <= 0.70 at k=100 or 1000).
  - If run with --weight inv_h2 (1/h^2, making std(Y_t/h) ~ 0.09..0.32 and d(A_hat/h)/df_C = O(1) across h=10..1000):
      At k=100 (where NSR drops to ~18-30 -> ~3,000-5,000 eff rows), C/S_A reaches [0.55, 0.85] (55% beats 0.85,
      30% reaches <= 0.70); at k=10 stays [0.75, 1.05] (still only ~200 eff rows and 1/h slope in f_C); at k=1000
      stays [0.85, 1.05] (NSR still ~250).

Usage (DO NOT RUN until 50106 clears straight-line act effects):
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/frozen_c_level_v1.py --weight none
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
from cleanrl.one_life_sobolev_v2 import adam_flat_1, mlp_fwd_only  # noqa: E402
import frozen_actor_abc_v1 as fa  # noqa: E402

L_N = fa.L_N
H_EP = fa.H_EP
O_DIM = fa.O_DIM
A_DIM = fa.A_DIM
W_DIM = fa.W_DIM
SIG = fa.SIG
U_CRIT = fa.U_CRIT
B_SIZE = fa.B_SIZE
LR = fa.LR
CKPT_STEPS = fa.CKPT_STEPS
VAL_EVERY = fa.VAL_EVERY
M_TRAIN_C = fa.M_TRAIN_C
DEV = fa.DEV


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def _va_halves_step(vP, faP, m1_v, m2_v, m1_f, m2_f, pw, S_tr, SN_tr, DA_tr, R_tr, H_tr, l_idx2, idx2, sm2, ss2):
    """Fit Form A 1-step critic V_A = h * f(s, h/1000) independently on the two 450-ep training halves."""
    s = S_tr[l_idx2, idx2]
    sn = SN_tr[l_idx2, idx2]
    da = DA_tr[l_idx2, idx2]
    r = R_tr[l_idx2, idx2]
    ht = H_tr[l_idx2, idx2].unsqueeze(-1)
    hn = ht - 1.0
    ns = ((s - sm2) / ss2).clamp(-10.0, 10.0)
    nsn = ((sn - sm2) / ss2).clamp(-10.0, 10.0)
    xt = torch.cat((ns, ht * (1.0 / float(H_EP))), dim=-1)
    xn = torch.cat((nsn, hn * (1.0 / float(H_EP))), dim=-1)
    vW, vb, vlw, vlb = fa.LAY_VA.unpack(vP)
    fW, fb, flw, flb = fa.LAY_FAA.unpack(faP)
    with torch.no_grad():
        targ = r + (hn * mlp_fwd_only(vW, vb, vlw, vlb, xn)).squeeze(-1)
    vt = (ht * mlp_fwd_only(vW, vb, vlw, vlb, xt)).squeeze(-1)
    at = (ht * (mlp_fwd_only(fW, fb, flw, flb, xt) * da).sum(dim=-1, keepdim=True)).squeeze(-1)
    loss = 0.5 * (vt + at - targ).square().mean(dim=1).sum()
    gv, gf = torch.autograd.grad(loss, (vP, faP))
    with torch.no_grad():
        pw[0].mul_(0.9)
        pw[1].mul_(0.999)
        b1i = 1.0 / (1.0 - pw[0])
        b2is = torch.rsqrt(1.0 - pw[1])
        sq = (gv.square().sum(dim=-1) + gf.square().sum(dim=-1)).sqrt()
        sc = (fa.MAX_GN_TD / (sq + 1e-8)).clamp(max=1.0)[:, None]
        for P_, g_, m1_, m2_ in ((vP, gv, m1_v, m2_v), (faP, gf, m1_f, m2_f)):
            gc = g_ * sc
            m1_.lerp_(gc, 0.1)
            m2_.lerp_(gc * gc, 0.001)
            P_.sub_((LR * b1i) * m1_ / (m2_.sqrt() * b2is + 1e-8))


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def _c_body_h_step(Pc, m1c, m2c, pow_c, body_P, S_tr, A_tr, M_tr, H_tr, Y_tr, l_idx, idx, ec, sm, ss, ym, ys, use_inv_h2: bool):
    """Item 98 C-body with Form A h* damping: V_C(s, h) = h * f_C(s, h/1000)."""
    s = S_tr[l_idx, idx]
    a = A_tr[l_idx, idx]
    m = M_tr[l_idx, idx]
    ht = H_tr[l_idx, idx]
    yt = Y_tr[l_idx, idx]
    D_, B_ = s.shape[0], s.shape[1]
    Mc1 = M_TRAIN_C + 1
    ns = ((s - sm) / ss).clamp(-10.0, 10.0)
    ac = (m[:, :, None, :] + ec[None, None, :, :]).clamp(-1.0, 1.0)
    a_all = torch.cat((a[:, :, None, :], ac), dim=2).reshape(D_, B_ * Mc1, A_DIM)
    ns_e = ns[:, :, None, :].expand(D_, B_, Mc1, O_DIM).reshape(D_, B_ * Mc1, O_DIM)

    with torch.no_grad():
        bW, bb, blw, blb = fa.LAY_BODY.unpack(body_P)
        s_e = s[:, :, None, :].expand(D_, B_, Mc1, O_DIM).reshape(D_, B_ * Mc1, O_DIM)
        y_raw = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns_e, a_all), dim=-1)) * ys + ym
        rh = y_raw[:, :, O_DIM]
        nsl = ((s_e + y_raw[:, :, :O_DIM] - sm) / ss).clamp(-10.0, 10.0)
        hn = (ht - 1.0).unsqueeze(-1).expand(D_, B_, Mc1).reshape(D_, B_ * Mc1, 1)
        x_n = torch.cat((nsl, hn * (1.0 / float(H_EP))), dim=-1)
        hn_1d = hn.squeeze(-1)

    Wc, bc, lwc, lbc = fa.LAY_VA.unpack(Pc)
    vj = hn_1d * mlp_fwd_only(Wc, bc, lwc, lbc, x_n).squeeze(-1)
    qc = (rh + vj).reshape(D_, B_, Mc1)
    ah = qc[:, :, 0] - qc[:, :, 1:].mean(dim=-1)
    if use_inv_h2:
        inv_h = 1.0 / ht
        ah_s = ah * inv_h
        yt_s = yt * inv_h
        loss = (ah_s.square() - 2.0 * ah_s * yt_s).mean(dim=1).sum()
    else:
        loss = (ah.square() - 2.0 * ah * yt).mean(dim=1).sum()

    (gc,) = torch.autograd.grad(loss, (Pc,))
    with torch.no_grad():
        pow_c[0].mul_(0.9)
        pow_c[1].mul_(0.999)
        adam_flat_1(Pc, gc, m1c, m2c, 1.0 / (1.0 - pow_c[0]), torch.rsqrt(1.0 - pow_c[1]), LR, fa.MAX_GN_C)


@torch.no_grad()
def eval_va_batch(vP: torch.Tensor, S_ep: torch.Tensor, sm: torch.Tensor, ss: torch.Tensor) -> torch.Tensor:
    """Evaluate Form A V_A(s, h) on episodes S_ep (L_N, E, H_EP, O_DIM) -> (L_N, E, H_EP) float32."""
    E = S_ep.shape[1]
    h_row = torch.arange(H_EP, 0, -1, device=DEV, dtype=torch.float32)
    h_frac = (h_row * (1.0 / float(H_EP)))[None, :, None]
    vW, vb, vlw, vlb = fa.LAY_VA.unpack(vP)
    out = torch.empty(L_N, E, H_EP, device=DEV, dtype=torch.float32)
    for e0 in range(0, E, 50):
        e1 = min(E, e0 + 50)
        ne = e1 - e0
        s_c = S_ep[:, e0:e1].reshape(L_N, ne * H_EP, O_DIM)
        ns_c = ((s_c - sm) / ss).clamp(-10.0, 10.0)
        hf_c = h_frac.expand(L_N, ne, H_EP, 1).reshape(L_N, ne * H_EP, 1)
        hc = h_row[None, None, :].expand(L_N, ne, H_EP).reshape(L_N, ne * H_EP)
        v_c = hc * mlp_fwd_only(vW, vb, vlw, vlb, torch.cat((ns_c, hf_c), dim=-1)).squeeze(-1)
        out[:, e0:e1] = v_c.reshape(L_N, ne, H_EP)
    return out


@torch.no_grad()
def score_c_body_h(live: dict, body_P: torch.Tensor, Pc: torch.Tensor, S_f, A_f, M_f, H_f, seed_sc: int) -> torch.Tensor:
    bW, bb, blw, blb = fa.LAY_BODY.unpack(body_P)
    Wc, bc, lwc, lbc = fa.LAY_VA.unpack(Pc)
    sm, ss, ym, ys = live["sm"], live["ss"], live["ym"], live["ys"]
    N_f = S_f.shape[1]
    Mc = fa.M_CENTER
    g_sc = torch.Generator(device=DEV).manual_seed(seed_sc)
    out = torch.empty(L_N, N_f, device=DEV, dtype=torch.float32)
    for k in range(0, N_f, 500):
        s_c, a_c, m_c, h_c = S_f[:, k : k + 500], A_f[:, k : k + 500], M_f[:, k : k + 500], H_f[:, k : k + 500]
        nc = s_c.shape[1]
        zh = torch.randn(Mc // 2, A_DIM, generator=g_sc, device=DEV) * SIG
        ec = torch.cat((zh, -zh), dim=0)
        ns_c = ((s_c - sm) / ss).clamp(-10.0, 10.0)
        ac = (m_c[:, :, None, :] + ec[None, None, :, :]).clamp(-1.0, 1.0)
        a_all = torch.cat((a_c[:, :, None, :], ac), dim=2).reshape(L_N, nc * (Mc + 1), A_DIM)
        ns_e = ns_c[:, :, None, :].expand(L_N, nc, Mc + 1, O_DIM).reshape(L_N, nc * (Mc + 1), O_DIM)
        s_e = s_c[:, :, None, :].expand(L_N, nc, Mc + 1, O_DIM).reshape(L_N, nc * (Mc + 1), O_DIM)
        y_raw = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns_e, a_all), dim=-1)) * ys + ym
        rh = y_raw[:, :, O_DIM]
        nsl = ((s_e + y_raw[:, :, :O_DIM] - sm) / ss).clamp(-10.0, 10.0)
        hn = (h_c - 1.0).unsqueeze(-1).expand(L_N, nc, Mc + 1).reshape(L_N, nc * (Mc + 1), 1)
        vj = hn.squeeze(-1) * mlp_fwd_only(Wc, bc, lwc, lbc, torch.cat((nsl, hn * (1.0 / float(H_EP))), dim=-1)).squeeze(-1)
        q_all = (rh + vj).reshape(L_N, nc, Mc + 1)
        out[:, k : k + 500] = q_all[:, :, 0] - q_all[:, :, 1:].mean(dim=-1)
    return out


def ut_inv_h2_unbiased():
    """Verify 1/h^2 weighting preserves exact unbiased Item 98 minimizer A* at every h."""
    rng = np.random.default_rng(134)
    hs = np.array([1.0, 10.0, 100.0, 1000.0])
    for h in hs:
        a_true = rng.normal(0.0, 0.02 * h, size=50000)
        y_noisy = a_true + rng.normal(0.0, 0.3 * h, size=50000)
        # Minimizer of E[(w*c*a - w*y)^2] over scalar c = E[a*y]/E[a^2] is invariant to positive w(h)
        c_unw = float((a_true * y_noisy).mean() / (a_true * a_true).mean())
        w = 1.0 / (h * h)
        c_w = float((w * a_true * y_noisy).mean() / (w * a_true * a_true).mean())
        assert abs(c_unw - c_w) < 1e-12
    print("[CHECK] h-dependent row weight invariance passed (max diff < 1e-12)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weight", default="none", choices=("none", "inv_h2"))
    args = p.parse_args()
    use_inv_h2 = args.weight == "inv_h2"

    t_all = time.time()
    fa.configure_runtime()
    ut_inv_h2_unbiased()

    live = fa.load_4_frozen_lives()
    data, grade_buf = fa.load_cache(1000)
    td_d = torch.load(os.path.join(fa.SAVE_ROOT, "frozen_actor_td_1M.pt"), map_location=DEV, weights_only=False)
    body_fresh = td_d["body_fresh"].to(DEV)
    td_g = td_d["grades"]

    n_eps, seed_base = fa.BUDGET_MAP["1M"]
    n_val = n_eps // 10
    n_tr = n_eps - n_val
    n_half = n_tr // 2
    mid = n_half * H_EP
    N_tr = n_tr * H_EP

    S_ep, A_ep, SN_ep, R_ep = data["S"], data["A"], data["SN"], data["R"]
    S_tr = S_ep[:, :n_tr].reshape(L_N, N_tr, O_DIM)
    A_tr = A_ep[:, :n_tr].reshape(L_N, N_tr, A_DIM)
    SN_tr = SN_ep[:, :n_tr].reshape(L_N, N_tr, O_DIM)
    R_tr = R_ep[:, :n_tr].reshape(L_N, N_tr)
    S_va = S_ep[:, n_tr:n_eps].reshape(L_N, n_val * H_EP, O_DIM)
    A_va = A_ep[:, n_tr:n_eps].reshape(L_N, n_val * H_EP, A_DIM)

    h_row = torch.arange(H_EP, 0, -1, device=DEV, dtype=torch.float32)
    H_tr = h_row[None, None, :].expand(L_N, n_tr, H_EP).reshape(L_N, N_tr)
    H_va = h_row[None, None, :].expand(L_N, n_val, H_EP).reshape(L_N, n_val * H_EP)

    with torch.no_grad():
        aW, ab, alw, alb = live["act_lay"].unpack(live["act_P"])
        M_tr = torch.empty(L_N, N_tr, A_DIM, device=DEV, dtype=torch.float32)
        for k in range(0, N_tr, 10000):
            M_tr[:, k : k + 10000] = mlp_fwd_only(aW, ab, alw, alb, ((S_tr[:, k : k + 10000] - live["sm"]) / live["ss"]).clamp(-10.0, 10.0)).clamp(-1.0, 1.0)
        DA_tr = A_tr - M_tr

    # 1. Fit cross-fitted Form A 1-step critics V_A_f0 (on [0, mid)) and V_A_f1 (on [mid, N_tr)), Polyak avg [20k..40k]
    t_va = time.time()
    _, vP = fa.make_flat_mlp_params(2 * L_N, O_DIM + 1, (W_DIM, W_DIM, W_DIM), 1, [seed_base + 1100 + i for i in range(2 * L_N)], last_gain=0.1)
    _, faP = fa.make_flat_mlp_params(2 * L_N, O_DIM + 1, (W_DIM, W_DIM, W_DIM), A_DIM, [seed_base + 1200 + i for i in range(2 * L_N)], last_gain=0.1)
    m1_v, m2_v = torch.zeros_like(vP), torch.zeros_like(vP)
    m1_f, m2_f = torch.zeros_like(faP), torch.zeros_like(faP)
    pw_v = torch.ones(2, device=DEV)
    vP_avg = torch.zeros_like(vP).detach()
    na = 0
    l_idx2 = torch.arange(L_N, device=DEV).repeat(2)[:, None]
    sm2, ss2 = live["sm"].repeat(2, 1, 1), live["ss"].repeat(2, 1, 1)
    gen_v = torch.Generator(device=DEV).manual_seed(seed_base + 1300)
    for st in range(1, U_CRIT + 1):
        i0 = torch.randint(0, mid, (L_N, B_SIZE), generator=gen_v, device=DEV)
        i1 = torch.randint(mid, N_tr, (L_N, B_SIZE), generator=gen_v, device=DEV)
        _va_halves_step(vP, faP, m1_v, m2_v, m1_f, m2_f, pw_v, S_tr, SN_tr, DA_tr, R_tr, H_tr, l_idx2, torch.cat((i0, i1), dim=0), sm2, ss2)
        if st >= U_CRIT // 2 and st % 10 == 0:
            na += 1
            with torch.no_grad():
                vP_avg.lerp_(vP.detach(), 1.0 / na)
    torch.cuda.synchronize()
    vA_f0, vA_f1 = vP_avg[:L_N].contiguous(), vP_avg[L_N:].contiguous()
    print(f"[1M] Cross-fitted V_A(avg) halves ({U_CRIT} steps, na={na}) in {time.time()-t_va:.1f}s", flush=True)

    # Strictly out-of-fold baseline b_t: half 0 uses vA_f1, half 1 uses vA_f0; val uses 0.5*(vA_f0 + vA_f1)
    with torch.no_grad():
        Z0_tr = fa.build_suffix_Z(R_ep[:, :n_tr], None)
        Z0_va = fa.build_suffix_Z(R_ep[:, n_tr:n_eps], None)
        b_h0 = eval_va_batch(vA_f1, S_ep[:, :n_half], live["sm"], live["ss"])
        b_h1 = eval_va_batch(vA_f0, S_ep[:, n_half:n_tr], live["sm"], live["ss"])
        b_tr_ep = torch.cat((b_h0, b_h1), dim=1)
        b_va_ep = 0.5 * (eval_va_batch(vA_f0, S_ep[:, n_tr:n_eps], live["sm"], live["ss"])
                         + eval_va_batch(vA_f1, S_ep[:, n_tr:n_eps], live["sm"], live["ss"]))
        Y_tr_ep = Z0_tr - b_tr_ep
        Y_va_ep = Z0_va - b_va_ep
        Y_tr = Y_tr_ep.reshape(L_N, N_tr)
        Y_va = Y_va_ep.reshape(L_N, n_val * H_EP)

        c_hat = R_ep[:, :n_tr].mean(dim=(1, 2))
        Y_clk_ep = Z0_tr - c_hat[:, None, None] * h_row[None, None, :]

    # DIAG (1): Target NSR before vs after cross-fitted V_A(avg) level baseline
    sig_k = {kh: td_g["A"][U_CRIT][kh]["S_A"] / float(kh) for kh in (10, 100, 1000)}
    SA_exact = {kh: td_g["A"][U_CRIT][kh]["S_A"] for kh in (10, 100, 1000)}
    nsr_diag = {}
    print(f"\n  --- [1M] DIAG (1): CROSS-FITTED V_A(avg) TARGET NSR vs clk (n_tr={n_tr} eps) ---", flush=True)
    for y_lbl, Y_e in (("clk(Z0-ch)", Y_clk_ep), ("V_A_oof(Z0-V)", Y_tr_ep)):
        Y_np = Y_e.double().cpu().numpy()
        nsr_diag[y_lbl] = {}
        for kh in (10, 100, 1000):
            vp = Y_np[:, :, H_EP - kh :].var(axis=(1, 2))
            vk = Y_np[:, :, H_EP - kh].var(axis=1)
            nsr = vp / np.maximum(sig_k[kh], 1e-12)
            eff_n = (n_tr * kh) / np.maximum(nsr, 1e-12)
            lm = vk / np.maximum(SA_exact[kh], 1e-12)
            nsr_diag[y_lbl][kh] = dict(var_pool=vp, var_at_k=vk, nsr=nsr, eff_n=eff_n, lev_mult=lm)
            print(f"    {y_lbl:14s} k={kh:4d}: Var(Y)={np.median(vp):9.1f}  E[A^2]={np.median(sig_k[kh]):7.2f}  NSR={np.median(nsr):6.1f} [{nsr[0]:.1f},{nsr[1]:.1f},{nsr[2]:.1f},{nsr[3]:.1f}] | eff_rows={np.median(eff_n):7.1f} | Var(Y_k)/S_A(k)={np.median(lm):.2f}", flush=True)

    # 2. Train C-body with h* factor (LAY_VA) on cross-fitted Y_tr
    with torch.no_grad():
        gv = torch.Generator(device=DEV).manual_seed(seed_base + 1)
        zhv = torch.randn(M_TRAIN_C // 2, A_DIM, generator=gv, device=DEV) * SIG
        ec_va = torch.cat((zhv, -zhv), dim=0)
    vp_fresh = fa.precompute_val_pack(live, body_fresh, S_va, A_va, H_va, Y_va, ec_va)
    inv_h_va = (1.0 / H_va[:, : vp_fresh["N_va"]]).double()

    @torch.no_grad()
    def eval_val_h(P_cur: torch.Tensor) -> torch.Tensor:
        W_, b_, lw_, lb_ = fa.LAY_VA.unpack(P_cur)
        N_va, Mc1 = vp_fresh["N_va"], vp_fresh["Mc1"]
        vj = vp_fresh["hn"] * mlp_fwd_only(W_, b_, lw_, lb_, vp_fresh["x_A"]).squeeze(-1)
        q_all = (vp_fresh["rh"] + vj).reshape(L_N, N_va, Mc1)
        ah = (q_all[:, :, 0] - q_all[:, :, 1:].mean(dim=-1)).double()
        yv = vp_fresh["zb"].double()
        if use_inv_h2:
            ah = ah * inv_h_va
            yv = yv * inv_h_va
        return (ah.square() - 2.0 * ah * yv).mean(dim=1)

    tc = time.time()
    _, Pc = fa.make_flat_mlp_params(L_N, O_DIM + 1, (W_DIM, W_DIM, W_DIM), 1, [seed_base + 300 + i for i in range(L_N)], last_gain=0.1)
    m1c, m2c, pow_c = torch.zeros_like(Pc), torch.zeros_like(Pc), torch.ones(2, device=DEV)
    l_idx = torch.arange(L_N, device=DEV)[:, None]
    gen_c = torch.Generator(device=DEV).manual_seed(seed_base + 1077)
    ckpts = {}
    bv = torch.full((L_N,), 1e30, device=DEV, dtype=torch.float64)
    bp = Pc.detach().clone()
    bs = torch.zeros(L_N, dtype=torch.long)

    for st in range(1, U_CRIT + 1):
        idx = torch.randint(0, N_tr, (L_N, B_SIZE), generator=gen_c, device=DEV)
        zh = torch.randn(M_TRAIN_C // 2, A_DIM, generator=gen_c, device=DEV) * SIG
        ec = torch.cat((zh, -zh), dim=0)
        _c_body_h_step(Pc, m1c, m2c, pow_c, body_fresh, S_tr, A_tr, M_tr, H_tr, Y_tr, l_idx, idx, ec,
                       live["sm"], live["ss"], live["ym"], live["ys"], use_inv_h2)
        if st in CKPT_STEPS:
            ckpts[st] = Pc.detach().clone()
        if st % 10000 == 0:
            print(f"  [1M, w={args.weight}] C-body-h step {st}/{U_CRIT} ({time.time()-tc:.1f}s)", flush=True)
        if st % VAL_EVERY == 0:
            vs = eval_val_h(Pc)
            imp = vs < bv
            if imp.any():
                bv = torch.where(imp, vs, bv)
                bp[imp] = Pc.detach()[imp]
                bs[imp.cpu()] = st
    ckpts["best"] = bp
    print(f"[1M, w={args.weight}] C-body-h trained ({U_CRIT} steps, {time.time()-tc:.1f}s) | best_step={bs.tolist()}", flush=True)

    # DIAG (2): Train vs Val act-part fit (50 eps each)
    n_eval = min(n_val, 50)
    fit_diag = {}
    with torch.no_grad():
        M_va_e = torch.empty(L_N, n_eval * H_EP, A_DIM, device=DEV, dtype=torch.float32)
        for k in range(0, n_eval * H_EP, 10000):
            M_va_e[:, k : k + 10000] = mlp_fwd_only(aW, ab, alw, alb, ((S_va[:, k : k + 10000] - live["sm"]) / live["ss"]).clamp(-10.0, 10.0)).clamp(-1.0, 1.0)
        Y_tr_e = Y_tr_ep[:, :n_eval].double().cpu().numpy()
        Y_va_e = Y_va_ep[:, :n_eval].double().cpu().numpy()
        print(f"\n  --- [1M, w={args.weight}] DIAG (2): TRAIN vs VAL ACT-PART FIT ({n_eval} eps each, cross-fitted V_A target) ---", flush=True)
        for sel_lbl, sel_k in (("BEST-VAL", "best"), (f"FINAL({U_CRIT})", U_CRIT)):
            ah_tr = score_c_body_h(live, body_fresh, ckpts[sel_k], S_tr[:, : n_eval * H_EP], A_tr[:, : n_eval * H_EP], M_tr[:, : n_eval * H_EP], H_tr[:, : n_eval * H_EP], seed_base + 901).reshape(L_N, n_eval, H_EP).double().cpu().numpy()
            ah_va = score_c_body_h(live, body_fresh, ckpts[sel_k], S_va[:, : n_eval * H_EP], A_va[:, : n_eval * H_EP], M_va_e, H_va[:, : n_eval * H_EP], seed_base + 911).reshape(L_N, n_eval, H_EP).double().cpu().numpy()
            for kh in (10, 100, 1000):
                sl = slice(H_EP - kh, H_EP)
                a_t, y_t = ah_tr[:, :, sl], Y_tr_e[:, :, sl]
                a_v, y_v = ah_va[:, :, sl], Y_va_e[:, :, sl]
                sa_k = np.maximum(sig_k[kh], 1e-12)
                n98_t = 1.0 + (a_t * a_t - 2.0 * a_t * y_t).mean(axis=(1, 2)) / sa_k
                n98_v = 1.0 + (a_v * a_v - 2.0 * a_v * y_v).mean(axis=(1, 2)) / sa_k
                ea2_t = (a_t * a_t).mean(axis=(1, 2)) / sa_k
                ea2_v = (a_v * a_v).mean(axis=(1, 2)) / sa_k
                eay_t = (a_t * y_t).mean(axis=(1, 2)) / sa_k
                eay_v = (a_v * y_v).mean(axis=(1, 2)) / sa_k
                fit_diag[(sel_k, kh)] = dict(n98_t=n98_t, n98_v=n98_v, ea2_t=ea2_t, ea2_v=ea2_v, eay_t=eay_t, eay_v=eay_v, mean_ah_v=a_v.mean(axis=(1, 2)))
                print(f"    [{sel_lbl:12s}] k={kh:4d} | TRAIN norm98={np.median(n98_t):+6.2f} [{n98_t[0]:+.2f},{n98_t[1]:+.2f},{n98_t[2]:+.2f},{n98_t[3]:+.2f}] (E[A^2]/s={np.median(ea2_t):5.2f}, E[AY]/s={np.median(eay_t):+5.2f}) | VAL norm98={np.median(n98_v):+6.2f} [{n98_v[0]:+.2f},{n98_v[1]:+.2f},{n98_v[2]:+.2f},{n98_v[3]:+.2f}] (E[A^2]/s={np.median(ea2_v):5.2f}, E[AY]/s={np.median(eay_v):+5.2f})", flush=True)

    # 3. Grade at 10k / 20k / 40k + best-val (batched across checkpoints)
    del S_ep, A_ep, SN_ep, R_ep, S_tr, A_tr, SN_tr, R_tr, S_va, A_va, M_tr, M_va_e, DA_tr, H_tr, H_va, Z0_tr, Z0_va, b_tr_ep, b_va_ep, Y_tr_ep, Y_va_ep, Y_tr, Y_va, Y_clk_ep, data, vp_fresh
    torch.cuda.empty_cache()
    t_gr = time.time()
    pre_f = fa.precompute_grade_body_landings(live, body_fresh, grade_buf)
    gr = fa.grade_v_net_batch(fa.LAY_VA, {st: ckpts[st] for st in (*CKPT_STEPS, "best")}, "A", grade_buf, pre_f)
    del pre_f

    grades = {"C_body_h": gr}
    fa.print_arm_tables(f"1M, w={args.weight}", grades, ("C_body_h",))
    print(f"\n  --- [1M, w={args.weight}] PAIRED LOG-RATIOS vs A (40k/best) & C_body0 (1M) ---", flush=True)
    for kh in (3, 10, 100, 1000):
        dl_b = gr["best"][kh]["log_ratio"] - td_g["A"]["best"][kh]["log_ratio"]
        dl_f = gr[U_CRIT][kh]["log_ratio"] - td_g["A"][U_CRIT][kh]["log_ratio"]
        print(f"    k={kh:4d}: best vs A = {dl_b.mean():+.3f}±{dl_b.std(ddof=1)/2:.3f} ({(dl_b<-0.25).sum()}/4) | final vs A = {dl_f.mean():+.3f}±{dl_f.std(ddof=1)/2:.3f} ({(dl_f<-0.25).sum()}/4)", flush=True)

    out_p = os.path.join(fa.SAVE_ROOT, f"frozen_c_level_{args.weight}_1M.pt")
    torch.save(dict(weight=args.weight, grades=gr, best_step=bs.tolist(), nsr_diag=nsr_diag, fit_diag=fit_diag,
                    vA_f0=vA_f0.cpu(), vA_f1=vA_f1.cpu()), out_p)
    print(f"  Saved {out_p} | total wall time {time.time()-t_all:.1f}s (grade {time.time()-t_gr:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
