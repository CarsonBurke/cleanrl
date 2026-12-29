"""Exact finite-horizon backward induction V_1 -> V_2 -> ... -> V_10 on 1M frozen-actor rows (Lead e6ee4885).

Separates "mixing horizons + moving-target bootstrapping" from "3x256 MLP capacity / descent cannot resolve
these levels" cleanly at k = 3 and k = 10:
  - Stage h in {1..10} is its OWN dedicated 3x256 LayerNorm+SiLU MLP V_h(s) (17 inputs, NO h input, NO h*
    multiplier; V_0(s) = 0 exact), batched across all 4 frozen lives (p0..p3 from 50076 ep 99 plain).
  - Target at stage h uses FROZEN Polyak-averaged V_{h-1}^{avg} from stage h-1:
        y_i^{(h)} = r_i + V_{h-1}^{avg}(s'_i)
    precomputed once over all 900,000 lived training transitions (episodes 0..899; 100k held-out val episodes
    900..999; stationary actor & body so every transition teaches every h in 1..10, matching 50108).
  - Warm-started from V_{h-1}^{avg} with final bias shifted by +c_hat (mean 1-turn reward) so stage h starts
    within O(1) of y^{(h)} without re-learning the level offset; fresh Adam + cosine LR decay 6e-4 -> 3e-5
    (U_1 = 20,000, U_{2..10} = 16,000, B = 512 -> 9.1-11.4 epochs/stage) + Polyak avg over final 25%.
  - Prints per-stage convergence (train MSE vs held-out val MSE at U/4, U/2, 3U/4, U, avg) and held-out level
    miss against S_A(h)/h (and S_A(10)/10), then grades V_1..V_10 at k = 1, 3, 10 (primary k = 3, 10) on the
    exact cached grading buffer from 50093 with body_fresh from 50096, plus Lead's m2/S, B2/S, L/S, floor, and
    real-first-landing checks.

SET BY HAND (not derived, explicitly labelled):
  - act noise sigma = 0.1, horizon K = 10, net width 3x256 LayerNorm+SiLU, U_1 = 20,000 / U_{2..10} = 16,000,
    B = 512, cosine LR 6e-4 -> 3e-5, Polyak average window [75%..100%], max_grad_norm = 10.0.

Fixed reading rule (Lead e6ee4885):
  - Print all 4 lives individually [p0, p1, p2, p3] alongside medians.
  - Levelled fits required (flag >5% held-out val MSE drop from 3U/4 to U).
  - C/S_A <= 0.50 at k = 10 -> mixing horizons while bootstrapping was at fault.
  - C/S_A >= 0.85 at k = 10 with levelled fits -> a 3x256 net fitted by descent does not resolve these levels
    (look at function class / representation).

Pre-registered guesses (Neon, fixed BEFORE running):
  - h=1 fits E[r|s] cleanly to held-out val_mse in [0.01, 0.05] (vs S_A(1) ~ 0.004).
  - k=3 C/S_A drops well below 50108's 0.67 into [0.15, 0.45] (75% <= 0.50).
  - k=10 C/S_A breaks the 0.98 wall, landing in [0.30, 0.65] (55% <= 0.50, 85% < 0.75, 15% >= 0.85), with
    per-stage val_mse growing from ~0.02 at h=1 to [0.15, 0.60] at h=10 and B2/S at k=10 rising into [0.40, 0.85].

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/backward_induction_v1.py
"""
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
import frozen_actor_abc_v1 as fa  # noqa: E402
from grade_50076_dae_v1 import M_CENTER, R_ROLL, SIG, grade_rollout_stats  # noqa: E402

DEV = fa.DEV
L_N = fa.L_N
O_DIM = fa.O_DIM
A_DIM = fa.A_DIM
W_DIM = fa.W_DIM
H_EP = fa.H_EP

K_MAX = 10
U_FIRST = 20000
U_STAGE = 16000
B_SIZE = 512
LR_MAX = 6e-4
LR_MIN = 3e-5
MAX_GN = 10.0

LAY_VS = FlatLayout(O_DIM, (W_DIM, W_DIM, W_DIM), 1)


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def _stage_step_kernel(P, m1, m2, pw, NS_tr, Y_tr, l_idx, idx, lr_t):
    ns = NS_tr[l_idx, idx]
    yt = Y_tr[l_idx, idx]
    W_, b_, lw_, lb_ = LAY_VS.unpack(P)
    pred = mlp_fwd_only(W_, b_, lw_, lb_, ns).squeeze(-1)
    loss = 0.5 * (pred - yt).square().mean(dim=1).sum()
    (gp,) = torch.autograd.grad(loss, (P,))
    with torch.no_grad():
        pw[0].mul_(0.9)
        pw[1].mul_(0.999)
        b1i = 1.0 / (1.0 - pw[0])
        b2is = torch.rsqrt(1.0 - pw[1])
        norm = gp.square().sum(dim=-1, keepdim=True).sqrt()
        gc = gp * (MAX_GN / (norm + 1e-8)).clamp(max=1.0)
        m1.lerp_(gc, 0.1)
        m2.lerp_(gc * gc, 0.001)
        P.sub_((lr_t * b1i) * m1 / (m2.sqrt() * b2is + 1e-8))


@torch.no_grad()
def eval_vs_chunked(P: torch.Tensor, NS: torch.Tensor, chunk: int = 20000) -> torch.Tensor:
    W_, b_, lw_, lb_ = LAY_VS.unpack(P)
    N = NS.shape[1]
    out = torch.empty(P.shape[0], N, device=DEV, dtype=torch.float32)
    for k in range(0, N, chunk):
        out[:, k : k + chunk] = mlp_fwd_only(W_, b_, lw_, lb_, NS[:, k : k + chunk]).squeeze(-1)
    return out


def ut_backward_induction():
    """Verify exact backward induction + grading pipeline on a known nonlinear deterministic 5-step toy body."""
    g = torch.Generator(device=DEV).manual_seed(135)
    D_s, D_a, K_t = 4, 2, 5
    # Deterministic nonlinear dynamics s' = 0.8*s + B*a + 0.15*tanh(s), pay r = c.s + d.a - 0.3*(s0^2 + a0^2)
    B_mat = torch.tensor([[0.6, -0.3], [0.2, 0.5], [-0.4, 0.4], [0.3, 0.6]], device=DEV)
    c_vec = torch.tensor([1.2, -0.8, 0.5, 0.9], device=DEV)
    d_vec = torch.tensor([0.7, -0.5], device=DEV)

    def step_toy(s, a):
        r = (s * c_vec).sum(-1) + (a * d_vec).sum(-1) - 0.25 * s[..., 0].square() - 0.2 * a[..., 0].square()
        sn = 0.75 * s + a @ B_mat.T + 0.12 * torch.tanh(s)
        return sn, r

    def pi_mean(s):
        return (0.4 * torch.tanh(s[..., :2])).clamp(-0.8, 0.8)

    # Generate 20k training transitions (stationary)
    N_t = 20000
    s_tr = torch.randn(1, N_t, D_s, generator=g, device=DEV)
    a_tr = (pi_mean(s_tr) + 0.2 * torch.randn(1, N_t, D_a, generator=g, device=DEV)).clamp(-1.0, 1.0)
    sn_tr, r_tr = step_toy(s_tr, a_tr)

    # Rollout grading buffer for K_t=5 (2 starts x 256 rolls)
    K_s, R_t, M_t = 2, 256, 32
    s0_t = torch.randn(1, K_s, D_s, generator=g, device=DEV)
    S_g = torch.empty(1, K_s, R_t, K_t, D_s, device=DEV)
    A_g = torch.empty(1, K_s, R_t, K_t, D_a, device=DEV)
    Z0_g = torch.zeros(1, K_s, R_t, device=DEV, dtype=torch.float64)
    sc = s0_t[:, :, None, :].expand(1, K_s, R_t, D_s).clone()
    for j in range(K_t):
        ac = (pi_mean(sc) + 0.2 * torch.randn(1, K_s, R_t, D_a, generator=g, device=DEV)).clamp(-1.0, 1.0)
        S_g[:, :, :, j] = sc
        A_g[:, :, :, j] = ac
        sc, rc = step_toy(sc, ac)
        Z0_g += rc.double()
    zh = torch.randn(K_t, M_t // 2, D_a, generator=g, device=DEV) * 0.2
    ec_t = torch.cat((zh, -zh), dim=1)

    # Fit V_1..V_5 by backward induction (64x64 MLP)
    lay_t = FlatLayout(D_s, (64, 64), 1)
    Vs = {}
    for h in range(1, K_t + 1):
        with torch.no_grad():
            if h == 1:
                yt = r_tr
            else:
                W_, b_, lw_, lb_ = lay_t.unpack(Vs[h - 1])
                yt = r_tr + mlp_fwd_only(W_, b_, lw_, lb_, sn_tr).squeeze(-1)
        if h == 1:
            _, P_t = fa.make_flat_mlp_params(1, D_s, (64, 64), 1, [900], last_gain=0.1)
        else:
            P_t = Vs[h - 1].detach().clone().requires_grad_(True)
        m1, m2, pw = torch.zeros_like(P_t), torch.zeros_like(P_t), torch.ones(2, device=DEV)
        avg = torch.zeros_like(P_t).detach()
        na = 0
        for st in range(1, 2001):
            ix = torch.randint(0, N_t, (1, 256), generator=g, device=DEV)
            W_, b_, lw_, lb_ = lay_t.unpack(P_t)
            pr = mlp_fwd_only(W_, b_, lw_, lb_, s_tr[0, ix[0]].unsqueeze(0)).squeeze(-1)
            loss = 0.5 * (pr - yt[0, ix[0]].unsqueeze(0)).square().mean()
            (gp,) = torch.autograd.grad(loss, (P_t,))
            with torch.no_grad():
                pw[0].mul_(0.9); pw[1].mul_(0.999)
                adam_flat_1(P_t, gp, m1, m2, 1.0 / (1.0 - pw[0]), torch.rsqrt(1.0 - pw[1]), 2e-3, 10.0)
                if st >= 1500:
                    na += 1; avg.lerp_(P_t.detach(), 1.0 / na)
        Vs[h] = avg

    # Grade at k=5 using true step_toy + learned V_{h-1}
    with torch.no_grad():
        X_sum = torch.zeros(1, K_s, R_t, device=DEV, dtype=torch.float64)
        for j in range(K_t):
            hn = K_t - 1 - j
            sj = S_g[:, :, :, j]
            aj = A_g[:, :, :, j]
            mj = pi_mean(sj)
            ac_c = (mj[:, :, :, None, :] + ec_t[j][None, None, None, :, :]).clamp(-1.0, 1.0)
            a_all = torch.cat((aj[:, :, :, None, :], ac_c), dim=3)
            s_all = sj[:, :, :, None, :].expand(1, K_s, R_t, M_t + 1, D_s)
            sn_all, r_all = step_toy(s_all, a_all)
            if hn == 0:
                q_all = r_all
            else:
                W_, b_, lw_, lb_ = lay_t.unpack(Vs[hn])
                v_all = mlp_fwd_only(W_, b_, lw_, lb_, sn_all.reshape(1, -1, D_s)).reshape(1, K_s, R_t, M_t + 1)
                q_all = r_all + v_all
            X_sum += (q_all[..., 0] - q_all[..., 1:].mean(dim=-1)).double()
        st_u = grade_rollout_stats(Z0_g.cpu().numpy(), X_sum.cpu().numpy())
        rat = float(st_u["ratio"][0])
        assert rat < 0.05, f"UT backward induction failed: C/S_A={rat:.4f}"
    print(f"[CHECK] Backward induction synthetic nonlinear K=5 passed: C/S_A={rat:.5f} (<0.05)", flush=True)


@torch.no_grad()
def grade_bi(Vs: dict[int, torch.Tensor], grade_buf: dict, pre_land: dict, ks=(1, 3, 10)) -> dict:
    """Grade stage-indexed critics V_1..V_{K_MAX} (stage h supplies V(., h)) on precomputed body landings."""
    unpacked = {h: LAY_VS.unpack(Vs[h]) for h in range(1, K_MAX + 1)}
    out = {}
    for k_h in ks:
        gb = grade_buf[k_h]
        r_hat, nsl = pre_land[k_h]
        K_s = r_hat.shape[1]
        X_sum = np.zeros((L_N, K_s, R_ROLL), dtype=np.float64)
        for si in range(K_s):
            acc = torch.zeros(L_N, R_ROLL, device=DEV, dtype=torch.float64)
            for j in range(k_h):
                hn = k_h - 1 - j
                rh = r_hat[:, si, :, j, :]
                if hn == 0:
                    q_all = rh
                else:
                    ns_j = nsl[:, si, :, j, :, :].reshape(L_N, R_ROLL * (M_CENTER + 1), O_DIM)
                    v_j = mlp_fwd_only(*unpacked[hn], ns_j).reshape(L_N, R_ROLL, M_CENTER + 1)
                    q_all = rh + v_j
                acc += (q_all[:, :, 0] - q_all[:, :, 1:].mean(dim=-1)).double()
            X_sum[:, si, :] = acc.cpu().numpy()
        out[k_h] = grade_rollout_stats(gb["Z0"], X_sum)
    return out


@torch.no_grad()
def diag_one_step_and_landing(live: dict, body_P: torch.Tensor, Vs: dict[int, torch.Tensor], grade_buf: dict, grades: dict, data_S_va, data_A_va, data_R_va):
    """Lead's one_step_miss (L/S, B2/S, m2/S, floor) + real-first-landing check + start-state level check."""
    sm, ss, ym, ys = live["sm"], live["ss"], live["ym"], live["ys"]
    b_unp = fa.LAY_BODY.unpack(body_P)
    v_unp = {h: LAY_VS.unpack(Vs[h]) for h in range(1, K_MAX + 1)}

    def norm(s):
        return ((s - sm) / ss).clamp(-10.0, 10.0)

    def pay(s, a):
        return (mlp_fwd_only(*b_unp, torch.cat((norm(s), a), -1)) * ys + ym)[..., O_DIM]

    def val(s, h):
        if h == 0:
            return torch.zeros(s.shape[:2], device=DEV)
        return mlp_fwd_only(*v_unp[h], norm(s)).squeeze(-1)

    for k in (3, 10):
        gb = grade_buf[k]
        S = torch.as_tensor(gb["S"], device=DEV, dtype=torch.float32)
        A = torch.as_tensor(gb["A"], device=DEV, dtype=torch.float32)
        s = S.reshape(L_N, -1, k, O_DIM)
        a = A.reshape(L_N, -1, k, A_DIM)
        L_sum = torch.zeros(L_N, device=DEV, dtype=torch.float64)
        per_h_L = []
        for j in range(k):
            h = k - j
            nxt = val(s[:, :, j + 1], h - 1) if h > 1 else 0.0
            d = pay(s[:, :, j], a[:, :, j]) + nxt - val(s[:, :, j], h)
            lh = d.double().square().mean(1)
            L_sum += lh
            per_h_L.append((h, lh.cpu().numpy()))
        # Real-first-landing diagnostic (scored_td_v1.py)
        s0, s1 = S[:, :, :, 0].reshape(L_N, -1, O_DIM), S[:, :, :, 1].reshape(L_N, -1, O_DIM)
        y0 = mlp_fwd_only(*b_unp, torch.cat((norm(s0), A[:, :, :, 0].reshape(L_N, -1, A_DIM)), -1)) * ys + ym
        q_body = (y0[..., O_DIM] + val(s0 + y0[..., :O_DIM], k - 1)).double().reshape(gb["Z0"].shape)
        q_real = (y0[..., O_DIM] + val(s1, k - 1)).double().reshape(gb["Z0"].shape)
        z = torch.as_tensor(gb["Z0"], device=DEV, dtype=torch.float64)
        c = lambda v: v - v.mean(2, keepdim=True)
        dif = c(q_real - q_body) * c(2 * z - q_real - q_body)
        land_gain = (dif.sum(2) / (z.shape[2] - 1)).mean(1) / c(z).square().sum(2).div(z.shape[2] - 1).mean(1)

        # Start-state level check: V_k(s_start) vs true MC mean(Z0 | s_start)
        s_st = S[:, :, 0, 0, :]  # (L_N, K_s, O_DIM)
        vk_st = val(s_st, k).double().cpu().numpy()
        z_mean = gb["Z0"].mean(axis=2)
        lvl_rmse = np.sqrt(np.mean((vk_st - z_mean) ** 2, axis=1))
        lvl_bias = np.mean(vk_st - z_mean, axis=1)

        # Pay-model error on val rows
        nv = min(data_S_va.shape[1], 20000)
        perr = (pay(data_S_va[:, :nv], data_A_va[:, :nv]) - data_R_va[:, :nv]).double().square().mean(1) * k

        g = grades[k]
        SA = torch.as_tensor(g["S_A"], device=DEV, dtype=torch.float64)
        cs = torch.as_tensor(g["ratio"], device=DEV, dtype=torch.float64).clamp_min(0)
        sx = torch.as_tensor(g["S_X"], device=DEV, dtype=torch.float64)
        floor = cs / (k - 1) + (1 - cs.sqrt()).square()
        fmt = lambda x: "[" + " ".join(f"{v:8.3g}" for v in x.tolist()) + "]"
        print(f"  BI(avg) k={k:2d}: C/S {fmt(cs)}  S {fmt(SA)}", flush=True)
        print(f"     L/S {fmt(L_sum / SA)}  floor {fmt(floor)}  B2/S {fmt(sx / SA)}  m2/S {fmt((L_sum - sx) / SA)}  1/(k-1)={1/(k-1):.3g}  pay-err/S {fmt(perr / SA)}", flush=True)
        print(f"     real-1st-landing gain: {fmt(land_gain)}  | start-state V_k vs MC E[Z0]: rmse={np.round(lvl_rmse, 3)} bias={np.round(lvl_bias, 3)}", flush=True)
        if k == 10:
            print("     per-turn L_h on grade_buf[10] (median across 4 lives):", "  ".join(f"h={h}:{float(np.median(lh)):.4f}" for h, lh in reversed(per_h_L)), flush=True)


def main():
    t_all = time.time()
    fa.configure_runtime()
    ut_backward_induction()

    live = fa.load_4_frozen_lives()
    data, grade_buf = fa.load_cache(1000)
    td_d = torch.load(os.path.join(fa.SAVE_ROOT, "frozen_actor_td_1M.pt"), map_location=DEV, weights_only=False)
    body_fresh = td_d["body_fresh"].to(DEV)
    td_g = td_d["grades"]

    n_eps = 1000
    n_val = 100
    n_tr = n_eps - n_val
    N_tr = n_tr * H_EP
    N_va = n_val * H_EP

    S_ep, A_ep, SN_ep, R_ep = data["S"], data["A"], data["SN"], data["R"]
    S_tr = S_ep[:, :n_tr].reshape(L_N, N_tr, O_DIM)
    SN_tr = SN_ep[:, :n_tr].reshape(L_N, N_tr, O_DIM)
    R_tr = R_ep[:, :n_tr].reshape(L_N, N_tr)
    S_va = S_ep[:, n_tr:n_eps].reshape(L_N, N_va, O_DIM)
    A_va = A_ep[:, n_tr:n_eps].reshape(L_N, N_va, A_DIM)
    SN_va = SN_ep[:, n_tr:n_eps].reshape(L_N, N_va, O_DIM)
    R_va = R_ep[:, n_tr:n_eps].reshape(L_N, N_va)

    sm, ss = live["sm"], live["ss"]
    with torch.no_grad():
        NS_tr = ((S_tr - sm) / ss).clamp(-10.0, 10.0)
        NSN_tr = ((SN_tr - sm) / ss).clamp(-10.0, 10.0)
        NS_va = ((S_va - sm) / ss).clamp(-10.0, 10.0)
        NSN_va = ((SN_va - sm) / ss).clamp(-10.0, 10.0)
        c_hat = R_tr.mean(dim=1)  # (L_N,)

    # Reference S_A(h)/h at h = 1, 3, 10 from cached grading buffer
    sa_per_h = {kh: td_g["A"][fa.U_CRIT][kh]["S_A"] / float(kh) for kh in (1, 3, 10)}
    print(f"[1M] Reference S_A(h)/h (median [p0..p3]): h=1: {np.median(sa_per_h[1]):.5f} {np.round(sa_per_h[1], 5)} | h=3: {np.median(sa_per_h[3]):.5f} {np.round(sa_per_h[3], 5)} | h=10: {np.median(sa_per_h[10]):.5f} {np.round(sa_per_h[10], 5)}", flush=True)

    l_idx = torch.arange(L_N, device=DEV)[:, None]
    Vs_avg = {}
    Vs_last = {}
    stage_stats = {}

    print(f"\n=== BACKWARD INDUCTION V_1 -> V_{K_MAX} (900k train / 100k val, B={B_SIZE}, cosine LR {LR_MAX:.0e}->{LR_MIN:.0e}) ===", flush=True)
    for h in range(1, K_MAX + 1):
        ts = time.time()
        U_h = U_FIRST if h == 1 else U_STAGE
        with torch.no_grad():
            if h == 1:
                Y_tr = R_tr
                Y_va = R_va
            else:
                Y_tr = R_tr + eval_vs_chunked(Vs_avg[h - 1], NSN_tr)
                Y_va = R_va + eval_vs_chunked(Vs_avg[h - 1], NSN_va)

        if h == 1:
            _, P = fa.make_flat_mlp_params(L_N, O_DIM, (W_DIM, W_DIM, W_DIM), 1, [300100 + i for i in range(L_N)], last_gain=0.1)
            with torch.no_grad():
                P[:, -1].copy_(c_hat)
        else:
            P = Vs_avg[h - 1].detach().clone()
            P[:, -1].add_(c_hat)
            # Verify exact warm-start layout: V_h_init(s) == V_{h-1}^{avg}(s) + c_hat
            with torch.no_grad():
                v_prev = mlp_fwd_only(*LAY_VS.unpack(Vs_avg[h - 1]), NS_va[:, :16]).squeeze(-1)
                v_init = mlp_fwd_only(*LAY_VS.unpack(P), NS_va[:, :16]).squeeze(-1)
                assert float((v_init - (v_prev + c_hat[:, None])).abs().max().item()) < 1e-4
            P.requires_grad_(True)

        m1, m2, pw = torch.zeros_like(P), torch.zeros_like(P), torch.ones(2, device=DEV)
        P_avg = torch.zeros_like(P).detach()
        na = 0
        gen = torch.Generator(device=DEV).manual_seed(300500 + 100 * h)
        chk_pts = (U_h // 4, U_h // 2, (3 * U_h) // 4, U_h)
        val_curve = {}
        lr_ten = torch.tensor(LR_MAX, device=DEV, dtype=torch.float32)

        for st in range(1, U_h + 1):
            lr_val = LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * st / float(U_h)))
            lr_ten.fill_(lr_val)
            idx = torch.randint(0, N_tr, (L_N, B_SIZE), generator=gen, device=DEV)
            _stage_step_kernel(P, m1, m2, pw, NS_tr, Y_tr, l_idx, idx, lr_ten)
            if st >= (3 * U_h) // 4 and st % 10 == 0:
                na += 1
                with torch.no_grad():
                    P_avg.lerp_(P.detach(), 1.0 / na)
            if st in chk_pts:
                with torch.no_grad():
                    pv = eval_vs_chunked(P.detach(), NS_va)
                    val_curve[st] = (pv - Y_va).double().square().mean(dim=1).cpu().numpy()

        with torch.no_grad():
            pv_avg = eval_vs_chunked(P_avg, NS_va)
            pt_avg = eval_vs_chunked(P_avg, NS_tr[:, :100000])
            vm_avg = (pv_avg - Y_va).double().square().mean(dim=1).cpu().numpy()
            tm_avg = (pt_avg - Y_tr[:, :100000]).double().square().mean(dim=1).cpu().numpy()
            y_var = Y_va.double().var(dim=1).cpu().numpy()
            r2_va = 1.0 - vm_avg / np.maximum(y_var, 1e-12)

        Vs_avg[h] = P_avg.contiguous()
        Vs_last[h] = P.detach().clone().contiguous()

        c1, c2, c3, c4 = [float(np.median(val_curve[s])) for s in chk_pts]
        ma = float(np.median(vm_avg))
        mt = float(np.median(tm_avg))
        drop_pct = 100.0 * (c3 - c4) / max(c3, 1e-12)
        flag = " [STILL FALLING]" if drop_pct > 5.0 else ""
        ref_str = ""
        if h in sa_per_h:
            rat_h = vm_avg / sa_per_h[h]
            ref_str = f" | val/(S_A({h})/{h})={float(np.median(rat_h)):5.2f} [{rat_h[0]:.2f},{rat_h[1]:.2f},{rat_h[2]:.2f},{rat_h[3]:.2f}]"
        rat_10 = vm_avg / sa_per_h[10]
        print(
            f"  h={h:2d} ({time.time()-ts:4.1f}s): val_mse {c1:.4f}->{c2:.4f}->{c3:.4f}->{c4:.4f} | avg={ma:.4f} (tr={mt:.4f}, R2={float(np.median(r2_va)):.5f}) "
            f"[{vm_avg[0]:.4f},{vm_avg[1]:.4f},{vm_avg[2]:.4f},{vm_avg[3]:.4f}] | /(S_10/10)={float(np.median(rat_10)):.2f}{ref_str}{flag}",
            flush=True,
        )
        stage_stats[h] = dict(val_curve=val_curve, val_avg=vm_avg, tr_avg=tm_avg, r2_va=r2_va, y_var=y_var, drop_pct=drop_pct)

    # Free training tensors before grading
    del S_ep, A_ep, SN_ep, R_ep, S_tr, SN_tr, R_tr, NS_tr, NSN_tr, NS_va, NSN_va, data
    torch.cuda.empty_cache()

    # Grade at k = 1, 3, 10 (primary k = 3 and 10)
    t_gr = time.time()
    gb_short = {k: grade_buf[k] for k in (1, 3, 10)}
    pre_f = fa.precompute_grade_body_landings(live, body_fresh, gb_short)
    g_avg = grade_bi(Vs_avg, gb_short, pre_f, ks=(1, 3, 10))
    g_last = grade_bi(Vs_last, gb_short, pre_f, ks=(1, 3, 10))
    del pre_f

    print(f"\n=== BACKWARD INDUCTION GRADES C / S_A (median [p0, p1, p2, p3]; grade {time.time()-t_gr:.1f}s) ===", flush=True)
    for nm, g_ in (("BI(avg) [PRIMARY]", g_avg), ("BI(last)", g_last)):
        print(f"  {nm}:", flush=True)
        for kh in (1, 3, 10):
            st = g_[kh]
            rv, d1, rh, al = st["ratio"], st["dir_err"], st["rho"], st["alpha"]
            print(
                f"    k={kh:2d}: C/S={float(np.median(rv)):6.3f} [{rv[0]:.3f},{rv[1]:.3f},{rv[2]:.3f},{rv[3]:.3f}] "
                f"| 1-r2={float(np.median(d1)):.3f} | rho={float(np.median(rh)):+.3f} [{rh[0]:+.2f},{rh[1]:+.2f},{rh[2]:+.2f},{rh[3]:+.2f}] "
                f"| alpha*={float(np.median(al)):+.3f} | S_X/S_A={float(np.median(st['S_X']/st['S_A'])):.3f}",
                flush=True,
            )

    print("\n=== ONE-STEP MISSES (m2/S, B2/S, L/S, floor) & REAL-FIRST-LANDING CHECK ===", flush=True)
    diag_one_step_and_landing(live, body_fresh, Vs_avg, gb_short, g_avg, S_va, A_va, R_va)

    print("\n=== PAIRED LOG-RATIO vs 1M ARM A (40k) ===", flush=True)
    for kh in (3, 10):
        dl = g_avg[kh]["log_ratio"] - td_g["A"][fa.U_CRIT][kh]["log_ratio"]
        print(f"  k={kh:2d}: log(C_BI / C_A) = {dl.mean():+.3f}±{dl.std(ddof=1)/2:.3f} ({(dl<-0.25).sum()}/4 lives < -0.25)", flush=True)

    out_p = os.path.join(fa.SAVE_ROOT, "backward_induction_v1.pt")
    torch.save(dict(g_avg=g_avg, g_last=g_last, stage_stats=stage_stats, Vs_avg={h: p.cpu() for h, p in Vs_avg.items()}), out_p)
    print(f"\nSaved {out_p} | total wall time {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
