"""Adaptive TD(lambda) with causal Item-145/146 lambda vs M, R, and lambda=1 control on saved 1M rows (Lead 9f885ef5).

Exact setting of mix_rest_more_v1.py (shared 3x256 LayerNorm+SiLU net V = h*f(s, sh.feat(h)), h in 1..10,
B = 512, U = 160,000 updates, cosine LR 6e-4 -> 3e-5, max_grad_norm = 10.0, Polyak avg over final quarter
before marks 20k, 40k, 80k, 160k), running four matched arms side-by-side on identical CRN batches:
  - M     : shared net, own moving 1-step targets (lam = 0; reproduces 50117 M)
  - R     : shared net, finished V_{h-1} targets from 50113 (reproduces 50117 R)
  - M_lam : M with causal per-horizon geometric weights lam_h^(t) derived from 145/146 (d-dim version):
                lam_h + 1/lam_h = 2 + (d * sigma_hat_h^2) / (N * e_hat_h^2),
            where d = LAY_V.total (137,473 params), N = 891,000 valid training rows, and e_hat_h^2, sigma_hat_h^2
            are estimated causally from lived rows ONLY via cross-batch inner product on a fixed whitened 64-dim
            state basis psi(s) = whiten([1, norm(s), silu(W_rf norm(s) + b_rf)]):
                D_{t,h} = G_{t,h}^{real} - V_h(s_t) = -e_h(s_t) + sum_{l<h} A_{t+l,h-l}
                e_hat_h^2 = EMA(<v_bar_h^(t-1), v_tilde_h^(t)>)   [exact unbiased lower bound ||Pi_psi e_h||^2]
                sigma_hat_h^2 = max(1e-5, EMA(d_h^2) - max(0, EMA(<u_bar_h^(t-1), u_tilde_h^(t)>))).
  - M_mc  : M with fixed lam = 1 (pure real h-step return G_{t,h}^{real}; essential control against "any high lam wins").

SET BY HAND (not derived, explicitly labelled):
  - M's exact hyperparams (HM=10, B=512, U=160,000, cosine LR 6e-4->3e-5, grad clip 10, Polyak final quarter),
  - probe dimension p = 64 (1 + 17 + 46 fixed random SiLU features) and causal EMA rate beta = 0.01 (100-step window).

Pre-registered guesses (Neon, fixed BEFORE running; median C/S at k = 3, 10):
  - M & R reproduce 50117 closely (k=10 end: M ~0.76, R ~0.67; R ~0.76 at 20k).
  - M_lam beats M early (20k: k=10 in [0.70, 0.82] vs M ~0.93, 80%) and at 160k (k=10 in [0.62, 0.72],
    beats M on 4/4 lives, 80%; within +-0.04 of R, 70%; k=3 in [0.52, 0.65]).
  - Causal lam_10 starts > 0.95 at step 2k and falls into [0.35, 0.85] by step 160k as e_hat^2 drops (75%).
  - M_mc (lam=1 control) at k=10 on 900k rows also lands in [0.58, 0.70] (65% within +-0.06 of M_lam, since
    S_A(10)=0.69 is small relative to 900k rows).

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/lam_td_shared_v1.py
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch._dynamo
import torch.nn.functional as F

torch._dynamo.config.trace_autograd_ops = True

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import backward_induction_v1 as bi  # noqa: E402
import frozen_actor_abc_v1 as fa  # noqa: E402
import one_step_miss_v1 as miss  # noqa: E402
import short_horizon_td_v1 as sh  # noqa: E402

DEV = fa.DEV
L = fa.L_N
B = 512
HM = 10
U = 160000
LAY_V = sh.LAY_V
P_DIM = 64        # SET BY HAND: 1 + 17 + 46 fixed random SiLU features (whitened once per life)
EMA_BETA = 0.01   # SET BY HAND: causal running EMA rate (~100-step window)
N_EP_TR = 900
T_VALID = fa.H_EP - HM  # 990 valid starting turns per ep -> t + h <= 1000 strictly inside episode!
N_VALID = N_EP_TR * T_VALID
D_PARAMS = float(LAY_V.total)  # exact parameter count of one critic (137,473)


def solve_lam_145(ratio: torch.Tensor) -> torch.Tensor:
    """Solve lam + 1/lam = 2 + ratio for lam in (0, 1] without large-ratio catastrophic cancellation."""
    r = ratio.clamp(min=0.0)
    return 2.0 / ((2.0 + r) + torch.sqrt((r * (r + 4.0)).clamp(min=0.0)))


def compute_lambda_target(R_fut: torch.Tensor, V_fut: torch.Tensor, h_int: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Exact finite-horizon truncated lambda-return G_{t,h}^{(lam)}.
    R_fut: (..., HM) = [r_t, ..., r_{t+HM-1}]
    V_fut: (..., HM-1) = [V_{h-1}(s_{t+1}), ..., V_{h-(HM-1)}(s_{t+HM-1})] (0 where h-m <= 0)
    h_int: (...,) integer reach in 1..HM
    lam:   (...,) scalar in [0, 1] per row
    """
    # Compute powers [1, lam, lam^2, ..., lam^{HM-1}] safely without 0**0 edge issues
    pows = [torch.ones_like(lam)]
    for _ in range(1, HM):
        pows.append(pows[-1] * lam)
    pow_r = torch.stack(pows, dim=-1)               # (..., HM)
    pow_v = pow_r[..., :-1]                         # (..., HM-1): [1, lam, ..., lam^{HM-2}]
    js = torch.arange(HM, device=R_fut.device)
    ms = torch.arange(1, HM, device=R_fut.device)
    m_r = (js < h_int.unsqueeze(-1)).float()
    m_v = (ms < h_int.unsqueeze(-1)).float()
    rew_part = (m_r * pow_r * R_fut).sum(dim=-1)
    boot_part = (1.0 - lam) * (m_v * pow_v * V_fut).sum(dim=-1)
    return rew_part + boot_part


def ut_lambda_target_and_145():
    """Verify exact telescoping identity G^{(lam)} - V_h = sum_{l=0}^{h-1} lam^l d_{t+l, h-l}, endpoints 0/1, and 145 root."""
    g = torch.Generator().manual_seed(150)
    N_u = 32
    R_f = torch.randn(N_u, HM, generator=g)
    # Build arbitrary V_grid[i, t, h] for t=0..HM, h=0..HM with V_grid[..., 0] = 0
    V_grid = torch.randn(N_u, HM + 1, HM + 1, generator=g)
    V_grid[:, :, 0] = 0.0
    h_int = torch.randint(1, HM + 1, (N_u,), generator=g)
    V_h0 = V_grid[torch.arange(N_u), 0, h_int]
    V_fut = torch.zeros(N_u, HM - 1)
    for m in range(1, HM):
        hm = (h_int - m).clamp(min=0)
        V_fut[:, m - 1] = V_grid[torch.arange(N_u), m, hm]

    for lam_val in (0.0, 0.37, 0.85, 1.0):
        lam = torch.full((N_u,), lam_val)
        G_l = compute_lambda_target(R_f, V_fut, h_int, lam)
        # Telescoping sum_{l=0}^{h-1} lam^l (r_{t+l} + V_{h-l-1}(s_{t+l+1}) - V_{h-l}(s_{t+l}))
        tele = torch.zeros(N_u)
        for i in range(N_u):
            hi = int(h_int[i].item())
            acc = 0.0
            pw = 1.0
            for l in range(hi):
                d_l = R_f[i, l] + V_grid[i, l + 1, hi - l - 1] - V_grid[i, l, hi - l]
                acc = acc + pw * d_l
                pw *= lam_val
            tele[i] = acc
        err = float((G_l - V_h0 - tele).abs().max().item())
        assert err < 1e-5, f"Telescoping identity failed at lam={lam_val}: err={err}"
        if lam_val == 0.0:
            assert float((G_l - (R_f[:, 0] + V_fut[:, 0])).abs().max().item()) < 1e-6
        if lam_val == 1.0:
            g_mc = torch.tensor([R_f[i, : int(h_int[i].item())].sum().item() for i in range(N_u)])
            assert float((G_l - g_mc).abs().max().item()) < 1e-6

    for r in (0.0, 0.01, 0.5, 4.0, 100.0):
        lm = float(solve_lam_145(torch.tensor(r)).item())
        if r > 0:
            assert abs((lm + 1.0 / lm) - (2.0 + r)) < 1e-5
        else:
            assert abs(lm - 1.0) < 1e-6
    print("[CHECK] Finite-horizon G^(lam) telescoping identity (lam=0, 0.37, 0.85, 1) & 145 root passed", flush=True)


@torch.no_grad()
def build_whitened_probe(S_ep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed 64-dim state basis [1, s_norm, silu(W s_norm + b)], whitened per life so (1/N) Psi^T Psi = I_64."""
    g = torch.Generator(device=DEV).manual_seed(15099)
    n_rf = P_DIM - 1 - fa.O_DIM
    W_rf = torch.randn(fa.O_DIM, n_rf, generator=g, device=DEV) / math.sqrt(float(fa.O_DIM))
    b_rf = torch.randn(n_rf, generator=g, device=DEV) * 0.5

    def raw_phi(ns):
        ones = torch.ones(*ns.shape[:-1], 1, device=ns.device, dtype=ns.dtype)
        rf = F.silu(ns @ W_rf + b_rf)
        return torch.cat((ones, ns, rf), dim=-1)

    S_flat = S_ep[:, :, :T_VALID].reshape(L, N_VALID, fa.O_DIM)
    cov = torch.zeros(L, P_DIM, P_DIM, device=DEV, dtype=torch.float64)
    for k in range(0, N_VALID, 50000):
        ph = raw_phi(S_flat[:, k : k + 50000]).double()
        cov += torch.bmm(ph.transpose(1, 2), ph)
    cov /= float(N_VALID)
    # Cholesky whitening transform W_white: phi @ W_white has exact identity covariance
    L_ch = torch.linalg.cholesky(cov + 1e-6 * torch.eye(P_DIM, device=DEV, dtype=torch.float64))
    W_white = torch.linalg.inv(L_ch).transpose(1, 2).float()  # (L, P_DIM, P_DIM)
    # Verify whitening on a slice
    ph0 = torch.bmm(raw_phi(S_flat[:, :20000]), W_white)
    diag_m = float((ph0.square().mean(dim=1) - 1.0).abs().max().item())
    print(f"[CHECK] Fixed whitened 64-dim probe built (max |diag(cov)-1| on 20k slice = {diag_m:.3f})", flush=True)
    return W_rf, b_rf, W_white


def main():
    t0 = time.time()
    fa.configure_runtime()
    ut_lambda_target_and_145()

    data, _ = fa.load_cache(1000)
    # Keep episode structure (L, 900, 1000, ...) so multi-step continuations NEVER cross episode boundaries!
    S_ep = miss.norm(data["S"][:, :N_EP_TR].reshape(L, N_EP_TR * fa.H_EP, fa.O_DIM)).clamp(-10.0, 10.0).reshape(L, N_EP_TR, fa.H_EP, fa.O_DIM)
    SN_ep = miss.norm(data["SN"][:, :N_EP_TR].reshape(L, N_EP_TR * fa.H_EP, fa.O_DIM)).clamp(-10.0, 10.0).reshape(L, N_EP_TR, fa.H_EP, fa.O_DIM)
    R_ep = data["R"][:, :N_EP_TR]  # (L, 900, 1000)
    del data
    torch.cuda.empty_cache()

    pre_body = torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=DEV, weights_only=False)["body_fresh"].to(DEV)
    pre = fa.precompute_grade_body_landings(miss.live, pre_body, {k: miss.gb[k] for k in (1, 3, 10)})

    # Finished V_{h-1} targets from 50113 for arm R (shape: L, 900, 1000, HM)
    Vs_50113 = torch.load(f"{fa.SAVE_ROOT}/backward_induction_v1.pt", map_location=DEV, weights_only=False)["Vs_avg"]
    SN_flat = SN_ep.reshape(L, N_EP_TR * fa.H_EP, fa.O_DIM)
    rest_ep = torch.stack(
        [torch.zeros(L, N_EP_TR * fa.H_EP, device=DEV)] + [bi.eval_vs_chunked(Vs_50113[h].to(DEV), SN_flat) for h in range(1, HM)],
        dim=-1,
    ).reshape(L, N_EP_TR, fa.H_EP, HM)
    del Vs_50113, SN_flat

    # Fixed whitened 64-dim state probe for causal e_hat^2 and sigma_hat^2 estimation
    W_rf, b_rf, W_white = build_whitened_probe(S_ep)

    # 4 arms x 4 lives = D = 16 lanes: [0:4]=M, [4:8]=R, [8:12]=M_lam, [12:16]=M_mc
    D = 4 * L
    seeds = [500300 + i for i in range(L)] * 4  # identical birth weights across all 4 arms per life!
    P = fa.make_flat_mlp_params(D, fa.O_DIM + 3, (fa.W_DIM,) * 3, 1, seeds)[1].detach().clone().requires_grad_(True)
    m1, m2, avg = (torch.zeros_like(P).detach() for _ in range(3))
    pw, na, lr = torch.ones(2, device=DEV), torch.zeros((), device=DEV), torch.zeros((), device=DEV)

    # Causal EMA state for M_lam (per life l in 0..3, per reach h in 0..9)
    v_ema = torch.zeros(L, HM, P_DIM, device=DEV)      # EMA of E[psi * (G_real - V_h)]
    u_ema = torch.zeros(L, HM, P_DIM, device=DEV)      # EMA of E[psi * d_h]
    e2_ema = torch.zeros(L, HM, device=DEV)            # causal unbiased ||Pi_psi e_h||^2
    m2_ema = torch.zeros(L, HM, device=DEV)            # causal unbiased ||Pi_psi m_h||^2
    d2_ema = torch.full((L, HM), 0.05, device=DEV)     # EMA of E[d_h^2]
    lam_cur = torch.full((L, HM), 0.99, device=DEV)    # initialized high until step 2 fills causal cross-product

    l_idx = torch.arange(L, device=DEV)[:, None]
    offsets_r = torch.arange(HM, device=DEV)[None, None, :]       # (1, 1, 10)
    offsets_v = torch.arange(1, HM, device=DEV)[None, None, :]    # (1, 1, 9)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def step_all(P, m1, m2, pw, avg, na, ep_ix, t_ix, h_int, lr, lam_cur, v_ema, u_ema, e2_ema, m2_ema, d2_ema, init_flag):
        # Gather exact CRN transitions for all 4 arms: shape (L, B, ...)
        s0 = S_ep[l_idx, ep_ix, t_ix]                   # (L, B, O)
        sn0 = SN_ep[l_idx, ep_ix, t_ix]                 # (L, B, O)
        r0 = R_ep[l_idx, ep_ix, t_ix]                   # (L, B)
        h_f = h_int.float().unsqueeze(-1)               # (L, B, 1)
        r_rest = rest_ep[l_idx, ep_ix, t_ix].gather(-1, (h_int - 1).unsqueeze(-1)).squeeze(-1)

        # Future rewards & states strictly within the same episode (t_ix < 990 -> t_ix + 9 <= 998)
        R_fut = R_ep[l_idx[:, :, None], ep_ix[:, :, None], t_ix[:, :, None] + offsets_r]       # (L, B, 10)
        S_fut = S_ep[l_idx[:, :, None], ep_ix[:, :, None], t_ix[:, :, None] + offsets_v]       # (L, B, 9, O)

        with torch.no_grad():
            # 1. Targets for M (moving 1-step) and R (finished 50113)
            V_M_unp = LAY_V.unpack(P[:L])
            hm1 = (h_f - 1.0)
            vn_M = (hm1 * fa.mlp_fwd_only(*V_M_unp, torch.cat((sn0, sh.feat(hm1)), -1))).squeeze(-1)
            targ_M = r0 + vn_M
            targ_R = r0 + r_rest

            # 2. Target for M_mc (lam = 1 pure real h-step return)
            m_r = (offsets_r < h_int.unsqueeze(-1)).float()
            G_real = (m_r * R_fut).sum(dim=-1)          # (L, B)

            # 3. Target for M_lam (batched evaluation of V_{h-m}(s_{t+m}) for m=1..9 in ONE forward pass!)
            V_L_unp = LAY_V.unpack(P[2 * L : 3 * L])
            h_rem = (h_int.unsqueeze(-1) - offsets_v).clamp(min=0).float()                     # (L, B, 9)
            x_fut = torch.cat((S_fut.reshape(L, B * (HM - 1), fa.O_DIM), sh.feat(h_rem.reshape(L, B * (HM - 1), 1))), -1)
            v_fut_L = (h_rem.reshape(L, B * (HM - 1), 1) * fa.mlp_fwd_only(*V_L_unp, x_fut)).reshape(L, B, HM - 1)
            lam_row = lam_cur.gather(1, h_int - 1)                                             # (L, B)
            targ_L = compute_lambda_target(R_fut, v_fut_L, h_int, lam_row)

            targs = torch.cat((targ_M, targ_R, targ_L, G_real), dim=0)                         # (4*L, B)

        # Joint forward + backward for all 4 arms (D = 16) in ONE batched MLP call!
        x_in = torch.cat((s0, sh.feat(h_f)), -1).repeat(4, 1, 1)
        pred = (h_f.repeat(4, 1, 1) * fa.mlp_fwd_only(*LAY_V.unpack(P), x_in)).squeeze(-1)     # (4*L, B)
        err = pred - targs
        loss = 0.5 * err.square().mean(dim=1).sum()
        (g,) = torch.autograd.grad(loss, (P,))

        with torch.no_grad():
            # Causal update of e_hat_h^2, sigma_hat_h^2, and lam_cur for M_lam using PRE-update predictions!
            pred_L = pred[2 * L : 3 * L].detach()
            D_real = G_real - pred_L                                                           # (L, B)
            d_1step = (r0 + v_fut_L[:, :, 0]) - pred_L                                         # (L, B)
            # Fixed whitened 64-dim probe psi(s0)
            ones = torch.ones(L, B, 1, device=DEV)
            psi_raw = torch.cat((ones, s0, F.silu(s0 @ W_rf + b_rf)), dim=-1)
            psi = torch.bmm(psi_raw, W_white)                                                  # (L, B, 64)
            # One-hot horizon assignment (L, HM, B) for per-horizon batch projections
            oh = F.one_hot(h_int - 1, num_classes=HM).float().transpose(1, 2)                  # (L, HM, B)
            cnt = oh.sum(dim=-1).clamp(min=1.0)                                                # (L, HM)
            v_new = torch.bmm(oh * D_real[:, None, :], psi) / cnt[:, :, None]                  # (L, HM, 64)
            u_new = torch.bmm(oh * d_1step[:, None, :], psi) / cnt[:, :, None]                 # (L, HM, 64)
            d2_new = (oh * d_1step.square()[:, None, :]).sum(dim=-1) / cnt                     # (L, HM)

            # Strictly causal unbiased cross-product: <EMA(<=t-1), fresh_batch(t)>
            q_e = (v_ema * v_new).sum(dim=-1)                                                  # (L, HM)
            q_m = (u_ema * u_new).sum(dim=-1)                                                  # (L, HM)

            # Step 1: seed v_ema/u_ema/d2_ema; step >= 2: update causal EMAs & lam_cur
            v_ema.copy_(torch.where(init_flag == 1, v_new, (1.0 - EMA_BETA) * v_ema + EMA_BETA * v_new))
            u_ema.copy_(torch.where(init_flag == 1, u_new, (1.0 - EMA_BETA) * u_ema + EMA_BETA * u_new))
            d2_ema.copy_(torch.where(init_flag == 1, d2_new, (1.0 - EMA_BETA) * d2_ema + EMA_BETA * d2_new))
            e2_ema.copy_(torch.where(init_flag == 2, q_e, torch.where(init_flag > 2, (1.0 - EMA_BETA) * e2_ema + EMA_BETA * q_e, e2_ema)))
            m2_ema.copy_(torch.where(init_flag == 2, q_m, torch.where(init_flag > 2, (1.0 - EMA_BETA) * m2_ema + EMA_BETA * q_m, m2_ema)))

            sig2_hat = (d2_ema - m2_ema.clamp(min=0.0)).clamp(min=1e-5)
            e2_pos = e2_ema.clamp(min=1e-8)
            ratio_145 = (D_PARAMS * sig2_hat) / (float(N_VALID) * e2_pos)
            lam_new = solve_lam_145(ratio_145)
            lam_cur.copy_(torch.where(init_flag >= 2, lam_new, lam_cur))

            # Exact Adam + grad clip + Polyak average matching mix_rest_more_v1.py!
            g = g * (10.0 / (g.norm(dim=-1, keepdim=True) + 1e-8)).clamp(max=1.0)
            pw[0].mul_(0.9)
            pw[1].mul_(0.999)
            m1.lerp_(g, 0.1)
            m2.lerp_(g * g, 0.001)
            P.sub_(lr / (1.0 - pw[0]) * m1 / ((m2 / (1.0 - pw[1])).sqrt() + 1e-8))
            na.add_(1)
            avg.lerp_(P, 1.0 / na)
            return err.square().mean(dim=1)

    gen = torch.Generator(device=DEV).manual_seed(1)
    marks = {U // 8, U // 4, U // 2, U}
    lam_log_steps = {2000, 10000, 20000, 40000, 80000, 160000}
    nxt = min(marks)
    init_t = torch.zeros((), device=DEV, dtype=torch.long)
    history = {}

    for i in range(1, U + 1):
        if i == nxt * 3 // 4 + 1:
            na.zero_()
        lr.fill_(3e-5 + 0.5 * (6e-4 - 3e-5) * (1.0 + math.cos(math.pi * i / float(U))))
        init_t.fill_(min(i, 3))
        ep_ix = torch.randint(0, N_EP_TR, (L, B), generator=gen, device=DEV)
        t_ix = torch.randint(0, T_VALID, (L, B), generator=gen, device=DEV)
        h_int = torch.randint(1, HM + 1, (L, B), generator=gen, device=DEV)
        lo = step_all(P, m1, m2, pw, avg, na, ep_ix, t_ix, h_int, lr, lam_cur, v_ema, u_ema, e2_ema, m2_ema, d2_ema, init_t)

        if i in lam_log_steps:
            lm_m = lam_cur.median(dim=0).values.cpu().numpy()
            e2_m = e2_ema.median(dim=0).values.cpu().numpy()
            s2_m = (d2_ema - m2_ema.clamp(min=0.0)).clamp(min=1e-5).median(dim=0).values.cpu().numpy()
            print(
                f"  [step {i:6d} ({time.time()-t0:4.0f}s)] lam(h=2,3,6,10)=[{lm_m[1]:.3f},{lm_m[2]:.3f},{lm_m[5]:.3f},{lm_m[9]:.3f}] "
                f"| e2_hat=[{e2_m[1]:.4f},{e2_m[2]:.4f},{e2_m[5]:.4f},{e2_m[9]:.4f}] "
                f"| sig2_hat=[{s2_m[1]:.4f},{s2_m[2]:.4f},{s2_m[5]:.4f},{s2_m[9]:.4f}]",
                flush=True,
            )

        if i in marks:
            with torch.no_grad():
                arm_res = {}
                print(f"\n=== STEP {i} ({time.time()-t0:.0f}s) ===", flush=True)
                for ai, nm in enumerate(("M", "R", "M_lam", "M_mc")):
                    g_a = sh.grade(avg[ai * L : (ai + 1) * L].contiguous(), pre)
                    arm_res[nm] = g_a
                    parts = []
                    for k, r in zip((1, 3, 10), g_a):
                        med = sorted(r)[1] / 2.0 + sorted(r)[2] / 2.0
                        parts.append(f"k={k:2d} {med:.3f} [{' '.join(f'{v:.2f}' for v in r)}]")
                    print(f"  {nm:6s} C/S | " + " | ".join(parts), flush=True)
                # Paired log-ratios at k=10
                lr_M = np.log(np.asarray(arm_res["M"][2]))
                lr_R = np.log(np.asarray(arm_res["R"][2]))
                lr_L = np.log(np.asarray(arm_res["M_lam"][2]))
                lr_C = np.log(np.asarray(arm_res["M_mc"][2]))
                for lbl, d_ in (("M_lam/M", lr_L - lr_M), ("M_lam/R", lr_L - lr_R), ("M_lam/M_mc", lr_L - lr_C), ("M_mc/M", lr_C - lr_M)):
                    print(f"    k=10 {lbl:10s}: {d_.mean():+.3f}±{d_.std(ddof=1)/2:.3f} (M_lam<other: {(d_<0).sum()}/4, <-0.25: {(d_<-0.25).sum()}/4)", flush=True)
                history[i] = arm_res
            nxt = min((m for m in marks if m > i), default=0)

    out_p = f"{fa.SAVE_ROOT}/lam_td_shared_v1.pt"
    torch.save(
        dict(
            avg=avg.cpu(),
            history=history,
            lam_final=lam_cur.cpu(),
            e2_final=e2_ema.cpu(),
            d2_final=d2_ema.cpu(),
            m2_final=m2_ema.cpu(),
        ),
        out_p,
    )
    print(f"\nSaved {out_p} | total wall time {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
