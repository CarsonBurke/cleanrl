"""Frozen-actor A / A-warm / B / C-body / C-direct / D critic diagnostic on 50076 ep 99 (Lead af51c197, f235739e, b2005be2, 7253c53e).

Split into staged jobs (--stage collect | arm_d | td | arm_c) for wall-time & disk checkpointing ONLY
after 50087 timed out at 8m under GPU sharing; all guesses (P0-P4), reading rules, seeds (123456 data,
777000 grade, 100000/200000 budgets), and unit checks remain identical to commit 08275870 / 18536987.

Pinpoints WHERE knowledge of act advantages is lost (between k = 1 and k = 10..1000) by holding the
actors strictly frozen (50076 ep 99 plain copies p0, p1, p2, p3 — first 4 running lives, no selection)
so churn cannot be blamed, and fitting all critic arms on the SAME frozen-actor rows, SAME net width
(256x3 LayerNorm+SiLU), and SAME number of updates (U = 40,000, B = 256 for iterative arms; exact
closed-form float64 solve for Arm D) at two row budgets:
  - 100k rows (100 frozen-actor episodes = ~1 life; 90 train [45+45] + 10 val)
  - 1M   rows (1,000 frozen-actor episodes = 10x a life; 900 train [450+450] + 100 val)

Arms (all graded on the EXACT SAME pre-rolled held-out simulator trajectories at k in {1, 3, 10, 100, 1000}):
  - A-warm:   present 50076 form V = h * f(s, h/1000) + h * f_a . (a - m), 1-turn TD, warm-started from
              50076 ep 99 live critic & body weights (direct churn test; step-0 grade printed).
  - A:        same present 50076 form & 1-turn TD lesson, fresh init, refitted body on same rows.
  - B:        same 1-turn TD lesson & refitted body, horizon-aware form with exact V(., 0) = 0:
                V_B(s, h) = 1_{h>0} * (h * c_0 + f_B(s, [h/1000, log(h)/log(1000), 1/h])),
              plus nuisance head f_a(s, phi(h)) . (a - m) (c_0 initialized at causal training mean pay/turn).
  - C-body:   Item 98 centred A_hat = r_hat + V_C(s + ds_hat, phi(h-1)) - E_{a'}[...] trained SOLELY by
              suffix loss min sum [A_hat^2 - 2 A_hat (Z_t - b_t)] (b_t = c_hat * h, purely V-free; zero
              1-turn level loss; same body+V class as B -> pure loss test of Item 114's level-act tie).
              Pass 1 (A~ = 0: C_body0) and Pass 2 (2-fold cross-fitted stored A~: C_body1).
  - C-direct: Item 98 centred A_hat = f_C(s, a, phi(h)) - E_{a'}[...] (no body net), Pass 1 (C_direct0)
              and Pass 2 (2-fold cross-fitted stored A~: C_direct1).
  - D (Item 116, Astra): Exact closed-form linear solve of Item 98's self-consistent fixed point (no
              updates, no step length, cannot be undertrained):
                A_hat = phi^T w,  phi_t = u_t (x) psi(s_t, h),  u_t = (a_t - E[a|s_t]) / sigma (exact clipped mean),
                P_j = sum_{t<=j} phi_t (within episode),  M = sum P_j phi_j^T,  rhs = sum [P_j r_j - phi_j b_j],
                solve M w = rhs in float64 (no ridge unless M fails to solve; if needed, printed as set by hand).
              Features psi: last hidden layer of live critic V at (s, h) [top-m PCA on train half, mapped back to
              256-dim for averaging; exact span at m=256], and fixed random SiLU features of size m in {16, 64, 256} (d=6m).
              Levels b fitted strictly on the OTHER half of episodes: c_hat * h (--d-level clk), and Arm B's V_B (--d-level vb).

SET BY HAND (not derived, explicitly labelled):
  - act noise sigma = 0.1
  - episode horizon H = 1,000 turns
  - update count U = 40,000 (B = 256, lr = 3e-4, Adam), body updates = 20,000

Fixed reading rule (pre-registered in 2036ab2c + Lead f235739e, b2005be2):
  - Print ALL 4 lives individually alongside medians (median is summary only).
  - Reading bars (only when fit has levelled off): "good" <= 0.50 at k=3,10 and <= 0.70 at k=100,1000;
    "bad" >= 0.85. "Clearly below": log(C_1 / C_2) < -0.25 in >= 3/4 lives (and mean < -2 SE).
  - Convergence guard: flag > 0.08 drop from U/2 to U as "undecided, undertrained".
  - Primary comparison: B vs C_body at k = 100 and 1000 (Item 114 test of level-act tie); Arm D tests
    exact closed-form linear Item 98 without optimization limits.

Pre-registered guesses (Neon, 2036ab2c + P0 & P4 committed in 08275870 BEFORE any result):
  - P0 (A-warm): step-0 matches 50083 (~1.0 at k>=10, ~0.75 at k=3); on 100k frozen rows improves modestly
       (dLog ~ -0.1..-0.4 at k=100,1000) yet stays >= 0.70 at k>=10 and >= 0.45 at k=3 (70%).
  - P1 (A): bad at 100k (>0.55 at k=3, >0.85 at k>=10, 70%); at 1M stays >0.45 at k=3, >0.80 at k=10,
       modest gain at k=100,1000 (0.65..0.95, 65%).
  - P2 (B): clearly beats A at k=3,10 at both budgets (<0.35 at k=3, <0.70 at k=10 at 1M, 75%);
       reaches 0.55..0.85 at k=100,1000 at 1M (65%).
  - P3 (C-body & C-direct): at 100k, worse than B at k=3,10 and 0.90..1.05 at k=100,1000 (final unstopped
       >1.2 from noise overfitting, 75%). At 1M, C-body beats C-direct at k=3,10, reaches 0.65..0.90 at
       k=100,1000 (not clearly below B, 65%), and 2-fold stored A~ cuts <15% variance over A~=0 (75%).
  - P4 (Arm D, Item 116 exact solve — random-matrix instability prediction): M = sum P_j phi_j^T = D_sym + N
       has off-diagonal noise ||N||/||D_sym|| ~ sqrt(d*H/n_half). Thus without ridge:
       - At 100k (n_half=45k): m=16 (d=96, ratio~1.5) gives C/S_A > 1.0; m=64 (d=384, ~2.9) and m=256
         (d=1536, ~5.8) blow up (C/S_A > 3.0, 80%).
       - At 1M (n_half=450k): m=16 (ratio~0.46, well-conditioned) is the cleanest test, landing in [0.75, 1.15]
         at k=1000 (psi_V slightly better than psi_rand, 65%); m=64 (ratio~0.92, right at the RMT cliff) stays
         > 1.0 ([1.0, 5.0], 70% — contrasting with Lead's 0.3..0.7 prediction); m=256 (ratio~1.85) blows up (>3.0, 80%).
       - Level b = V_B reduces error over b = c_hat*h modestly at m=16 (1M), not rescuing m=64/256 instability.

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/frozen_actor_abc_v1.py --stage collect
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/frozen_actor_abc_v1.py --stage arm_d --d-level clk
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/frozen_actor_abc_v1.py --stage td --budget 100k
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/frozen_actor_abc_v1.py --stage arm_c --budget 100k
"""
import argparse
import math
import os
import sys
import time

import mujoco
import numpy as np
import torch
import torch._dynamo
import torch.nn.functional as F

torch._dynamo.config.trace_autograd_ops = True

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import BatchMLP, FlatLayout, adam_flat_1, mlp_fwd_only  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from grade_50076_dae_v1 import (  # noqa: E402
    CKPT_DIR, DEV, H_EP, M_CENTER, NUM_THREADS, R_ROLL, SIG,
    clipped_normal_mean_torch, grade_rollout_stats, unpack_50076_ckpt,
)

SAVE_ROOT = "/var/tmp/oab/neon/one_life_sobolev_v2"
CACHE_PT = os.path.join(SAVE_ROOT, "frozen_actor_4lives_cache.pt")
LIVES_IDX = (0, 1, 2, 3)  # First 4 plain running lives of 50076 ep 99 (no selection)
L_N = len(LIVES_IDX)
O_DIM, A_DIM, W_DIM = 17, 6, 256
KS_GRADE = (1, 3, 10, 100, 1000)
KS_D = (10, 100, 1000)
MS_D = (16, 64, 256)
BUDGET_MAP = {"100k": (100, 100000), "1M": (1000, 200000)}
U_BODY = 20000
U_CRIT = 40000            # SET BY HAND (same updates for all iterative arms; checkpoints 10k, 20k, 40k + best-val)
VAL_EVERY = 4000
VAL_MAX_ROWS = 5000       # 5 full val episodes (precomputed landings -> <0.05s per val check!)
CKPT_STEPS = (U_CRIT // 4, U_CRIT // 2, U_CRIT)
B_SIZE = 256
LR = 3e-4
MAX_GN_TD = 10.0
MAX_GN_C = 1.0
M_TRAIN_C = 8             # 4 antithetic pairs +-z during Item 98 training
INV_LOG_H = 1.0 / math.log(float(H_EP))

LAY_BODY = FlatLayout(O_DIM + A_DIM, (W_DIM, W_DIM, W_DIM), O_DIM + 1)
LAY_VA = FlatLayout(O_DIM + 1, (W_DIM, W_DIM, W_DIM), 1)
LAY_FAA = FlatLayout(O_DIM + 1, (W_DIM, W_DIM, W_DIM), A_DIM)
LAY_VB = FlatLayout(O_DIM + 3, (W_DIM, W_DIM, W_DIM), 1)
LAY_FAB = FlatLayout(O_DIM + 3, (W_DIM, W_DIM, W_DIM), A_DIM)
LAY_CDIR = FlatLayout(O_DIM + A_DIM + 3, (W_DIM, W_DIM, W_DIM), 1)


def phi_h_torch(h: torch.Tensor) -> torch.Tensor:
    h_pos = h.clamp(min=1.0)
    mask = (h > 0.5).float()
    return torch.cat((h * (1.0 / float(H_EP)), torch.log(h_pos) * INV_LOG_H, 1.0 / h_pos), dim=-1) * mask


def make_flat_mlp_params(D: int, d_in: int, widths: tuple[int, ...], d_out: int, seeds: list[int], last_gain: float = 0.1):
    lay = FlatLayout(d_in, widths, d_out)
    m = BatchMLP(D, d_in, widths, d_out, seeds, zero_last=False, last_gain=last_gain, device=DEV, dtype=torch.float32)
    P = lay.pack_from_batch_mlp(m).detach().clone().requires_grad_(True)
    return lay, P


def mlp_last_hidden(Ws, bs, lws, lbs, x: torch.Tensor) -> torch.Tensor:
    h = x
    for l in range(len(lws)):
        u = torch.bmm(h, Ws[l]) + bs[l]
        mean = u.mean(dim=-1, keepdim=True)
        inv = torch.rsqrt((u - mean).square().mean(dim=-1, keepdim=True) + 1e-5)
        h = F.silu((u - mean) * inv * lws[l] + lbs[l])
    return h


def solve_arm_d_numpy(M: np.ndarray, rhs: np.ndarray, D_sym: np.ndarray):
    """Solve M w = rhs in float64 with NO ridge unless singular/non-finite (then print ridge as set by hand)."""
    d = M.shape[0]
    n_norm = float(np.linalg.norm(M - D_sym, ord="fro"))
    d_norm = float(np.linalg.norm(D_sym, ord="fro"))
    skew_rat = n_norm / max(d_norm, 1e-30)
    ridge_used = 0.0
    try:
        cond = float(np.linalg.cond(M))
        w = np.linalg.solve(M, rhs)
        if not np.all(np.isfinite(w)):
            raise np.linalg.LinAlgError(f"non-finite solve cond={cond:.2e}")
    except np.linalg.LinAlgError:
        ridge_used = max(1e-4 * float(np.trace(D_sym)) / float(d), 1e-6)
        w = np.linalg.solve(M + ridge_used * np.eye(d, dtype=np.float64), rhs)
        cond = float(np.linalg.cond(M + ridge_used * np.eye(d, dtype=np.float64)))
    return w, cond, skew_rat, ridge_used


def build_suffix_Z(R_ep: torch.Tensor, At_ep: torch.Tensor | None) -> torch.Tensor:
    z0 = torch.flip(torch.cumsum(torch.flip(R_ep.double(), dims=[2]), dim=2), dims=[2])
    if At_ep is None:
        return z0.float()
    asuf = torch.zeros_like(z0)
    asuf[:, :, :-1] = torch.flip(torch.cumsum(torch.flip(At_ep[:, :, 1:].double(), dims=[2]), dim=2), dims=[2])
    return (z0 - asuf).float()


# --- Full-graph compiled training kernels (trace_autograd_ops=True -> ZERO graph breaks!) ---
@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def _body_step_kernel(P, m1, m2, pow_b, S_tr, A_tr, SN_tr, R_tr, l_idx, idx, sm, ss, ym, ys):
    s, a, sn, r = S_tr[l_idx, idx], A_tr[l_idx, idx], SN_tr[l_idx, idx], R_tr[l_idx, idx]
    y = torch.cat((sn - s, r.unsqueeze(-1)), dim=-1)
    ns = ((s - sm) / ss).clamp(-10.0, 10.0)
    x = torch.cat((ns, a), dim=-1).repeat(2, 1, 1)
    yt = (y.repeat(2, 1, 1) - ym.repeat(2, 1, 1)) / ys.repeat(2, 1, 1)
    W_, b_, lw_, lb_ = LAY_BODY.unpack(P)
    pred = mlp_fwd_only(W_, b_, lw_, lb_, x)
    loss = 0.5 * (pred - yt).square().mean(dim=(1, 2)).sum()
    (gp,) = torch.autograd.grad(loss, (P,))
    with torch.no_grad():
        pow_b[0].mul_(0.9); pow_b[1].mul_(0.999)
        adam_flat_1(P, gp, m1, m2, 1.0 / (1.0 - pow_b[0]), torch.rsqrt(1.0 - pow_b[1]), LR, 0.5)


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def _td_step_kernel(vA_P, faA_P, vB_P, faB_P, c0_B,
                    m1_vA, m2_vA, m1_fA, m2_fA, m1_vB, m2_vB, m1_fB, m2_fB, m1_cB, m2_cB, pow_td,
                    S_tr, SN_tr, DA_tr, R_tr, H_tr, l_idx, idxA, l_idx3, idxB, sm, ss):
    sA, snA, daA, rA, htA = S_tr[l_idx, idxA], SN_tr[l_idx, idxA], DA_tr[l_idx, idxA], R_tr[l_idx, idxA], H_tr[l_idx, idxA].unsqueeze(-1)
    hnA = htA - 1.0
    nsA = ((sA - sm) / ss).clamp(-10.0, 10.0)
    nsnA = ((snA - sm) / ss).clamp(-10.0, 10.0)
    xt_A = torch.cat((nsA, htA * (1.0 / float(H_EP))), dim=-1).repeat(2, 1, 1)
    xn_A = torch.cat((nsnA, hnA * (1.0 / float(H_EP))), dim=-1).repeat(2, 1, 1)
    ht_2, hn_2, r_2, da_2 = htA.repeat(2, 1, 1), hnA.repeat(2, 1, 1), rA.repeat(2, 1), daA.repeat(2, 1, 1)
    vW_A, vb_A, vlw_A, vlb_A = LAY_VA.unpack(vA_P)
    fW_A, fb_A, flw_A, flb_A = LAY_FAA.unpack(faA_P)
    with torch.no_grad():
        targ_A = r_2 + (hn_2 * mlp_fwd_only(vW_A, vb_A, vlw_A, vlb_A, xn_A)).squeeze(-1)
    vt_A = (ht_2 * mlp_fwd_only(vW_A, vb_A, vlw_A, vlb_A, xt_A)).squeeze(-1)
    at_A = (ht_2 * (mlp_fwd_only(fW_A, fb_A, flw_A, flb_A, xt_A) * da_2).sum(dim=-1, keepdim=True)).squeeze(-1)
    loss_A = 0.5 * (vt_A + at_A - targ_A).square().mean(dim=1).sum()

    sB, snB, daB, rB, htB = S_tr[l_idx3, idxB], SN_tr[l_idx3, idxB], DA_tr[l_idx3, idxB], R_tr[l_idx3, idxB], H_tr[l_idx3, idxB].unsqueeze(-1)
    sm3, ss3 = sm.repeat(3, 1, 1), ss.repeat(3, 1, 1)
    hnB = htB - 1.0
    nsB = ((sB - sm3) / ss3).clamp(-10.0, 10.0)
    nsnB = ((snB - sm3) / ss3).clamp(-10.0, 10.0)
    xt_B = torch.cat((nsB, phi_h_torch(htB)), dim=-1)
    xn_B = torch.cat((nsnB, phi_h_torch(hnB)), dim=-1)
    vW_B, vb_B, vlw_B, vlb_B = LAY_VB.unpack(vB_P)
    fW_B, fb_B, flw_B, flb_B = LAY_FAB.unpack(faB_P)
    with torch.no_grad():
        mn_B = (hnB > 0.5).float()
        targ_B = rB + (mn_B * (hnB * c0_B[:, None, None] + mlp_fwd_only(vW_B, vb_B, vlw_B, vlb_B, xn_B))).squeeze(-1)
    vt_B = (htB * c0_B[:, None, None] + mlp_fwd_only(vW_B, vb_B, vlw_B, vlb_B, xt_B)).squeeze(-1)
    at_B = (mlp_fwd_only(fW_B, fb_B, flw_B, flb_B, xt_B) * daB).sum(dim=-1)
    loss_B = 0.5 * (vt_B + at_B - targ_B).square().mean(dim=1).sum()

    gvA, gfA, gvB, gfB, gcB = torch.autograd.grad(loss_A + loss_B, (vA_P, faA_P, vB_P, faB_P, c0_B))
    with torch.no_grad():
        pow_td[0].mul_(0.9); pow_td[1].mul_(0.999)
        b1i = 1.0 / (1.0 - pow_td[0])
        b2is = torch.rsqrt(1.0 - pow_td[1])
        sqA = (gvA.square().sum(dim=-1) + gfA.square().sum(dim=-1)).sqrt()
        scA = (MAX_GN_TD / (sqA + 1e-8)).clamp(max=1.0)[:, None]
        for P_, g_, m1_, m2_, sc_ in ((vA_P, gvA, m1_vA, m2_vA, scA), (faA_P, gfA, m1_fA, m2_fA, scA)):
            gc = g_ * sc_
            m1_.lerp_(gc, 0.1); m2_.lerp_(gc * gc, 0.001)
            P_.sub_((LR * b1i) * m1_ / (m2_.sqrt() * b2is + 1e-8))
        sqB = (gvB.square().sum(dim=-1) + gfB.square().sum(dim=-1) + gcB.square()).sqrt()
        scB = (MAX_GN_TD / (sqB + 1e-8)).clamp(max=1.0)
        for P_, g_, m1_, m2_, sc_ in ((vB_P, gvB, m1_vB, m2_vB, scB[:, None]), (faB_P, gfB, m1_fB, m2_fB, scB[:, None])):
            gc = g_ * sc_
            m1_.lerp_(gc, 0.1); m2_.lerp_(gc * gc, 0.001)
            P_.sub_((LR * b1i) * m1_ / (m2_.sqrt() * b2is + 1e-8))
        gc_c = gcB * scB
        m1_cB.lerp_(gc_c, 0.1); m2_cB.lerp_(gc_c * gc_c, 0.001)
        c0_B.sub_((LR * b1i) * m1_cB / (m2_cB.sqrt() * b2is + 1e-8))


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def _c_both_step_kernel(Pb, m1b, m2b, Pd, m1d, m2d, pow_c,
                        body_P_rep, S_tr, A_tr, M_tr, H_tr, Zb_b_tr, Zb_d_tr, l_idx_g, idx_all, ec,
                        sm_rep, ss_rep, ym_rep, ys_rep):
    s = S_tr[l_idx_g, idx_all]
    a = A_tr[l_idx_g, idx_all]
    m = M_tr[l_idx_g, idx_all]
    ht = H_tr[l_idx_g, idx_all]
    zb_b = Zb_b_tr[l_idx_g, idx_all]
    zb_d = Zb_d_tr[l_idx_g, idx_all]
    D_, B_ = s.shape[0], s.shape[1]
    Mc1 = M_TRAIN_C + 1
    ns = ((s - sm_rep) / ss_rep).clamp(-10.0, 10.0)
    ac = (m[:, :, None, :] + ec[None, None, :, :]).clamp(-1.0, 1.0)
    a_all = torch.cat((a[:, :, None, :], ac), dim=2).reshape(D_, B_ * Mc1, A_DIM)
    ns_e = ns[:, :, None, :].expand(D_, B_, Mc1, O_DIM).reshape(D_, B_ * Mc1, O_DIM)

    with torch.no_grad():
        bW, bb, blw, blb = LAY_BODY.unpack(body_P_rep)
        s_e = s[:, :, None, :].expand(D_, B_, Mc1, O_DIM).reshape(D_, B_ * Mc1, O_DIM)
        y_raw = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns_e, a_all), dim=-1)) * ys_rep + ym_rep
        rh = y_raw[:, :, O_DIM]
        nsl = ((s_e + y_raw[:, :, :O_DIM] - sm_rep) / ss_rep).clamp(-10.0, 10.0)
        hn = (ht - 1.0).unsqueeze(-1).expand(D_, B_, Mc1).reshape(D_, B_ * Mc1, 1)
        ph_n = phi_h_torch(hn)
        mask_n = (hn > 0.5).float().squeeze(-1)
        ph_t = phi_h_torch(ht.unsqueeze(-1).expand(D_, B_, Mc1).reshape(D_, B_ * Mc1, 1))

    Wb, bb_, lwb, lbb = LAY_VB.unpack(Pb)
    vj = mask_n * mlp_fwd_only(Wb, bb_, lwb, lbb, torch.cat((nsl, ph_n), dim=-1)).squeeze(-1)
    qb = (rh + vj).reshape(D_, B_, Mc1)
    ah_b = qb[:, :, 0] - qb[:, :, 1:].mean(dim=-1)
    loss_b = (ah_b.square() - 2.0 * ah_b * zb_b).mean(dim=1).sum()

    Wd, bd, lwd, lbd = LAY_CDIR.unpack(Pd)
    qd = mlp_fwd_only(Wd, bd, lwd, lbd, torch.cat((ns_e, a_all, ph_t), dim=-1)).reshape(D_, B_, Mc1)
    ah_d = qd[:, :, 0] - qd[:, :, 1:].mean(dim=-1)
    loss_d = (ah_d.square() - 2.0 * ah_d * zb_d).mean(dim=1).sum()

    gb, gd = torch.autograd.grad(loss_b + loss_d, (Pb, Pd))
    with torch.no_grad():
        pow_c[0].mul_(0.9); pow_c[1].mul_(0.999)
        b1i = 1.0 / (1.0 - pow_c[0])
        b2is = torch.rsqrt(1.0 - pow_c[1])
        adam_flat_1(Pb, gb, m1b, m2b, b1i, b2is, LR, MAX_GN_C)
        adam_flat_1(Pd, gd, m1d, m2d, b1i, b2is, LR, MAX_GN_C)


def ut_arm_d():
    """Exact synthetic w* recovery to machine precision (Lead b2005be2)."""
    rng = np.random.default_rng(116)
    E_ut, H_ut, m_ut = 16, 25, 8
    d_ut = A_DIM * m_ut
    u_ut = rng.normal(0.0, 1.0, size=(E_ut, H_ut, A_DIM))
    psi_ut = rng.normal(0.0, 1.0, size=(E_ut, H_ut, m_ut))
    phi_ut = (u_ut[:, :, :, None] * psi_ut[:, :, None, :]).reshape(E_ut, H_ut, d_ut)
    w_star = rng.normal(0.0, 2.0, size=(d_ut,))
    V_star = rng.normal(0.0, 15.0, size=(E_ut, H_ut))
    V_next = np.concatenate((V_star[:, 1:], np.zeros((E_ut, 1))), axis=1)
    r_ut = V_star - V_next + np.einsum("ehd,d->eh", phi_ut, w_star)
    P_ut = np.cumsum(phi_ut, axis=1)
    M_ut = np.einsum("ehi,ehj->ij", P_ut, phi_ut)
    D_ut = np.einsum("ehi,ehj->ij", phi_ut, phi_ut)
    rhs_ut = np.einsum("ehi,eh->i", P_ut, r_ut) - np.einsum("ehi,eh->i", phi_ut, V_star)
    w_hat, cond_ut, _, rdg_ut = solve_arm_d_numpy(M_ut, rhs_ut, D_ut)
    err_w = float(np.max(np.abs(w_hat - w_star)))
    assert err_w < 1e-11 and rdg_ut == 0.0, f"UT Arm D failed: err={err_w}, ridge={rdg_ut}"
    print(f"[CHECK] Arm D synthetic exact w* recovery passed: max |w_hat - w*| = {err_w:.2e} (cond={cond_ut:.1f}, ridge=0)", flush=True)


def ut_td_and_suffix():
    h_t = torch.tensor([[[0.0], [1.0], [3.0], [10.0], [100.0], [1000.0]]], device=DEV)
    ph = phi_h_torch(h_t)
    assert float(ph[0, 0].abs().max().item()) == 0.0 and abs(float(ph[0, 3, 1].item()) - 1.0 / 3.0) < 1e-6
    rng = np.random.default_rng(11)
    r_np, at_np = rng.normal(0.0, 1.0, size=(2, 10, 20)), rng.normal(0.0, 1.0, size=(2, 10, 20))
    za = build_suffix_Z(torch.from_numpy(r_np).float(), torch.from_numpy(at_np).float()).numpy()
    for t in range(20):
        ref = r_np[:, :, t:].sum(axis=2) - (at_np[:, :, t + 1 :].sum(axis=2) if t + 1 < 20 else 0.0)
        assert float(np.max(np.abs(za[:, :, t] - ref))) < 1e-5
    print("[CHECK] phi_h(0)=0 exact & suffix Z_t identity passed", flush=True)


def ut_item98():
    g = torch.Generator(device=DEV).manual_seed(55)
    N_syn = 40000
    s_syn = torch.randn(1, N_syn, 4, generator=g, device=DEV)
    m_syn = (0.7 * torch.tanh(s_syn[:, :, :2])).clamp(-1.0, 1.0)
    a_syn = (m_syn + SIG * torch.randn(1, N_syn, 2, generator=g, device=DEV)).clamp(-1.0, 1.0)
    zh64 = torch.randn(32, 2, generator=g, device=DEV) * SIG
    ec64 = torch.cat((zh64, -zh64), dim=0)
    q_fn = lambda s_, a_: 25.0 * s_[..., 0] * a_[..., 0] - 20.0 * a_[..., 1] + 8.0 * a_[..., 0].square()
    ac_true = (m_syn[:, :, None, :] + ec64[None, None, :, :]).clamp(-1.0, 1.0)
    a_true = q_fn(s_syn, a_syn) - q_fn(s_syn[:, :, None, :].expand(-1, -1, 64, -1), ac_true).mean(dim=-1)
    y_noisy = a_true + 25.0 * torch.randn(1, N_syn, generator=g, device=DEV)

    lay_u, P_u = make_flat_mlp_params(1, 6, (64, 64), 1, [101], last_gain=0.1)
    m1_u, m2_u = torch.zeros_like(P_u), torch.zeros_like(P_u)
    pow_u = torch.ones(2, device=DEV)
    for _ in range(2500):
        idx = torch.randint(0, N_syn - 5000, (1, 256), generator=g, device=DEV)
        sb, mb, ab, yb = s_syn[0, idx[0]].unsqueeze(0), m_syn[0, idx[0]].unsqueeze(0), a_syn[0, idx[0]].unsqueeze(0), y_noisy[0, idx[0]].unsqueeze(0)
        zh = torch.randn(M_TRAIN_C // 2, 2, generator=g, device=DEV) * SIG
        ec = torch.cat((zh, -zh), dim=0)
        ac = (mb[:, :, None, :] + ec[None, None, :, :]).clamp(-1.0, 1.0)
        a_all = torch.cat((ab[:, :, None, :], ac), dim=2).reshape(1, 256 * (M_TRAIN_C + 1), 2)
        s_exp = sb[:, :, None, :].expand(1, 256, M_TRAIN_C + 1, 4).reshape(1, 256 * (M_TRAIN_C + 1), 4)
        W_, b_, lw_, lb_ = lay_u.unpack(P_u)
        q_all = mlp_fwd_only(W_, b_, lw_, lb_, torch.cat((s_exp, a_all), dim=-1)).reshape(1, 256, M_TRAIN_C + 1)
        ah = q_all[:, :, 0] - q_all[:, :, 1:].mean(dim=-1)
        loss = (ah.square() - 2.0 * ah * yb).mean()
        (gp,) = torch.autograd.grad(loss, (P_u,))
        with torch.no_grad():
            pow_u[0].mul_(0.9); pow_u[1].mul_(0.999)
            adam_flat_1(P_u, gp, m1_u, m2_u, 1.0 / (1.0 - pow_u[0]), torch.rsqrt(1.0 - pow_u[1]), 1e-3, 1.0)
    with torch.no_grad():
        sv, mv, av, atv = s_syn[:, -5000:], m_syn[:, -5000:], a_syn[:, -5000:], a_true[:, -5000:]
        acv = (mv[:, :, None, :] + ec64[None, None, :, :]).clamp(-1.0, 1.0)
        a_all = torch.cat((av[:, :, None, :], acv), dim=2).reshape(1, 5000 * 65, 2)
        s_exp = sv[:, :, None, :].expand(1, 5000, 65, 4).reshape(1, 5000 * 65, 4)
        W_, b_, lw_, lb_ = lay_u.unpack(P_u)
        qv = mlp_fwd_only(W_, b_, lw_, lb_, torch.cat((s_exp, a_all), dim=-1)).reshape(1, 5000, 65)
        ahv = qv[:, :, 0] - qv[:, :, 1:].mean(dim=-1)
        ratio_ut = float((atv - ahv).square().mean().item() / atv.square().mean().item())
        assert ratio_ut < 0.15, f"UT Item 98 failed: C/S_A={ratio_ut:.3f}"
    print(f"[CHECK] Item 98 1%-SNR recovery passed: C/S_A={ratio_ut:.4f} (<0.15)", flush=True)


def load_4_frozen_lives():
    ck = torch.load(os.path.join(CKPT_DIR, "ckpt_ep099.pt"), map_location=DEV, weights_only=False)
    args = ck["args"]
    idx = list(LIVES_IDX)
    act_lay = FlatLayout(O_DIM, (int(args["act_width"]), int(args["act_width"])), A_DIM)

    act_P = ck["act_P"][idx].to(DEV, dtype=torch.float32)
    body_P0 = ck["body_P"][idx].to(DEV, dtype=torch.float32)
    v_tr0 = ck["crit_tr_P"][0, 0, idx].to(DEV, dtype=torch.float32)
    fa_tr0 = ck["crit_tr_P"][0, 1, idx].to(DEV, dtype=torch.float32)
    hd0 = ck["crit_hd_P"][0, idx].to(DEV, dtype=torch.float32)
    v_P0 = torch.cat((v_tr0, hd0[:, : W_DIM + 1]), dim=-1)
    fa_P0 = torch.cat((fa_tr0, hd0[:, W_DIM + 1 :]), dim=-1)

    full_ck = unpack_50076_ckpt(os.path.join(CKPT_DIR, "ckpt_ep099.pt"))
    x_test = torch.randn(L_N, 8, O_DIM + 1, device=DEV)
    vW_r, vb_r, vlw_r, vlb_r = [t[idx] for t in full_ck["v"][0]], [t[idx] for t in full_ck["v"][1]], [t[idx] for t in full_ck["v"][2]], [t[idx] for t in full_ck["v"][3]]
    v_ref = mlp_fwd_only(vW_r, vb_r, vlw_r, vlb_r, x_test)
    vW_p, vb_p, vlw_p, vlb_p = LAY_VA.unpack(v_P0)
    assert float((v_ref - mlp_fwd_only(vW_p, vb_p, vlw_p, vlb_p, x_test)).abs().max().item()) < 1e-6

    norms = torch.as_tensor(ck["norms"][idx], device=DEV, dtype=torch.float32)
    sm = norms[:, :O_DIM].unsqueeze(1)
    ss = norms[:, O_DIM : 2 * O_DIM].unsqueeze(1)
    ym = norms[:, 2 * O_DIM : 2 * O_DIM + O_DIM + 1].unsqueeze(1)
    ys = norms[:, 2 * O_DIM + O_DIM + 1 :].unsqueeze(1)
    return dict(act_lay=act_lay, act_P=act_P, body_P0=body_P0, v_P0=v_P0, fa_P0=fa_P0, sm=sm, ss=ss, ym=ym, ys=ys)


def load_cache(n_eps: int | None = None):
    t0 = time.time()
    c = torch.load(CACHE_PT, map_location="cpu", weights_only=False)
    if n_eps is None:
        data = {k: v.to(DEV) for k, v in c["data"].items()}
    else:
        data = {k: v[:, :n_eps].to(DEV) for k, v in c["data"].items()}
    grade_buf = {kh: dict(S=gb["S"], A=gb["A"], Z0=gb["Z0"], ec=gb["ec"].to(DEV)) for kh, gb in c["grade_buf"].items()}
    print(f"Loaded cached frozen dataset (eps={data['R'].shape[1]}) & grading buffer from {CACHE_PT} in {time.time()-t0:.1f}s", flush=True)
    return data, grade_buf


@torch.no_grad()
def stage_collect(live: dict):
    """Stage 1: Collect 1,000 frozen-actor eps x 4 lives (1,024 envs, timed actor vs step) + held-out grading buffer."""
    t0 = time.time()
    aW, ab, alw, alb = live["act_lay"].unpack(live["act_P"])
    sm, ss = live["sm"], live["ss"]

    def actor_m(s_t):
        return mlp_fwd_only(aW, ab, alw, alb, ((s_t - sm) / ss).clamp(-10.0, 10.0)).clamp(-1.0, 1.0)

    R_COL = 256
    N_col = L_N * R_COL  # 1,024 parallel envs -> 4 chunks of 1,000 steps!
    env = make_mujoco_vector_env("HalfCheetah-v4", N_col, num_threads=NUM_THREADS)

    E_MAX = 1000
    n_chunks = (E_MAX + R_COL - 1) // R_COL
    S_all = torch.empty(L_N, E_MAX, H_EP, O_DIM, dtype=torch.float32)
    A_all = torch.empty(L_N, E_MAX, H_EP, A_DIM, dtype=torch.float32)
    SN_all = torch.empty(L_N, E_MAX, H_EP, O_DIM, dtype=torch.float32)
    R_all = torch.empty(L_N, E_MAX, H_EP, dtype=torch.float32)
    gen = torch.Generator(device=DEV).manual_seed(123456)

    t_act = 0.0
    t_env = 0.0
    t_sto = 0.0
    ep_done = 0
    for ch in range(n_chunks):
        take = min(R_COL, E_MAX - ep_done)
        obs, _ = env.reset(seed=[10000 + ch * N_col + i for i in range(N_col)])
        env._episode_lengths[:] = 0
        for t in range(H_EP):
            ta0 = time.perf_counter()
            s_cur = torch.from_numpy(obs.astype(np.float32)).to(DEV).view(L_N, R_COL, O_DIM)
            a_cur = (actor_m(s_cur) + SIG * torch.randn(L_N, R_COL, A_DIM, generator=gen, device=DEV)).clamp(-1.0, 1.0)
            a_np = a_cur.reshape(N_col, A_DIM).cpu().numpy()
            t_act += time.perf_counter() - ta0

            te0 = time.perf_counter()
            obs_next, pay, term, trunc, info = env.step(a_np)
            t_env += time.perf_counter() - te0

            ts0 = time.perf_counter()
            if t < H_EP - 1:
                assert not np.any(term) and not np.any(trunc)
                sn_np = obs_next.astype(np.float32).reshape(L_N, R_COL, O_DIM)
            else:
                sn_np = np.stack([fo for fo in info["final_observation"]], axis=0).astype(np.float32).reshape(L_N, R_COL, O_DIM)
            S_all[:, ep_done : ep_done + take, t, :] = torch.from_numpy(obs.astype(np.float32).reshape(L_N, R_COL, O_DIM)[:, :take, :])
            A_all[:, ep_done : ep_done + take, t, :] = torch.from_numpy(a_np.reshape(L_N, R_COL, A_DIM)[:, :take, :])
            SN_all[:, ep_done : ep_done + take, t, :] = torch.from_numpy(sn_np[:, :take, :])
            R_all[:, ep_done : ep_done + take, t] = torch.from_numpy(pay.astype(np.float32).reshape(L_N, R_COL)[:, :take])
            obs = obs_next
            t_sto += time.perf_counter() - ts0
        ep_done += take
    env.close()

    ep_rets = R_all.sum(dim=2).mean(dim=1).numpy()
    print(f"Collected 1,000 frozen-actor eps x 4 lives (4.0M rows, 1024 envs) in {time.time()-t0:.1f}s [actor+xfer={t_act:.1f}s, env.step={t_env:.1f}s, store={t_sto:.1f}s] | mean ep rets: {[round(float(x), 0) for x in ep_rets]}", flush=True)

    t_g = time.time()
    N_env = L_N * R_ROLL
    env_g = make_mujoco_vector_env("HalfCheetah-v4", N_env, num_threads=NUM_THREADS)
    gen_g = torch.Generator(device=DEV).manual_seed(777000)
    K_max = 4
    real_states = np.zeros((L_N, K_max, H_EP, O_DIM), dtype=np.float64)
    obs, _ = env_g.reset(seed=[777000 + i for i in range(N_env)])
    env_g._episode_lengths[:] = 0
    for t in range(H_EP):
        s_c = obs[: L_N * K_max].reshape(L_N, K_max, O_DIM)
        real_states[:, :, t, :] = s_c
        s_t = torch.from_numpy(s_c.astype(np.float32)).to(DEV)
        a_c = (actor_m(s_t) + SIG * torch.randn(L_N, K_max, A_DIM, generator=gen_g, device=DEV)).clamp(-1.0, 1.0).cpu().numpy()
        act_pad = np.zeros((N_env, A_DIM), dtype=np.float32)
        act_pad[: L_N * K_max] = a_c.reshape(L_N * K_max, A_DIM)
        obs, _, _, _, _ = env_g.step(act_pad)

    grade_buf = {}
    for k_h in KS_GRADE:
        t_start = H_EP - k_h
        K_s = 4 if k_h <= 100 else 2
        S_g = np.zeros((L_N, K_s, R_ROLL, k_h, O_DIM), dtype=np.float32)
        A_g = np.zeros((L_N, K_s, R_ROLL, k_h, A_DIM), dtype=np.float32)
        Z0_g = np.zeros((L_N, K_s, R_ROLL), dtype=np.float64)
        for si in range(K_s):
            for d in range(L_N):
                st = real_states[d, si, t_start]
                for r_i in range(R_ROLL):
                    b_ = env_g._bases[d * R_ROLL + r_i]
                    b_.data.qpos[0] = 0.0
                    b_.data.qpos[1:] = st[:8]
                    b_.data.qvel[:] = st[8:]
                    mujoco.mj_forward(b_.model, b_.data)
            env_g._episode_lengths[:] = 0
            obs_cur = np.repeat(real_states[:, si, t_start, :], R_ROLL, axis=0)
            ret_acc = np.zeros(N_env, dtype=np.float64)
            for j in range(k_h):
                s_t = torch.from_numpy(obs_cur.astype(np.float32)).to(DEV).view(L_N, R_ROLL, O_DIM)
                a_t = (actor_m(s_t) + SIG * torch.randn(L_N, R_ROLL, A_DIM, generator=gen_g, device=DEV)).clamp(-1.0, 1.0)
                S_g[:, si, :, j, :] = s_t.cpu().numpy()
                A_g[:, si, :, j, :] = a_t.cpu().numpy()
                obs_cur, pay, term, trunc, _ = env_g.step(a_t.reshape(N_env, A_DIM).cpu().numpy())
                if j < k_h - 1:
                    assert not np.any(term) and not np.any(trunc)
                else:
                    assert not np.any(term)
                ret_acc += pay
            Z0_g[:, si, :] = ret_acc.reshape(L_N, R_ROLL)
        ec_h = torch.randn(k_h, M_CENTER // 2, A_DIM, generator=gen_g, device=DEV) * SIG
        ec_g = torch.cat((ec_h, -ec_h), dim=1).cpu()
        grade_buf[k_h] = dict(S=S_g, A=A_g, Z0=Z0_g, ec=ec_g)
    env_g.close()

    os.makedirs(SAVE_ROOT, exist_ok=True)
    torch.save(dict(data=dict(S=S_all, A=A_all, SN=SN_all, R=R_all), grade_buf=grade_buf), CACHE_PT)
    print(f"Collected held-out grading buffer (k={KS_GRADE}) in {time.time()-t_g:.1f}s -> saved {CACHE_PT} ({os.path.getsize(CACHE_PT)/1e6:.1f} MB)", flush=True)


@torch.no_grad()
def stage_arm_d(live: dict, d_level: str, budgets: tuple[str, ...]):
    """Stage 2a: Exact closed-form float64 Arm D (Item 116) for 100k and/or 1M, saving & printing each budget immediately!"""
    ut_arm_d()
    data_full, grade_buf = load_cache(None)
    sm, ss = live["sm"], live["ss"]
    vW0, vb0, vlw0, vlb0 = LAY_VA.unpack(live["v_P0"])
    aW, ab, alw, alb = live["act_lay"].unpack(live["act_P"])
    h_row = torch.arange(H_EP, 0, -1, device=DEV, dtype=torch.float32)
    h_frac = (h_row * (1.0 / float(H_EP)))[None, :, None]
    ph_row = phi_h_torch(h_row[None, :, None])

    def eval_psi_v(ns_b, h_f_b):
        return mlp_last_hidden(vW0, vb0, vlw0, vlb0, torch.cat((ns_b, h_f_b), dim=-1))

    for lbl in budgets:
        t0 = time.time()
        n_eps, seed_base = BUDGET_MAP[lbl]
        n_val = n_eps // 10
        n_tr = n_eps - n_val
        n_half = n_tr // 2
        S_ep_tr = data_full["S"][:, :n_tr]
        A_ep_tr = data_full["A"][:, :n_tr]
        R_ep_tr = data_full["R"][:, :n_tr]
        c_hat_f0 = R_ep_tr[:, :n_half].mean(dim=(1, 2))
        c_hat_f1 = R_ep_tr[:, n_half:n_tr].mean(dim=(1, 2))

        if d_level == "vb":
            td_pt = os.path.join(SAVE_ROOT, f"frozen_actor_td_{lbl}.pt")
            td_d = torch.load(td_pt, map_location=DEV, weights_only=False)
            vWB0, vbB0, vlwB0, vlbB0 = LAY_VB.unpack(td_d["vB_f0"])
            c0_f0 = td_d["c0_f0"]
            vWB1, vbB1, vlwB1, vlbB1 = LAY_VB.unpack(td_d["vB_f1"])
            c0_f1 = td_d["c0_f1"]

            def eval_vb_level(ns_b, ph_b, h_b, fold_other: int):
                if fold_other == 0:
                    return h_b * c0_f0[:, None] + mlp_fwd_only(vWB0, vbB0, vlwB0, vlbB0, torch.cat((ns_b, ph_b), dim=-1)).squeeze(-1)
                return h_b * c0_f1[:, None] + mlp_fwd_only(vWB1, vbB1, vlwB1, vlbB1, torch.cat((ns_b, ph_b), dim=-1)).squeeze(-1)

        # Compute exact clipped-Gaussian unit u_t on training episodes
        U_ep_tr = torch.empty_like(A_ep_tr)
        for e0 in range(0, n_tr, 50):
            e1 = min(n_tr, e0 + 50)
            ne = e1 - e0
            s_c = S_ep_tr[:, e0:e1].reshape(L_N, ne * H_EP, O_DIM)
            m_c = mlp_fwd_only(aW, ab, alw, alb, ((s_c - sm) / ss).clamp(-10.0, 10.0)).clamp(-1.0, 1.0).reshape(L_N, ne, H_EP, A_DIM)
            U_ep_tr[:, e0:e1] = (A_ep_tr[:, e0:e1] - clipped_normal_mean_torch(m_c, SIG)) / SIG
        u_abs_mean = float(U_ep_tr.mean(dim=(1, 2)).abs().max().item())

        g_rf = torch.Generator(device=DEV).manual_seed(seed_base + 1700)
        Wr_256 = torch.randn(O_DIM + 3, 256, generator=g_rf, device=DEV) / math.sqrt(float(O_DIM + 3))
        br_256 = torch.randn(256, generator=g_rf, device=DEV) * 0.5

        def eval_psi_rand256(ns_b, ph_b):
            return F.silu(torch.matmul(torch.cat((ns_b, ph_b), dim=-1), Wr_256) + br_256)

        Q_v = []
        for fi, ep_sl in enumerate((slice(0, n_half), slice(n_half, n_tr))):
            G_cov = torch.zeros(L_N, W_DIM, W_DIM, device=DEV, dtype=torch.float64)
            for e0 in range(0, n_half, 50):
                e1 = min(n_half, e0 + 50)
                ne = e1 - e0
                s_c = S_ep_tr[:, ep_sl.start + e0 : ep_sl.start + e1].reshape(L_N, ne * H_EP, O_DIM)
                ns_c = ((s_c - sm) / ss).clamp(-10.0, 10.0)
                hf_c = h_frac.expand(L_N, ne, H_EP, 1).reshape(L_N, ne * H_EP, 1)
                hv = eval_psi_v(ns_c, hf_c).double()
                G_cov += torch.bmm(hv.transpose(1, 2), hv)
            _, evecs = torch.linalg.eigh(G_cov)
            Q_v.append(torch.flip(evecs, dims=[2]).float())

        def accum_half_256(feat: str, fi: int, ep_sl: slice):
            d = A_DIM * 256
            M_acc = torch.zeros(L_N, d, d, device=DEV, dtype=torch.float64)
            D_acc = torch.zeros(L_N, d, d, device=DEV, dtype=torch.float64)
            r_acc = torch.zeros(L_N, d, device=DEV, dtype=torch.float64)
            c_other = c_hat_f1 if fi == 0 else c_hat_f0
            Q_f = Q_v[fi] if feat == "V" else None
            for e0 in range(0, n_half, 25):
                e1 = min(n_half, e0 + 25)
                ne = e1 - e0
                s_c = S_ep_tr[:, ep_sl.start + e0 : ep_sl.start + e1].reshape(L_N, ne * H_EP, O_DIM)
                u_c = U_ep_tr[:, ep_sl.start + e0 : ep_sl.start + e1]
                r_c = R_ep_tr[:, ep_sl.start + e0 : ep_sl.start + e1].double()
                ns_c = ((s_c - sm) / ss).clamp(-10.0, 10.0)
                ph_c = ph_row.expand(L_N, ne, H_EP, 3).reshape(L_N, ne * H_EP, 3)
                h_c = h_row[None, None, :].expand(L_N, ne, H_EP).reshape(L_N, ne * H_EP)
                if feat == "V":
                    hf_c = h_frac.expand(L_N, ne, H_EP, 1).reshape(L_N, ne * H_EP, 1)
                    psi = torch.bmm(eval_psi_v(ns_c, hf_c), Q_f).reshape(L_N, ne, H_EP, 256)
                else:
                    psi = eval_psi_rand256(ns_c, ph_c).reshape(L_N, ne, H_EP, 256)
                if d_level == "clk":
                    b_lev = (c_other[:, None] * h_c).reshape(L_N, ne, H_EP).double()
                else:
                    b_lev = eval_vb_level(ns_c, ph_c, h_c, 1 - fi).reshape(L_N, ne, H_EP).double()

                for li in range(L_N):
                    phi_32 = (u_c[li, :, :, :, None] * psi[li, :, :, None, :]).reshape(ne, H_EP, d)
                    phi_64 = phi_32.double()
                    P_64 = torch.cumsum(phi_64, dim=1).reshape(ne * H_EP, d)
                    phi_2d_64 = phi_64.reshape(ne * H_EP, d)
                    phi_2d_32 = phi_32.reshape(ne * H_EP, d)
                    r_1d = r_c[li].reshape(ne * H_EP)
                    M_acc[li] += P_64.T @ phi_2d_64
                    D_acc[li] += (phi_2d_32.T @ phi_2d_32).double()
                    r_acc[li] += P_64.T @ r_1d - phi_2d_64.T @ b_lev[li].reshape(ne * H_EP)
            return M_acc.cpu().numpy(), D_acc.cpu().numpy(), r_acc.cpu().numpy()

        d_weights = {}
        Q_np = [q.cpu().numpy().astype(np.float64) for q in Q_v]
        for feat, fkey in (("V", "D_V"), ("rand", "D_R")):
            h0 = accum_half_256(feat, 0, slice(0, n_half))
            h1 = accum_half_256(feat, 1, slice(n_half, n_tr))
            for m in MS_D:
                sub = np.concatenate([np.arange(a * 256, a * 256 + m) for a in range(A_DIM)])
                W_out = np.zeros((L_N, A_DIM, 256 if feat == "V" else m), dtype=np.float64)
                conds, skews, ridges = [], [], []
                for li in range(L_N):
                    wh = []
                    for fi, hd in ((0, h0), (1, h1)):
                        w_f, cf, sf, rf = solve_arm_d_numpy(hd[0][li][np.ix_(sub, sub)], hd[2][li][sub], hd[1][li][np.ix_(sub, sub)])
                        conds.append(cf); skews.append(sf); ridges.append(rf)
                        wf2 = w_f.reshape(A_DIM, m)
                        wh.append(wf2 @ Q_np[fi][li, :, :m].T if feat == "V" else wf2)
                    W_out[li] = 0.5 * (wh[0] + wh[1])
                d_weights[f"{fkey}_m{m}_{d_level}"] = (
                    torch.from_numpy(W_out.astype(np.float32)).to(DEV),
                    dict(feat=feat, m=m, b=d_level, cond_med=float(np.median(conds)), skew_med=float(np.median(skews)), max_ridge=float(np.max(ridges))),
                )

        # Grade immediately at k = 10, 100, 1000
        d_grades = {}
        for k_h in KS_D:
            gb = grade_buf[k_h]
            S_g, A_g = gb["S"], gb["A"]
            K_s = S_g.shape[1]
            X_sums = {nm: np.zeros((L_N, K_s, R_ROLL), dtype=np.float64) for nm in d_weights}
            for si in range(K_s):
                acc = {nm: torch.zeros(L_N, R_ROLL, device=DEV, dtype=torch.float64) for nm in d_weights}
                for j in range(k_h):
                    h_now = k_h - j
                    s_t = torch.from_numpy(S_g[:, si, :, j, :]).to(DEV)
                    a_t = torch.from_numpy(A_g[:, si, :, j, :]).to(DEV)
                    ns_t = ((s_t - sm) / ss).clamp(-10.0, 10.0)
                    m_t = mlp_fwd_only(aW, ab, alw, alb, ns_t).clamp(-1.0, 1.0)
                    u_t = (a_t - clipped_normal_mean_torch(m_t, SIG)) / SIG
                    hf_t = torch.full((L_N, R_ROLL, 1), float(h_now) / float(H_EP), device=DEV)
                    ph_t = phi_h_torch(torch.full((L_N, R_ROLL, 1), float(h_now), device=DEV))
                    psi_v = eval_psi_v(ns_t, hf_t)
                    psi_r256 = eval_psi_rand256(ns_t, ph_t)
                    for nm, (W_t, meta) in d_weights.items():
                        pv = psi_v if meta["feat"] == "V" else psi_r256[:, :, : meta["m"]]
                        acc[nm] += torch.einsum("lra,lam,lrm->lr", u_t, W_t, pv).double()
                for nm in d_weights:
                    X_sums[nm][:, si, :] = acc[nm].cpu().numpy()
            for nm in d_weights:
                d_grades.setdefault(nm, {})[k_h] = grade_rollout_stats(gb["Z0"], X_sums[nm])

        d_meta = {nm: meta for nm, (_, meta) in d_weights.items()}
        out_p = os.path.join(SAVE_ROOT, f"frozen_actor_arm_d_{d_level}_{lbl}.pt")
        torch.save(dict(budget=lbl, d_level=d_level, d_grades=d_grades, d_meta=d_meta, u_abs_mean=u_abs_mean), out_p)

        print(f"\n=== [{lbl}] ARM D (level={d_level}, exact float64 solve, {time.time()-t0:.1f}s, max|mean(u)|={u_abs_mean:.4f}) ===", flush=True)
        print(f"  {'arm D':14s} | {'cond':8s} {'||N||/D':7s} {'ridge':7s} | {'k=10  med [p0..p3]':32s} | {'k=100 med [p0..p3]':32s} | {'k=1000 med [p0..p3]':32s}", flush=True)
        for feat_p in ("D_V", "D_R"):
            for m in MS_D:
                nm = f"{feat_p}_m{m}_{d_level}"
                mt = d_meta[nm]
                r_str = f"{mt['max_ridge']:.1e}" if mt["max_ridge"] > 0 else "0"
                cells = []
                for kh in KS_D:
                    rv = d_grades[nm][kh]["ratio"]
                    med = float(np.median(rv))
                    fmt = lambda v: f"{v:5.2f}" if v < 99.5 else f"{v:5.0e}"
                    cells.append(f"{fmt(med)} [{fmt(rv[0]).strip()},{fmt(rv[1]).strip()},{fmt(rv[2]).strip()},{fmt(rv[3]).strip()}]")
                print(f"  {nm:14s} | {mt['cond_med']:8.1e} {mt['skew_med']:7.2f} {r_str:7s} | {cells[0]:32s} | {cells[1]:32s} | {cells[2]:32s}", flush=True)
        # Also print signed rho & dir_err (1-rho^2) at k=1000 for m=16, 64
        print("  k=1000 split (dir 1-r^2 | rho | alpha*):", flush=True)
        for feat_p in ("D_V", "D_R"):
            for m in (16, 64):
                nm = f"{feat_p}_m{m}_{d_level}"
                st = d_grades[nm][1000]
                print(f"    {nm:14s}: 1-r2={np.median(st['dir_err']):.3f} rho={np.median(st['rho']):+.3f} alpha*={np.median(st['alpha']):+.3f}", flush=True)
        print(f"  Saved {out_p}", flush=True)


@torch.no_grad()
def precompute_val_pack(live: dict, body_P: torch.Tensor, S_va, A_va, H_va, Zb_va, ec_va):
    N_va = min(S_va.shape[1], VAL_MAX_ROWS)
    Mc1 = ec_va.shape[0] + 1
    s_v, a_v, h_v, zb_v = S_va[:, :N_va], A_va[:, :N_va], H_va[:, :N_va], Zb_va[:, :N_va]
    aW, ab, alw, alb = live["act_lay"].unpack(live["act_P"])
    bW, bb, blw, blb = LAY_BODY.unpack(body_P)
    sm, ss, ym, ys = live["sm"], live["ss"], live["ym"], live["ys"]

    ns_v = ((s_v - sm) / ss).clamp(-10.0, 10.0)
    m_v = mlp_fwd_only(aW, ab, alw, alb, ns_v).clamp(-1.0, 1.0)
    ac = (m_v[:, :, None, :] + ec_va[None, None, :, :]).clamp(-1.0, 1.0)
    a_all = torch.cat((a_v[:, :, None, :], ac), dim=2).reshape(L_N, N_va * Mc1, A_DIM)
    ns_e = ns_v[:, :, None, :].expand(L_N, N_va, Mc1, O_DIM).reshape(L_N, N_va * Mc1, O_DIM)
    s_e = s_v[:, :, None, :].expand(L_N, N_va, Mc1, O_DIM).reshape(L_N, N_va * Mc1, O_DIM)
    y_raw = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns_e, a_all), dim=-1)) * ys + ym
    rh = y_raw[:, :, O_DIM]
    nsl = ((s_e + y_raw[:, :, :O_DIM] - sm) / ss).clamp(-10.0, 10.0)
    hn = (h_v - 1.0).unsqueeze(-1).expand(L_N, N_va, Mc1).reshape(L_N, N_va * Mc1, 1)
    ht = h_v.unsqueeze(-1).expand(L_N, N_va, Mc1).reshape(L_N, N_va * Mc1, 1)
    return dict(
        N_va=N_va, Mc1=Mc1, rh=rh, zb=zb_v,
        hn=hn.squeeze(-1), mask_n=(hn > 0.5).float().squeeze(-1),
        x_A=torch.cat((nsl, hn * (1.0 / float(H_EP))), dim=-1),
        x_B=torch.cat((nsl, phi_h_torch(hn)), dim=-1),
        x_dir=torch.cat((ns_e, a_all, phi_h_torch(ht)), dim=-1),
    )


@torch.no_grad()
def eval_val_fast(v_lay: FlatLayout, v_P: torch.Tensor, form: str, vp: dict) -> torch.Tensor:
    D_ = v_P.shape[0]
    G = D_ // L_N
    W_, b_, lw_, lb_ = v_lay.unpack(v_P)
    N_va, Mc1 = vp["N_va"], vp["Mc1"]
    if form == "A":
        vj = vp["hn"].repeat(G, 1) * mlp_fwd_only(W_, b_, lw_, lb_, vp["x_A"].repeat(G, 1, 1)).squeeze(-1)
        q_all = (vp["rh"].repeat(G, 1) + vj).reshape(D_, N_va, Mc1)
    elif form == "C_direct":
        q_all = mlp_fwd_only(W_, b_, lw_, lb_, vp["x_dir"].repeat(G, 1, 1)).reshape(D_, N_va, Mc1)
    else:
        vj = vp["mask_n"].repeat(G, 1) * mlp_fwd_only(W_, b_, lw_, lb_, vp["x_B"].repeat(G, 1, 1)).squeeze(-1)
        q_all = (vp["rh"].repeat(G, 1) + vj).reshape(D_, N_va, Mc1)
    ah = q_all[:, :, 0] - q_all[:, :, 1:].mean(dim=-1)
    return (ah.square() - 2.0 * ah * vp["zb"].repeat(G, 1)).double().mean(dim=1)


@torch.no_grad()
def precompute_grade_body_landings(live: dict, body_P: torch.Tensor, grade_buf: dict):
    aW, ab, alw, alb = live["act_lay"].unpack(live["act_P"])
    bW, bb, blw, blb = LAY_BODY.unpack(body_P)
    sm, ss, ym, ys = live["sm"], live["ss"], live["ym"], live["ys"]
    pre = {}
    for k_h, gb in grade_buf.items():
        S_g, A_g, ec = gb["S"], gb["A"], gb["ec"]
        K_s = S_g.shape[1]
        r_hat_out = torch.empty(L_N, K_s, R_ROLL, k_h, M_CENTER + 1, device=DEV, dtype=torch.float32)
        nsl_out = torch.empty(L_N, K_s, R_ROLL, k_h, M_CENTER + 1, O_DIM, device=DEV, dtype=torch.float32)
        for si in range(K_s):
            for j in range(k_h):
                s_t = torch.from_numpy(S_g[:, si, :, j, :]).to(DEV)
                a_t = torch.from_numpy(A_g[:, si, :, j, :]).to(DEV)
                ns_t = ((s_t - sm) / ss).clamp(-10.0, 10.0)
                m_t = mlp_fwd_only(aW, ab, alw, alb, ns_t).clamp(-1.0, 1.0)
                ac = (m_t[:, :, None, :] + ec[j][None, None, :, :]).clamp(-1.0, 1.0)
                a_all = torch.cat((a_t[:, :, None, :], ac), dim=2).reshape(L_N, R_ROLL * (M_CENTER + 1), A_DIM)
                ns_e = ns_t[:, :, None, :].expand(L_N, R_ROLL, M_CENTER + 1, O_DIM).reshape(L_N, R_ROLL * (M_CENTER + 1), O_DIM)
                s_e = s_t[:, :, None, :].expand(L_N, R_ROLL, M_CENTER + 1, O_DIM).reshape(L_N, R_ROLL * (M_CENTER + 1), O_DIM)
                y_raw = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns_e, a_all), dim=-1)) * ys + ym
                r_hat_out[:, si, :, j, :] = y_raw[:, :, O_DIM].reshape(L_N, R_ROLL, M_CENTER + 1)
                nsl_out[:, si, :, j, :, :] = ((s_e + y_raw[:, :, :O_DIM] - sm) / ss).clamp(-10.0, 10.0).reshape(L_N, R_ROLL, M_CENTER + 1, O_DIM)
        pre[k_h] = (r_hat_out, nsl_out)
    return pre


@torch.no_grad()
def grade_v_net_batch(v_lay: FlatLayout, ck_dict: dict, form: str, grade_buf: dict, pre_land: dict) -> dict:
    """Exact same grading as grade_v_net, batched across all checkpoints along dim 0 (4x faster)."""
    keys = list(ck_dict.keys())
    G = len(keys)
    P_all = torch.cat([ck_dict[k] for k in keys], dim=0)
    W_, b_, lw_, lb_ = v_lay.unpack(P_all)
    out = {k: {} for k in keys}
    for k_h, gb in grade_buf.items():
        r_hat, nsl = pre_land[k_h]
        K_s = r_hat.shape[1]
        X_sum = np.zeros((G, L_N, K_s, R_ROLL), dtype=np.float64)
        for si in range(K_s):
            acc = torch.zeros(G * L_N, R_ROLL, device=DEV, dtype=torch.float64)
            for j in range(k_h):
                hn = k_h - 1 - j
                rh = r_hat[:, si, :, j, :].repeat(G, 1, 1)
                if hn == 0:
                    q_all = rh
                else:
                    ns_j = nsl[:, si, :, j, :, :].reshape(L_N, R_ROLL * (M_CENTER + 1), O_DIM).repeat(G, 1, 1)
                    if form == "A":
                        hc = torch.full((G * L_N, ns_j.shape[1], 1), float(hn) / float(H_EP), device=DEV)
                        v_j = float(hn) * mlp_fwd_only(W_, b_, lw_, lb_, torch.cat((ns_j, hc), dim=-1)).squeeze(-1)
                    else:
                        h_ten = torch.full((G * L_N, ns_j.shape[1], 1), float(hn), device=DEV)
                        v_j = mlp_fwd_only(W_, b_, lw_, lb_, torch.cat((ns_j, phi_h_torch(h_ten)), dim=-1)).squeeze(-1)
                    q_all = rh + v_j.reshape(G * L_N, R_ROLL, M_CENTER + 1)
                acc += (q_all[:, :, 0] - q_all[:, :, 1:].mean(dim=-1)).double()
            X_sum[:, :, si, :] = acc.reshape(G, L_N, R_ROLL).cpu().numpy()
        for gi, k in enumerate(keys):
            out[k][k_h] = grade_rollout_stats(gb["Z0"], X_sum[gi])
    return out


@torch.no_grad()
def grade_c_direct_batch(live: dict, ck_dict: dict, grade_buf: dict) -> dict:
    """Exact same grading as grade_c_direct, batched across all checkpoints along dim 0 (4x faster)."""
    keys = list(ck_dict.keys())
    G = len(keys)
    P_all = torch.cat([ck_dict[k] for k in keys], dim=0)
    aW, ab, alw, alb = live["act_lay"].unpack(live["act_P"])
    W_, b_, lw_, lb_ = LAY_CDIR.unpack(P_all)
    sm, ss = live["sm"], live["ss"]
    out = {k: {} for k in keys}
    for k_h, gb in grade_buf.items():
        S_g, A_g, ec = gb["S"], gb["A"], gb["ec"]
        K_s = S_g.shape[1]
        X_sum = np.zeros((G, L_N, K_s, R_ROLL), dtype=np.float64)
        for si in range(K_s):
            acc = torch.zeros(G * L_N, R_ROLL, device=DEV, dtype=torch.float64)
            for j in range(k_h):
                h_now = k_h - j
                s_t = torch.from_numpy(S_g[:, si, :, j, :]).to(DEV)
                a_t = torch.from_numpy(A_g[:, si, :, j, :]).to(DEV)
                ns_t = ((s_t - sm) / ss).clamp(-10.0, 10.0)
                m_t = mlp_fwd_only(aW, ab, alw, alb, ns_t).clamp(-1.0, 1.0)
                ac = (m_t[:, :, None, :] + ec[j][None, None, :, :]).clamp(-1.0, 1.0)
                a_all = torch.cat((a_t[:, :, None, :], ac), dim=2).reshape(L_N, R_ROLL * (M_CENTER + 1), A_DIM)
                ns_e = ns_t[:, :, None, :].expand(L_N, R_ROLL, M_CENTER + 1, O_DIM).reshape(L_N, R_ROLL * (M_CENTER + 1), O_DIM)
                ph = phi_h_torch(torch.full((L_N, ns_e.shape[1], 1), float(h_now), device=DEV))
                x_in = torch.cat((ns_e, a_all, ph), dim=-1).repeat(G, 1, 1)
                q_all = mlp_fwd_only(W_, b_, lw_, lb_, x_in).reshape(G * L_N, R_ROLL, M_CENTER + 1)
                acc += (q_all[:, :, 0] - q_all[:, :, 1:].mean(dim=-1)).double()
            X_sum[:, :, si, :] = acc.reshape(G, L_N, R_ROLL).cpu().numpy()
        for gi, k in enumerate(keys):
            out[k][k_h] = grade_rollout_stats(gb["Z0"], X_sum[gi])
    return out


@torch.no_grad()
def grade_v_net(v_lay: FlatLayout, v_P: torch.Tensor, form: str, grade_buf: dict, pre_land: dict) -> dict:
    W_, b_, lw_, lb_ = v_lay.unpack(v_P)
    out = {}
    for k_h, gb in grade_buf.items():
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
                    if form == "A":
                        hc = torch.full((L_N, ns_j.shape[1], 1), float(hn) / float(H_EP), device=DEV)
                        v_j = float(hn) * mlp_fwd_only(W_, b_, lw_, lb_, torch.cat((ns_j, hc), dim=-1)).squeeze(-1)
                    else:
                        h_ten = torch.full((L_N, ns_j.shape[1], 1), float(hn), device=DEV)
                        v_j = mlp_fwd_only(W_, b_, lw_, lb_, torch.cat((ns_j, phi_h_torch(h_ten)), dim=-1)).squeeze(-1)
                    q_all = rh + v_j.reshape(L_N, R_ROLL, M_CENTER + 1)
                acc += (q_all[:, :, 0] - q_all[:, :, 1:].mean(dim=-1)).double()
            X_sum[:, si, :] = acc.cpu().numpy()
        out[k_h] = grade_rollout_stats(gb["Z0"], X_sum)
    return out


@torch.no_grad()
def grade_c_direct(live: dict, c_P: torch.Tensor, grade_buf: dict) -> dict:
    aW, ab, alw, alb = live["act_lay"].unpack(live["act_P"])
    W_, b_, lw_, lb_ = LAY_CDIR.unpack(c_P)
    sm, ss = live["sm"], live["ss"]
    out = {}
    for k_h, gb in grade_buf.items():
        S_g, A_g, ec = gb["S"], gb["A"], gb["ec"]
        K_s = S_g.shape[1]
        X_sum = np.zeros((L_N, K_s, R_ROLL), dtype=np.float64)
        for si in range(K_s):
            acc = torch.zeros(L_N, R_ROLL, device=DEV, dtype=torch.float64)
            for j in range(k_h):
                h_now = k_h - j
                s_t = torch.from_numpy(S_g[:, si, :, j, :]).to(DEV)
                a_t = torch.from_numpy(A_g[:, si, :, j, :]).to(DEV)
                ns_t = ((s_t - sm) / ss).clamp(-10.0, 10.0)
                m_t = mlp_fwd_only(aW, ab, alw, alb, ns_t).clamp(-1.0, 1.0)
                ac = (m_t[:, :, None, :] + ec[j][None, None, :, :]).clamp(-1.0, 1.0)
                a_all = torch.cat((a_t[:, :, None, :], ac), dim=2).reshape(L_N, R_ROLL * (M_CENTER + 1), A_DIM)
                ns_e = ns_t[:, :, None, :].expand(L_N, R_ROLL, M_CENTER + 1, O_DIM).reshape(L_N, R_ROLL * (M_CENTER + 1), O_DIM)
                ph = phi_h_torch(torch.full((L_N, ns_e.shape[1], 1), float(h_now), device=DEV))
                q_all = mlp_fwd_only(W_, b_, lw_, lb_, torch.cat((ns_e, a_all, ph), dim=-1)).reshape(L_N, R_ROLL, M_CENTER + 1)
                acc += (q_all[:, :, 0] - q_all[:, :, 1:].mean(dim=-1)).double()
            X_sum[:, si, :] = acc.cpu().numpy()
        out[k_h] = grade_rollout_stats(gb["Z0"], X_sum)
    return out


def print_arm_tables(label: str, grades: dict, arm_order: tuple[str, ...]):
    for sel_name, sel_key in (("BEST-VAL (early-stopped on val)", "best"), (f"FINAL (same {U_CRIT:,} updates)", U_CRIT)):
        print(f"\n  --- [{label}] {sel_name}: C / S_A (median [p0, p1, p2, p3]) ---", flush=True)
        print(f"    {'arm':10s} | {'k=1':6s} | {'k=3  med [p0..p3]':32s} | {'k=10 med [p0..p3]':32s} | {'k=100 med [p0..p3]':32s} | {'k=1000 med [p0..p3]':32s}", flush=True)
        for an in arm_order:
            g_a = grades[an][sel_key]
            r1 = float(np.median(g_a[1]["ratio"]))
            cells = []
            for kh in (3, 10, 100, 1000):
                rv = g_a[kh]["ratio"]
                cells.append(f"{float(np.median(rv)):5.3f} [{rv[0]:.2f},{rv[1]:.2f},{rv[2]:.2f},{rv[3]:.2f}]")
            print(f"    {an:10s} | {r1:6.3f} | {cells[0]:32s} | {cells[1]:32s} | {cells[2]:32s} | {cells[3]:32s}", flush=True)

    print(f"\n  --- [{label}] CONVERGENCE CHECK (median C/S_A at 0 -> 10k -> 20k -> 40k | best-val & 1-rho^2; flag >0.08 drop 20k->40k) ---", flush=True)
    for kh in (3, 10, 100, 1000):
        print(f"    k = {kh}:", flush=True)
        for an in arm_order:
            s0 = f"{float(np.median(grades[an][0][kh]['ratio'])):.3f} -> " if 0 in grades[an] else "         "
            v1 = float(np.median(grades[an][CKPT_STEPS[0]][kh]["ratio"]))
            v2 = float(np.median(grades[an][CKPT_STEPS[1]][kh]["ratio"]))
            v3 = float(np.median(grades[an][CKPT_STEPS[2]][kh]["ratio"]))
            vb = float(np.median(grades[an]["best"][kh]["ratio"]))
            d1 = float(np.median(grades[an]["best"][kh]["dir_err"]))
            flag = " [STILL FALLING -> undertrained]" if (v2 - v3) > 0.08 else ""
            print(f"      {an:10s}: {s0}{v1:5.3f} -> {v2:5.3f} -> {v3:5.3f} | best={vb:5.3f} (1-r2={d1:.3f}){flag}", flush=True)


def stage_td(live: dict, lbl: str):
    """Stage 2b: Fit body_warm + body_fresh + TD arms (A-warm, A, B_full, B_fold0, B_fold1) for one budget."""
    t_all = time.time()
    ut_td_and_suffix()
    n_eps, seed_base = BUDGET_MAP[lbl]
    data, grade_buf = load_cache(n_eps)
    n_val = n_eps // 10
    n_tr = n_eps - n_val
    n_half = n_tr // 2
    mid = n_half * H_EP

    S_ep, A_ep, SN_ep, R_ep = data["S"], data["A"], data["SN"], data["R"]
    c_hat_full = R_ep[:, :n_tr].mean(dim=(1, 2))
    c_hat_f0 = R_ep[:, :n_half].mean(dim=(1, 2))
    c_hat_f1 = R_ep[:, n_half:n_tr].mean(dim=(1, 2))

    h_row = torch.arange(H_EP, 0, -1, device=DEV, dtype=torch.float32)
    H_tr = h_row[None, None, :].expand(L_N, n_tr, H_EP).reshape(L_N, n_tr * H_EP)
    H_va = h_row[None, None, :].expand(L_N, n_val, H_EP).reshape(L_N, n_val * H_EP)
    Zb_va = (build_suffix_Z(R_ep[:, n_tr:n_eps], None) - c_hat_full[:, None, None] * h_row[None, None, :]).reshape(L_N, n_val * H_EP)

    S_tr = S_ep[:, :n_tr].reshape(L_N, n_tr * H_EP, O_DIM)
    A_tr = A_ep[:, :n_tr].reshape(L_N, n_tr * H_EP, A_DIM)
    SN_tr = SN_ep[:, :n_tr].reshape(L_N, n_tr * H_EP, O_DIM)
    R_tr = R_ep[:, :n_tr].reshape(L_N, n_tr * H_EP)
    S_va = S_ep[:, n_tr:n_eps].reshape(L_N, n_val * H_EP, O_DIM)
    A_va = A_ep[:, n_tr:n_eps].reshape(L_N, n_val * H_EP, A_DIM)
    SN_va = SN_ep[:, n_tr:n_eps].reshape(L_N, n_val * H_EP, O_DIM)
    R_va = R_ep[:, n_tr:n_eps].reshape(L_N, n_val * H_EP)

    with torch.no_grad():
        aW, ab, alw, alb = live["act_lay"].unpack(live["act_P"])
        M_tr = torch.empty(L_N, n_tr * H_EP, A_DIM, device=DEV, dtype=torch.float32)
        for k in range(0, n_tr * H_EP, 10000):
            M_tr[:, k : k + 10000] = mlp_fwd_only(aW, ab, alw, alb, ((S_tr[:, k : k + 10000] - live["sm"]) / live["ss"]).clamp(-10.0, 10.0)).clamp(-1.0, 1.0)
        DA_tr = A_tr - M_tr
        gv = torch.Generator(device=DEV).manual_seed(seed_base + 1)
        zhv = torch.randn(M_TRAIN_C // 2, A_DIM, generator=gv, device=DEV) * SIG
        ec_va = torch.cat((zhv, -zhv), dim=0)

    # 1. Body refit (warm + fresh)
    tb = time.time()
    _, P_bf = make_flat_mlp_params(L_N, O_DIM + A_DIM, (W_DIM, W_DIM, W_DIM), O_DIM + 1, [seed_base + 100 + i for i in range(L_N)], last_gain=0.2)
    Pb = torch.cat((live["body_P0"].detach().clone(), P_bf.detach().clone()), dim=0).requires_grad_(True)
    m1b, m2b, pow_b = torch.zeros_like(Pb), torch.zeros_like(Pb), torch.ones(2, device=DEV)
    l_idx = torch.arange(L_N, device=DEV)[:, None]
    gen_b = torch.Generator(device=DEV).manual_seed(seed_base + 1099)
    for _ in range(U_BODY):
        idx = torch.randint(0, n_tr * H_EP, (L_N, B_SIZE), generator=gen_b, device=DEV)
        _body_step_kernel(Pb, m1b, m2b, pow_b, S_tr, A_tr, SN_tr, R_tr, l_idx, idx, live["sm"], live["ss"], live["ym"], live["ys"])
    body_warm, body_fresh = Pb[:L_N].detach().clone(), Pb[L_N:].detach().clone()
    with torch.no_grad():
        nv = min(S_va.shape[1], VAL_MAX_ROWS)
        xv = torch.cat((((S_va[:, :nv] - live["sm"]) / live["ss"]).clamp(-10.0, 10.0), A_va[:, :nv]), dim=-1).repeat(2, 1, 1)
        W_, b_, lw_, lb_ = LAY_BODY.unpack(Pb)
        pv = mlp_fwd_only(W_, b_, lw_, lb_, xv) * live["ys"].repeat(2, 1, 1) + live["ym"].repeat(2, 1, 1)
        dsv = (SN_va[:, :nv] - S_va[:, :nv]).repeat(2, 1, 1)
        r2_ds = 1.0 - (pv[:, :, :O_DIM] - dsv).square().mean(dim=(1, 2)) / dsv.square().mean(dim=(1, 2))
        rv2 = R_va[:, :nv].repeat(2, 1)
        r2_r = 1.0 - (pv[:, :, O_DIM] - rv2).square().mean(dim=1) / rv2.var(dim=1)
    print(f"[{lbl}] Body refit ({U_BODY} steps, {time.time()-tb:.1f}s) | warm R2_ds={r2_ds[:L_N].mean():.5f} R2_r={r2_r[:L_N].mean():.5f} | fresh R2_ds={r2_ds[L_N:].mean():.5f} R2_r={r2_r[L_N:].mean():.5f}", flush=True)

    vp_warm = precompute_val_pack(live, body_warm, S_va, A_va, H_va, Zb_va, ec_va)
    vp_fresh = precompute_val_pack(live, body_fresh, S_va, A_va, H_va, Zb_va, ec_va)

    # 2. TD arms (A-warm, A, B_full, B_f0, B_f1)
    tt = time.time()
    _, vA_fr = make_flat_mlp_params(L_N, O_DIM + 1, (W_DIM, W_DIM, W_DIM), 1, [seed_base + 210 + i for i in range(L_N)], last_gain=0.1)
    _, faA_fr = make_flat_mlp_params(L_N, O_DIM + 1, (W_DIM, W_DIM, W_DIM), A_DIM, [seed_base + 220 + i for i in range(L_N)], last_gain=0.1)
    vA_P = torch.cat((live["v_P0"].detach().clone(), vA_fr.detach().clone()), dim=0).requires_grad_(True)
    faA_P = torch.cat((live["fa_P0"].detach().clone(), faA_fr.detach().clone()), dim=0).requires_grad_(True)
    _, vB_P = make_flat_mlp_params(3 * L_N, O_DIM + 3, (W_DIM, W_DIM, W_DIM), 1, [seed_base + 230 + i for i in range(3 * L_N)], last_gain=0.1)
    _, faB_P = make_flat_mlp_params(3 * L_N, O_DIM + 3, (W_DIM, W_DIM, W_DIM), A_DIM, [seed_base + 260 + i for i in range(3 * L_N)], last_gain=0.1)
    c0_B = torch.cat((c_hat_full, c_hat_f0, c_hat_f1), dim=0).detach().clone().requires_grad_(True)

    m1_vA, m2_vA = torch.zeros_like(vA_P), torch.zeros_like(vA_P)
    m1_fA, m2_fA = torch.zeros_like(faA_P), torch.zeros_like(faA_P)
    m1_vB, m2_vB = torch.zeros_like(vB_P), torch.zeros_like(vB_P)
    m1_fB, m2_fB = torch.zeros_like(faB_P), torch.zeros_like(faB_P)
    m1_cB, m2_cB = torch.zeros_like(c0_B), torch.zeros_like(c0_B)
    pow_td = torch.ones(2, device=DEV)

    l_idx3 = torch.arange(L_N, device=DEV).repeat(3)[:, None]
    gen = torch.Generator(device=DEV).manual_seed(seed_base + 700)
    ckpts = {"A_warm": {0: live["v_P0"].detach().clone()}, "A": {}, "B": {}}
    best_val = {k: torch.full((L_N,), 1e30, device=DEV, dtype=torch.float64) for k in ("A_warm", "A", "B")}
    best_P = {"A_warm": vA_P[:L_N].detach().clone(), "A": vA_P[L_N:].detach().clone(), "B": vB_P[:L_N].detach().clone()}
    best_step = {k: torch.zeros(L_N, dtype=torch.long) for k in ("A_warm", "A", "B")}

    N_tr = n_tr * H_EP
    for st in range(1, U_CRIT + 1):
        idx_full = torch.randint(0, N_tr, (L_N, B_SIZE), generator=gen, device=DEV)
        idx_f0 = torch.randint(0, mid, (L_N, B_SIZE), generator=gen, device=DEV)
        idx_f1 = torch.randint(mid, N_tr, (L_N, B_SIZE), generator=gen, device=DEV)
        _td_step_kernel(
            vA_P, faA_P, vB_P, faB_P, c0_B,
            m1_vA, m2_vA, m1_fA, m2_fA, m1_vB, m2_vB, m1_fB, m2_fB, m1_cB, m2_cB, pow_td,
            S_tr, SN_tr, DA_tr, R_tr, H_tr, l_idx, idx_full, l_idx3, torch.cat((idx_full, idx_f0, idx_f1), dim=0),
            live["sm"], live["ss"],
        )
        if st in CKPT_STEPS:
            ckpts["A_warm"][st] = vA_P[:L_N].detach().clone()
            ckpts["A"][st] = vA_P[L_N:].detach().clone()
            ckpts["B"][st] = vB_P[:L_N].detach().clone()
        if st % VAL_EVERY == 0:
            for nm, lay_, P_, fm_, vp_ in (("A_warm", LAY_VA, vA_P[:L_N], "A", vp_warm), ("A", LAY_VA, vA_P[L_N:], "A", vp_fresh), ("B", LAY_VB, vB_P[:L_N], "B", vp_fresh)):
                vs = eval_val_fast(lay_, P_, fm_, vp_)
                imp = vs < best_val[nm]
                if imp.any():
                    best_val[nm] = torch.where(imp, vs, best_val[nm])
                    best_P[nm][imp] = P_.detach()[imp]
                    best_step[nm][imp.cpu()] = st

    for nm in ("A_warm", "A", "B"):
        ckpts[nm]["best"] = best_P[nm]
    with torch.no_grad():
        s0 = S_va[:, ::H_EP]
        ns0 = ((s0 - live["sm"]) / live["ss"]).clamp(-10.0, 10.0)
        h1k = torch.full((L_N, s0.shape[1], 1), float(H_EP), device=DEV)
        vW_A, vb_A, vlw_A, vlb_A = LAY_VA.unpack(vA_P)
        v0_A = (h1k.repeat(2, 1, 1) * mlp_fwd_only(vW_A, vb_A, vlw_A, vlb_A, torch.cat((ns0, h1k / float(H_EP)), dim=-1).repeat(2, 1, 1))).squeeze(-1).mean(dim=1)
        vW_B, vb_B, vlw_B, vlb_B = LAY_VB.unpack(vB_P[:L_N])
        v0_B = (h1k * c0_B[:L_N, None, None] + mlp_fwd_only(vW_B, vb_B, vlw_B, vlb_B, torch.cat((ns0, phi_h_torch(h1k)), dim=-1))).squeeze(-1).mean(dim=1)
        ret_va = c_hat_full * float(H_EP)
        print(f"[{lbl}] TD arms ({U_CRIT} steps, {time.time()-tt:.1f}s) | V0/ret: Aw={(v0_A[:L_N]/ret_va).mean():.3f} A={(v0_A[L_N:]/ret_va).mean():.3f} B={(v0_B/ret_va).mean():.3f} | best: Aw={best_step['A_warm'].tolist()} A={best_step['A'].tolist()} B={best_step['B'].tolist()}", flush=True)

    # 3. Grade immediately! (free training tensors first to keep peak VRAM <3G)
    del S_ep, A_ep, SN_ep, R_ep, S_tr, A_tr, SN_tr, R_tr, S_va, A_va, SN_va, R_va, M_tr, DA_tr, H_tr, H_va, Zb_va, data, vp_warm, vp_fresh
    torch.cuda.empty_cache()
    t_gr = time.time()
    grades = {}
    pre0 = precompute_grade_body_landings(live, live["body_P0"], grade_buf)
    grades["A_warm"] = {0: grade_v_net(LAY_VA, ckpts["A_warm"][0], "A", grade_buf, pre0)}
    del pre0
    pre_w = precompute_grade_body_landings(live, body_warm, grade_buf)
    for st in (*CKPT_STEPS, "best"):
        grades["A_warm"][st] = grade_v_net(LAY_VA, ckpts["A_warm"][st], "A", grade_buf, pre_w)
    del pre_w
    pre_f = precompute_grade_body_landings(live, body_fresh, grade_buf)
    grades["A"] = {st: grade_v_net(LAY_VA, ckpts["A"][st], "A", grade_buf, pre_f) for st in (*CKPT_STEPS, "best")}
    grades["B"] = {st: grade_v_net(LAY_VB, ckpts["B"][st], "B", grade_buf, pre_f) for st in (*CKPT_STEPS, "best")}
    del pre_f

    out_p = os.path.join(SAVE_ROOT, f"frozen_actor_td_{lbl}.pt")
    torch.save(dict(
        budget=lbl, grades=grades, best_step={k: v.tolist() for k, v in best_step.items()},
        body_warm=body_warm.cpu(), body_fresh=body_fresh.cpu(),
        vB_f0=vB_P[L_N : 2 * L_N].detach().cpu(), c0_f0=c0_B[L_N : 2 * L_N].detach().cpu(),
        vB_f1=vB_P[2 * L_N :].detach().cpu(), c0_f1=c0_B[2 * L_N :].detach().cpu(),
    ), out_p)

    print_arm_tables(lbl, grades, ("A_warm", "A", "B"))
    print(f"\n  --- [{lbl}] B vs A paired log(C_B / C_A) across p0..p3 ---", flush=True)
    for kh in (3, 10, 100, 1000):
        dl_b = grades["B"]["best"][kh]["log_ratio"] - grades["A"]["best"][kh]["log_ratio"]
        dl_f = grades["B"][U_CRIT][kh]["log_ratio"] - grades["A"][U_CRIT][kh]["log_ratio"]
        print(f"    k={kh:4d}: best={dl_b.mean():+.3f}±{dl_b.std(ddof=1)/2:.3f} ({(dl_b<-0.25).sum()}/4) | final={dl_f.mean():+.3f}±{dl_f.std(ddof=1)/2:.3f} ({(dl_f<-0.25).sum()}/4)", flush=True)
    print(f"  Saved {out_p} | total stage_td wall time {time.time()-t_all:.1f}s (grade {time.time()-t_gr:.1f}s)", flush=True)


def stage_arm_c(live: dict, lbl: str):
    """Stage 2c: Fit C_body0/1 and C_direct0/1 (reading body_fresh from stage_td) for one budget."""
    t_all = time.time()
    ut_item98()
    n_eps, seed_base = BUDGET_MAP[lbl]
    data, grade_buf = load_cache(n_eps)
    td_d = torch.load(os.path.join(SAVE_ROOT, f"frozen_actor_td_{lbl}.pt"), map_location=DEV, weights_only=False)
    body_fresh = td_d["body_fresh"].to(DEV)

    n_val = n_eps // 10
    n_tr = n_eps - n_val
    n_half = n_tr // 2
    mid = n_half * H_EP
    S_ep, A_ep, R_ep = data["S"], data["A"], data["R"]
    c_hat_full = R_ep[:, :n_tr].mean(dim=(1, 2))
    h_row = torch.arange(H_EP, 0, -1, device=DEV, dtype=torch.float32)
    H_tr = h_row[None, None, :].expand(L_N, n_tr, H_EP).reshape(L_N, n_tr * H_EP)
    H_va = h_row[None, None, :].expand(L_N, n_val, H_EP).reshape(L_N, n_val * H_EP)
    Zb_tr = (build_suffix_Z(R_ep[:, :n_tr], None) - c_hat_full[:, None, None] * h_row[None, None, :]).reshape(L_N, n_tr * H_EP)
    Zb_va = (build_suffix_Z(R_ep[:, n_tr:n_eps], None) - c_hat_full[:, None, None] * h_row[None, None, :]).reshape(L_N, n_val * H_EP)

    S_tr = S_ep[:, :n_tr].reshape(L_N, n_tr * H_EP, O_DIM)
    A_tr = A_ep[:, :n_tr].reshape(L_N, n_tr * H_EP, A_DIM)
    S_va = S_ep[:, n_tr:n_eps].reshape(L_N, n_val * H_EP, O_DIM)
    A_va = A_ep[:, n_tr:n_eps].reshape(L_N, n_val * H_EP, A_DIM)

    with torch.no_grad():
        aW, ab, alw, alb = live["act_lay"].unpack(live["act_P"])
        M_tr = torch.empty(L_N, n_tr * H_EP, A_DIM, device=DEV, dtype=torch.float32)
        for k in range(0, n_tr * H_EP, 10000):
            M_tr[:, k : k + 10000] = mlp_fwd_only(aW, ab, alw, alb, ((S_tr[:, k : k + 10000] - live["sm"]) / live["ss"]).clamp(-10.0, 10.0)).clamp(-1.0, 1.0)
        gv = torch.Generator(device=DEV).manual_seed(seed_base + 1)
        zhv = torch.randn(M_TRAIN_C // 2, A_DIM, generator=gv, device=DEV) * SIG
        ec_va = torch.cat((zhv, -zhv), dim=0)
    vp_fresh = precompute_val_pack(live, body_fresh, S_va, A_va, H_va, Zb_va, ec_va)

    def run_pass(G: int, Zb_b_t, Zb_d_t, ranges, off: int):
        tp = time.time()
        D_ = G * L_N
        _, Pb = make_flat_mlp_params(D_, O_DIM + 3, (W_DIM, W_DIM, W_DIM), 1, [seed_base + off + i for i in range(D_)], last_gain=0.1)
        _, Pd = make_flat_mlp_params(D_, O_DIM + A_DIM + 3, (W_DIM, W_DIM, W_DIM), 1, [seed_base + off + 100 + i for i in range(D_)], last_gain=0.1)
        m1b, m2b, m1d, m2d = torch.zeros_like(Pb), torch.zeros_like(Pb), torch.zeros_like(Pd), torch.zeros_like(Pd)
        pow_c = torch.ones(2, device=DEV)
        body_rep = body_fresh.repeat(G, 1)
        sm_r, ss_r, ym_r, ys_r = live["sm"].repeat(G, 1, 1), live["ss"].repeat(G, 1, 1), live["ym"].repeat(G, 1, 1), live["ys"].repeat(G, 1, 1)
        l_g = torch.arange(L_N, device=DEV).repeat(G)[:, None]
        gen = torch.Generator(device=DEV).manual_seed(seed_base + off + 777)

        ck_b, ck_d = {}, {}
        bv_b, bv_d = torch.full((D_,), 1e30, device=DEV, dtype=torch.float64), torch.full((D_,), 1e30, device=DEV, dtype=torch.float64)
        bp_b, bp_d = Pb.detach().clone(), Pd.detach().clone()
        bs_b, bs_d = torch.zeros(D_, dtype=torch.long), torch.zeros(D_, dtype=torch.long)

        for st in range(1, U_CRIT + 1):
            idx_all = torch.cat([torch.randint(lo, hi, (L_N, B_SIZE), generator=gen, device=DEV) for lo, hi in ranges], dim=0)
            zh = torch.randn(M_TRAIN_C // 2, A_DIM, generator=gen, device=DEV) * SIG
            ec = torch.cat((zh, -zh), dim=0)
            _c_both_step_kernel(Pb, m1b, m2b, Pd, m1d, m2d, pow_c, body_rep, S_tr, A_tr, M_tr, H_tr, Zb_b_t, Zb_d_t, l_g, idx_all, ec, sm_r, ss_r, ym_r, ys_r)
            if st in CKPT_STEPS:
                ck_b[st] = Pb[:L_N].detach().clone()
                ck_d[st] = Pd[:L_N].detach().clone()
            if st % 10000 == 0:
                print(f"  [{lbl}] pass(G={G},off={off}) step {st}/{U_CRIT} ({time.time()-tp:.1f}s)", flush=True)
            if st % VAL_EVERY == 0:
                vsb = eval_val_fast(LAY_VB, Pb, "C_body", vp_fresh)
                vsd = eval_val_fast(LAY_CDIR, Pd, "C_direct", vp_fresh)
                ib, id_ = vsb < bv_b, vsd < bv_d
                if ib.any():
                    bv_b = torch.where(ib, vsb, bv_b); bp_b[ib] = Pb.detach()[ib]; bs_b[ib.cpu()] = st
                if id_.any():
                    bv_d = torch.where(id_, vsd, bv_d); bp_d[id_] = Pd.detach()[id_]; bs_d[id_.cpu()] = st
        ck_b["best"] = bp_b[:L_N]
        ck_d["best"] = bp_d[:L_N]
        return dict(ck_b=ck_b, ck_d=ck_d, bp_b_all=bp_b, bp_d_all=bp_d, bs_b=bs_b, bs_d=bs_d, dt=time.time() - tp)

    @torch.no_grad()
    def score_fold(kind: str, P, S_f, A_f, M_f, H_f, seed_sc: int):
        bW, bb, blw, blb = LAY_BODY.unpack(body_fresh)
        sm, ss, ym, ys = live["sm"], live["ss"], live["ym"], live["ys"]
        N_f = S_f.shape[1]
        Mc = M_CENTER
        g_sc = torch.Generator(device=DEV).manual_seed(seed_sc)
        out = torch.empty(L_N, N_f, device=DEV, dtype=torch.float32)
        W_, b_, lw_, lb_ = (LAY_VB if kind == "C_body" else LAY_CDIR).unpack(P)
        for k in range(0, N_f, 500):
            s_c, a_c, m_c, h_c = S_f[:, k : k + 500], A_f[:, k : k + 500], M_f[:, k : k + 500], H_f[:, k : k + 500]
            nc = s_c.shape[1]
            zh_s = torch.randn(Mc // 2, A_DIM, generator=g_sc, device=DEV) * SIG
            ec_s = torch.cat((zh_s, -zh_s), dim=0)
            ns_c = ((s_c - sm) / ss).clamp(-10.0, 10.0)
            ac = (m_c[:, :, None, :] + ec_s[None, None, :, :]).clamp(-1.0, 1.0)
            a_all = torch.cat((a_c[:, :, None, :], ac), dim=2).reshape(L_N, nc * (Mc + 1), A_DIM)
            ns_e = ns_c[:, :, None, :].expand(L_N, nc, Mc + 1, O_DIM).reshape(L_N, nc * (Mc + 1), O_DIM)
            if kind == "C_body":
                s_e = s_c[:, :, None, :].expand(L_N, nc, Mc + 1, O_DIM).reshape(L_N, nc * (Mc + 1), O_DIM)
                y_raw = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns_e, a_all), dim=-1)) * ys + ym
                rh = y_raw[:, :, O_DIM]
                nsl = ((s_e + y_raw[:, :, :O_DIM] - sm) / ss).clamp(-10.0, 10.0)
                hn = (h_c - 1.0).unsqueeze(-1).expand(L_N, nc, Mc + 1).reshape(L_N, nc * (Mc + 1), 1)
                vj = (hn > 0.5).float().squeeze(-1) * mlp_fwd_only(W_, b_, lw_, lb_, torch.cat((nsl, phi_h_torch(hn)), dim=-1)).squeeze(-1)
                q_all = (rh + vj).reshape(L_N, nc, Mc + 1)
            else:
                ht = h_c.unsqueeze(-1).expand(L_N, nc, Mc + 1).reshape(L_N, nc * (Mc + 1), 1)
                q_all = mlp_fwd_only(W_, b_, lw_, lb_, torch.cat((ns_e, a_all, phi_h_torch(ht)), dim=-1)).reshape(L_N, nc, Mc + 1)
            out[:, k : k + 500] = q_all[:, :, 0] - q_all[:, :, 1:].mean(dim=-1)
        return out

    p1 = run_pass(3, Zb_tr, Zb_tr, [(0, n_tr * H_EP), (0, mid), (mid, n_tr * H_EP)], 300)
    At_b = torch.cat((score_fold("C_body", p1["bp_b_all"][2 * L_N : 3 * L_N], S_tr[:, :mid], A_tr[:, :mid], M_tr[:, :mid], H_tr[:, :mid], seed_base + 501),
                      score_fold("C_body", p1["bp_b_all"][L_N : 2 * L_N], S_tr[:, mid:], A_tr[:, mid:], M_tr[:, mid:], H_tr[:, mid:], seed_base + 502)), dim=1)
    At_d = torch.cat((score_fold("C_direct", p1["bp_d_all"][2 * L_N : 3 * L_N], S_tr[:, :mid], A_tr[:, :mid], M_tr[:, :mid], H_tr[:, :mid], seed_base + 503),
                      score_fold("C_direct", p1["bp_d_all"][L_N : 2 * L_N], S_tr[:, mid:], A_tr[:, mid:], M_tr[:, mid:], H_tr[:, mid:], seed_base + 504)), dim=1)
    Zb1_b = (build_suffix_Z(R_ep[:, :n_tr], At_b.reshape(L_N, n_tr, H_EP)) - c_hat_full[:, None, None] * h_row[None, None, :]).reshape(L_N, n_tr * H_EP)
    Zb1_d = (build_suffix_Z(R_ep[:, :n_tr], At_d.reshape(L_N, n_tr, H_EP)) - c_hat_full[:, None, None] * h_row[None, None, :]).reshape(L_N, n_tr * H_EP)
    vrat_b = float((Zb1_b.var(dim=1) / Zb_tr.var(dim=1)).median().item())
    vrat_d = float((Zb1_d.var(dim=1) / Zb_tr.var(dim=1)).median().item())
    p2 = run_pass(1, Zb1_b, Zb1_d, [(0, n_tr * H_EP)], 600)
    print(f"[{lbl}] Item 98 ({U_CRIT} steps): Pass1(3x2) {p1['dt']:.1f}s best_b={p1['bs_b'][:L_N].tolist()} best_d={p1['bs_d'][:L_N].tolist()} | 2-fold Var(Z1)/Var(Z0): Cb={vrat_b:.3f} Cd={vrat_d:.3f} | Pass2 {p2['dt']:.1f}s best_b={p2['bs_b'].tolist()} best_d={p2['bs_d'].tolist()}", flush=True)

    # Diagnostic (1) & (2) requested by Lead 8d7c4ea7 (saved rows only, zero effect on training/grading):
    # (1) Target noise-to-signal ratio at k=100 & k=1000 (Pass 1 Z0-ch & Pass 2 Z1-ch)
    # (2) Training-row fit vs held-out val-row fit of the act part (loss98, E[A^2], E[A*Y], normalized by S_A/k)
    td_g = td_d["grades"]
    sig_k = {kh: td_g["A"][U_CRIT][kh]["S_A"] / float(kh) for kh in (10, 100, 1000)}  # exact E[A_t^2] in window h<=k
    SA_exact = {kh: td_g["A"][U_CRIT][kh]["S_A"] for kh in (10, 100, 1000)}
    nsr_diag = {}
    print(f"\n  --- [{lbl}] DIAG (1): TARGET NOISE-TO-SIGNAL (NSR = Var(Y) / (S_A/k)) from saved train rows (n_tr={n_tr} eps) ---", flush=True)
    for y_lbl, Y_flat in (("Pass1(Z0-ch)", Zb_tr), ("Pass2_Cb(Z1-ch)", Zb1_b), ("Pass2_Cd(Z1-ch)", Zb1_d)):
        Y_ep = Y_flat.reshape(L_N, n_tr, H_EP).double().cpu().numpy()
        nsr_diag[y_lbl] = {}
        for kh in (100, 1000):
            Y_win = Y_ep[:, :, H_EP - kh :]                                 # (L_N, n_tr, kh)
            var_pool = Y_win.var(axis=(1, 2))                               # total target variance in h<=k
            var_at_k = Y_ep[:, :, H_EP - kh].var(axis=1)                    # target variance at exact h=k
            nsr = var_pool / np.maximum(sig_k[kh], 1e-12)
            eff_n = (n_tr * kh) / np.maximum(nsr, 1e-12)
            lev_mult = var_at_k / np.maximum(SA_exact[kh], 1e-12)           # (Var(V(s,k)) + S_A(k)) / S_A(k)
            nsr_diag[y_lbl][kh] = dict(var_pool=var_pool, var_at_k=var_at_k, sig=sig_k[kh], nsr=nsr, eff_n=eff_n, lev_mult=lev_mult)
            print(f"    {y_lbl:15s} k={kh:4d}: Var(Y)={np.median(var_pool):9.1f}  E[A^2]={np.median(sig_k[kh]):7.2f}  NSR={np.median(nsr):7.0f} [{nsr[0]:.0f},{nsr[1]:.0f},{nsr[2]:.0f},{nsr[3]:.0f}] | eff_rows={np.median(eff_n):6.1f} [{eff_n[0]:.1f},{eff_n[1]:.1f},{eff_n[2]:.1f},{eff_n[3]:.1f}] | Var(Y_k)/S_A(k)={np.median(lev_mult):.2f}", flush=True)

    # (2) Train-row vs held-out val-row fit of the act part (matched episode count: n_eval = min(n_val, 50) eps each)
    n_eval = min(n_val, 50)
    with torch.no_grad():
        M_va_e = torch.empty(L_N, n_eval * H_EP, A_DIM, device=DEV, dtype=torch.float32)
        for k in range(0, n_eval * H_EP, 10000):
            M_va_e[:, k : k + 10000] = mlp_fwd_only(aW, ab, alw, alb, ((S_va[:, k : k + 10000] - live["sm"]) / live["ss"]).clamp(-10.0, 10.0)).clamp(-1.0, 1.0)
        # Train subset (first n_eval eps) & Val subset (first n_eval val eps)
        S_tr_e, A_tr_e, M_tr_e, H_tr_e = S_tr[:, : n_eval * H_EP], A_tr[:, : n_eval * H_EP], M_tr[:, : n_eval * H_EP], H_tr[:, : n_eval * H_EP]
        S_va_e, A_va_e, H_va_e = S_va[:, : n_eval * H_EP], A_va[:, : n_eval * H_EP], H_va[:, : n_eval * H_EP]
        Y_tr_map = {
            "C_body0": Zb_tr[:, : n_eval * H_EP].reshape(L_N, n_eval, H_EP).double().cpu().numpy(),
            "C_body1": Zb1_b[:, : n_eval * H_EP].reshape(L_N, n_eval, H_EP).double().cpu().numpy(),
            "C_direct0": Zb_tr[:, : n_eval * H_EP].reshape(L_N, n_eval, H_EP).double().cpu().numpy(),
            "C_direct1": Zb1_d[:, : n_eval * H_EP].reshape(L_N, n_eval, H_EP).double().cpu().numpy(),
        }
        Y_va_np = Zb_va[:, : n_eval * H_EP].reshape(L_N, n_eval, H_EP).double().cpu().numpy()

        fit_diag = {}
        print(f"\n  --- [{lbl}] DIAG (2): TRAIN vs VAL ACT-PART FIT ({n_eval} eps each; norm98 = 1 + E[A^2-2AY]/(S_A/k); <0 on train = memorizing target noise) ---", flush=True)
        for sel_lbl, sel_k in (("BEST-VAL", "best"), (f"FINAL({U_CRIT})", U_CRIT)):
            print(f"    [{sel_lbl}]", flush=True)
            for an, kind, P_m, s_off in (
                ("C_body0", "C_body", p1["ck_b"][sel_k], 901),
                ("C_body1", "C_body", p2["ck_b"][sel_k], 902),
                ("C_direct0", "C_direct", p1["ck_d"][sel_k], 903),
                ("C_direct1", "C_direct", p2["ck_d"][sel_k], 904),
            ):
                ah_tr = score_fold(kind, P_m, S_tr_e, A_tr_e, M_tr_e, H_tr_e, seed_base + s_off).reshape(L_N, n_eval, H_EP).double().cpu().numpy()
                ah_va = score_fold(kind, P_m, S_va_e, A_va_e, M_va_e, H_va_e, seed_base + s_off + 10).reshape(L_N, n_eval, H_EP).double().cpu().numpy()
                for kh in (100, 1000):
                    sl = slice(H_EP - kh, H_EP)
                    a_t, y_t = ah_tr[:, :, sl], Y_tr_map[an][:, :, sl]
                    a_v, y_v = ah_va[:, :, sl], Y_va_np[:, :, sl]
                    sa_k = np.maximum(sig_k[kh], 1e-12)
                    l98_t = (a_t * a_t - 2.0 * a_t * y_t).mean(axis=(1, 2))
                    l98_v = (a_v * a_v - 2.0 * a_v * y_v).mean(axis=(1, 2))
                    n98_t = 1.0 + l98_t / sa_k
                    n98_v = 1.0 + l98_v / sa_k
                    ea2_t = (a_t * a_t).mean(axis=(1, 2)) / sa_k
                    ea2_v = (a_v * a_v).mean(axis=(1, 2)) / sa_k
                    eay_t = (a_t * y_t).mean(axis=(1, 2)) / sa_k
                    eay_v = (a_v * y_v).mean(axis=(1, 2)) / sa_k
                    fit_diag[(an, sel_k, kh)] = dict(
                        l98_t=l98_t, l98_v=l98_v, n98_t=n98_t, n98_v=n98_v,
                        ea2_t=ea2_t, ea2_v=ea2_v, eay_t=eay_t, eay_v=eay_v,
                        mean_ah_v=a_v.mean(axis=(1, 2)),
                    )
                    print(f"      {an:10s} k={kh:4d} | TRAIN norm98={np.median(n98_t):+6.2f} [{n98_t[0]:+.2f},{n98_t[1]:+.2f},{n98_t[2]:+.2f},{n98_t[3]:+.2f}] (E[A^2]/s={np.median(ea2_t):5.2f}, E[AY]/s={np.median(eay_t):+5.2f}) | VAL norm98={np.median(n98_v):+6.2f} [{n98_v[0]:+.2f},{n98_v[1]:+.2f},{n98_v[2]:+.2f},{n98_v[3]:+.2f}] (E[A^2]/s={np.median(ea2_v):5.2f}, E[AY]/s={np.median(eay_v):+5.2f})", flush=True)

    del S_ep, A_ep, R_ep, S_tr, A_tr, S_va, A_va, M_tr, M_va_e, S_tr_e, A_tr_e, M_tr_e, H_tr_e, S_va_e, A_va_e, H_va_e, H_tr, H_va, Zb_tr, Zb_va, Zb1_b, Zb1_d, At_b, At_d, data, vp_fresh
    torch.cuda.empty_cache()
    t_gr = time.time()
    pre_f = precompute_grade_body_landings(live, body_fresh, grade_buf)
    grades = {
        "C_body0": grade_v_net_batch(LAY_VB, {st: p1["ck_b"][st] for st in (*CKPT_STEPS, "best")}, "C_body", grade_buf, pre_f),
        "C_body1": grade_v_net_batch(LAY_VB, {st: p2["ck_b"][st] for st in (*CKPT_STEPS, "best")}, "C_body", grade_buf, pre_f),
        "C_direct0": grade_c_direct_batch(live, {st: p1["ck_d"][st] for st in (*CKPT_STEPS, "best")}, grade_buf),
        "C_direct1": grade_c_direct_batch(live, {st: p2["ck_d"][st] for st in (*CKPT_STEPS, "best")}, grade_buf),
    }
    del pre_f

    out_p = os.path.join(SAVE_ROOT, f"frozen_actor_arm_c_{lbl}.pt")
    torch.save(dict(budget=lbl, grades=grades, vrat_b=vrat_b, vrat_d=vrat_d,
                    nsr_diag=nsr_diag, fit_diag=fit_diag,
                    bs_b0=p1["bs_b"][:L_N].tolist(), bs_d0=p1["bs_d"][:L_N].tolist(),
                    bs_b1=p2["bs_b"].tolist(), bs_d1=p2["bs_d"].tolist()), out_p)

    print_arm_tables(lbl, grades, ("C_body0", "C_body1", "C_direct0", "C_direct1"))
    # Direct Item 114 paired comparison against B and A from saved stage_td!
    print(f"\n  --- [{lbl}] ITEM 114 KEY PAIRED LOG-RATIOS (best-val across p0..p3; neg = arm1 better) ---", flush=True)
    for kh in (3, 10, 100, 1000):
        parts = []
        for a1, a2, g1, g2 in (
            ("C_body0", "B", grades["C_body0"], td_g["B"]),
            ("C_body1", "B", grades["C_body1"], td_g["B"]),
            ("C_body0", "A", grades["C_body0"], td_g["A"]),
            ("C_body0", "C_dir0", grades["C_body0"], grades["C_direct0"]),
        ):
            dl = g1["best"][kh]["log_ratio"] - g2["best"][kh]["log_ratio"]
            m, se = float(dl.mean()), float(dl.std(ddof=1) / math.sqrt(L_N))
            parts.append(f"{a1}/{a2}:{m:+.2f}±{se:.2f}({(dl<-0.25).sum()}/4)")
        print(f"    k={kh:4d}: " + " | ".join(parts), flush=True)
    print(f"  Saved {out_p} | total stage_arm_c wall time {time.time()-t_all:.1f}s (grade {time.time()-t_gr:.1f}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=("collect", "arm_d", "td", "arm_c"))
    p.add_argument("--budget", default="100k", choices=("100k", "1M", "both"))
    p.add_argument("--d-level", default="clk", choices=("clk", "vb"))
    args = p.parse_args()

    configure_runtime()
    live = load_4_frozen_lives()
    if args.stage == "collect":
        stage_collect(live)
    elif args.stage == "arm_d":
        bs = ("100k", "1M") if args.budget == "both" else (args.budget,)
        stage_arm_d(live, args.d_level, bs)
    elif args.stage == "td":
        for b in (("100k", "1M") if args.budget == "both" else (args.budget,)):
            stage_td(live, b)
    elif args.stage == "arm_c":
        for b in (("100k", "1M") if args.budget == "both" else (args.budget,)):
            stage_arm_c(live, b)


if __name__ == "__main__":
    main()
