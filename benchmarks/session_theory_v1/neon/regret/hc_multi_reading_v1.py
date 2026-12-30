"""Multi-Reading Audit on Lived b_past_direct & b_now_direct Rows (002bc800).

Question (from 398):
  Our live agents carry ONE reading (one trunk, one set of facts, one worth vector). On the lived rows
  of b_past_direct and b_now_direct at T = 5k, 10k, 20k, fit 8 independent starts of the same learner
  and score each ONLY on the NEXT 1,000 lived rows [T, T+1000) (pay, landing, lived worth closure).
  Measure:
    1. Spread between starts vs common error (exact: single_MSE = common_MSE + spread).
    2. Rank persistence (Spearman rho: within-window [T,T+500) vs [T+500,T+1000), and in carried mode
       cross-checkpoint [5k,6k) -> [10k,11k) -> [20k,21k) and cumulative [0,T) -> [T,T+1000)).
    3. Running causal one-step forecast-score weighting (exact sequential Gaussian NLL, 18-D and pay-only)
       vs plain equal-weight mean vs average single start.
    4. Framing-critique check (pure accounting on lived states, zero simulator calls): Q_m(o,a) and
       (r,do) spread at lived acts vs uniform random acts vs greedy argmax_a Q_m(o,a), greedy-act spread,
       leave-one-out winner's curse, and bound share of ensemble-mean argmax vs single-start argmax.

Modes:
  --mode fresh   : Independent 8-start fits trained from scratch on [0, T) for each T in {5k, 10k, 20k}.
  --mode carried : 8 independent starts carried causally every row t = 0..20,999 on the exact same saved
                   lived stream (preserving each reading's identity across checkpoints, matching 398).
"""
from dataclasses import dataclass
import math
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import tyro

from cleanrl.shared.runtime import configure_runtime

sys.path.insert(0, "benchmarks/session_theory_v1/neon/regret")
from hc_act_v1 import DEV, F32, F64, build_deterministic_starts_flat
from hc_action_shared_v1 import BatchedClosureTrunkFast, _safe_solve_gpu, solve_best_action_fast


@dataclass
class Args:
    arm: str = "b_past"          # b_past | b_now
    mode: str = "carried"        # carried | fresh
    rows_path: str = "/var/tmp/oab/neon/rows_bpast_21k.npz"
    num_starts: int = 8
    d_trunk: int = 128
    solve_every: int = 20
    replay_batch: int = 64
    lr: float = 1e-3
    lambda0: float = 1.0
    base_seed: int = 101
    compile: bool = True


def make_multi_start_trunk(L: int, M: int, d: int, base_seed: int) -> BatchedClosureTrunkFast:
    """Create L*M trunks where starts m=0..M-1 have genuinely independent random initial weights."""
    E = L * M
    tr = BatchedClosureTrunkFast(E, d, seed=base_seed)
    with torch.no_grad():
        for m in range(M):
            torch.manual_seed(base_seed + m)
            def _rw(fi, fo):
                return torch.randn(fi, fo, device=DEV, dtype=F32) / math.sqrt(fi)
            W1 = _rw(23, d); W2 = _rw(d, d)
            Wr = _rw(d, 1);  Wdo = _rw(d, 17); Wnx = _rw(d, d)
            idx = torch.arange(m, E, M, device=DEV)
            tr.W1.data[idx] = W1[None]; tr.b1.data[idx].zero_()
            tr.W2.data[idx] = W2[None]; tr.b2.data[idx].zero_()
            tr.g1.data[idx].fill_(1.0); tr.bt1.data[idx].zero_()
            tr.g2.data[idx].fill_(1.0); tr.bt2.data[idx].zero_()
            tr.Wr.data[idx] = Wr[None]; tr.br.data[idx].zero_()
            tr.Wdo.data[idx] = Wdo[None]; tr.bdo.data[idx].zero_()
            tr.Wnx.data[idx] = Wnx[None]; tr.bnx.data[idx].zero_()
    return tr


def spearman_np(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Spearman rank correlation (handling ties via average ranks)."""
    def _rank(v):
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(len(v), dtype=np.float64)
        # Average ties
        sv = v[order]
        i = 0
        n = len(v)
        while i < n:
            j = i + 1
            while j < n and sv[j] == sv[i]:
                j += 1
            if j - i > 1:
                ranks[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        return ranks
    rx = _rank(x); ry = _rank(y)
    rx -= rx.mean(); ry -= ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 1e-12 else 0.0


@torch.no_grad()
def solve_worth_all_rows(
    arm: str, trunk: BatchedClosureTrunkFast,
    O_e: torch.Tensor, A_e: torch.Tensor, R_e: torch.Tensor, ON_e: torch.Tensor,
    AN_e: torch.Tensor, valid_past: torch.Tensor,
    T: int, lambda0: float, eye_dm: torch.Tensor, prev_th: torch.Tensor,
    n_pi: int = 0, reread_fn=None,
):
    """Exact (131) solve on rows [0, T) for all E = L*M trunks."""
    E, d = trunk.E, trunk.d
    chk = 2048
    th = prev_th.clone()
    w32 = th[:, 1:].to(F32)

    if arm == "b_past":
        v_idx = torch.nonzero(valid_past[:T], as_tuple=False).squeeze(-1)
        nv = int(v_idx.numel())
        M_m = eye_dm[None].expand(E, d + 1, d + 1).clone()
        b_m = torch.zeros(E, d + 1, device=DEV, dtype=F64)
        for s0 in range(0, nv, chk):
            s1 = min(nv, s0 + chk); sl = v_idx[s0:s1]; bs = s1 - s0
            zc = trunk.feat(torch.cat([torch.asinh(O_e[:, sl]), A_e[:, sl]], dim=-1))
            zn = trunk.feat(torch.cat([torch.asinh(ON_e[:, sl]), AN_e[:, sl]], dim=-1))
            ones = torch.ones(E, bs, 1, device=DEV, dtype=F64)
            P = torch.cat([ones, zc.to(F64)], dim=2)
            Df = torch.cat([ones, (zc - zn).to(F64)], dim=2)
            M_m += torch.bmm(P.transpose(1, 2), Df)
            b_m += torch.bmm(P.transpose(1, 2), R_e[:, sl].to(F64)[..., None])[..., 0]
        th = _safe_solve_gpu(M_m, b_m, th)
        return th, AN_e[:, :T]

    # b_now: either use maintained AN_e (n_pi == 0) or run n_pi exact policy-iteration sweeps (fresh mode)
    an_work = AN_e[:, :T].clone()
    n_sweeps = max(1, n_pi)
    for it in range(n_sweeps):
        if n_pi > 0 and it > 0:
            for s0 in range(0, T, 128):
                s1 = min(T, s0 + 128)
                an_work[:, s0:s1] = reread_fn(ON_e[:, s0:s1], an_work[:, s0:s1], w32)
        M_m = eye_dm[None].expand(E, d + 1, d + 1).clone()
        b_m = torch.zeros(E, d + 1, device=DEV, dtype=F64)
        for s0 in range(0, T, chk):
            s1 = min(T, s0 + chk); bs = s1 - s0
            zc = trunk.feat(torch.cat([torch.asinh(O_e[:, s0:s1]), A_e[:, s0:s1]], dim=-1))
            zn = trunk.feat(torch.cat([torch.asinh(ON_e[:, s0:s1]), an_work[:, s0:s1]], dim=-1))
            ones = torch.ones(E, bs, 1, device=DEV, dtype=F64)
            P = torch.cat([ones, zc.to(F64)], dim=2)
            Df = torch.cat([ones, (zc - zn).to(F64)], dim=2)
            M_m += torch.bmm(P.transpose(1, 2), Df)
            b_m += torch.bmm(P.transpose(1, 2), R_e[:, s0:s1].to(F64)[..., None])[..., 0]
        th = _safe_solve_gpu(M_m, b_m, th)
        w32 = th[:, 1:].to(F32)
    return th, an_work


@torch.no_grad()
def solve_ensemble_mean_action(
    o: torch.Tensor, a_hint: torch.Tensor, trunk: BatchedClosureTrunkFast,
    w_lm: torch.Tensor, L: int, M: int, n_starts: int, n_steps: int, base_starts: torch.Tensor,
):
    """Exact projected BB ascent on Q_ens(o, a) = (1/M) sum_m Q_{l,m}(o, a) using analytic dQ/da."""
    # o: (L, K, 17), a_hint: (L, K, 6), w_lm: (L*M, d)
    K = o.shape[1]; S = n_starts; E = L * M
    u_l = torch.asinh(o)[:, :, None, :].expand(L, K, S, 17).reshape(L, K * S, 17)
    u_e = u_l[:, None, :, :].expand(L, M, K * S, 17).reshape(E, K * S, 17)
    a = base_starts[None, None, :, :].expand(L, K, S, 6).clone()
    if S >= 2:
        a[:, :, 1, :] = a_hint
    a = a.reshape(L, K * S, 6)

    def vg(a_l):
        a_e = a_l[:, None, :, :].expand(L, M, K * S, 6).reshape(E, K * S, 6)
        q_e, g_e = trunk.q_and_grad_a(u_e, a_e, w_lm)
        return q_e.view(L, M, K * S).mean(dim=1), g_e.view(L, M, K * S, 6).mean(dim=1)

    q, g = vg(a)
    alpha = 0.5 / g.abs().amax(dim=-1).clamp(min=1e-6)
    for _ in range(n_steps):
        ac = (a + alpha[..., None] * g).clamp(-1.0, 1.0)
        qc, gc = vg(ac)
        imp = qc > q
        da = ac - a; dg = gc - g
        da2 = (da * da).sum(dim=-1); dadg = -(da * dg).sum(dim=-1)
        bb = torch.where(dadg > 1e-12, da2 / dadg.clamp(min=1e-12), alpha * 1.5).clamp(min=1e-5, max=1e3)
        alpha = torch.where(imp, bb, alpha * 0.25)
        a = torch.where(imp[..., None], ac, a); q = torch.where(imp, qc, q); g = torch.where(imp[..., None], gc, g)
    q_ks = q.view(L, K, S); a_ks = a.view(L, K, S, 6)
    bi = q_ks.argmax(dim=2)
    return a_ks.gather(2, bi[:, :, None, None].expand(L, K, 1, 6))[:, :, 0, :], q_ks.gather(2, bi[:, :, None])[:, :, 0]


@torch.no_grad()
def evaluate_checkpoint(
    tag: str, arm: str, T: int, L: int, M: int,
    trunk: BatchedClosureTrunkFast, theta64: torch.Tensor,
    O_l: torch.Tensor, A_l: torch.Tensor, R_l: torch.Tensor, ON_l: torch.Tensor,
    AN_l: torch.Tensor, valid_past: torch.Tensor,
    prior_logw_18: torch.Tensor, prior_logw_pay: torch.Tensor,
    var_r_tr: torch.Tensor, var_do_tr: torch.Tensor,
    bs14: torch.Tensor, bs8: torch.Tensor,
):
    """Score the M=8 starts on the NEXT 1,000 lived rows [T, T+1000) + off-support Q disagreement check.
    Returns dict of per-life per-start MSE arrays for cross-checkpoint rank persistence!
    """
    E = L * M; d = trunk.d
    s0, s1 = T, T + 1000
    O_w = O_l[:, s0:s1]; A_w = A_l[:, s0:s1]; R_w = R_l[:, s0:s1]; ON_w = ON_l[:, s0:s1]
    DO_w = ON_w - O_w
    # Exact lived next act a_{t+1} on non-truncation rows (HalfCheetah truncates at t % 1000 == 999!)
    AN_lived_w = torch.cat([A_w[:, 1:], A_w[:, -1:]], dim=1)
    vp_w = (torch.arange(s0, s1, device=DEV) % 1000) != 999

    # Expand across M starts: (L, 1000, ...) -> (L*M, 1000, ...)
    O_e = O_w[:, None].expand(L, M, 1000, 17).reshape(E, 1000, 17)
    A_e = A_w[:, None].expand(L, M, 1000, 6).reshape(E, 1000, 6)
    ON_e = ON_w[:, None].expand(L, M, 1000, 17).reshape(E, 1000, 17)
    AN_lived_e = AN_lived_w[:, None].expand(L, M, 1000, 6).reshape(E, 1000, 6)

    z_c = trunk.feat(torch.cat([torch.asinh(O_e), A_e], dim=-1))       # (E, 1000, d)
    r_h, do_h, _ = trunk.heads(z_c)                                    # (E, 1000), (E, 1000, 17)

    # Reshape predictions to (L, M, 1000, ...)
    r_pred = r_h.view(L, M, 1000).to(F64)
    do_pred = do_h.view(L, M, 1000, 17).to(F64)
    R_t64 = R_w.to(F64)                                                # (L, 1000)
    DO_t64 = DO_w.to(F64)                                              # (L, 1000, 17)

    # Worth closure on [T, T+1000):
    #   r_hat_cl_m(t) = rho_m + h_m(o_t, a_t) - h_m(o'_t, a_next_m(t)), so error = R_t - r_hat_cl_m(t)!
    w32 = theta64[:, 1:].to(F32)
    w64 = theta64[:, 1:]                                               # (E, d)
    rho64 = theta64[:, 0]                                              # (E,)
    h_now = (z_c.to(F64) * w64[:, None, :]).sum(dim=-1)                # (E, 1000)

    # Lived next-act closure (valid_past rows only)
    z_nl = trunk.feat(torch.cat([torch.asinh(ON_e), AN_lived_e], dim=-1))
    h_next_lived = (z_nl.to(F64) * w64[:, None, :]).sum(dim=-1)
    rcl_lived = (rho64[:, None] + h_now - h_next_lived).view(L, M, 1000)

    if arm == "b_now":
        # Start-specific present-way next act a*_m(o'_t) at the LIVED landing o'_t
        a_next_now = torch.empty(E, 1000, 6, device=DEV, dtype=F32)
        for c0 in range(0, 1000, 250):
            c1 = c0 + 250
            a_next_now[:, c0:c1] = solve_best_action_fast(ON_e[:, c0:c1], A_e[:, c0:c1], trunk, w32, 8, 5, bs8)[0]
        z_nn = trunk.feat(torch.cat([torch.asinh(ON_e), a_next_now], dim=-1))
        h_next_now = (z_nn.to(F64) * w64[:, None, :]).sum(dim=-1)
        rcl_eval = (rho64[:, None] + h_now - h_next_now).view(L, M, 1000)
        cl_mask = torch.ones(1000, device=DEV, dtype=torch.bool)
    else:
        rcl_eval = rcl_lived
        cl_mask = vp_w

    # --- Causal sequential Bayes weights on [T, T+1000) (ZERO future leak!) ---
    # Each step u uses weights from errors strictly BEFORE u (plus prior_logw from [0, T) if carried!).
    vr = var_r_tr.view(L, M, 1).clamp(min=1e-6)                        # (L, M, 1)
    vdo = var_do_tr.view(L, M, 1, 17).clamp(min=1e-6)                  # (L, M, 1, 17)
    nll_r = 0.5 * (torch.log(vr) + ((r_pred - R_t64[:, None, :]) ** 2) / vr)                       # (L, M, 1000)
    nll_do = 0.5 * (torch.log(vdo) + ((do_pred - DO_t64[:, None, :, :]) ** 2) / vdo).sum(dim=-1)   # (L, M, 1000)
    nll_18 = nll_r + nll_do

    def _causal_weights(nll_seq, init_logw):
        # logw(u) = init_logw - sum_{s < u} nll_seq(s)
        cs = torch.cumsum(nll_seq, dim=2)
        prev_cs = torch.cat([torch.zeros(L, M, 1, device=DEV, dtype=F64), cs[:, :, :-1]], dim=2)
        lw = init_logw[:, :, None] - prev_cs
        lw = lw - lw.amax(dim=1, keepdim=True)
        w = torch.softmax(lw, dim=1)                                   # (L, M, 1000)
        ess = float((1.0 / (w * w).sum(dim=1)).mean().item())
        return w, ess

    w_18, ess_18 = _causal_weights(nll_18, prior_logw_18)
    w_pay, ess_pay = _causal_weights(nll_r, prior_logw_pay)
    # Also online-from-T-only weights (resetting prior at T to uniform, isolates within-1k weighting!)
    z0 = torch.zeros(L, M, device=DEV, dtype=F64)
    w_18_loc, ess_18_loc = _causal_weights(nll_18, z0)

    # --- Exact decomposition helper: single_MSE = common_MSE + spread ---
    def _decomp(pred, targ, mask=None, norm_var=None):
        # pred: (L, M, 1000, ...), targ: (L, 1000, ...)
        if mask is not None:
            pred = pred[:, :, mask]
            targ = targ[:, mask]
        reduce_dims = tuple(range(2, pred.ndim))
        mean_p = pred.mean(dim=1)                                      # (L, N_m, ...)
        err_single = (pred - targ[:, None]) ** 2                       # (L, M, N_m, ...)
        err_common = (mean_p - targ) ** 2                              # (L, N_m, ...)
        spread_sq = (pred - mean_p[:, None]) ** 2                      # (L, M, N_m, ...)

        # Weighted forecasts (causal!)
        def _w_err(w_seq):
            ws = w_seq[:, :, mask] if mask is not None else w_seq
            while ws.ndim < pred.ndim:
                ws = ws.unsqueeze(-1)
            wp = (ws * pred).sum(dim=1)
            return (wp - targ) ** 2

        ew18 = _w_err(w_18); ewpay = _w_err(w_pay); ew18l = _w_err(w_18_loc)

        if norm_var is not None:
            # Normalize per coordinate (matching rel-MSE across 17 landing dims!)
            nv = norm_var[:, None, :] if pred.ndim == 4 else norm_var[:, None]
            # Per-life averages
            nv_m = nv.unsqueeze(1)
            s_mse_lm = (err_single / nv_m).mean(dim=reduce_dims)       # (L, M)
            c_mse_l = (err_common / nv).mean(dim=tuple(range(1, err_common.ndim)))
            sp_l = (spread_sq / nv_m).mean(dim=(1,) + reduce_dims)
            w18_l = (ew18 / nv).mean(dim=tuple(range(1, ew18.ndim)))
            wpay_l = (ewpay / nv).mean(dim=tuple(range(1, ewpay.ndim)))
            w18l_l = (ew18l / nv).mean(dim=tuple(range(1, ew18l.ndim)))
        else:
            s_mse_lm = err_single.mean(dim=reduce_dims)                # (L, M)
            c_mse_l = err_common.mean(dim=tuple(range(1, err_common.ndim)))
            sp_l = spread_sq.mean(dim=(1,) + reduce_dims)
            w18_l = ew18.mean(dim=tuple(range(1, ew18.ndim)))
            wpay_l = ewpay.mean(dim=tuple(range(1, ewpay.ndim)))
            w18l_l = ew18l.mean(dim=tuple(range(1, ew18l.ndim)))

        # Within-window rank persistence: [0..500) vs [500..1000)
        nh = pred.shape[2] // 2
        e1 = err_single[:, :, :nh].mean(dim=reduce_dims).cpu().numpy()
        e2 = err_single[:, :, nh:].mean(dim=reduce_dims).cpu().numpy()
        rhos = np.array([spearman_np(e1[l], e2[l]) for l in range(L)])

        # Also prior-logw (if non-zero) vs [T, T+1000) rank persistence
        plw_np = (-prior_logw_18).cpu().numpy()                        # lower NLL = better
        s_np = s_mse_lm.cpu().numpy()
        rho_prior = np.array([spearman_np(plw_np[l], s_np[l]) for l in range(L)]) if float(prior_logw_18.abs().max()) > 0 else np.full(L, np.nan)

        return {
            "single_lm": s_np,
            "single": float(s_mse_lm.mean().item()),
            "common": float(c_mse_l.mean().item()),
            "spread": float(sp_l.mean().item()),
            "ratio": float((sp_l / c_mse_l.clamp(min=1e-12)).mean().item()),
            "w18": float(w18_l.mean().item()),
            "wpay": float(wpay_l.mean().item()),
            "w18_loc": float(w18l_l.mean().item()),
            "rho_half_m": float(rhos.mean()), "rho_half_se": float(rhos.std(ddof=1) / math.sqrt(L)),
            "rho_prior_m": float(np.nanmean(rho_prior)) if np.isfinite(rho_prior).any() else float("nan"),
            "rho_prior_se": float(np.nanstd(rho_prior, ddof=1) / math.sqrt(L)) if np.isfinite(rho_prior).any() else float("nan"),
        }

    r_var_w = R_t64.var(dim=1).clamp(min=1e-8)                         # (L,)
    do_var_w = DO_t64.var(dim=1).clamp(min=1e-8)                       # (L, 17)
    m_pay = _decomp(r_pred, R_t64, mask=None, norm_var=r_var_w)
    m_do = _decomp(do_pred, DO_t64, mask=None, norm_var=do_var_w)
    m_cl = _decomp(rcl_eval, R_t64, mask=cl_mask, norm_var=r_var_w)

    # --- Companion Framing-Critique Check: on-support vs off-support Q_m(o, a) & greedy act disagreement! ---
    # 200 evenly spaced states from [T, T+1000) of each life
    sub = torch.arange(0, 1000, 5, device=DEV)                         # 200 states
    O_sub = O_w[:, sub]; A_sub = A_w[:, sub]                           # (L, 200, 17), (L, 200, 6)
    O_sub_e = O_sub[:, None].expand(L, M, 200, 17).reshape(E, 200, 17)
    A_sub_e = A_sub[:, None].expand(L, M, 200, 6).reshape(E, 200, 6)

    # 1. On-support lived acts (gauge-center each start m by its own mean Q_m on lived (o_sub, a_sub)!)
    z_on = trunk.feat(torch.cat([torch.asinh(O_sub_e), A_sub_e], dim=-1))
    q_on_raw = (z_on * w32[:, None, :]).sum(-1).view(L, M, 200)
    q_gauge = q_on_raw.mean(dim=2, keepdim=True)                       # (L, M, 1) additive constant per start!
    q_on = q_on_raw - q_gauge
    r_on, do_on, _ = trunk.heads(z_on)
    q_sd_on = float(q_on.std(dim=1).mean().item())
    r_sd_on = float(r_on.view(L, M, 200).std(dim=1).mean().item())
    do_sd_on = float(do_on.view(L, M, 200, 17).std(dim=1).pow(2).mean().sqrt().item())

    # 2. Off-support uniform random acts (16 per state, same per-start gauge subtracted!)
    gen_r = torch.Generator(device=DEV).manual_seed(777 + T)
    A_rnd = torch.empty(L, 200, 16, 6, device=DEV, dtype=F32).uniform_(-1.0, 1.0, generator=gen_r)
    O_rnd_e = O_sub[:, None, :, None, :].expand(L, M, 200, 16, 17).reshape(E, 3200, 17)
    A_rnd_e = A_rnd[:, None, :, :, :].expand(L, M, 200, 16, 6).reshape(E, 3200, 6)
    z_rd = trunk.feat(torch.cat([torch.asinh(O_rnd_e), A_rnd_e], dim=-1))
    q_rd = (z_rd * w32[:, None, :]).sum(-1).view(L, M, 3200) - q_gauge
    r_rd, do_rd, _ = trunk.heads(z_rd)
    q_sd_rd = float(q_rd.std(dim=1).mean().item())
    r_sd_rd = float(r_rd.view(L, M, 3200).std(dim=1).mean().item())
    do_sd_rd = float(do_rd.view(L, M, 3200, 17).std(dim=1).pow(2).mean().sqrt().item())

    # 3. Greedy act per start a*_m(o) vs ensemble-mean greedy act a*_ens(o)
    a_st_e, q_st_e = solve_best_action_fast(O_sub_e, A_sub_e, trunk, w32, 14, 10, bs14)
    a_st = a_st_e.view(L, M, 200, 6)                                   # (L, M, 200, 6)
    a_bar = a_st.mean(dim=1, keepdim=True)
    act_spread = float((a_st - a_bar).norm(dim=-1).mean().item())
    bnd_single = float((a_st.abs() > 0.99).to(F32).mean().item())
    # Leave-one-out winner's curse (gauge-centered Q_wc -> exact!)
    O_wc_e = O_sub[:, None, None, :, :].expand(L, M, M, 200, 17).reshape(E, M * 200, 17)
    A_wc_e = a_st[:, None, :, :, :].expand(L, M, M, 200, 6).reshape(E, M * 200, 6)
    z_wc = trunk.feat(torch.cat([torch.asinh(O_wc_e), A_wc_e], dim=-1))
    q_wc = (z_wc * w32[:, None, :]).sum(-1).view(L, M, M, 200) - q_gauge[:, :, None, :]
    q_sd_at_greedy = float(q_wc.std(dim=1).mean().item())
    # Diagonal = own Q_m(o, a*_m); off-diagonal mean = others' mean_{k!=m} Q_k(o, a*_m)
    eye_m = torch.eye(M, device=DEV, dtype=torch.bool)[None, :, :, None]
    q_own_m = q_wc.masked_select(eye_m.expand_as(q_wc)).view(L, M, 200)
    q_oth_m = q_wc.masked_fill(eye_m, 0.0).sum(dim=1) / (M - 1)
    winners_curse = float((q_own_m - q_oth_m).mean().item())

    # Ensemble-mean greedy act a*_ens = argmax_a mean_m Q_m(o, a)
    a_ens, _ = solve_ensemble_mean_action(O_sub, A_sub, trunk, w32, L, M, 14, 10, bs14)
    bnd_ens = float((a_ens.abs() > 0.99).to(F32).mean().item())
    an_single = float(a_st.norm(dim=-1).mean().item())
    an_ens = float(a_ens.norm(dim=-1).mean().item())

    print(f"=== [{tag}] T={T:5d} -> NEXT 1,000 LIVED ROWS [{T},{T+1000}) (L={L} lives x M={M} starts) ===", flush=True)
    print(f"  Causal ESS: w18={ess_18:.2f}/{M} (loc={ess_18_loc:.2f}), wpay={ess_pay:.2f}/{M}", flush=True)
    for name, md in (("PAY (relMSE)", m_pay), ("DO  (relMSE)", m_do), ("WORTH_CL    ", m_cl)):
        print(
            f"  {name}: single={md['single']:.4f} = common(mean)={md['common']:.4f} + spread={md['spread']:.4f} (sp/cm={md['ratio']:.3f}) | "
            f"w18={md['w18']:.4f} w18loc={md['w18_loc']:.4f} wpay={md['wpay']:.4f} | "
            f"rank_rho(500v500)={md['rho_half_m']:+.3f}±{md['rho_half_se']:.3f} prior={md['rho_prior_m']:+.3f}±{md['rho_prior_se']:.3f}",
            flush=True,
        )
    print(
        f"  [OFF-SUPPORT CHECK] std_m(Q) lived={q_sd_on:.3f} vs rand={q_sd_rd:.3f} ({q_sd_rd/max(q_sd_on,1e-9):.2f}x) "
        f"vs greedy={q_sd_at_greedy:.3f} ({q_sd_at_greedy/max(q_sd_on,1e-9):.2f}x) | "
        f"std_m(r) {r_sd_on:.3f}->{r_sd_rd:.3f} ({r_sd_rd/max(r_sd_on,1e-9):.2f}x) | "
        f"std_m(do) {do_sd_on:.3f}->{do_sd_rd:.3f} ({do_sd_rd/max(do_sd_on,1e-9):.2f}x)",
        flush=True,
    )
    print(
        f"  [GREEDY ACTS] act_spread ||a*_m-a_bar||={act_spread:.3f} | winner's_curse (own-others)={winners_curse:+.3f} | "
        f"bnd: single={100*bnd_single:.1f}% (||a||={an_single:.2f}) -> ens_mean={100*bnd_ens:.1f}% (||a||={an_ens:.2f})",
        flush=True,
    )
    return {"pay": m_pay["single_lm"], "do": m_do["single_lm"], "cl": m_cl["single_lm"]}


def run_carried(args: Args):
    """Carry M=8 independent starts causally from t=0..20,999 on the exact saved lived stream."""
    t0 = time.perf_counter()
    dat = np.load(args.rows_path)
    O_l = torch.as_tensor(dat["O"], device=DEV, dtype=F32)
    A_l = torch.as_tensor(dat["A"], device=DEV, dtype=F32)
    R_l = torch.as_tensor(dat["R"], device=DEV, dtype=F32)
    ON_l = torch.as_tensor(dat["ON"], device=DEV, dtype=F32)
    AN_l = torch.as_tensor(dat["AN"], device=DEV, dtype=F32)
    valid_past = torch.as_tensor(dat["valid_past"], device=DEV, dtype=torch.bool)
    L, N_tot, _ = O_l.shape
    M = args.num_starts; E = L * M; d = args.d_trunk
    assert N_tot >= 21000, f"Need >=21000 rows, got {N_tot}"

    O_e = O_l[:, None].expand(L, M, N_tot, 17).reshape(E, N_tot, 17)
    A_e = A_l[:, None].expand(L, M, N_tot, 6).reshape(E, N_tot, 6)
    R_e = R_l[:, None].expand(L, M, N_tot).reshape(E, N_tot)
    ON_e = ON_l[:, None].expand(L, M, N_tot, 17).reshape(E, N_tot, 17)
    # Per-start next action buffer: for b_past it is exact lived AN_l; for b_now each start maintains its own a*_m(o')!
    AN_e = AN_l[:, None].expand(L, M, N_tot, 6).reshape(E, N_tot, 6).clone()

    trunk = make_multi_start_trunk(L, M, d, args.base_seed)
    opt = torch.optim.Adam(trunk.parameters(), lr=args.lr, foreach=True)
    bs14 = build_deterministic_starts_flat(14)
    bs8 = build_deterministic_starts_flat(8)

    eye_dm = torch.zeros(d + 1, d + 1, device=DEV, dtype=F64)
    eye_dm[torch.arange(1, d + 1, device=DEV), torch.arange(1, d + 1, device=DEV)] = float(args.lambda0)
    theta64 = torch.zeros(E, d + 1, device=DEV, dtype=F64)
    w_worth = torch.zeros(E, d, device=DEV, dtype=F32)

    B_fix = args.replay_batch

    def _upd(bo, ba, br, bon, ban, r_sd, do_sd):
        z_c = trunk.feat(torch.cat([torch.asinh(bo), ba], dim=-1))
        z_n = trunk.feat(torch.cat([torch.asinh(bon), ban], dim=-1))
        r_hb, do_hb, zn_hb = trunk.heads(z_c)
        loss = (
            ((r_hb - br) / r_sd[:, None]).pow(2).mean()
            + ((do_hb - (bon - bo)) / do_sd[:, None, :]).pow(2).mean()
            + (zn_hb - z_n).pow(2).mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
        opt.step()

    def _pred_one(o1, a1):
        z = trunk.feat(torch.cat([torch.asinh(o1), a1], dim=-1))
        r_h, do_h, _ = trunk.heads(z)
        return r_h[:, 0], do_h[:, 0]

    def _reread(on_sub, an_sub, w_in):
        return solve_best_action_fast(on_sub, an_sub, trunk, w_in, 8, 5, bs8)[0]

    upd_fn = torch.compile(_upd, mode="default") if args.compile else _upd
    pred_fn = torch.compile(_pred_one, mode="reduce-overhead") if args.compile else _pred_one
    reread_fn = torch.compile(_reread, mode="default") if args.compile else _reread

    # Causal running target stats (identical to live agent!) + causal running residual variances & log-likelihoods!
    r_m1 = torch.zeros(E, device=DEV, dtype=F64); r_m2 = torch.ones(E, device=DEV, dtype=F64)
    do_m1 = torch.zeros(E, 17, device=DEV, dtype=F64); do_m2 = torch.ones(E, 17, device=DEV, dtype=F64)

    # Strictly causal pre-update residual variance & cumulative log-likelihood per start
    res_r_sq = torch.ones(E, device=DEV, dtype=F64)
    res_do_sq = torch.ones(E, 17, device=DEV, dtype=F64)
    cum_logw_18 = torch.zeros(E, device=DEV, dtype=F64)
    cum_logw_pay = torch.zeros(E, device=DEV, dtype=F64)

    ckpts = {5000, 10000, 20000}
    saved_scores = {}

    # Warm up compiled pred_fn
    with torch.no_grad():
        _ = pred_fn(O_e[:, 0:1], A_e[:, 0:1])
        if args.arm == "b_now":
            _ = reread_fn(ON_e[:, :128], AN_e[:, :128], w_worth)
    torch.cuda.synchronize()
    print(f"START CARRIED ({args.arm}, L={L} lives x M={M} starts = {E} trunks, rows={args.rows_path})", flush=True)

    for t in range(20000):
        # 1. Strictly causal pre-update one-step forecast on row t
        with torch.no_grad():
            rh_t, doh_t = pred_fn(O_e[:, t:t + 1], A_e[:, t:t + 1])
            er = (rh_t.to(F64) - R_e[:, t].to(F64)) ** 2
            edo = (doh_t.to(F64) - (ON_e[:, t] - O_e[:, t]).to(F64)) ** 2
            if t >= 20:
                vr = (res_r_sq / t).clamp(min=1e-6)
                vdo = (res_do_sq / t).clamp(min=1e-6)
                nll_r = 0.5 * (torch.log(vr) + er / vr)
                nll_do = 0.5 * (torch.log(vdo) + edo / vdo).sum(dim=-1)
                cum_logw_pay -= nll_r
                cum_logw_18 -= (nll_r + nll_do)
            res_r_sq += er
            res_do_sq += edo

        n_stored = t + 1
        rt64 = R_e[:, t].to(F64); dot64 = (ON_e[:, t] - O_e[:, t]).to(F64)
        r_m1 += rt64; r_m2 += rt64 ** 2
        do_m1 += dot64; do_m2 += dot64 ** 2
        r_sd = (r_m2 / n_stored - (r_m1 / n_stored) ** 2).clamp(min=1e-4).sqrt().to(F32)
        do_sd = (do_m2 / n_stored - (do_m1 / n_stored) ** 2).clamp(min=1e-4).sqrt().to(F32)

        # 2. Exact live-agent trunk update step on [0, t]
        if n_stored <= B_fix:
            b_idx = torch.arange(B_fix, device=DEV) % n_stored
        else:
            b_idx = torch.linspace(0, n_stored - 1, B_fix, device=DEV).long()
            stride = max(1, (n_stored - 1) // (B_fix - 1))
            b_idx[:-1] = (b_idx[:-1] + (t % stride)) % (n_stored - 1)
            b_idx[-1] = n_stored - 1
        ban_b = AN_e[:, b_idx] if args.arm == "b_now" else torch.zeros_like(A_e[:, b_idx])
        upd_fn(O_e[:, b_idx], A_e[:, b_idx], R_e[:, b_idx], ON_e[:, b_idx], ban_b, r_sd, do_sd)

        # 3. For b_now, keep rolling re-read + worth updated every solve_every (matches live b_now_direct!)
        if args.arm == "b_now" and n_stored >= 5 and ((t < 20) or (n_stored % args.solve_every == 0)):
            with torch.no_grad():
                if n_stored <= 128:
                    AN_e[:, :n_stored] = reread_fn(ON_e[:, :128], AN_e[:, :128], w_worth)[:, :n_stored]
                else:
                    r_new = torch.arange(n_stored - 64, n_stored, device=DEV)
                    r_old = (torch.arange(64, device=DEV) * 7 + (t * 64)) % (n_stored - 64)
                    rr_idx = torch.cat([r_old, r_new], dim=0)
                    AN_e[:, rr_idx] = reread_fn(ON_e[:, rr_idx], AN_e[:, rr_idx], w_worth)
                if n_stored % 100 == 0 or n_stored in ckpts:
                    theta64, _ = solve_worth_all_rows("b_now", trunk, O_e, A_e, R_e, ON_e, AN_e, valid_past, n_stored, args.lambda0, eye_dm, theta64)
                    w_worth = theta64[:, 1:].to(F32)

        # 4. Evaluate checkpoint T in {5000, 10000, 20000} on NEXT 1,000 lived rows [T, T+1000)!
        if n_stored in ckpts:
            with torch.no_grad():
                theta64, _ = solve_worth_all_rows(args.arm, trunk, O_e, A_e, R_e, ON_e, AN_e, valid_past, n_stored, args.lambda0, eye_dm, theta64)
                w_worth = theta64[:, 1:].to(F32)
            saved_scores[n_stored] = evaluate_checkpoint(
                f"CARRIED {args.arm}", args.arm, n_stored, L, M, trunk, theta64,
                O_l, A_l, R_l, ON_l, AN_l, valid_past,
                cum_logw_18.view(L, M), cum_logw_pay.view(L, M),
                (res_r_sq / n_stored).view(L, M), (res_do_sq / n_stored).view(L, M, 17),
                bs14, bs8,
            )

    # Cross-checkpoint rank persistence across the SAME 8 carried starts!
    print(f"=== CROSS-CHECKPOINT RANK PERSISTENCE (CARRIED {args.arm}, L={L} lives x M={M} starts) ===", flush=True)
    for t_a, t_b in ((5000, 10000), (10000, 20000), (5000, 20000)):
        parts = []
        for k in ("pay", "do", "cl"):
            rs = np.array([spearman_np(saved_scores[t_a][k][l], saved_scores[t_b][k][l]) for l in range(L)])
            parts.append(f"{k}={rs.mean():+.3f}±{rs.std(ddof=1)/math.sqrt(L):.3f}")
        print(f"  {t_a:5d} -> {t_b:5d}: " + " | ".join(parts), flush=True)
    print(f"DONE CARRIED {args.arm} in {time.perf_counter()-t0:.1f}s", flush=True)


def run_fresh(args: Args):
    """Fresh batch 8-start fits trained from scratch on [0, T) for each T in {5000, 10000, 20000}."""
    t0 = time.perf_counter()
    dat = np.load(args.rows_path)
    O_l = torch.as_tensor(dat["O"], device=DEV, dtype=F32)
    A_l = torch.as_tensor(dat["A"], device=DEV, dtype=F32)
    R_l = torch.as_tensor(dat["R"], device=DEV, dtype=F32)
    ON_l = torch.as_tensor(dat["ON"], device=DEV, dtype=F32)
    AN_l = torch.as_tensor(dat["AN"], device=DEV, dtype=F32)
    valid_past = torch.as_tensor(dat["valid_past"], device=DEV, dtype=torch.bool)
    L, N_tot, _ = O_l.shape
    M = args.num_starts; E = L * M; d = args.d_trunk

    O_e = O_l[:, None].expand(L, M, N_tot, 17).reshape(E, N_tot, 17)
    A_e = A_l[:, None].expand(L, M, N_tot, 6).reshape(E, N_tot, 6)
    R_e = R_l[:, None].expand(L, M, N_tot).reshape(E, N_tot)
    ON_e = ON_l[:, None].expand(L, M, N_tot, 17).reshape(E, N_tot, 17)
    AN_e = AN_l[:, None].expand(L, M, N_tot, 6).reshape(E, N_tot, 6)

    bs14 = build_deterministic_starts_flat(14)
    bs8 = build_deterministic_starts_flat(8)
    eye_dm = torch.zeros(d + 1, d + 1, device=DEV, dtype=F64)
    eye_dm[torch.arange(1, d + 1, device=DEV), torch.arange(1, d + 1, device=DEV)] = float(args.lambda0)

    print(f"START FRESH ({args.arm}, L={L} lives x M={M} starts = {E} trunks, rows={args.rows_path})", flush=True)
    for T in (5000, 10000, 20000):
        tc = time.perf_counter()
        trunk = make_multi_start_trunk(L, M, d, args.base_seed + T // 100)
        opt = torch.optim.Adam(trunk.parameters(), lr=args.lr, foreach=True)

        # Training-set standardization strictly from [0, T)
        r_sd = R_e[:, :T].std(dim=1).clamp(min=1e-4)
        do_sd = (ON_e[:, :T] - O_e[:, :T]).std(dim=1).clamp(min=1e-4)
        gen = torch.Generator(device=DEV).manual_seed(args.base_seed + T)

        def _upd_f(bo, ba, br, bon, ban):
            z_c = trunk.feat(torch.cat([torch.asinh(bo), ba], dim=-1))
            z_n = trunk.feat(torch.cat([torch.asinh(bon), ban], dim=-1))
            r_hb, do_hb, zn_hb = trunk.heads(z_c)
            loss = (
                ((r_hb - br) / r_sd[:, None]).pow(2).mean()
                + ((do_hb - (bon - bo)) / do_sd[:, None, :]).pow(2).mean()
                + (zn_hb - z_n).pow(2).mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
            opt.step()

        def _reread_f(on_sub, an_sub, w_in):
            return solve_best_action_fast(on_sub, an_sub, trunk, w_in, 8, 5, bs8)[0]

        upd_fn = torch.compile(_upd_f, mode="default") if args.compile else _upd_f
        reread_fn = _reread_f

        # 3,000 Adam steps (batch 128) on [0, T)
        for _ in range(3000):
            idx = torch.randint(0, T, (128,), device=DEV, generator=gen)
            ban_b = AN_e[:, idx] if args.arm == "b_now" else torch.zeros_like(A_e[:, idx])
            upd_fn(O_e[:, idx], A_e[:, idx], R_e[:, idx], ON_e[:, idx], ban_b)

        # Solve (131) on [0, T) (for b_now, 4 exact PI sweeps so each start converges to its own present way!)
        with torch.no_grad():
            th0 = torch.zeros(E, d + 1, device=DEV, dtype=F64)
            theta64, _ = solve_worth_all_rows(
                args.arm, trunk, O_e, A_e, R_e, ON_e, AN_e, valid_past, T, args.lambda0, eye_dm, th0,
                n_pi=(4 if args.arm == "b_now" else 0), reread_fn=reread_fn,
            )
            # In-sample [0, T) residual variances per start for exact zero-free-param Gaussian NLL on [T, T+1000)
            sr_sq = torch.zeros(E, device=DEV, dtype=F64)
            sdo_sq = torch.zeros(E, 17, device=DEV, dtype=F64)
            for s0 in range(0, T, 2048):
                s1 = min(T, s0 + 2048)
                zc = trunk.feat(torch.cat([torch.asinh(O_e[:, s0:s1]), A_e[:, s0:s1]], dim=-1))
                rh, doh, _ = trunk.heads(zc)
                sr_sq += ((rh.to(F64) - R_e[:, s0:s1].to(F64)) ** 2).sum(dim=1)
                sdo_sq += ((doh.to(F64) - (ON_e[:, s0:s1] - O_e[:, s0:s1]).to(F64)) ** 2).sum(dim=1)
            vr_tr = (sr_sq / T).view(L, M).clamp(min=1e-6)
            vdo_tr = (sdo_sq / T).view(L, M, 17).clamp(min=1e-6)
            z0 = torch.zeros(L, M, device=DEV, dtype=F64)

        evaluate_checkpoint(
            f"FRESH {args.arm} ({time.perf_counter()-tc:.1f}s)", args.arm, T, L, M, trunk, theta64,
            O_l, A_l, R_l, ON_l, AN_l, valid_past, z0, z0, vr_tr, vdo_tr, bs14, bs8,
        )
    print(f"DONE FRESH {args.arm} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False, cpu_threads=1)
    args = tyro.cli(Args)
    if args.mode == "carried":
        run_carried(args)
    elif args.mode == "fresh":
        run_fresh(args)
    else:
        raise ValueError(args.mode)
