"""How far does the trace of an act's free noise eps_t last in s_j? (Lead 7b7b2870 & Astra identity).
Pre-registered in /var/tmp/oab/neon/reply_7b7b_prereg.md. Saved rows only; zero simulator calls.

Uses BIT-EXACT pre-clip Gaussian noise z_t ~ N(0, I_6) (eps_t = 0.1 * z_t, verified <2.3e-6 on all 33/33 lives).
Strictly within-life 5-fold whole-episode CV (ep % 5 == f) so shared seed=1 z_t across twin lives never leaks,
plus chronological 70/30 episode split check on settled gaits.

Measures:
  1. Held-out R^2(L) of predicting z_t from (s_t, s_{t+L}) at lags L in {1,2,4,8,16,32,64,128,256,512,800},
     against s_t-alone control and B=20 episode-permuted z_t nulls (95% noise floor R^2_null95):
       - Ridge (closed-form inner-val lam + shrinkage)
       - MLP (2x128 LN+SiLU, 5 folds batched on GPU, inner-val early stopping + shrinkage)
       - Posture_only (Trap 2: [s_t, cos(th_j), sin(th_j), 1_{cos(th_j)<0}] ONLY — zero joints/vels at j!)
     Across 4 strictly causal regimes:
       - level_run      (9 canonical level settings, ep 20..99, cos>=0.5 & vx>=1.5)
       - back_crawl     (4 on_back settings [8 lives], ep 20..99, cos<0)
       - clumsy_upright (cos>=0.5 & vx<1.0; stuck 4 settings ep 0..99 AND mixed-flip 6 lives / 5 settings)
       - falls_tilted   (cos in [-0.5,0.5] or |om|>=4 & cos>=-0.3; stuck 4 settings AND mixed-flip 5 settings)
  2. Effective reach: L_half, L_noise, N_eff_var = 1 + sum_{L=1}^{999} R^2_+(L) (vs 50.25 for gamma=.99),
     N_eff_amp = 1 + sum_{L=1}^{999} sqrt(R^2_+(L)) (vs 100 for gamma=.99), and tail share at L >= 64 (Trap 1).
  3. Consequence on held-out episodes with real pay delta_j = r_j - r_bar_train:
       G_unit1(t) = z_t * sum_{j=t}^{999} delta_j
       G_gam99(t) = z_t * sum_{j=t}^{999} 0.99^{j-t} delta_j
       G_trace(t) = z_t * delta_t + sum_{j=t+1}^{999} w_hat(s_t, s_j, j-t) * delta_j
     Compares per-turn RMS spread S, unconditioned mean ||E[G]||, state-projected gradient U = E[G x [1,s_n]]
     (split-half cosine across held-out episodes + regression slope & cosine on U_unit1 & U_gam99),
     and per-lag identity E[w_hat_{t,t+L} delta_{t+L}] vs E[z_t delta_{t+L}].
     Note (Trap 3): cross-episode trace can only be carried by memory/weights and is not measured here.

Mandatory synthetic unit tests (run before loading real lives):
  UT1: Analytical AR(1) Markov chain -> exact R^2(L), s_t-alone ~0, E[G_trace]==E[G_unit1] with lower spread.
  UT2: Trap 2 fast-mixing joints + permanent binary flip -> Posture_only stays positive at L=512 while joints vanish.
"""
import glob
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, DEV, short_life_name, config_group, classify_life_end
from check_v5_rng_replay import replay_act_noise
from twin_gradient_signal import verify_noise_on_checkpoints

LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 800)
LAG_BINS = (
    (1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 8), (9, 12), (13, 16),
    (17, 24), (25, 32), (33, 64), (65, 128), (129, 256), (257, 512), (513, 999),
)
LAM_GRID = (1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e12)
MIXED_FLIP_NAMES = ("w3_w32_g1_n1", "w3_w32_g997_n0", "w3_w32_g997_n1", "w3_w8_g1_n3", "v5_noise", "w5_carry1_n1")


# =============================================================================
# BATCHED 5-FOLD GPU MODELS (RIDGE + MLP)
# =============================================================================
class BatchedLinear(nn.Module):
    def __init__(self, K: int, d_in: int, d_out: int, zero_init: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(K, d_in, d_out))
        self.bias = nn.Parameter(torch.zeros(K, 1, d_out))
        if zero_init:
            nn.init.zeros_(self.weight)
        else:
            for k in range(K):
                w = torch.empty(d_out, d_in)
                nn.init.orthogonal_(w, gain=math.sqrt(2.0))
                self.weight.data[k] = w.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight) + self.bias


class BatchedLN(nn.Module):
    def __init__(self, K: int, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(K, 1, d))
        self.bias = nn.Parameter(torch.zeros(K, 1, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.mean(dim=-1, keepdim=True)
        v = x.var(dim=-1, unbiased=False, keepdim=True)
        return (x - m) / torch.sqrt(v + 1e-5) * self.weight + self.bias


class BatchedMLP(nn.Module):
    def __init__(self, K: int, d_in: int, width: int, d_out: int):
        super().__init__()
        self.l1, self.n1 = BatchedLinear(K, d_in, width), BatchedLN(K, width)
        self.l2, self.n2 = BatchedLinear(K, width, width), BatchedLN(K, width)
        self.out = BatchedLinear(K, width, d_out, zero_init=True)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.n1(self.l1(x)))
        h = self.act(self.n2(self.l2(h)))
        return self.out(h)


def build_pair_features(S_t: np.ndarray, S_j: np.ndarray | None, mode: str, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """mode: 'st_only', 'full', 'posture_only'."""
    st_n = np.clip((S_t - mu) / sd, -10.0, 10.0).astype(np.float32)
    if mode == "st_only":
        return st_n
    th_j = S_j[:, 1]
    post_j = np.stack([np.cos(th_j), np.sin(th_j), (np.cos(th_j) < 0.0).astype(np.float32)], axis=1).astype(np.float32)
    if mode == "posture_only":
        return np.concatenate([st_n, post_j], axis=1)
    sj_n = np.clip((S_j - mu) / sd, -10.0, 10.0).astype(np.float32)
    return np.concatenate([st_n, sj_n, sj_n - st_n, post_j], axis=1)


def r2_score_6d(Z_true: np.ndarray, Z_pred: np.ndarray) -> float:
    """Mean R^2 across action coords (denom = sample var of Z_true per coord)."""
    mse = np.mean((Z_true - Z_pred) ** 2, axis=0)
    var = np.maximum(np.var(Z_true, axis=0), 1e-8)
    return float(np.mean(1.0 - mse / var))


@torch.no_grad()
def fit_eval_ridge_5fold(
    ep_ids: np.ndarray, S_t: np.ndarray, S_j: np.ndarray | None, Z: np.ndarray,
    mode: str, n_perm: int = 20, seed: int = 0, chrono: bool = False,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact closed-form Ridge with 5-fold whole-episode CV (or chronological 70/30 split) + inner-val lam selection
    + B episode-permuted z nulls (exact finite-sample null, reusing eigendecomposition!).
    Returns (r2_oos, Z_oof_pred, null_r2s)."""
    N, D_z = Z.shape
    uniq_eps = np.unique(ep_ids)
    if len(uniq_eps) < 5 or N < 200:
        return float("nan"), np.zeros_like(Z), np.full(n_perm, float("nan"))

    # Pre-build episode permutations (permute episode identities so state autocorrelation stays intact!)
    rng = np.random.default_rng(seed)
    # Group Z by episode index (for fast per-episode Z permutation when episodes have equal/variable lengths:
    # permute whole-episode Z blocks by cyclically/randomly assigning another episode's Z slice of same/wrapped len!)
    ep_to_idx = {int(e): np.nonzero(ep_ids == e)[0] for e in uniq_eps}
    Z_perms = []
    for _ in range(n_perm):
        perm_eps = rng.permutation(uniq_eps)
        Zp = np.empty_like(Z)
        for e_dst, e_src in zip(uniq_eps, perm_eps):
            id_d = ep_to_idx[int(e_dst)]
            id_s = ep_to_idx[int(e_src)]
            if len(id_s) >= len(id_d):
                Zp[id_d] = Z[id_s[: len(id_d)]]
            else:
                rep = np.resize(id_s, len(id_d))
                Zp[id_d] = Z[rep]
        Z_perms.append(Zp)

    oof = np.zeros_like(Z, dtype=np.float32)
    oof_perms = [np.zeros_like(Z, dtype=np.float32) for _ in range(n_perm)]
    test_mask_all = np.zeros(N, dtype=bool)

    if chrono:
        n_e = len(uniq_eps)
        e_tr_end = int(0.55 * n_e); e_va_end = int(0.75 * n_e)
        splits = [(set(uniq_eps[:e_tr_end]), set(uniq_eps[e_tr_end:e_va_end]), set(uniq_eps[e_va_end:]))]
    else:
        splits = []
        ep_mod = {int(e): i % 5 for i, e in enumerate(uniq_eps)}
        for f in range(5):
            te_e = {e for e, m in ep_mod.items() if m == f}
            va_e = {e for e, m in ep_mod.items() if m == (f + 1) % 5}
            tr_e = {e for e, m in ep_mod.items() if m not in (f, (f + 1) % 5)}
            splits.append((tr_e, va_e, te_e))

    for tr_e, va_e, te_e in splits:
        m_tr = np.isin(ep_ids, list(tr_e))
        m_va = np.isin(ep_ids, list(va_e))
        m_te = np.isin(ep_ids, list(te_e))
        if m_tr.sum() < 50 or m_va.sum() < 20 or m_te.sum() < 20:
            continue
        test_mask_all |= m_te
        mu = S_t[m_tr].mean(0); sd = np.maximum(S_t[m_tr].std(0), 1e-2)
        X_tr = build_pair_features(S_t[m_tr], S_j[m_tr] if S_j is not None else None, mode, mu, sd)
        X_va = build_pair_features(S_t[m_va], S_j[m_va] if S_j is not None else None, mode, mu, sd)
        X_te = build_pair_features(S_t[m_te], S_j[m_te] if S_j is not None else None, mode, mu, sd)
        # Add intercept column
        def add1(X):
            return torch.from_numpy(np.concatenate([X, np.ones((len(X), 1), np.float32)], 1)).to(DEV, dtype=torch.float64)
        Phi_tr, Phi_va, Phi_te = add1(X_tr), add1(X_va), add1(X_te)
        G = Phi_tr.T @ Phi_tr  # (D, D)
        evals, evecs = torch.linalg.eigh(G)
        evals = evals.clamp(min=0.0)
        # Solve real Z + all B permuted Zs in ONE batched projection!
        Z_all_tr = torch.from_numpy(np.concatenate([Z[m_tr]] + [zp[m_tr] for zp in Z_perms], axis=1)).to(DEV, dtype=torch.float64)
        Z_all_va = torch.from_numpy(np.concatenate([Z[m_va]] + [zp[m_va] for zp in Z_perms], axis=1)).to(DEV, dtype=torch.float64)
        Vt_XtZ = evecs.T @ (Phi_tr.T @ Z_all_tr)  # (D, (1+B)*D_z)
        Phi_va_V = Phi_va @ evecs
        Phi_te_V = Phi_te @ evecs

        n_series = 1 + n_perm
        best_mse = np.full(n_series, float("inf"))
        best_pred_te = [None] * n_series

        for lam in LAM_GRID:
            inv_d = 1.0 / (evals + lam)
            W_v = inv_d[:, None] * Vt_XtZ  # (D, (1+B)*D_z)
            P_va = Phi_va_V @ W_v          # (N_va, (1+B)*D_z)
            # Compute MSE per series
            diff2 = (P_va - Z_all_va).pow(2).reshape(len(X_va), n_series, D_z).mean(dim=(0, 2)).cpu().numpy()
            need_te = [s for s in range(n_series) if diff2[s] < best_mse[s]]
            if need_te:
                P_te = Phi_te_V @ W_v
                for s in need_te:
                    best_mse[s] = diff2[s]
                    c0, c1 = s * D_z, (s + 1) * D_z
                    # Inner-val linear shrinkage per coord
                    pv = P_va[:, c0:c1]; zv = Z_all_va[:, c0:c1]
                    c_sh = torch.clamp((pv * zv).sum(0) / ((pv * pv).sum(0) + 1e-12), 0.0, 1.0)
                    best_pred_te[s] = (P_te[:, c0:c1] * c_sh[None, :]).cpu().numpy().astype(np.float32)

        oof[m_te] = best_pred_te[0]
        for b in range(n_perm):
            oof_perms[b][m_te] = best_pred_te[1 + b]

    if test_mask_all.sum() < 50:
        return float("nan"), oof, np.full(n_perm, float("nan"))
    r2_real = r2_score_6d(Z[test_mask_all], oof[test_mask_all])
    r2_nulls = np.array([r2_score_6d(Z_perms[b][test_mask_all], oof_perms[b][test_mask_all]) for b in range(n_perm)])
    return r2_real, oof, r2_nulls


def fit_eval_mlp_5fold(
    ep_ids: np.ndarray, S_t: np.ndarray, S_j: np.ndarray | None, Z: np.ndarray,
    mode: str, steps: int = 350, width: int = 128, batch_size: int = 512, seed: int = 1,
) -> tuple[float, np.ndarray]:
    """5-fold whole-episode CV MLP (all 5 folds trained in parallel on GPU!) with inner-val early stopping + shrinkage."""
    N, D_z = Z.shape
    uniq_eps = np.unique(ep_ids)
    if len(uniq_eps) < 5 or N < 200:
        return float("nan"), np.zeros_like(Z)

    ep_mod = {int(e): i % 5 for i, e in enumerate(uniq_eps)}
    K = 5
    X_tr_l, Z_tr_l, X_va_l, Z_va_l, X_te_l, idx_te_l = [], [], [], [], [], []
    for f in range(K):
        te_e = [e for e, m in ep_mod.items() if m == f]
        va_e = [e for e, m in ep_mod.items() if m == (f + 1) % 5]
        tr_e = [e for e, m in ep_mod.items() if m not in (f, (f + 1) % 5)]
        m_tr = np.isin(ep_ids, tr_e); m_va = np.isin(ep_ids, va_e); m_te = np.isin(ep_ids, te_e)
        if m_tr.sum() < 50 or m_va.sum() < 20 or m_te.sum() < 20:
            return float("nan"), np.zeros_like(Z)
        mu = S_t[m_tr].mean(0); sd = np.maximum(S_t[m_tr].std(0), 1e-2)
        X_tr_l.append(torch.from_numpy(build_pair_features(S_t[m_tr], S_j[m_tr] if S_j is not None else None, mode, mu, sd)).to(DEV))
        Z_tr_l.append(torch.from_numpy(Z[m_tr].astype(np.float32)).to(DEV))
        X_va_l.append(torch.from_numpy(build_pair_features(S_t[m_va], S_j[m_va] if S_j is not None else None, mode, mu, sd)).to(DEV))
        Z_va_l.append(torch.from_numpy(Z[m_va].astype(np.float32)).to(DEV))
        X_te_l.append(torch.from_numpy(build_pair_features(S_t[m_te], S_j[m_te] if S_j is not None else None, mode, mu, sd)).to(DEV))
        idx_te_l.append(np.nonzero(m_te)[0])

    d_in = X_tr_l[0].shape[1]
    torch.manual_seed(seed)
    net = BatchedMLP(K, d_in, width, D_z).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    # Pad training sets to equal length for zero-overhead batched GPU indexing
    n_tr_list = [len(x) for x in X_tr_l]
    B = min(batch_size, min(n_tr_list))
    gen = torch.Generator(device=DEV).manual_seed(seed + 77)

    best_va_mse = [float("inf")] * K
    best_te_pred = [None] * K
    eval_every = 50

    for st in range(1, steps + 1):
        idxs = [torch.randint(0, n_tr_list[f], (B,), device=DEV, generator=gen) for f in range(K)]
        xb = torch.stack([X_tr_l[f][idxs[f]] for f in range(K)], dim=0)
        zb = torch.stack([Z_tr_l[f][idxs[f]] for f in range(K)], dim=0)
        pred = net(xb)
        loss = (pred - zb).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0 * math.sqrt(K))
        opt.step()
        sched.step()

        if st % eval_every == 0 or st == steps:
            net.eval()
            with torch.no_grad():
                for f in range(K):
                    # Eval fold f using weights of member f directly
                    pv = eval_member(net, f, X_va_l[f])
                    zv = Z_va_l[f]
                    c_sh = torch.clamp((pv * zv).sum(0) / ((pv * pv).sum(0) + 1e-12), 0.0, 1.0)
                    mse_v = float(((pv * c_sh[None, :] - zv) ** 2).mean().item())
                    if mse_v < best_va_mse[f]:
                        best_va_mse[f] = mse_v
                        pt = eval_member(net, f, X_te_l[f]) * c_sh[None, :]
                        best_te_pred[f] = pt.cpu().numpy().astype(np.float32)
            net.train()

    oof = np.zeros_like(Z, dtype=np.float32)
    for f in range(K):
        oof[idx_te_l[f]] = best_te_pred[f]
    return r2_score_6d(Z, oof), oof


@torch.no_grad()
def eval_member(net: BatchedMLP, f: int, x: torch.Tensor, blk: int = 16384) -> torch.Tensor:
    """Evaluate member f of a BatchedMLP on (N, d_in) -> (N, d_out)."""
    outs = []
    w1, b1 = net.l1.weight[f], net.l1.bias[f, 0]
    g1, bt1 = net.n1.weight[f, 0], net.n1.bias[f, 0]
    w2, b2 = net.l2.weight[f], net.l2.bias[f, 0]
    g2, bt2 = net.n2.weight[f, 0], net.n2.bias[f, 0]
    wo, bo = net.out.weight[f], net.out.bias[f, 0]
    for i0 in range(0, len(x), blk):
        h = x[i0 : i0 + blk] @ w1 + b1
        h = (h - h.mean(-1, keepdim=True)) / torch.sqrt(h.var(-1, unbiased=False, keepdim=True) + 1e-5) * g1 + bt1
        h = torch.nn.functional.silu(h)
        h = h @ w2 + b2
        h = (h - h.mean(-1, keepdim=True)) / torch.sqrt(h.var(-1, unbiased=False, keepdim=True) + 1e-5) * g2 + bt2
        h = torch.nn.functional.silu(h)
        outs.append(h @ wo + bo)
    return torch.cat(outs, dim=0)


# =============================================================================
# FULL-EPISODE CONSEQUENCE: LAG-CONDITIONED MLP (5 FOLDS) -> G_trace vs G_gam99 vs G_unit1
# =============================================================================
def run_consequence_5fold(
    S_ep: np.ndarray, Z_ep: np.ndarray, R_ep: np.ndarray, reg_mask_ep: np.ndarray,
    ep_list: np.ndarray, seed: int = 7, max_eval_t_per_ep: int = 200,
) -> dict:
    """Trains a lag-conditioned MLP w_hat(s_t, s_j, log(1+L), L/1000) in 5-fold whole-episode CV with
    per-log-bin inner-val shrinkage, then evaluates on held-out episodes:
      G_unit1(t) = z_t * sum_{j=t}^{T-1} delta_j
      G_gam99(t) = z_t * sum_{j=t}^{T-1} 0.99^{j-t} delta_j
      G_trace(t) = z_t * delta_t + sum_{j=t+1}^{T-1} w_hat(s_t, s_j, j-t) * delta_j
    where delta_j = r_j - r_bar_train (scalar mean level from training episodes only!)."""
    E_tot, T, D_s = S_ep.shape
    D_z = Z_ep.shape[2]
    uniq_eps = np.asarray(ep_list, dtype=np.int64)
    if len(uniq_eps) < 5:
        return dict(ok=False)

    ep_mod = {int(e): i % 5 for i, e in enumerate(uniq_eps)}
    K = 5
    # Precompute per-fold training/val episode pools (turns where reg_mask_ep[e, t] is True and t < T-1)
    tr_eps_f, va_eps_f, te_eps_f = [], [], []
    mu_f, sd_f, rbar_f = [], [], []
    S_n_all = {}

    for f in range(K):
        te_e = [int(e) for e, m in ep_mod.items() if m == f]
        va_e = [int(e) for e, m in ep_mod.items() if m == (f + 1) % 5]
        tr_e = [int(e) for e, m in ep_mod.items() if m not in (f, (f + 1) % 5)]
        tr_eps_f.append(tr_e); va_eps_f.append(va_e); te_eps_f.append(te_e)
        S_tr_flat = S_ep[tr_e].reshape(-1, D_s)
        mu = S_tr_flat.mean(0).astype(np.float32); sd = np.maximum(S_tr_flat.std(0), 1e-2).astype(np.float32)
        mu_f.append(mu); sd_f.append(sd)
        rbar_f.append(float(R_ep[tr_e].mean()))
        S_n_all[f] = torch.from_numpy(np.clip((S_ep - mu[None, None, :]) / sd[None, None, :], -10.0, 10.0).astype(np.float32)).to(DEV)

    # Precompute posture features (E_tot, T, 3) on GPU
    th_all = S_ep[:, :, 1]
    POST_all = torch.from_numpy(
        np.stack([np.cos(th_all), np.sin(th_all), (np.cos(th_all) < 0.0).astype(np.float32)], axis=2).astype(np.float32)
    ).to(DEV)
    Z_all_gpu = torch.from_numpy(Z_ep.astype(np.float32)).to(DEV)

    # Build flat lists of valid in-regime (e, t) indices per fold for fast GPU sampling
    tr_et_gpu, va_et_gpu = [], []
    for f in range(K):
        e_l, t_l = [], []
        for e in tr_eps_f[f]:
            ts = np.nonzero(reg_mask_ep[e, : T - 1])[0]
            if len(ts) > 0:
                e_l.append(np.full(len(ts), e, dtype=np.int64)); t_l.append(ts)
        if not e_l:
            return dict(ok=False)
        tr_et_gpu.append((torch.from_numpy(np.concatenate(e_l)).to(DEV), torch.from_numpy(np.concatenate(t_l)).to(DEV)))
        ev_l, tv_l = [], []
        for e in va_eps_f[f]:
            ts = np.nonzero(reg_mask_ep[e, : T - 1])[0]
            if len(ts) > 0:
                ev_l.append(np.full(len(ts), e, dtype=np.int64)); tv_l.append(ts)
        if not ev_l:
            return dict(ok=False)
        va_et_gpu.append((torch.from_numpy(np.concatenate(ev_l)).to(DEV), torch.from_numpy(np.concatenate(tv_l)).to(DEV)))

    d_in = 3 * D_s + 3 + 1  # [s_t, s_j, s_j-s_t, post_j(3), frac_in_bin]
    gen = torch.Generator(device=DEV).manual_seed(seed + 19)

    def make_bin_feats(f: int, e_idx: torch.Tensor, t_idx: torch.Tensor, L_idx: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
        j_idx = t_idx + L_idx
        st = S_n_all[f][e_idx, t_idx]
        sj = S_n_all[f][e_idx, j_idx]
        pj = POST_all[e_idx, j_idx]
        denom = float(max(hi - lo, 1))
        f_rel = ((L_idx.float() - float(lo)) / denom).unsqueeze(1)
        return torch.cat([st, sj, sj - st, pj, f_rel], dim=1)

    # Train Ridge + nonlinear MLP_resid per active log-lag bin (zero cross-lag interference, zero MLP overfit at long lags!)
    active_bins = [(b, lo, min(hi, T - 1)) for b, (lo, hi) in enumerate(LAG_BINS) if lo <= T - 1]
    bin_models = {}  # b -> (W_ridge [K, d_in+1, D_z], net_resid, c_mlp [K, D_z], lo, hi)
    B = 512

    for b, lo, hi in active_bins:
        tr_b, va_b = [], []
        ok_bin = True
        for f in range(K):
            et_e, et_t = tr_et_gpu[f]
            mk = (T - 1 - et_t) >= lo
            ve, vt = va_et_gpu[f]
            mkv = (T - 1 - vt) >= lo
            if mk.sum() < 40 or mkv.sum() < 20:
                ok_bin = False; break
            tr_b.append((et_e[mk], et_t[mk]))
            va_b.append((ve[mkv], vt[mkv]))
        if not ok_bin:
            continue

        # 1. Exact closed-form Ridge on up to 24,000 sampled pairs per fold in this bin (fast & optimal at weak long lags!)
        W_ridge_f = torch.zeros((K, d_in + 1, D_z), device=DEV, dtype=torch.float32)
        va_X, va_Z, va_Pr = [], [], []
        for f in range(K):
            et_e, et_t = tr_b[f]
            n_tr_s = min(24000, len(et_e) * (hi - lo + 1))
            pi_t = torch.randint(0, len(et_e), (n_tr_s,), device=DEV, generator=gen)
            eb_t, tb_t = et_e[pi_t], et_t[pi_t]
            hi_t = torch.minimum(torch.full_like(tb_t, hi), T - 1 - tb_t)
            Lb_t = lo + (torch.rand(n_tr_s, device=DEV, generator=gen) * (hi_t - lo + 1).float()).long()
            Lb_t = torch.minimum(Lb_t, hi_t)
            X_tr_r = make_bin_feats(f, eb_t, tb_t, Lb_t, lo, hi)
            Z_tr_r = Z_all_gpu[eb_t, tb_t]

            ve, vt = va_b[f]
            n_va_s = min(8000, len(ve) * (hi - lo + 1))
            pi_v = torch.randint(0, len(ve), (n_va_s,), device=DEV, generator=gen)
            eb_v, tb_v = ve[pi_v], vt[pi_v]
            hi_v = torch.minimum(torch.full_like(tb_v, hi), T - 1 - tb_v)
            Lb_v = lo + (torch.rand(n_va_s, device=DEV, generator=gen) * (hi_v - lo + 1).float()).long()
            Lb_v = torch.minimum(Lb_v, hi_v)
            X_va_r = make_bin_feats(f, eb_v, tb_v, Lb_v, lo, hi)
            Z_va_r = Z_all_gpu[eb_v, tb_v]

            ones_t = torch.ones((len(X_tr_r), 1), device=DEV, dtype=torch.float64)
            ones_v = torch.ones((len(X_va_r), 1), device=DEV, dtype=torch.float64)
            Phi_tr = torch.cat([X_tr_r.double(), ones_t], dim=1)
            Phi_va = torch.cat([X_va_r.double(), ones_v], dim=1)
            G = Phi_tr.T @ Phi_tr
            evals, evecs = torch.linalg.eigh(G)
            evals = evals.clamp(min=0.0)
            Vt_XtZ = evecs.T @ (Phi_tr.T @ Z_tr_r.double())
            Phi_va_V = Phi_va @ evecs
            Z_va_d = Z_va_r.double()

            best_mv = float("inf")
            best_W = torch.zeros((d_in + 1, D_z), device=DEV, dtype=torch.float64)
            best_pv = torch.zeros_like(Z_va_d)
            for lam in LAM_GRID:
                W_v = (1.0 / (evals + lam))[:, None] * Vt_XtZ
                pv = Phi_va_V @ W_v
                cs = torch.clamp((pv * Z_va_d).sum(0) / ((pv * pv).sum(0) + 1e-12), 0.0, 1.0)
                pv_s = pv * cs[None, :]
                mv = float(((pv_s - Z_va_d) ** 2).mean().item())
                if mv < best_mv:
                    best_mv = mv
                    best_W = (evecs @ W_v) * cs[None, :]
                    best_pv = pv_s
            W_ridge_f[f] = best_W.float()
            va_X.append(X_va_r); va_Z.append(Z_va_r); va_Pr.append(best_pv.float())

        # 2. Nonlinear MLP residual on Z - Ridge_pred (with inner-val shrinkage so linear/noise bins keep c_mlp=0!)
        steps_b = 300 if lo <= 32 else 180
        torch.manual_seed(seed + 37 * b)
        net = BatchedMLP(K, d_in, width=128, d_out=D_z).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_b, eta_min=2e-4)

        best_mse = [float(((va_Pr[f] - va_Z[f]) ** 2).mean().item()) for f in range(K)]
        best_state = [None] * K
        best_c = [torch.zeros(D_z, device=DEV) for _ in range(K)]

        for st in range(1, steps_b + 1):
            xb_l, resb_l = [], []
            for f in range(K):
                et_e, et_t = tr_b[f]
                pick = torch.randint(0, len(et_e), (B,), device=DEV, generator=gen)
                eb, tb = et_e[pick], et_t[pick]
                hi_eff = torch.minimum(torch.full_like(tb, hi), T - 1 - tb)
                Lb = lo + (torch.rand(B, device=DEV, generator=gen) * (hi_eff - lo + 1).float()).long()
                Lb = torch.minimum(Lb, hi_eff)
                xf = make_bin_feats(f, eb, tb, Lb, lo, hi)
                pr = xf @ W_ridge_f[f, :-1] + W_ridge_f[f, -1:]
                xb_l.append(xf)
                resb_l.append(Z_all_gpu[eb, tb] - pr)
            pred = net(torch.stack(xb_l, dim=0))
            resb = torch.stack(resb_l, dim=0)
            loss = (pred - resb).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0 * math.sqrt(K))
            opt.step()
            sched.step()

            if st % 60 == 0 or st == steps_b:
                net.eval()
                with torch.no_grad():
                    for f in range(K):
                        pv = eval_member(net, f, va_X[f])
                        res_v = va_Z[f] - va_Pr[f]
                        cs = torch.clamp((pv * res_v).sum(0) / ((pv * pv).sum(0) + 1e-12), 0.0, 1.0)
                        mv = float(((va_Pr[f] + pv * cs[None, :] - va_Z[f]) ** 2).mean().item())
                        if mv < best_mse[f]:
                            best_mse[f] = mv
                            best_c[f] = cs.clone()
                            best_state[f] = {k: v[f].detach().clone() for k, v in net.state_dict().items()}
                net.train()

        net.eval()
        sd_cur = net.state_dict()
        c_mlp_f = torch.zeros((K, D_z), device=DEV, dtype=torch.float32)
        for f in range(K):
            if best_state[f] is not None:
                for k in sd_cur:
                    sd_cur[k][f].copy_(best_state[f][k])
                c_mlp_f[f] = best_c[f]
        bin_models[b] = (W_ridge_f, net, c_mlp_f, lo, hi)

    # Evaluate held-out episodes: exact sum over EVERY j = t+1..T-1 by bin!
    G_u1_list, G_g99_list, G_tr_list, G_tr_rdg_list = [], [], [], []
    St_eval_list, Ep_eval_list = [], []
    check_lags = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    lag_z_d = {L: [] for L in check_lags}
    lag_w_d = {L: [] for L in check_lags}
    lag_r2_num = {L: 0.0 for L in check_lags}
    lag_r2_den = {L: 0.0 for L in check_lags}

    rng_ev = np.random.default_rng(seed + 999)
    with torch.no_grad():
        for f in range(K):
            rbar = rbar_f[f]
            for e in te_eps_f[f]:
                ts_all = np.nonzero(reg_mask_ep[e, : T - 1])[0]
                if len(ts_all) == 0:
                    continue
                if len(ts_all) > max_eval_t_per_ep:
                    ts = np.sort(rng_ev.choice(ts_all, size=max_eval_t_per_ep, replace=False))
                else:
                    ts = ts_all
                delta = (R_ep[e].astype(np.float64) - rbar)
                delta_gpu = torch.from_numpy(delta.astype(np.float32)).to(DEV)
                cs_u1 = np.cumsum(delta[::-1])[::-1]
                g99_sum = np.zeros(T, dtype=np.float64)
                acc = 0.0
                for t_i in range(T - 1, -1, -1):
                    acc = delta[t_i] + 0.99 * acc
                    g99_sum[t_i] = acc

                z_ts = Z_ep[e, ts].astype(np.float64)
                G_u1_ep = z_ts * cs_u1[ts, None]
                G_g99_ep = z_ts * g99_sum[ts, None]

                M_ep = len(ts)
                sum_w_d = torch.zeros((M_ep, D_z), device=DEV, dtype=torch.float64)
                sum_wr_d = torch.zeros((M_ep, D_z), device=DEV, dtype=torch.float64)

                for b, (W_rdg_f, net_b, c_mlp_f, lo, hi) in bin_models.items():
                    Wr = W_rdg_f[f]
                    cm = c_mlp_f[f]
                    has_mlp = bool((cm > 0).any().item())
                    has_rdg = bool((Wr.abs().max() > 0).item())
                    if (not has_mlp) and (not has_rdg):
                        continue
                    t_rep, j_rep, m_rep = [], [], []
                    for m_i, t_val in enumerate(ts):
                        j0 = int(t_val) + lo
                        j1 = min(int(t_val) + hi + 1, T)
                        if j0 < j1:
                            t_rep.append(np.full(j1 - j0, int(t_val), dtype=np.int64))
                            j_rep.append(np.arange(j0, j1, dtype=np.int64))
                            m_rep.append(np.full(j1 - j0, m_i, dtype=np.int64))
                    if not t_rep:
                        continue
                    t_p = torch.from_numpy(np.concatenate(t_rep)).to(DEV)
                    j_p = torch.from_numpy(np.concatenate(j_rep)).to(DEV)
                    m_p = torch.from_numpy(np.concatenate(m_rep)).to(DEV)
                    L_p = j_p - t_p
                    e_p = torch.full_like(t_p, e)
                    BLK = 65536
                    for p0 in range(0, len(t_p), BLK):
                        p1 = min(len(t_p), p0 + BLK)
                        xf = make_bin_feats(f, e_p[p0:p1], t_p[p0:p1], L_p[p0:p1], lo, hi)
                        w_rdg = xf @ Wr[:-1] + Wr[-1:] if has_rdg else torch.zeros((p1 - p0, D_z), device=DEV)
                        w_tot = w_rdg + (eval_member(net_b, f, xf) * cm[None, :] if has_mlp else 0.0)
                        dj = delta_gpu[j_p[p0:p1]].unsqueeze(1)
                        sum_w_d.index_add_(0, m_p[p0:p1], (w_tot * dj).double())
                        sum_wr_d.index_add_(0, m_p[p0:p1], (w_rdg * dj).double())
                        Lp_sub = L_p[p0:p1]
                        for Lc in check_lags:
                            if lo <= Lc <= hi:
                                mk = (Lp_sub == Lc)
                                if mk.any():
                                    w_c = w_tot[mk].double(); d_c = dj[mk].double()
                                    z_c = Z_all_gpu[e, t_p[p0:p1][mk]].double()
                                    lag_z_d[Lc].append((z_c * d_c).cpu().numpy())
                                    lag_w_d[Lc].append((w_c * d_c).cpu().numpy())
                                    lag_r2_num[Lc] += float(((z_c - w_c) ** 2).sum().item())
                                    lag_r2_den[Lc] += float((z_c ** 2).sum().item())

                G_tr_ep = z_ts * delta[ts, None] + sum_w_d.cpu().numpy()
                G_tr_rdg_ep = z_ts * delta[ts, None] + sum_wr_d.cpu().numpy()

                G_u1_list.append(G_u1_ep); G_g99_list.append(G_g99_ep)
                G_tr_list.append(G_tr_ep); G_tr_rdg_list.append(G_tr_rdg_ep)
                St_eval_list.append(S_ep[e, ts])
                Ep_eval_list.append(np.full(M_ep, e, dtype=np.int64))

    G_u1 = np.concatenate(G_u1_list, 0); G_g99 = np.concatenate(G_g99_list, 0)
    G_tr = np.concatenate(G_tr_list, 0); G_tr_raw = np.concatenate(G_tr_rdg_list, 0)
    St_ev = np.concatenate(St_eval_list, 0); Ep_ev = np.concatenate(Ep_eval_list, 0)

    # Metrics: per-turn RMS spread S, unconditioned mean ||E[G]||, state-projected gradient U = E[G x phi(s)]
    def spread_S(G):
        return float(np.sqrt(np.mean((G - G.mean(0, keepdims=True)) ** 2)))

    mu_s = St_ev.mean(0); sd_s = np.maximum(St_ev.std(0), 1e-2)
    Phi = np.concatenate([np.ones((len(St_ev), 1)), np.clip((St_ev - mu_s) / sd_s, -10, 10)], axis=1)  # (N, 18)

    def split_half_cos(G):
        ue = np.unique(Ep_ev)
        h1 = np.isin(Ep_ev, ue[::2]); h2 = np.isin(Ep_ev, ue[1::2])
        U1 = (G[h1].T @ Phi[h1]) / max(h1.sum(), 1)
        U2 = (G[h2].T @ Phi[h2]) / max(h2.sum(), 1)
        n1, n2 = np.linalg.norm(U1), np.linalg.norm(U2)
        return float(np.sum(U1 * U2) / max(n1 * n2, 1e-12))

    U_u1 = (G_u1.T @ Phi) / len(G_u1)
    U_g99 = (G_g99.T @ Phi) / len(G_g99)
    U_tr = (G_tr.T @ Phi) / len(G_tr)
    def cos_slope(Ua, Ub):
        na, nb = np.linalg.norm(Ua), np.linalg.norm(Ub)
        cos = float(np.sum(Ua * Ub) / max(na * nb, 1e-12))
        slope = float(np.sum(Ua * Ub) / max(nb * nb, 1e-12))
        return cos, slope

    # Paired episode-level unconditioned mean diff
    ue = np.unique(Ep_ev)
    ep_diff = np.array([G_tr[Ep_ev == e].mean(0) - G_u1[Ep_ev == e].mean(0) for e in ue])
    se_diff = np.linalg.norm(ep_diff.std(0, ddof=1) / math.sqrt(len(ue)))
    m_u1, m_g99, m_tr = G_u1.mean(0), G_g99.mean(0), G_tr.mean(0)

    # Per-lag Astra check
    lag_check = {}
    for Lc in check_lags:
        if lag_z_d[Lc]:
            zd = np.concatenate(lag_z_d[Lc], 0); wd = np.concatenate(lag_w_d[Lc], 0)
            mz, mw = zd.mean(0), wd.mean(0)
            lag_check[Lc] = dict(
                sz=float(np.sqrt(np.mean((zd - mz)**2))), sw=float(np.sqrt(np.mean((wd - mw)**2))),
                nz=float(np.linalg.norm(mz)), nw=float(np.linalg.norm(mw)),
                cos_m=float(np.dot(mz, mw) / max(np.linalg.norm(mz) * np.linalg.norm(mw), 1e-12)),
                r2=1.0 - lag_r2_num[Lc] / max(lag_r2_den[Lc], 1e-12),
            )

    c_u1, sl_u1 = cos_slope(U_tr, U_u1)
    c_g99, sl_g99 = cos_slope(U_tr, U_g99)
    return dict(
        ok=True, n_eval=len(G_u1),
        S_u1=spread_S(G_u1), S_g99=spread_S(G_g99), S_tr=spread_S(G_tr), S_tr_raw=spread_S(G_tr_raw),
        mean_u1=float(np.linalg.norm(m_u1)), mean_g99=float(np.linalg.norm(m_g99)), mean_tr=float(np.linalg.norm(m_tr)),
        mean_diff=float(np.linalg.norm(m_tr - m_u1)), mean_diff_se=float(se_diff),
        sh_u1=split_half_cos(G_u1), sh_g99=split_half_cos(G_g99), sh_tr=split_half_cos(G_tr),
        cos_U_u1=c_u1, slope_U_u1=sl_u1, cos_U_g99=c_g99, slope_U_g99=sl_g99,
        lag_check=lag_check,
    )


# =============================================================================
# REACH INTEGRATION HELPER (LOG-LINEAR INTERPOLATION OVER L=1..999)
# =============================================================================
def integrate_reach(r2_by_lag: dict[int, float]) -> tuple[float, float, float, float]:
    """Piecewise log-linear interpolation of R^2_+(L) over L=1..999.
    Returns (N_eff_var = 1 + sum R^2_+, N_eff_amp = 1 + sum sqrt(R^2_+), tail64_var_share, tail64_amp_share)."""
    ls = np.array(sorted(r2_by_lag.keys()), dtype=np.float64)
    vals = np.array([max(0.0, float(r2_by_lag[int(L)])) if math.isfinite(r2_by_lag[int(L)]) else 0.0 for L in ls])
    L_all = np.arange(1, 1000, dtype=np.float64)
    # Extrapolate flat from 800..999 (conservative, usually ~0)
    r2_all = np.interp(np.log(L_all), np.log(ls), vals)
    n_var = 1.0 + float(r2_all.sum())
    n_amp = 1.0 + float(np.sqrt(r2_all).sum())
    t64_v = float(r2_all[63:].sum()) / n_var
    t64_a = float(np.sqrt(r2_all[63:]).sum()) / n_amp
    return n_var, n_amp, t64_v, t64_a


# =============================================================================
# MANDATORY SYNTHETIC UNIT TESTS (UT1: EXACT AR(1), UT2: TRAP 2 BINARY FLIP)
# =============================================================================
def run_unit_tests():
    print("================ UNIT TESTS (SYNTHETIC) ================", flush=True)
    rng = np.random.default_rng(2026)

    # UT1: Exact AR(1) Markov chain (E=80 eps, T=300, D_s=17, D_z=6)
    E1, T1, Ds, Dz = 80, 300, 17, 6
    rho, b, sw = 0.85, 1.0, 0.25
    S1 = np.zeros((E1, T1, Ds), dtype=np.float32)
    Z1 = rng.normal(0, 1.0, size=(E1, T1, Dz)).astype(np.float32)
    W1 = rng.normal(0, sw, size=(E1, T1, Ds)).astype(np.float32)
    for t in range(T1 - 1):
        S1[:, t + 1, :Dz] = rho * S1[:, t, :Dz] + b * Z1[:, t] + W1[:, t, :Dz]
        S1[:, t + 1, Dz:] = rho * S1[:, t, Dz:] + W1[:, t, Dz:]
    c_pay = np.array([1.0, -0.8, 0.6, -0.5, 0.4, -0.3], dtype=np.float32)
    R1 = (S1[:, :, :Dz] @ c_pay) + rng.normal(0, 1.0, size=(E1, T1)).astype(np.float32)

    # Exact theoretical R^2(L) = (b^2/(b^2+sw^2)) * rho^(2(L-1)) * (1-rho^2)/(1-rho^(2L))
    ep_ids_0 = np.repeat(np.arange(E1), T1)
    r2_st, _, null_st = fit_eval_ridge_5fold(ep_ids_0, S1.reshape(-1, Ds), None, Z1.reshape(-1, Dz), "st_only", n_perm=10, seed=1)
    assert abs(r2_st) < 0.01, f"UT1 s_t-alone failed: {r2_st}"
    max_err = 0.0
    for L in (1, 2, 4, 8, 16):
        th_r2 = (b**2 / (b**2 + sw**2)) * (rho ** (2 * (L - 1))) * (1 - rho**2) / (1 - rho ** (2 * L))
        ep_l = np.repeat(np.arange(E1), T1 - L)
        St_l = S1[:, : T1 - L].reshape(-1, Ds); Sj_l = S1[:, L:].reshape(-1, Ds); Z_l = Z1[:, : T1 - L].reshape(-1, Dz)
        r2_r, _, nulls = fit_eval_ridge_5fold(ep_l, St_l, Sj_l, Z_l, "full", n_perm=10, seed=L)
        r2_m, _ = fit_eval_mlp_5fold(ep_l, St_l, Sj_l, Z_l, "full", steps=250, seed=L)
        max_err = max(max_err, abs(r2_r - th_r2), abs(r2_m - th_r2))
    assert max_err < 0.035, f"UT1 AR(1) R^2 mismatch: max_err={max_err:.4f}"
    # Check Astra consequence: E[G_trace] == E[G_unit1] while S_trace << S_unit1!
    reg_m = np.ones((E1, T1), dtype=bool)
    cq = run_consequence_5fold(S1, Z1, R1, reg_m, np.arange(E1), seed=7, max_eval_t_per_ep=100)
    # Finite-horizon exact expected norm averaged over t in 0..T1-2
    rem_mean = float(np.mean([ (1.0 - rho**(T1 - 1 - t)) / (1.0 - rho) for t in range(T1 - 1) ]))
    true_norm = float(np.linalg.norm(c_pay * b * rem_mean))
    assert cq["S_tr"] < 0.35 * cq["S_u1"], f"UT1 spread cut failed: {cq['S_tr']} vs {cq['S_u1']}"
    assert abs(cq["mean_tr"] - true_norm) / true_norm < 0.15, f"UT1 mean preservation failed: {cq['mean_tr']:.2f} vs true {true_norm:.2f}"
    print(f"UT1 PASS: AR(1) s_t-alone={r2_st:+.4f}, max|R2-theory|={max_err:.4f}, "
          f"S_trace/S_u1={cq['S_tr']/cq['S_u1']:.2f}, ||E[G_tr]||={cq['mean_tr']:.2f} vs true={true_norm:.2f} (u1={cq['mean_u1']:.2f}).", flush=True)

    # UT2: Trap 2 planted permanent binary posture flip (theta=pi when flipped!) + fast-mixing joints (rho=0.5)
    E2, T2 = 50, 600
    S2 = np.zeros((E2, T2, Ds), dtype=np.float32)
    Z2 = rng.normal(0, 1.0, size=(E2, T2, Dz)).astype(np.float32)
    flipped = np.zeros(E2, dtype=bool)
    for t in range(T2 - 1):
        S2[:, t + 1, 2:8] = 0.5 * S2[:, t, 2:8] + 0.8 * Z2[:, t] + rng.normal(0, 0.3, size=(E2, 6)).astype(np.float32)
        if t == 5:
            flipped = (1.2 * Z2[:, t, 0] + rng.normal(0, 0.8, size=E2)) > 0.0
        S2[:, t + 1, 1] = np.where(flipped, math.pi, 0.0).astype(np.float32)  # pitch theta!
    # At t=5, check lag L=512: Posture_only must recover strong R^2 on Z2[:,5,0] while joints alone vanish!
    ep2 = np.arange(E2)
    # Replicate slight jittered window t=3..7 with flip at t=5? No, test exact t=5 across 150 episodes for clean 5-fold CV!
    E2b = 200
    S2b = np.zeros((E2b, T2, Ds), dtype=np.float32)
    Z2b = rng.normal(0, 1.0, size=(E2b, T2, Dz)).astype(np.float32)
    fl = (1.5 * Z2b[:, 5, 0] + rng.normal(0, 0.5, size=E2b)) > 0.0
    S2b[:, 6:, 1] = np.where(fl[:, None], math.pi, 0.0).astype(np.float32)
    for t in range(5, 520):
        S2b[:, t + 1, 2:8] = 0.5 * S2b[:, t, 2:8] + 0.8 * Z2b[:, t] + rng.normal(0, 0.3, size=(E2b, 6)).astype(np.float32)
    r2_post, _, n_post = fit_eval_ridge_5fold(np.arange(E2b), S2b[:, 5], S2b[:, 517], Z2b[:, 5, :1], "posture_only", n_perm=10, seed=2)
    r2_st2, _, _ = fit_eval_ridge_5fold(np.arange(E2b), S2b[:, 5], None, Z2b[:, 5, :1], "st_only", n_perm=10, seed=2)
    assert r2_post > 0.35 and abs(r2_st2) < 0.05, f"UT2 Trap-2 posture test failed: post={r2_post}, st={r2_st2}"
    print(f"UT2 PASS: Trap-2 permanent flip at L=512: Posture_only R2={r2_post:+.3f} (null95={np.percentile(n_post,95):+.3f}) vs s_t-alone={r2_st2:+.4f}.", flush=True)
    print("UNIT TESTS PASSED!\n", flush=True)


# =============================================================================
# EVALUATE ONE (LIFE, REGIME) TASK
# =============================================================================
def eval_life_regime(
    S_ep: np.ndarray, A_ep: np.ndarray, Z_ep: np.ndarray, R_ep: np.ndarray,
    reg_mask: np.ndarray, ep_list: np.ndarray, max_pairs: int = 24000, seed: int = 1,
    do_chrono: bool = False,
) -> dict:
    """Runs s_t-alone, all 11 lags (Ridge + B=20 null + MLP + Posture_only Ridge/MLP), reach integration,
    and full-episode consequence G_trace vs G_gam99 vs G_unit1."""
    T = S_ep.shape[1]
    rng = np.random.default_rng(seed)
    res = dict(lags={}, ok=True)

    # Check total in-regime turns and P(back at t+200) flip variance
    e_ok, t_ok = np.nonzero(reg_mask[ep_list, : T - 200])
    if len(e_ok) < 200:
        return dict(ok=False)
    real_e = ep_list[e_ok]
    p_bk200 = float((np.cos(S_ep[real_e, t_ok + 200, 1]) < 0.0).mean())
    clip_frac = float((np.abs(A_ep[real_e, t_ok]) >= 0.999).mean())
    res["n_turns"] = int(reg_mask[ep_list].sum())
    res["p_bk200"] = p_bk200
    res["clip_frac"] = clip_frac

    # Helper to sample up to max_pairs (e, t) pairs for lag L (strictly inside same episode: t + L < T!)
    def sample_lag(L: int):
        e_i, t_i = np.nonzero(reg_mask[ep_list, : T - L])
        if len(e_i) < 200:
            return None
        e_real = ep_list[e_i]
        if len(e_real) > max_pairs:
            sel = np.sort(rng.choice(len(e_real), size=max_pairs, replace=False))
            e_real, t_i = e_real[sel], t_i[sel]
        return e_real, S_ep[e_real, t_i], S_ep[e_real, t_i + L], Z_ep[e_real, t_i], A_ep[e_real, t_i]

    # 1. s_t-alone control (on L=1 turns)
    pack1 = sample_lag(1)
    if pack1 is None:
        return dict(ok=False)
    e1, St1, Sj1, Z1, A1 = pack1
    r2_st_r, _, null_st = fit_eval_ridge_5fold(e1, St1, None, Z1, "st_only", n_perm=20, seed=seed)
    r2_st_m, _ = fit_eval_mlp_5fold(e1, St1, None, Z1, "st_only", steps=250, seed=seed)
    res["st_ridge"] = r2_st_r; res["st_mlp"] = r2_st_m; res["st_null95"] = float(np.percentile(null_st, 95))

    # 2. Lag sweep L in LAGS
    r2_mlp_map, r2_ridge_map, r2_post_map = {}, {}, {}
    for L in LAGS:
        pack = pack1 if L == 1 else sample_lag(L)
        if pack is None:
            res["lags"][L] = dict(ridge=float("nan"), mlp=float("nan"), post_r=float("nan"), post_m=float("nan"),
                                  null95=float("nan"), unclip_m=float("nan"), chrono_r=float("nan"), n=0)
            continue
        eL, StL, SjL, ZL, AL = pack
        r2_r, _, nulls_r = fit_eval_ridge_5fold(eL, StL, SjL, ZL, "full", n_perm=20, seed=seed + L)
        r2_m, oof_m = fit_eval_mlp_5fold(eL, StL, SjL, ZL, "full", steps=320, seed=seed + L)
        r2_pr, _, nulls_pr = fit_eval_ridge_5fold(eL, StL, SjL, ZL, "posture_only", n_perm=20, seed=seed + 1000 + L)
        r2_pm, _ = fit_eval_mlp_5fold(eL, StL, SjL, ZL, "posture_only", steps=250, seed=seed + 1000 + L)
        # Unclipped diagnostic at L=1 ONLY
        unclip_m = float("nan")
        if L == 1:
            uc = np.abs(AL) < 0.999
            if uc.sum() > 100:
                unclip_m = 1.0 - float(np.mean((ZL[uc] - oof_m[uc]) ** 2)) / max(float(np.var(ZL[uc])), 1e-8)
        # Optional chronological 70/30 check on settled gaits
        chrono_r = float("nan")
        if do_chrono and L in (1, 4, 16, 64, 256):
            chrono_r, _, _ = fit_eval_ridge_5fold(eL, StL, SjL, ZL, "full", n_perm=5, seed=seed + 2000 + L, chrono=True)

        null95 = float(np.nanpercentile(nulls_r, 95))
        post_null95 = float(np.nanpercentile(nulls_pr, 95))
        res["lags"][L] = dict(
            ridge=r2_r, mlp=r2_m, post_r=r2_pr, post_m=r2_pm,
            null95=null95, post_null95=post_null95, unclip_m=unclip_m, chrono_r=chrono_r, n=len(eL),
        )
        r2_mlp_map[L] = r2_m; r2_ridge_map[L] = r2_r; r2_post_map[L] = max(r2_pr, r2_pm)

    # Effective reach & half-life / noise crossing
    nv_m, na_m, t64v_m, t64a_m = integrate_reach(r2_mlp_map)
    nv_r, na_r, t64v_r, t64a_r = integrate_reach(r2_ridge_map)
    r2_1 = r2_mlp_map.get(1, float("nan"))
    l_half = next((L for L in LAGS if math.isfinite(r2_mlp_map.get(L, float("nan"))) and r2_mlp_map[L] < 0.5 * r2_1), 999)
    l_noise = next((L for L in LAGS if math.isfinite(res["lags"][L]["mlp"]) and res["lags"][L]["mlp"] <= max(res["lags"][L]["null95"], 0.002)), 999)
    res["reach"] = dict(nv_m=nv_m, na_m=na_m, t64v_m=t64v_m, t64a_m=t64a_m,
                        nv_r=nv_r, na_r=na_r, l_half=l_half, l_noise=l_noise)

    # 3. Full-episode consequence G_trace vs G_gam99 vs G_unit1
    res["conseq"] = run_consequence_5fold(S_ep, Z_ep, R_ep, reg_mask, ep_list, seed=seed + 500, max_eval_t_per_ep=180)
    return res


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    run_unit_tests()

    # Replay exact shared z_t stream (verified on 33/33 lives in 49566!)
    z_shared = replay_act_noise(seed=1, u_q=8, u_act=4, batch_size=256, total_timesteps=100000, act_dim=6, device=DEV, D=4, d_idx=0)
    Z_ep_shared = z_shared.cpu().numpy().reshape(100, 1000, 6).astype(np.float32)

    SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
    all_lives = {}
    level_by_cfg = {}
    stuck_lives = []

    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd = os.path.dirname(p); bname = os.path.basename(rd)
        if any(k in bname for k in SKIP):
            continue
        L_data = torch.load(p, map_location="cpu", weights_only=False)
        S = L_data["S"].numpy()
        if len(S) < 80000:
            continue
        # Quick bit-exact verification on checkpoints (assert <1e-4!)
        err, nu, nco, nc = verify_noise_on_checkpoints(rd, L_data, z_shared)
        assert err < 1e-4 and nco == nc and nu > 0, f"Exact z_t check failed for {bname}: err={err}"
        A = L_data["A"].numpy(); R = L_data["R"].numpy()
        er = np.asarray(L_data["ep_returns"], dtype=np.float64)
        S_ep = S[:100000].reshape(100, 1000, 17).astype(np.float32)
        A_ep = A[:100000].reshape(100, 1000, 6).astype(np.float32)
        R_ep = R[:100000].reshape(100, 1000).astype(np.float32)
        name = short_life_name(bname); cfg = config_group(name); cls = classify_life_end(S, er)
        rec = dict(name=name, cfg=cfg, cls=cls, S_ep=S_ep, A_ep=A_ep, R_ep=R_ep)
        all_lives[name] = rec
        if cls == "on_back":
            stuck_lives.append(rec)
        elif cls == "level" and cfg not in level_by_cfg:
            level_by_cfg[cfg] = rec

    level_lives = [level_by_cfg[c] for c in sorted(level_by_cfg)]
    mixed_lives = [all_lives[nm] for nm in MIXED_FLIP_NAMES if nm in all_lives]
    print(f"Loaded & bit-exact verified z_t (<1e-4) on {len(all_lives)} lives: "
          f"level={len(level_lives)} cfg, stuck={len(stuck_lives)} ({len({l['cfg'] for l in stuck_lives})} cfg), "
          f"mixed_flip={len(mixed_lives)} ({len({l['cfg'] for l in mixed_lives})} cfg) in {time.perf_counter()-t0:.1f}s\n", flush=True)

    # Build strictly causal regime masks on each life
    def masks_for(lv):
        cth = np.cos(lv["S_ep"][:, :, 1]); vx = lv["S_ep"][:, :, 8]; om = lv["S_ep"][:, :, 10]
        return dict(
            level_run=(cth >= 0.5) & (vx >= 1.5),
            back_crawl=(cth < 0.0),
            clumsy_up=(cth >= 0.5) & (vx < 1.0),
            falls_tilt=((cth >= -0.5) & (cth <= 0.5)) | ((np.abs(om) >= 4.0) & (cth >= -0.3)),
        )

    REGIME_SPECS = [
        ("level_run",      level_lives, "level_run",  np.arange(20, 100), True),
        ("back_crawl",     stuck_lives, "back_crawl", np.arange(20, 100), True),
        ("clumsy_stuck",   stuck_lives, "clumsy_up",  np.arange(0, 100),  False),
        ("clumsy_mixed",   mixed_lives, "clumsy_up",  np.arange(0, 100),  False),
        ("falls_stuck",    stuck_lives, "falls_tilt", np.arange(0, 100),  False),
        ("falls_mixed",    mixed_lives, "falls_tilt", np.arange(0, 100),  False),
    ]

    summary_rows = []
    for rname, llist, mkey, ep_arr, do_ch in REGIME_SPECS:
        t_r = time.perf_counter()
        by_cfg = defaultdict(list)
        for idx, lv in enumerate(llist):
            mk = masks_for(lv)[mkey]
            out = eval_life_regime(lv["S_ep"], lv["A_ep"], Z_ep_shared, lv["R_ep"], mk, ep_arr, seed=100 + idx, do_chrono=do_ch)
            if out["ok"]:
                out["name"] = lv["name"]
                by_cfg[lv["cfg"]].append(out)

        cfgs = sorted(by_cfg.keys())
        n_lives_ok = sum(len(by_cfg[c]) for c in cfgs)
        print(f"==========================================================================================", flush=True)
        print(f"REGIME: {rname} ({n_lives_ok} lives across {len(cfgs)} distinct settings, time={time.perf_counter()-t_r:.1f}s)", flush=True)
        print(f"==========================================================================================", flush=True)

        # Setting-level metadata: n_turns, P(back@+200), clip_frac, s_t-alone
        def cfg_mean(fn):
            return float(np.nanmean([np.nanmean([fn(d) for d in by_cfg[c]]) for c in cfgs]))
        def cfg_rng(fn):
            vs = [float(np.nanmean([fn(d) for d in by_cfg[c]])) for c in cfgs]
            return float(np.nanmin(vs)), float(np.nanmax(vs))

        p_lo, p_hi = cfg_rng(lambda d: d["p_bk200"])
        print(f"  Turns/life med={np.median([d['n_turns'] for c in cfgs for d in by_cfg[c]]):.0f} | "
              f"P(back@t+200)={cfg_mean(lambda d: d['p_bk200']):.3f} [{p_lo:.2f}..{p_hi:.2f}] | "
              f"clip={100*cfg_mean(lambda d: d['clip_frac']):.1f}% | "
              f"s_t-alone R2: Ridge={cfg_mean(lambda d: d['st_ridge']):+.4f} (null95={cfg_mean(lambda d: d['st_null95']):+.4f}), "
              f"MLP={cfg_mean(lambda d: d['st_mlp']):+.4f}")

        # Lag decay table (setting-averaged across distinct settings)
        print(f"\n  --- [{rname}] Held-out R^2(L) of predicting exact z_t from (s_t, s_{{t+L}}) (n={len(cfgs)} settings) ---")
        print(f"  {'L':4s} | {'MLP R2 [min..max]':21s} | {'Ridge R2':9s} {'null95':8s} | {'Post_MLP':9s} {'Post_Rdg':9s} {'p_null95':8s} | {'unclip1':8s} {'chrono_R':8s}")
        for L in LAGS:
            mm = cfg_mean(lambda d: d["lags"][L]["mlp"])
            mlo, mhi = cfg_rng(lambda d: d["lags"][L]["mlp"])
            rm = cfg_mean(lambda d: d["lags"][L]["ridge"])
            n95 = cfg_mean(lambda d: d["lags"][L]["null95"])
            pm = cfg_mean(lambda d: d["lags"][L]["post_m"])
            pr = cfg_mean(lambda d: d["lags"][L]["post_r"])
            pn95 = cfg_mean(lambda d: d["lags"][L]["post_null95"])
            uc = cfg_mean(lambda d: d["lags"][L]["unclip_m"]) if L == 1 else float("nan")
            ch = cfg_mean(lambda d: d["lags"][L]["chrono_r"]) if (do_ch and L in (1, 4, 16, 64, 256)) else float("nan")
            uc_s = f"{uc:+8.4f}" if math.isfinite(uc) else "      - "
            ch_s = f"{ch:+8.4f}" if math.isfinite(ch) else "      - "
            print(f"  {L:4d} | {mm:+7.4f} [{mlo:+.3f},{mhi:+.3f}] | {rm:+9.4f} {n95:+8.4f} | {pm:+9.4f} {pr:+9.4f} {pn95:+8.4f} | {uc_s} {ch_s}")

        # Reach summary
        nv_m = cfg_mean(lambda d: d["reach"]["nv_m"]); nv_lo, nv_hi = cfg_rng(lambda d: d["reach"]["nv_m"])
        na_m = cfg_mean(lambda d: d["reach"]["na_m"]); na_lo, na_hi = cfg_rng(lambda d: d["reach"]["na_m"])
        t64v = cfg_mean(lambda d: d["reach"]["t64v_m"]); t64a = cfg_mean(lambda d: d["reach"]["t64a_m"])
        lh = float(np.median([d["reach"]["l_half"] for c in cfgs for d in by_cfg[c]]))
        ln = float(np.median([d["reach"]["l_noise"] for c in cfgs for d in by_cfg[c]]))
        print(f"\n  Effective reach (MLP): L_half med={lh:.0f}t | L_noise med={ln:.0f}t | "
              f"N_eff_var={nv_m:.2f} [{nv_lo:.2f}..{nv_hi:.2f}] (vs 50.25 gam.99, tail64={100*t64v:.1f}%) | "
              f"N_eff_amp={na_m:.1f} [{na_lo:.1f}..{na_hi:.1f}] (vs 100 gam.99, tail64={100*t64a:.1f}%)")

        # Consequence table (G_trace vs G_gam99 vs G_unit1)
        cq_ok = {c: [d["conseq"] for d in by_cfg[c] if d["conseq"]["ok"]] for c in cfgs}
        cq_cfgs = [c for c in cfgs if cq_ok[c]]
        if cq_cfgs:
            cm = lambda k: float(np.nanmean([np.nanmean([x[k] for x in cq_ok[c]]) for c in cq_cfgs]))
            s_u1, s_g99, s_tr, s_tr_raw = cm("S_u1"), cm("S_g99"), cm("S_tr"), cm("S_tr_raw")
            print(f"\n  --- [{rname}] CONSEQUENCE: G_trace vs G_gam99 vs G_unit1 (held-out eps, delta = r - r_bar_train, n={len(cq_cfgs)} cfg) ---")
            print(f"    Spread S (per-turn RMS): Unit1={s_u1:7.2f} | Gam99={s_g99:7.2f} | Trace={s_tr:7.2f} (rdg={s_tr_raw:7.2f}) | "
                  f"S_tr/S_u1={s_tr/s_u1:.3f} ({s_u1/s_tr:.1f}x cut) | S_tr/S_g99={s_tr/s_g99:.3f} ({s_g99/s_tr:.1f}x cut)")
            print(f"    Uncond mean ||E[G]||   : Unit1={cm('mean_u1'):6.3f} | Gam99={cm('mean_g99'):6.3f} | Trace={cm('mean_tr'):6.3f} | "
                  f"||E[G_tr]-E[G_u1]||={cm('mean_diff'):6.3f} (ep SE={cm('mean_diff_se'):6.3f})")
            print(f"    State grad U=E[G x phi]: split-half cos Unit1={cm('sh_u1'):+.3f} | Gam99={cm('sh_g99'):+.3f} | Trace={cm('sh_tr'):+.3f}")
            print(f"    Trace U alignment      : vs Unit1 cos={cm('cos_U_u1'):+.3f} slope={cm('slope_U_u1'):+.3f} | "
                  f"vs Gam99 cos={cm('cos_U_g99'):+.3f} slope={cm('slope_U_g99'):+.3f}")
            # Per-lag Astra check
            parts = []
            for Lc in (1, 2, 4, 8, 16, 32, 64, 128, 256):
                r2_c = float(np.nanmean([np.nanmean([x["lag_check"][Lc]["r2"] for x in cq_ok[c] if Lc in x["lag_check"]]) for c in cq_cfgs]))
                sz_c = float(np.nanmean([np.nanmean([x["lag_check"][Lc]["sz"] for x in cq_ok[c] if Lc in x["lag_check"]]) for c in cq_cfgs]))
                sw_c = float(np.nanmean([np.nanmean([x["lag_check"][Lc]["sw"] for x in cq_ok[c] if Lc in x["lag_check"]]) for c in cq_cfgs]))
                nz_c = float(np.nanmean([np.nanmean([x["lag_check"][Lc]["nz"] for x in cq_ok[c] if Lc in x["lag_check"]]) for c in cq_cfgs]))
                nw_c = float(np.nanmean([np.nanmean([x["lag_check"][Lc]["nw"] for x in cq_ok[c] if Lc in x["lag_check"]]) for c in cq_cfgs]))
                parts.append(f"L{Lc:<3d}(R2={r2_c:+.3f}, sw/sz={sw_c/max(sz_c,1e-9):.2f}, |Ew|/|Ez|={nw_c/max(nz_c,1e-9):.2f})")
            print("    Lag check (lag-MLP)    : " + " | ".join(parts[:5]))
            print("                             " + " | ".join(parts[5:]))
        print("", flush=True)

    print(f"Total time: {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
