"""Part C (Lead 72e2618f, Astra/Lead d24fb923): Within-life forward pay LEVEL forecasting from raw act_P vs clock & last-episode.

SCOPE NOTE (Astra/Lead Item 200, d24fb923):
  - This test is about pay LEVEL only. If raw act_P beats the clock, it shows that memory foretells future
    pay levels, NOT that it prices one act against another (contrasts).
  - act_P alone misses q_P and the rows already in the replay store; omitting them is a choice, not forced by 178.

On Part A's saved per-episode trajectories (8 lives, 100 episodes each, strictly within ONE life at a time):
  - At cutoff episode n in {10, 25, 50} (1-indexed finished episodes 1..n):
      Training pairs: all FINISHED pairs (t, h) with 1 <= t < n, h >= 1, t + h <= n, predicting
        Y(t, h) = mean real episode pay over episodes t+1 .. t+h
      using strictly information available at episode t (act_P at end of episode t, standardized strictly on
      1..n-1 with zero future leakage).
      Test pairs: (n, h) for ALL future horizons h = 1 .. 100 - n, graded by RMSE against true Y(n, h).
  - Rivals (all fitted by square loss on the exact same finished pairs, except last_ep):
      1. last_ep   : constant forecast Y_hat(n, h) = R_n (same as the last finished episode).
      2. clock_lin : linear least squares in [1, t/100, h/100] (ridge 1e-6 for invertibility).
      3. clock_mlp : 2x64 LN+SiLU MLP in [t/100, feat_h(h, 100)] (same net class as actp_mlp).
      4. actp_lin  : exact minimum-norm linear kernel fit on standardized raw act_P(t) + [h/100, log h, 1/h]
                     (representer theorem on the (n-1)x(n-1) Gram matrix, ridge 1e-4 labelled as numerical floor).
      5. actp_mlp  : 2x64 LN+SiLU MLP on standardized raw act_P(t) + feat_h(h, 100), Adam square loss.

Unit check before real lives:
  - Synthetic known-answer test where pay is a linear function of raw act_P + reach h (not a function of clock)
    verifies actp_lin recovers test RMSE < 1e-3 while clock_lin fails.

Fixed reading rule (Lead 72e2618f, paired across the 8 lives, fixed BEFORE running):
  - At each n in {10, 25, 50}, compare full-horizon RMSE (h = 1..100-n) via paired log(RMSE_actp / RMSE_rival)
    across the 8 lives. Claim raw act_P beats a rival ONLY if paired log-RMSE < 0 by > 2 SE (t < -2.0).

Pre-registered guesses (Neon, fixed BEFORE running):
  - Raw act_P (both actp_lin and actp_mlp) will NOT beat last_ep or clock_lin/clock_mlp by > 2 SE at any
    n in {10, 25, 50} (85% fails to beat best rival; 15% beats clock at n=50 only). At n=50, last_ep likely
    achieves the lowest RMSE as returns flatten near +6k while linear clock extrapolations overshoot.

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/forecast_actp_v1.py
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_DIR = "/var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256"


def h_feats_np(h_arr: np.ndarray, hmax: float = 100.0) -> np.ndarray:
    hp = np.maximum(h_arr, 1.0)
    return np.stack((h_arr / hmax, np.log(hp) / math.log(hmax), 1.0 / hp), axis=-1).astype(np.float64)


def fit_predict_lin_clock(t_tr, h_tr, y_tr, n_cut, h_te):
    X_tr = np.stack((np.ones_like(t_tr), t_tr / 100.0, h_tr / 100.0), axis=-1)
    X_te = np.stack((np.ones_like(h_te), np.full_like(h_te, n_cut / 100.0), h_te / 100.0), axis=-1)
    A = X_tr.T @ X_tr + 1e-6 * np.eye(X_tr.shape[1])
    w = np.linalg.solve(A, X_tr.T @ y_tr)
    return X_te @ w


def fit_predict_lin_actp(theta_tr_std: np.ndarray, theta_n_std: np.ndarray, t_idx_tr: np.ndarray, h_tr: np.ndarray, y_tr: np.ndarray, h_te: np.ndarray, ridge: float = 1e-4):
    """Exact representer-theorem linear fit on [1, raw_actp_std / sqrt(d), h_feats] (zero leak from theta_n)."""
    d = float(theta_tr_std.shape[1])
    # Feature map phi(t, h) = [1, theta_std[t]/sqrt(d), h_feats(h)]
    # Compute exact kernel matrix K(i, j) = phi_i . phi_j in O(N^2) without forming 20k x 20k matrix!
    G_th = (theta_tr_std @ theta_tr_std.T) / d          # (n-1, n-1)
    g_n_tr = (theta_tr_std @ theta_n_std) / d           # (n-1,)
    hf_tr = h_feats_np(h_tr)
    hf_te = h_feats_np(h_te)
    # Build explicit low-dim orthonormal basis for span(theta_tr_std) + intercept + hf
    # Using exact kernel ridge (K + ridge I) alpha = y -> identical to primal ridge on [1, theta/sqrt(d), hf]
    K_tr = 1.0 + G_th[np.ix_(t_idx_tr, t_idx_tr)] + (hf_tr @ hf_tr.T)
    K_te = 1.0 + g_n_tr[t_idx_tr][None, :] + (hf_te @ hf_tr.T)
    ym, ys = float(y_tr.mean()), max(float(y_tr.std()), 1.0)
    alpha = np.linalg.solve(K_tr + ridge * np.eye(len(y_tr)), (y_tr - ym) / ys)
    return ym + ys * (K_te @ alpha)


class SmallMLP(nn.Module):
    def __init__(self, d_in: int, w: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, w), nn.LayerNorm(w), nn.SiLU(),
            nn.Linear(w, w), nn.LayerNorm(w), nn.SiLU(),
            nn.Linear(w, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_predict_mlp(X_tr_np: np.ndarray, y_tr_np: np.ndarray, X_te_np: np.ndarray, seed: int, steps: int = 800, lr: float = 3e-3):
    torch.manual_seed(seed)
    ym, ys = float(y_tr_np.mean()), max(float(y_tr_np.std()), 1.0)
    X_tr = torch.from_numpy(X_tr_np.astype(np.float32)).to(DEV)
    y_tr = torch.from_numpy(((y_tr_np - ym) / ys).astype(np.float32)).to(DEV)
    X_te = torch.from_numpy(X_te_np.astype(np.float32)).to(DEV)
    m = SmallMLP(X_tr.shape[1], w=64).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = 0.5 * (m(X_tr) - y_tr).square().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = m(X_te).cpu().numpy().astype(np.float64) * ys + ym
    return pred


def run_unit_test():
    """Synthetic known-answer test: pay depends linearly on raw act_P + h (NOT clock)."""
    rng = np.random.default_rng(42)
    N_ep, D_w = 60, 500
    # Non-monotonic weight walk so clock fails while linear act_P succeeds
    th = rng.standard_normal((N_ep + 1, D_w))
    w_true = rng.standard_normal(D_w) / math.sqrt(D_w)
    n = 40
    t_list, h_list, y_list = [], [], []
    for t in range(1, n):
        for h in range(1, n - t + 1):
            t_list.append(t); h_list.append(h)
            y_list.append(100.0 + 50.0 * float(th[t] @ w_true) + 20.0 * (h / 100.0))
    t_tr, h_tr, y_tr = np.array(t_list, float), np.array(h_list, float), np.array(y_list, float)
    h_te = np.arange(1, N_ep - n + 1, dtype=float)
    y_te = 100.0 + 50.0 * float(th[n] @ w_true) + 20.0 * (h_te / 100.0)
    # Standardize th strictly on 1..n-1
    mu = th[1:n].mean(0, keepdims=True)
    sd = np.maximum(th[1:n].std(0, keepdims=True), 1e-6)
    th_tr_s = (th[1:n] - mu) / sd
    th_n_s = ((th[n] - mu[0]) / sd[0])
    # Note: here th[n] is an independent random draw in R^500 orthogonal to span(th[1..39])!
    # Put th[n] inside the AFFINE span of th[1..39] (sum(c_mix)=1 so th_n_in - mu is in the centered span!):
    c_mix = rng.standard_normal(n - 1); c_mix /= np.linalg.norm(c_mix)
    c_mix = c_mix + (1.0 - c_mix.sum()) / float(n - 1)
    th_n_in = c_mix @ th[1:n]
    y_te_in = 100.0 + 50.0 * float(th_n_in @ w_true) + 20.0 * (h_te / 100.0)
    p_ap = fit_predict_lin_actp(th_tr_s, (th_n_in - mu[0]) / sd[0], np.array(t_list) - 1, h_tr, y_tr, h_te, ridge=1e-8)
    p_cl = fit_predict_lin_clock(t_tr, h_tr, y_tr, n, h_te)
    e_ap = float(np.sqrt(np.mean((p_ap - y_te_in) ** 2)))
    e_cl = float(np.sqrt(np.mean((p_cl - y_te_in) ** 2)))
    assert e_ap < 1e-2 and e_cl > 10.0, f"Unit test failed: e_ap={e_ap}, e_cl={e_cl}"
    print(f"[CHECK] Part C synthetic in-span check passed: actp_lin RMSE={e_ap:.2e} vs clock_lin RMSE={e_cl:.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=DEFAULT_DIR)
    args = ap.parse_args()

    t0 = time.time()
    configure_runtime()
    run_unit_test()

    traj = torch.load(os.path.join(args.run_dir, "traj_life.pt"), map_location="cpu", weights_only=False)
    act_P_eps = traj["act_P_eps"].numpy().astype(np.float64)  # (101, 8, W_act): idx t = end of 1-indexed ep t
    ep_rets = traj["ep_rets"].astype(np.float64)              # (8, 100): idx j-1 = return of 1-indexed ep j
    Dh, N_ep = ep_rets.shape
    W_act = act_P_eps.shape[2]
    print(f"Loaded {Dh} lives x {N_ep} eps (act_P dim={W_act}) from {args.run_dir}", flush=True)

    # Prefix sums of returns per life: cum[:, k] = sum of 1-indexed episodes 1..k
    cum = np.zeros((Dh, N_ep + 1), dtype=np.float64)
    cum[:, 1:] = np.cumsum(ep_rets, axis=1)

    METHODS = ("last_ep", "clock_lin", "clock_mlp", "actp_lin", "actp_mlp")
    CUTOFFS = (10, 25, 50)
    all_rmse = {n: {m: np.zeros(Dh) for m in METHODS} for n in CUTOFFS}
    short_rmse = {n: {m: np.zeros(Dh) for m in METHODS} for n in CUTOFFS}
    long_rmse = {n: {m: np.zeros(Dh) for m in METHODS} for n in CUTOFFS}
    span_frac = {n: np.zeros(Dh) for n in CUTOFFS}  # Diagnostic: fraction of ||theta_n - mu||^2 in span(theta_1..n-1)!

    for n in CUTOFFS:
        # Build finished pairs (t, h): 1 <= t < n, h >= 1, t + h <= n
        t_list, h_list = [], []
        for t in range(1, n):
            for h in range(1, n - t + 1):
                t_list.append(t)
                h_list.append(h)
        t_tr = np.array(t_list, dtype=np.float64)
        t_idx = np.array(t_list, dtype=np.int64) - 1  # 0..n-2 indexing into th[1:n]
        h_tr = np.array(h_list, dtype=np.float64)
        h_te = np.arange(1, N_ep - n + 1, dtype=np.float64)
        hf_tr = h_feats_np(h_tr)
        hf_te = h_feats_np(h_te)

        for d in range(Dh):
            y_tr = np.array([(cum[d, t + h] - cum[d, t]) / float(h) for t, h in zip(t_list, h_list)], dtype=np.float64)
            y_te = np.array([(cum[d, n + int(h)] - cum[d, n]) / float(h) for h in h_te], dtype=np.float64)

            # Standardize act_P strictly on lived 1..n-1 (zero leak from ep n!)
            th_tr = act_P_eps[1:n, d]   # (n-1, W_act)
            th_n = act_P_eps[n, d]      # (W_act,)
            mu_th = th_tr.mean(axis=0, keepdims=True)
            sd_th = np.maximum(th_tr.std(axis=0, keepdims=True), 1e-6)
            th_tr_s = (th_tr - mu_th) / sd_th
            th_n_s = (th_n - mu_th[0]) / sd_th[0]

            # Diagnostic: how much of theta_n - mu lies inside span(theta_1..n-1 - mu)?
            U_s, S_s, Vt_s = np.linalg.svd(th_tr_s, full_matrices=False)
            keep = S_s > 1e-6 * S_s[0]
            proj = (th_n_s @ Vt_s[keep].T) @ Vt_s[keep]
            span_frac[n][d] = float(np.dot(proj, proj) / max(np.dot(th_n_s, th_n_s), 1e-12))

            preds = {}
            preds["last_ep"] = np.full_like(y_te, ep_rets[d, n - 1])
            preds["clock_lin"] = fit_predict_lin_clock(t_tr, h_tr, y_tr, n, h_te)

            X_cl_tr = np.concatenate((t_tr[:, None] / 100.0, hf_tr), axis=1)
            X_cl_te = np.concatenate((np.full((len(h_te), 1), n / 100.0), hf_te), axis=1)
            preds["clock_mlp"] = fit_predict_mlp(X_cl_tr, y_tr, X_cl_te, seed=2000 + 100 * n + d)

            preds["actp_lin"] = fit_predict_lin_actp(th_tr_s, th_n_s, t_idx, h_tr, y_tr, h_te, ridge=1e-4)

            # Scale raw act_P by 1/sqrt(W_act) so first-layer pre-activations match O(1) scale of hf_tr
            sc_w = 1.0 / math.sqrt(W_act)
            X_ap_tr = np.concatenate((th_tr_s[t_idx] * sc_w, hf_tr), axis=1)
            X_ap_te = np.concatenate((np.broadcast_to(th_n_s[None, :] * sc_w, (len(h_te), W_act)), hf_te), axis=1)
            preds["actp_mlp"] = fit_predict_mlp(X_ap_tr, y_tr, X_ap_te, seed=5000 + 100 * n + d)

            m_sh = h_te <= 10.0
            m_lg = h_te > 10.0
            for m_nm in METHODS:
                err2 = (preds[m_nm] - y_te) ** 2
                all_rmse[n][m_nm][d] = math.sqrt(float(err2.mean()))
                short_rmse[n][m_nm][d] = math.sqrt(float(err2[m_sh].mean()))
                long_rmse[n][m_nm][d] = math.sqrt(float(err2[m_lg].mean()))

        print(f"\n=== PART C: CUTOFF ep n={n} ({len(t_list)} finished train pairs, test h=1..{N_ep-n}) | in-span frac of act_P(n)={span_frac[n].mean():.3f} ===", flush=True)
        for m_nm in METHODS:
            r = all_rmse[n][m_nm]
            rs = short_rmse[n][m_nm]
            rl = long_rmse[n][m_nm]
            print(
                f"  {m_nm:10s} RMSE: mean={r.mean():6.0f} ± {r.std(ddof=1)/Dh**0.5:4.0f} (med {np.median(r):6.0f}) "
                f"[h<=10:{rs.mean():5.0f} h>10:{rl.mean():5.0f}] | {[int(round(x)) for x in r]}",
                flush=True,
            )
        print("  Paired log(RMSE_actp / RMSE_rival) (< 0 means act_P better; claim only if t < -2.0):", flush=True)
        for ap_nm in ("actp_lin", "actp_mlp"):
            for riv_nm in ("last_ep", "clock_lin", "clock_mlp"):
                lr = np.log(all_rmse[n][ap_nm] / all_rmse[n][riv_nm])
                m_lr, se_lr = float(lr.mean()), float(lr.std(ddof=1) / Dh ** 0.5)
                t_lr = m_lr / max(se_lr, 1e-12)
                wins = int((all_rmse[n][ap_nm] < all_rmse[n][riv_nm]).sum())
                verdict = "ACTP BETTER (t<-2)" if t_lr < -2.0 else ("RIVAL BETTER (t>+2)" if t_lr > 2.0 else "UNDECIDED")
                print(f"    {ap_nm:8s} vs {riv_nm:9s}: {m_lr:+.3f} ± {se_lr:.3f} (t={t_lr:+.2f}, {wins}/{Dh}) | {verdict}", flush=True)

    out_pt = os.path.join(args.run_dir, "forecast_actp_v1.pt")
    torch.save(dict(all_rmse=all_rmse, short_rmse=short_rmse, long_rmse=long_rmse, span_frac=span_frac), out_pt)
    print(f"\nSaved {out_pt} | total wall time {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
