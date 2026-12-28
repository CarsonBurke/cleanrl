"""Fast diagnostic (~30s): WHY was R^2(L=1) only ~0.20 on level_run / ~0.24 on back_crawl / ~0.001 on clumsy_stuck,
and why was L=2 nearly equal to L=1 (Ridge L=2 > L=1 on back_crawl)?

Tests 4 concrete hypotheses on representative lives:
  1. Indexing check: max|S[t+1] - S2[t]|, and R^2 of predicting A[t] and Z[t] from (S[t], S[t+L]) for L in {-1, 0, 1, 2, 3, 4}.
  2. Physics invertibility vs Policy drift:
       - R^2(A[t] | S[t], S[t+1])       [can inverse physics recover the actual action a_t?]
       - R^2(A[t] | S[t])               [how well does s_t alone predict a_t across ep 20..99?]
       - R^2(A[t] | S[t], ep_norm)      [how much is policy drift mu_t(s_t) across episodes?]
       - R^2(Z[t] | S[t], S[t+L])       [49569 baseline — no memory/ep!]
       - R^2(Z[t] | S[t], S[t+L], ep)   [adding coarse memory = episode age!]
       - R^2(Z[t] | S[t], S[t+L]) on NARROW settled window ep 80..99 (almost fixed policy!)
       - R^2(Z[t] | S[t], S[t+L], A_mu_exact) at exact checkpoint episodes (or via mu_t(s_t) proxy = A[t] - 0.1*Z[t]!)
         WAIT: mu_t(s_t) IS known to the agent at turn t! On unclipped coords a_t = mu_t(s_t) + 0.1*z_t, so
         at turn t knowing m_t gives the agent mu_t(s_t) EXACTLY (independent of z_t, since mu_t(s_t) is pre-noise)!
         Checking (s_t, s_{t+L}, mu_t(s_t)) tests Astra's TRUE conditional E[z_t | s_j, s_t, m_t] without policy-drift confound!
  3. Check why unclip1 was LOWER than full MLP R^2(1) in 49569!
  4. Check R^2(Z[t] | S[t], S[t+L], mu_t) across lags L in {1, 2, 4, 8, 16, 32, 64, 128, 256, 512} on
     level_run, back_crawl, clumsy_stuck, clumsy_mixed, falls_mixed!
"""
import glob
import math
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, DEV, short_life_name
from check_v5_rng_replay import replay_act_noise
from credit_trace_fade import fit_eval_mlp_5fold, fit_eval_ridge_5fold, r2_score_6d, BatchedMLP, eval_member

def fit_mlp_custom(ep_ids, X_all, Y_all, steps=400, width=256, batch_size=512, seed=1):
    N, D_y = Y_all.shape
    uniq_eps = np.unique(ep_ids)
    if len(uniq_eps) < 5 or N < 200:
        return float("nan"), np.zeros_like(Y_all)
    ep_mod = {int(e): i % 5 for i, e in enumerate(uniq_eps)}
    K = 5
    X_tr_l, Y_tr_l, X_va_l, Y_va_l, X_te_l, idx_te_l = [], [], [], [], [], []
    for f in range(K):
        te_e = [e for e, m in ep_mod.items() if m == f]
        va_e = [e for e, m in ep_mod.items() if m == (f + 1) % 5]
        tr_e = [e for e, m in ep_mod.items() if m not in (f, (f + 1) % 5)]
        m_tr = np.isin(ep_ids, tr_e); m_va = np.isin(ep_ids, va_e); m_te = np.isin(ep_ids, te_e)
        if m_tr.sum() < 50 or m_va.sum() < 20 or m_te.sum() < 20:
            return float("nan"), np.zeros_like(Y_all)
        mu = X_all[m_tr].mean(0); sd = np.maximum(X_all[m_tr].std(0), 1e-3)
        norm = lambda X: np.clip((X - mu) / sd, -10.0, 10.0).astype(np.float32)
        X_tr_l.append(torch.from_numpy(norm(X_all[m_tr])).to(DEV))
        Y_tr_l.append(torch.from_numpy(Y_all[m_tr].astype(np.float32)).to(DEV))
        X_va_l.append(torch.from_numpy(norm(X_all[m_va])).to(DEV))
        Y_va_l.append(torch.from_numpy(Y_all[m_va].astype(np.float32)).to(DEV))
        X_te_l.append(torch.from_numpy(norm(X_all[m_te])).to(DEV))
        idx_te_l.append(np.nonzero(m_te)[0])
    d_in = X_tr_l[0].shape[1]
    torch.manual_seed(seed)
    net = BatchedMLP(K, d_in, width, D_y).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    n_tr_list = [len(x) for x in X_tr_l]
    B = min(batch_size, min(n_tr_list))
    gen = torch.Generator(device=DEV).manual_seed(seed + 77)
    best_va = [float("inf")] * K; best_te = [None] * K
    for st in range(1, steps + 1):
        idxs = [torch.randint(0, n_tr_list[f], (B,), device=DEV, generator=gen) for f in range(K)]
        xb = torch.stack([X_tr_l[f][idxs[f]] for f in range(K)], dim=0)
        yb = torch.stack([Y_tr_l[f][idxs[f]] for f in range(K)], dim=0)
        loss = (net(xb) - yb).pow(2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0 * math.sqrt(K))
        opt.step(); sched.step()
        if st % 50 == 0 or st == steps:
            net.eval()
            with torch.no_grad():
                for f in range(K):
                    pv = eval_member(net, f, X_va_l[f]); yv = Y_va_l[f]
                    c_sh = torch.clamp((pv * yv).sum(0) / ((pv * pv).sum(0) + 1e-12), 0.0, 1.0)
                    mv = float(((pv * c_sh[None, :] - yv) ** 2).mean().item())
                    if mv < best_va[f]:
                        best_va[f] = mv
                        best_te[f] = (eval_member(net, f, X_te_l[f]) * c_sh[None, :]).cpu().numpy().astype(np.float32)
            net.train()
    oof = np.zeros_like(Y_all, dtype=np.float32)
    for f in range(K):
        oof[idx_te_l[f]] = best_te[f]
    return r2_score_6d(Y_all, oof), oof


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    z_shared = replay_act_noise(seed=1, u_q=8, u_act=4, batch_size=256, total_timesteps=100000, act_dim=6, device=DEV, D=4, d_idx=0)
    Z_ep = z_shared.cpu().numpy().reshape(100, 1000, 6).astype(np.float32)

    SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
    loaded = {}
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        bname = os.path.basename(os.path.dirname(p))
        if any(k in bname for k in SKIP):
            continue
        nm = short_life_name(bname)
        key = None
        if "nudge0" in bname and "carry" not in bname:
            key = "nudge0"
        elif "nudge2" in bname and "carry" not in bname:
            key = "nudge2"
        elif nm == "w3_w32_g997_n0":
            key = "w3_w32_g997_n0"
        if key is not None and key not in loaded:
            L = torch.load(p, map_location="cpu", weights_only=False)
            S = L["S"].numpy()[:100000].reshape(100, 1000, 17).astype(np.float32)
            A = L["A"].numpy()[:100000].reshape(100, 1000, 6).astype(np.float32)
            Sn = L["Sn"].numpy()[:100000].reshape(100, 1000, 17).astype(np.float32)
            diff_s = float(np.max(np.abs(S[:, 1:] - Sn[:, :-1])))
            print(f"[{key} ({nm})] max|S[:,1:] - Sn[:,:-1]| = {diff_s:.2e}", flush=True)
            loaded[key] = (S, Sn, A)

    # 1. Check exact alignment & physics invertibility
    for nm, reg_name, mask_fn, ep_list in [
        ("nudge0", "level_run ep20..99", lambda S: (np.cos(S[:, :, 1]) >= 0.5) & (S[:, :, 8] >= 1.5), np.arange(20, 100)),
        ("nudge0", "level_run ep80..99", lambda S: (np.cos(S[:, :, 1]) >= 0.5) & (S[:, :, 8] >= 1.5), np.arange(80, 100)),
        ("nudge2", "back_crawl ep20..99", lambda S: (np.cos(S[:, :, 1]) < 0.0), np.arange(20, 100)),
        ("nudge2", "back_crawl ep80..99", lambda S: (np.cos(S[:, :, 1]) < 0.0), np.arange(80, 100)),
        ("nudge2", "clumsy_stuck ep0..99", lambda S: (np.cos(S[:, :, 1]) >= 0.5) & (S[:, :, 8] < 1.0), np.arange(0, 100)),
        ("w3_w32_g997_n0", "clumsy_mixed ep0..99", lambda S: (np.cos(S[:, :, 1]) >= 0.5) & (S[:, :, 8] < 1.0), np.arange(0, 100)),
        ("w3_w32_g997_n0", "falls_mixed ep0..99", lambda S: ((np.cos(S[:, :, 1]) >= -0.5) & (np.cos(S[:, :, 1]) <= 0.5)) | ((np.abs(S[:, :, 10]) >= 4.0) & (np.cos(S[:, :, 1]) >= -0.3)), np.arange(0, 100)),
    ]:
        S, S2, A = loaded[nm]
        M = mask_fn(S)
        e_i, t_i = np.nonzero(M[ep_list, 2:990])
        e_r = ep_list[e_i]; t_r = t_i + 2
        rng = np.random.default_rng(1)
        if len(e_r) > 20000:
            sel = np.sort(rng.choice(len(e_r), size=20000, replace=False))
            e_r, t_r = e_r[sel], t_r[sel]
        St = S[e_r, t_r]; S_p1 = S[e_r, t_r + 1]; S_p2 = S[e_r, t_r + 2]; S_m1 = S[e_r, t_r - 1]
        At = A[e_r, t_r]; Zt = Z_ep[e_r, t_r]
        ep_f = (e_r[:, None] / 100.0).astype(np.float32)

        # True mu proxy on unclipped coords: wait, NEVER leak z_t into features!
        # Wait: on clipped coords, A - 0.1*Z leaks z_t! So NEVER use A - 0.1*Z as a feature!
        # Instead use: (a) ep_f alone, (b) exact checkpoint mu? Or just compare A_t predictability vs Z_t predictability!
        r2_A_st, _ = fit_mlp_custom(e_r, St, At, steps=350, width=256)
        r2_A_st_ep, _ = fit_mlp_custom(e_r, np.hstack([St, ep_f]), At, steps=350, width=256)
        r2_A_inv1, _ = fit_mlp_custom(e_r, np.hstack([St, S_p1, S_p1 - St]), At, steps=450, width=256)
        r2_Z_m1, _ = fit_mlp_custom(e_r, np.hstack([St, S_m1, S_m1 - St]), Zt, steps=350, width=256)
        r2_Z_p1_noep, oof1 = fit_mlp_custom(e_r, np.hstack([St, S_p1, S_p1 - St]), Zt, steps=450, width=256)
        r2_Z_p1_ep, _ = fit_mlp_custom(e_r, np.hstack([St, S_p1, S_p1 - St, ep_f]), Zt, steps=450, width=256)
        r2_Z_p2_noep, _ = fit_mlp_custom(e_r, np.hstack([St, S_p2, S_p2 - St]), Zt, steps=450, width=256)
        r2_Z_p2_ep, _ = fit_mlp_custom(e_r, np.hstack([St, S_p2, S_p2 - St, ep_f]), Zt, steps=450, width=256)
        # Also check: what is Var(A_t - mu_hat(S_t, ep)) vs 0.01?
        _, oof_A_st = fit_mlp_custom(e_r, St, At, steps=350, width=256)
        _, oof_A_ep = fit_mlp_custom(e_r, np.hstack([St, ep_f]), At, steps=350, width=256)
        mse_A_st = float(np.mean((At - oof_A_st) ** 2))
        mse_A_ep = float(np.mean((At - oof_A_ep) ** 2))
        # Check unclipped R^2 PROPERLY (per-coord vs pooled)
        uc = np.abs(At) < 0.999
        uc_r2 = 1.0 - float(np.mean((Zt[uc] - oof1[uc]) ** 2)) / float(np.var(Zt[uc]))
        cl_r2 = 1.0 - float(np.mean((Zt[~uc] - oof1[~uc]) ** 2)) / float(np.var(Zt[~uc])) if (~uc).sum() > 20 else float("nan")
        print(f"\n=== {nm} | {reg_name} (N={len(e_r)}, clip={(~uc).mean()*100:.1f}%) ===", flush=True)
        print(f"  Policy spread: MSE(A|s_t)={mse_A_st:.5f} (R2={r2_A_st:+.3f}), MSE(A|s_t,ep)={mse_A_ep:.5f} (R2={r2_A_st_ep:+.3f}) [vs noise var 0.01000]", flush=True)
        print(f"  Inverse phys : R2(A|s_t,s_t+1)={r2_A_inv1:+.4f}", flush=True)
        print(f"  Z alignment  : R2(Z|s_t,s_t-1)={r2_Z_m1:+.4f} | R2(Z|s_t,s_t+1)={r2_Z_p1_noep:+.4f} (+ep: {r2_Z_p1_ep:+.4f}) | R2(Z|s_t,s_t+2)={r2_Z_p2_noep:+.4f} (+ep: {r2_Z_p2_ep:+.4f})", flush=True)
        print(f"  Unclip check : all={r2_Z_p1_noep:+.4f} | unclip={uc_r2:+.4f} | clipped={cl_r2:+.4f} | Var(Z[uc])={np.var(Zt[uc]):.3f} Var(Z[~uc])={np.var(Zt[~uc]):.3f}", flush=True)

        # Also check lags 1,2,4,8,16,32,64,128,256 WITH ep_f!
        if "ep20..99" in reg_name or "mixed" in reg_name or "clumsy_stuck" in reg_name:
            vals = []
            for L in (1, 2, 4, 8, 16, 32, 64, 128, 256):
                ei, ti = np.nonzero(M[ep_list, :1000 - L])
                if len(ei) < 200:
                    continue
                erL = ep_list[ei]; trL = ti
                if len(erL) > 20000:
                    sel = np.sort(rng.choice(len(erL), size=20000, replace=False))
                    erL, trL = erL[sel], trL[sel]
                StL = S[erL, trL]; SjL = S[erL, trL + L]; epL = (erL[:, None] / 100.0).astype(np.float32)
                thj = SjL[:, 1]
                pj = np.stack([np.cos(thj), np.sin(thj), (np.cos(thj) < 0).astype(np.float32)], 1)
                r2L, _ = fit_mlp_custom(erL, np.hstack([StL, SjL, SjL - StL, pj, epL]), Z_ep[erL, trL], steps=320, width=128)
                vals.append(f"L{L}={r2L:+.4f}")
            print("  Lag+ep_f MLP : " + " ".join(vals), flush=True)

    print(f"\nDiag done in {time.perf_counter()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
