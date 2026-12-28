"""Deep diagnostic #2 (~45s): Separate (1) MLP underfitting, (2) policy drift / missing memory m_t,
and (3) true MuJoCo physics fade of a_t and z_t across lags L in {1,2,4,8,16,32,64,128,256}.

Uses strictly causal prior-checkpoint actor mean mu_prev(s_t) (from latest ckpt with C['step'] <= t;
zero leakage of z_t, exact proxy for memory m_t at turn t!).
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
from cleanrl.one_life_neural_v5_lives import ActorNet
from cleanrl.shared.runtime import configure_runtime
from small_cases_vs_escape import LEAD, DEV, short_life_name
from check_v5_rng_replay import replay_act_noise
from credit_trace_diag import fit_mlp_custom
from credit_trace_fade import r2_score_6d


@torch.no_grad()
def compute_causal_ckpt_mu(rd: str, L_data: dict) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Returns (mu_prev[100,1000,6], ckpt_age_ep[100,1000], ckpt_steps).
    For every turn t, uses the latest checkpoint with step <= t (for t < min_step, uses NaN)."""
    args = L_data["args"]
    ckpts = []
    for cp in sorted(glob.glob(f"{rd}/ckpt_ep*.pt")):
        C = torch.load(cp, map_location="cpu", weights_only=False)
        st = int(C["step"])
        if st < 100000:
            ckpts.append((st, C))
    ckpts.sort(key=lambda x: x[0])
    S_all = L_data["S"][:100000].to(DEV).float()
    mu_prev = np.full((100000, 6), np.nan, dtype=np.float32)
    age_ep = np.full(100000, -1, dtype=np.int32)
    steps = [st for st, _ in ckpts]
    for i, (st, C) in enumerate(ckpts):
        t_hi = ckpts[i + 1][0] if i + 1 < len(ckpts) else 100000
        act = ActorNet(17, 6, int(args["act_width"])).to(DEV)
        act.load_state_dict(C["actor"]); act.eval()
        om = C["obs_mean"].to(DEV).float(); os_ = C["obs_std"].to(DEV).float()
        preds = []
        for j0 in range(st, t_hi, 8192):
            preds.append(act(S_all[j0 : min(j0 + 8192, t_hi)], om, os_).cpu().numpy())
        mu_prev[st:t_hi] = np.concatenate(preds, axis=0)
        age_ep[st:t_hi] = (np.arange(st, t_hi) - st) // 1000
    return mu_prev.reshape(100, 1000, 6), age_ep.reshape(100, 1000), steps


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    z_shared = replay_act_noise(seed=1, u_q=8, u_act=4, batch_size=256, total_timesteps=100000, act_dim=6, device=DEV, D=4, d_idx=0)
    Z_ep = z_shared.cpu().numpy().reshape(100, 1000, 6).astype(np.float32)

    SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
    loaded = {}
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd = os.path.dirname(p); bname = os.path.basename(rd)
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
            mu_prev, age_ep, steps = compute_causal_ckpt_mu(rd, L)
            print(f"[{key} ({nm})] ckpt_steps={steps}", flush=True)
            # Print policy drift MSE(A - clip(mu_prev)) by age_ep since checkpoint!
            for a_lo, a_hi in ((0, 0), (1, 2), (3, 5), (6, 10), (11, 30), (31, 50)):
                m = (age_ep >= a_lo) & (age_ep <= a_hi) & (np.abs(A).max(-1) < 0.999)
                if m.sum() > 50:
                    mse_a = float(np.mean((A[m] - mu_prev[m]) ** 2))
                    mse_z = float(np.mean((A[m] - (mu_prev[m] + 0.1 * Z_ep[m])) ** 2))
                    print(f"   ckpt_age [{a_lo:2d}..{a_hi:2d}] ep (N={m.sum():5d}): MSE(A-mu_prev)={mse_a:.5f} (vs noise 0.010), "
                          f"MSE(A-(mu_prev+.1z))={mse_z:.5f} [drift var]", flush=True)
            loaded[key] = (S, A, mu_prev, age_ep)

    # Check exact R^2(Z | ...) with causal mu_prev AND stronger MLP AND pure action physics fade R^2(A | s_t, s_{t+L})!
    rng = np.random.default_rng(1)
    for key, reg_name, mask_fn, ep_list, max_age in [
        ("nudge0", "level_run ep20..99 (all)", lambda S: (np.cos(S[:, :, 1]) >= 0.5) & (S[:, :, 8] >= 1.5), np.arange(20, 100), 99),
        ("nudge0", "level_run ckpt+0..4ep (low drift)", lambda S: (np.cos(S[:, :, 1]) >= 0.5) & (S[:, :, 8] >= 1.5), np.arange(15, 55), 4),
        ("nudge2", "back_crawl ep20..99 (all)", lambda S: (np.cos(S[:, :, 1]) < 0.0), np.arange(20, 100), 99),
        ("nudge2", "back_crawl ckpt+0..4ep (low drift)", lambda S: (np.cos(S[:, :, 1]) < 0.0), np.arange(15, 55), 4),
        ("nudge2", "clumsy_stuck ep2..99", lambda S: (np.cos(S[:, :, 1]) >= 0.5) & (S[:, :, 8] < 1.0), np.arange(2, 100), 99),
        ("w3_w32_g997_n0", "clumsy_mixed ep2..99", lambda S: (np.cos(S[:, :, 1]) >= 0.5) & (S[:, :, 8] < 1.0), np.arange(2, 100), 99),
        ("w3_w32_g997_n0", "falls_mixed ep2..99", lambda S: ((np.cos(S[:, :, 1]) >= -0.5) & (np.cos(S[:, :, 1]) <= 0.5)) | ((np.abs(S[:, :, 10]) >= 4.0) & (np.cos(S[:, :, 1]) >= -0.3)), np.arange(2, 100), 99),
    ]:
        S, A, mu_prev, age_ep = loaded[key]
        M = mask_fn(S) & (age_ep >= 0) & (age_ep <= max_age)
        print(f"\n=== {key} | {reg_name} (eligible turns={int(M[ep_list].sum())}) ===", flush=True)
        # Check s_t + mu_prev alone -> Z_t (MUST BE ~0! Verifies zero leakage!)
        ei, ti = np.nonzero(M[ep_list, :999])
        er = ep_list[ei]; tr = ti
        if len(er) > 20000:
            sel = np.sort(rng.choice(len(er), size=20000, replace=False))
            er, tr = er[sel], tr[sel]
        r2_ctrl, _ = fit_mlp_custom(er, np.hstack([S[er, tr], mu_prev[er, tr]]), Z_ep[er, tr], steps=350, width=128)
        # Also baseline A_t from s_t alone vs (s_t, mu_prev)
        _, oof_A0 = fit_mlp_custom(er, np.hstack([S[er, tr], mu_prev[er, tr]]), A[er, tr], steps=400, width=256)
        mse_A0 = float(np.mean((A[er, tr] - oof_A0) ** 2))
        print(f"  Leak check R2(Z | s_t, mu_prev)={r2_ctrl:+.4f} | Baseline MSE(A | s_t, mu_prev)={mse_A0:.5f}", flush=True)

        # Two-step inverse physics at L=1: a_hat(s_t, s_{t+1}) - mu_prev -> Z_t!
        St = S[er, tr]; Sp1 = S[er, tr + 1]; At = A[er, tr]; Zt = Z_ep[er, tr]; Mt = mu_prev[er, tr]
        r2_A1, oof_A1 = fit_mlp_custom(er, np.hstack([St, Sp1, Sp1 - St]), At, steps=1000, width=256)
        z_twostep = (oof_A1 - Mt) / 0.1
        # Shrink z_twostep by constant c (just diagnostic!)
        c_ts = float(np.sum(z_twostep * Zt) / max(np.sum(z_twostep ** 2), 1e-12))
        r2_ts = r2_score_6d(Zt, c_ts * z_twostep)
        # Direct strong MLP (w=256, steps=1200) without vs with mu_prev at L=1!
        r2_z1_no, _ = fit_mlp_custom(er, np.hstack([St, Sp1, Sp1 - St]), Zt, steps=1200, width=256)
        r2_z1_mu, _ = fit_mlp_custom(er, np.hstack([St, Sp1, Sp1 - St, Mt]), Zt, steps=1200, width=256)
        print(f"  L=1 strong(1200,256): invA R2={r2_A1:+.4f} | 2step (a_hat-mu_prev) R2={r2_ts:+.4f} | "
              f"direct no_mu={r2_z1_no:+.4f} | direct +mu_prev={r2_z1_mu:+.4f}", flush=True)

        # Lag sweep WITH mu_prev (stronger MLP 800 steps, w=256) + Posture_only + Action incremental MSE cut!
        lags_d = (1, 2, 4, 8, 16, 32, 64, 128, 256)
        row_z, row_p, row_a = [], [], []
        for L in lags_d:
            eiL, tiL = np.nonzero(M[ep_list, :1000 - L])
            if len(eiL) < 200:
                continue
            erL = ep_list[eiL]; trL = tiL
            if len(erL) > 20000:
                sel = np.sort(rng.choice(len(erL), size=20000, replace=False))
                erL, trL = erL[sel], trL[sel]
            StL = S[erL, trL]; SjL = S[erL, trL + L]; MtL = mu_prev[erL, trL]
            thj = SjL[:, 1]
            pj = np.stack([np.cos(thj), np.sin(thj), (np.cos(thj) < 0).astype(np.float32)], 1)
            r2z, _ = fit_mlp_custom(erL, np.hstack([StL, SjL, SjL - StL, pj, MtL]), Z_ep[erL, trL], steps=800, width=256)
            row_z.append(f"L{L}={r2z:+.4f}")
            if "mixed" in reg_name or L in (1, 4, 16, 64, 128, 256):
                r2p, _ = fit_mlp_custom(erL, np.hstack([StL, pj, MtL]), Z_ep[erL, trL], steps=350, width=128)
                row_p.append(f"L{L}={r2p:+.4f}")
            if L in (1, 2, 4, 8, 16, 32, 64):
                _, oof_AL = fit_mlp_custom(erL, np.hstack([StL, SjL, SjL - StL, pj, MtL]), A[erL, trL], steps=600, width=256)
                mse_AL = float(np.mean((A[erL, trL] - oof_AL) ** 2))
                row_a.append(f"L{L}={1.0 - mse_AL/mse_A0:+.3f}")
        print("  Z|s_t,s_j,mu_prev : " + " ".join(row_z), flush=True)
        print("  Z|s_t,post,mu_prev: " + " ".join(row_p), flush=True)
        print("  dR2(A|s_j beyond mu): " + " ".join(row_a), flush=True)

    print(f"\nDiag2 done in {time.perf_counter()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
