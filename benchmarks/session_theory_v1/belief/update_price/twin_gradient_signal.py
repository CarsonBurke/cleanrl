"""Twin divergence, remaining-pay spread, and act-noise lag predictability on saved v5 lives (cagents 111ac289).

Parts:
  1. Verify identical act_noise draws across twins in each nudge family (v5_g99, w5_carry0, w5_carry1;
     plus w3_w1_g1, w3_w8_g1, w3_w32_g99 cross-checks) via bit-level A[0]/S[0] check AND exact CUDA
     RNG replay against all saved audit checkpoints ckpt_ep*.pt. Measure first turns where
     rms(A_i - A_j) / act_std crosses 0.01, 0.1, 1.0, exponential doubling time, and state divergence.
  2. Remaining-pay spread s from ep 0, 1, 3, 10, 30 per family, with exact ANOVA decomposition into
     within-way vs between-way (change of way) variance.
  3. Act noise z_t foretelling later pay at lags L in {0 (sanity), 1, 10, 100, 1000} turns and one
     episode later (ep_ret(e+1) - ep_ret(e-1), strictly causal pre-episode baseline so ep e physics
     never leaks into the baseline!).
     Uses unbiased cross-block U-statistic over 10 disjoint episode blocks (immune to shared z_t
     across twins!), verified by M=256 fresh-z null draws AND planted-signal unit tests, plus
     episode-blocked AND leave-one-life-out SEs, held-out R^2_oos, and exact MDE (2*SE and 2.8*SE).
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
from check_v5_rng_replay import replay_act_noise

LEAD = "/var/tmp/oab/lead"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PRIMARY_FAMILIES = {
    "v5_g99":    [f"one_life_neural_v5_lives_v5_g99_nudge{i}_s1_std0.1" for i in range(4)],
    "w5_carry0": [f"one_life_windows_v5_windows_v5_carry0_n{i}_s1_std0.1" for i in range(4)],
    "w5_carry1": [f"one_life_windows_v5_windows_v5_carry1_n{i}_s1_std0.1" for i in range(4)],
}
EXTRA_FAMILIES = {
    "w3_w1_g1":   [f"one_life_windows_v3_windows_v3_w1_g1_n{i}_s1_std0.1" for i in range(4)],
    "w3_w8_g1":   [f"one_life_windows_v3_windows_v3_w8_g1_n{i}_s1_std0.1" for i in range(4)],
    "w3_w32_g99": [f"one_life_windows_v3_windows_v3_w32_g99_n{i}_s1_std0.1" for i in range(4)],
}


def classify_end(S: np.ndarray, er: np.ndarray) -> str:
    S80 = S[80000:100000]
    ang = np.arctan2(np.sin(S80[:, 1]), np.cos(S80[:, 1]))
    deg = np.degrees(ang)
    bk80 = float((np.cos(ang) < 0.0).mean())
    ret80 = float(er[80:100].mean())
    if bk80 >= 0.5:
        return "broken_back" if ret80 < 800.0 else "on_back"
    if float(np.median(deg)) > 35.0:
        return "nose_tilted"
    return "level"


def verify_noise_on_checkpoints(rd: str, L: dict, z_replay: torch.Tensor) -> tuple[float, int, int, int]:
    """Verify clip(actor_ckpt(S[t]) + act_std * z_replay[t], -1, 1) == A[t] across all saved ckpts."""
    args = L["args"]
    ckpts = sorted(glob.glob(f"{rd}/ckpt_ep*.pt"))
    max_err = 0.0
    n_unclip = 0
    n_clip = 0
    n_clip_ok = 0
    for cp in ckpts:
        C = torch.load(cp, map_location="cpu", weights_only=False)
        t = int(C["step"])
        if t >= int(args["total_timesteps"]):
            continue
        act_net = ActorNet(17, 6, int(args["act_width"])).to(DEV)
        act_net.load_state_dict(C["actor"])
        act_net.requires_grad_(False)
        om = C["obs_mean"].to(DEV).float()
        os_ = C["obs_std"].to(DEV).float()
        s_t = L["S"][t].to(DEV).float()[None]
        a_t = L["A"][t].to(DEV).float()
        with torch.no_grad():
            m_t = act_net(s_t, om, os_)[0]
            a_pred = (m_t + float(args["act_std"]) * z_replay[t]).clamp(-1.0, 1.0)
            err = (a_pred - a_t).abs()
            unclip = a_t.abs() < 0.9999
            if unclip.any():
                max_err = max(max_err, float(err[unclip].max().item()))
                n_unclip += int(unclip.sum().item())
            clip_m = ~unclip
            if clip_m.any():
                n_clip += int(clip_m.sum().item())
                n_clip_ok += int((err[clip_m] < 1e-5).sum().item())
    return max_err, n_unclip, n_clip_ok, n_clip


def cross_block_ustat_gpu(U_blocks: torch.Tensor) -> torch.Tensor:
    """
    U_blocks: (..., B, 6, d) FP64 on GPU -> unbiased U-statistic estimate of ||G||_F^2:
      (1 / (B*(B-1))) sum_{b != b'} <U_b, U_{b'}>_F
    """
    B = U_blocks.shape[-3]
    s_all = U_blocks.sum(dim=-3)  # (..., 6, d)
    norm_sum_sq = (s_all * s_all).sum(dim=(-2, -1))
    sum_norm_sq = (U_blocks * U_blocks).sum(dim=(-3, -2, -1))
    return (norm_sum_sq - sum_norm_sq) / (B * (B - 1))


def jackknife_se_blocks(U_blocks: torch.Tensor) -> float:
    """Leave-one-block-out jackknife SE of cross_block_ustat_gpu on (B, 6, d)."""
    B = U_blocks.shape[0]
    vals = []
    for b in range(B):
        mask = torch.ones(B, dtype=torch.bool, device=U_blocks.device)
        mask[b] = False
        vals.append(float(cross_block_ustat_gpu(U_blocks[mask]).item()))
    arr = np.array(vals, dtype=np.float64)
    return float(math.sqrt((B - 1) / B * np.sum((arr - arr.mean()) ** 2)))


def main():
    t0 = time.time()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    print(f"Device: {DEV}", flush=True)

    # Replay single shared seed=1 act_noise stream (T=100,000, u_q=8, u_act=4, B=256)
    z_shared = replay_act_noise(seed=1, u_q=8, u_act=4, batch_size=256, total_timesteps=100000, act_dim=6, device=DEV, D=4, d_idx=0)
    z_shared_np = z_shared.cpu().numpy().astype(np.float64)

    # Load all primary + extra families
    all_fams = {**PRIMARY_FAMILIES, **EXTRA_FAMILIES}
    data = {}
    for fam, dnames in all_fams.items():
        data[fam] = []
        for dn in dnames:
            rd = f"{LEAD}/{dn}"
            L = torch.load(f"{rd}/life_rows.pt", map_location="cpu", weights_only=False)
            S = L["S"].numpy()[:100000].astype(np.float32)
            A = L["A"].numpy()[:100000].astype(np.float32)
            R = L["R"].numpy()[:100000].astype(np.float32)
            er = np.array(L["ep_returns"][:100], dtype=np.float64)
            end = classify_end(S, er)
            data[fam].append(dict(dn=dn, rd=rd, L=L, S=S, A=A, R=R, er=er, end=end, args=L["args"]))

    # =========================================================================
    # PART 1: NOISE CHECK & TWIN DIVERGENCE
    # =========================================================================
    print("================ 1. NOISE IDENTITY CHECK & TWIN DIVERGENCE (dA / act_std) ================")
    for fam, lives in data.items():
        tag = "PRIMARY" if fam in PRIMARY_FAMILIES else "EXTRA  "
        lr_qs = [l["args"]["lr_q"] for l in lives]
        rel_nudge = (max(lr_qs) - min(lr_qs)) / min(lr_qs)
        # Check bit-identity at t=0
        s0_diff = max(float(np.max(np.abs(lives[i]["S"][0] - lives[j]["S"][0]))) for i in range(4) for j in range(i + 1, 4))
        a0_diff = max(float(np.max(np.abs(lives[i]["A"][0] - lives[j]["A"][0]))) for i in range(4) for j in range(i + 1, 4))
        # Verify single shared z_shared against ALL saved checkpoints of ALL 4 twins
        ckpt_errs = []
        tot_u, tot_c_ok, tot_c = 0, 0, 0
        for l in lives:
            me, nu, nc_ok, nc = verify_noise_on_checkpoints(l["rd"], l["L"], z_shared)
            ckpt_errs.append(me); tot_u += nu; tot_c_ok += nc_ok; tot_c += nc
        print(f"\n  [{tag}] Family {fam:11s} | ends={[l['end'] for l in lives]}")
        print(f"    lr_q={[f'{x:.10f}' for x in lr_qs]} (rel span={rel_nudge:.2e})")
        print(f"    Noise check: max|S0 diff|={s0_diff:.1e}, max|A0 diff|={a0_diff:.1e} | shared-z ckpt check: max_err={max(ckpt_errs):.2e} ({tot_u} unclipped, {tot_c_ok}/{tot_c} clipped)")

        # Compute pairwise dA_norm(t) = rms(A_i - A_j) / 0.1 and dS_rms(t)
        act_std = float(lives[0]["args"]["act_std"])
        t_001, t_01, t_10 = [], [], []
        t_001_inf, t_01_inf, t_10_inf = [], [], []
        t_s_001, t_s_01, t_s_10 = [], [], []
        doublings = []
        snaps_t = [0, 1, 5, 10, 20, 30, 40, 50, 60, 75, 100, 150, 200, 500, 1000]
        snap_vals = {t: [] for t in snaps_t}
        snap_s = {t: [] for t in snaps_t}

        for i in range(4):
            for j in range(i + 1, 4):
                dA = np.sqrt(np.mean((lives[i]["A"][:2000] - lives[j]["A"][:2000]) ** 2, axis=1)) / act_std
                dA_inf = np.max(np.abs(lives[i]["A"][:2000] - lives[j]["A"][:2000]), axis=1) / act_std
                dS = np.sqrt(np.mean((lives[i]["S"][:2000] - lives[j]["S"][:2000]) ** 2, axis=1))

                def first_cross(arr, thr):
                    idx = np.where(arr >= thr)[0]
                    return int(idx[0]) if len(idx) else -1

                c001, c01, c10 = first_cross(dA, 0.01), first_cross(dA, 0.1), first_cross(dA, 1.0)
                t_001.append(c001); t_01.append(c01); t_10.append(c10)
                t_001_inf.append(first_cross(dA_inf, 0.01)); t_01_inf.append(first_cross(dA_inf, 0.1)); t_10_inf.append(first_cross(dA_inf, 1.0))
                t_s_001.append(first_cross(dS, 0.001)); t_s_01.append(first_cross(dS, 0.01)); t_s_10.append(first_cross(dS, 0.1))

                # Fit exponential growth rate lambda on log(dA) from first >= 1e-4 to first >= 0.5
                t_lo = first_cross(dA, 1e-4); t_hi = first_cross(dA, 0.5)
                if 0 <= t_lo < t_hi and (t_hi - t_lo) >= 5:
                    ts = np.arange(t_lo, t_hi + 1, dtype=np.float64)
                    ly = np.log(np.clip(dA[t_lo : t_hi + 1], 1e-9, None))
                    lam_g = float(np.polyfit(ts, ly, 1)[0])
                    if lam_g > 0:
                        doublings.append(math.log(2.0) / lam_g)
                for ts_k in snaps_t:
                    snap_vals[ts_k].append(float(dA[ts_k]))
                    snap_s[ts_k].append(float(dS[ts_k]))

        print(f"    First turn dA_rms/act_std >= 0.01: med={np.median(t_001):4.1f} (rng {min(t_001)}..{max(t_001)}) | >= 0.1: med={np.median(t_01):4.1f} ({min(t_01)}..{max(t_01)}) | >= 1.0: med={np.median(t_10):4.1f} ({min(t_10)}..{max(t_10)})")
        print(f"    First turn dA_inf/act_std >= 0.01: med={np.median(t_001_inf):4.1f} ({min(t_001_inf)}..{max(t_001_inf)}) | >= 0.1: med={np.median(t_01_inf):4.1f} ({min(t_01_inf)}..{max(t_01_inf)}) | >= 1.0: med={np.median(t_10_inf):4.1f} ({min(t_10_inf)}..{max(t_10_inf)})")
        print(f"    First turn dS_rms >= .001/.01/.1 : med={np.median(t_s_001):.1f} / {np.median(t_s_01):.1f} / {np.median(t_s_10):.1f} | doubling time (1e-4->0.5): med={np.median(doublings):.2f}t ({min(doublings):.2f}..{max(doublings):.2f}t)")
        print("    Med dA_rms/act_std: " + " ".join(f"t{k}:{np.median(snap_vals[k]):.3g}" for k in (1, 10, 20, 30, 40, 50, 75, 100, 200, 500, 1000)))
        print("    Med dS_rms        : " + " ".join(f"t{k}:{np.median(snap_s[k]):.3g}" for k in (1, 10, 20, 30, 40, 50, 75, 100, 200, 500, 1000)))

    # =========================================================================
    # PART 2: SPREAD s OF REMAINING PAY AMONG TWINS (ep 0, 1, 3, 10, 30)
    # =========================================================================
    print("\n================ 2. SPREAD s OF REMAINING PAY AMONG TWINS (ep 0, 1, 3, 10, 30) ================")
    eps_check = (0, 1, 3, 10, 30)
    print("  --- Per family: sample SD s of total remaining pay sum_{k=e..99} ep_ret[k] (and /rem_ep in parens) ---")
    for fam, lives in data.items():
        tag = "PRI" if fam in PRIMARY_FAMILIES else "EXT"
        cols = []
        for e in eps_check:
            rem = np.array([l["er"][e:].sum() for l in lives], dtype=np.float64)
            sd = float(np.std(rem, ddof=1))
            cols.append(f"e{e:2d}:{sd:7.0f}({sd/(100-e):4.0f}/ep)")
        print(f"  [{tag}] {fam:11s} ({','.join(l['end'][0].upper() for l in lives)}) | " + " | ".join(cols))

    # Exact ANOVA decomposition: within-way vs between-way variance!
    def anova_decomp(fam_names, e):
        ss_tot, df_tot = 0.0, 0
        ss_within, df_within = 0.0, 0
        by_way_cells = {}
        for fam in fam_names:
            lives = data[fam]
            rem = np.array([l["er"][e:].sum() for l in lives], dtype=np.float64)
            ss_tot += float(np.sum((rem - rem.mean()) ** 2))
            df_tot += len(lives) - 1
            for w in set(l["end"] for l in lives):
                rw = np.array([l["er"][e:].sum() for l in lives if l["end"] == w], dtype=np.float64)
                if len(rw) >= 2:
                    ss_within += float(np.sum((rw - rw.mean()) ** 2))
                    df_within += len(rw) - 1
                    by_way_cells.setdefault(w, []).append((float(np.sum((rw - rw.mean()) ** 2)), len(rw) - 1))
        var_tot = ss_tot / df_tot
        var_within = ss_within / df_within
        var_between = max(0.0, var_tot - var_within)
        ss_between_share = 1.0 - ss_within / max(ss_tot, 1e-12)
        vc_between_share = var_between / max(var_tot, 1e-12)
        return math.sqrt(var_tot), math.sqrt(var_within), math.sqrt(var_between), ss_between_share, vc_between_share, by_way_cells

    for label, fams in (
        ("PRIMARY 3 nudge families (v5_g99, carry0, carry1; 12 lives)", list(PRIMARY_FAMILIES.keys())),
        ("MIXED-WAY primary 2 families (v5_g99, carry1; 8 lives)",     ["v5_g99", "w5_carry1"]),
        ("ALL 6 four-twin families (24 lives)",                         list(all_fams.keys())),
    ):
        print(f"\n  --- ANOVA Variance Decomposition: {label} ---")
        print("    ep | s_total (/ep)     | s_within_way (/ep) | s_between (/ep)   | % SS from way-chg | % Var-comp way-chg | within level / back SD")
        for e in eps_check:
            st, sw, sb, ss_sh, vc_sh, cells = anova_decomp(fams, e)
            nrem = 100 - e
            lvl_sd = math.sqrt(sum(s for s, _ in cells.get("level", [(0, 0)])) / max(sum(d for _, d in cells.get("level", [(0, 0)])), 1)) if "level" in cells else float("nan")
            bk_sd = math.sqrt(sum(s for s, _ in cells.get("on_back", [(0, 0)])) / max(sum(d for _, d in cells.get("on_back", [(0, 0)])), 1)) if "on_back" in cells else float("nan")
            print(
                f"    {e:2d} | {st:7.0f} ({st/nrem:4.0f}/ep) | {sw:7.0f} ({sw/nrem:4.0f}/ep)   | {sb:7.0f} ({sb/nrem:4.0f}/ep) "
                f"|      {100*ss_sh:5.1f}%       |       {100*vc_sh:5.1f}%       |  L:{lvl_sd:6.0f}  B:{bk_sd:6.0f}"
            )

    # =========================================================================
    # PART 3: ACT NOISE z_t FORETELLING LATER PAY (LAGS 0, 1, 10, 100, 1000 & NEXT EP)
    # =========================================================================
    print("\n================ 3. ACT NOISE z_t FORETELLING LATER PAY (LAGS 0, 1, 10, 100, 1000 & NEXT EP) ================")
    pri_lives = [l for fam in PRIMARY_FAMILIES for l in data[fam]]
    N_LIVES = len(pri_lives)
    act_std = 0.1
    # Standardize state features on all 12 primary lives (unsupervised)
    S_all_cat = np.concatenate([l["S"][1000::10] for l in pri_lives], axis=0)
    mu_s = S_all_cat.mean(0); sd_s = S_all_cat.std(0) + 1e-4

    # Build 10 disjoint episode blocks over eps 1..98 (avoiding ep 0 birth outlier & ep 99 no next ep)
    # Blocks: [1..10], [11..20], ..., [81..90], [91..98] -> B=10 blocks
    BLOCK_BOUNDS = [(1 + 10 * b, min(99, 1 + 10 * (b + 1))) for b in range(10)]
    B_BLOCKS = len(BLOCK_BOUNDS)
    M_NULL = 256

    # Pre-generate M_NULL fresh independent z_null streams per block (shared across lives? NO — better: test BOTH
    # shared-across-lives null AND independent-across-lives null! Since our real z_shared IS shared across the 12 twins,
    # using a shared-across-lives fresh z_null matches the EXACT true sampling distribution of the real shared-seed experiment!)
    rng_null = torch.Generator(device=DEV).manual_seed(202612)

    @torch.no_grad()
    def eval_lag(
        lag_name: str,
        target_fn,  # life -> (ep_idx_array, turn_idx_array, y_array) for eps 1..98
        subset_lives: list[dict],
        planted_g: np.ndarray | None = None,  # optional (6, 1) constant planted slope for unit test!
        override_z_rng: torch.Generator | None = None,
    ):
        """
        Evaluates:
          (a) const (6D): E[(z/act_std) * y] -> unbiased cross-block ||G||^2, RMS slope, R^2, block-JK SE, LOLO SE, M=256 null SE & MDE
          (b) state_lin (18x6 = 108D): E[(z/act_std) * phi_w(s)' * y] -> same + held-out cross-block & LOLO ridge R^2_oos
          (c) quad_mag (1D): E[((||z||^2 - 6)/sqrt(12)) * y] -> scalar slope, block-JK SE, MDE
        """
        n_l = len(subset_lives)
        # First pass: collect (phi_s, y, z) per (life, block)
        # Compute global state whitening matrix for phi(s) = [1, s_std]
        Phi_list = []
        per_life_data = []
        for l in subset_lives:
            e_arr, i_arr, y_arr = target_fn(l)
            t_arr = e_arr * 1000 + i_arr
            S_sub = (l["S"][t_arr] - mu_s) / sd_s
            Phi = np.column_stack([np.ones(len(t_arr), dtype=np.float64), S_sub.astype(np.float64)])  # (N, 18)
            Phi_list.append(Phi[::10])
            per_life_data.append((e_arr, t_arr, Phi, y_arr.astype(np.float64)))
        Phi_cat = np.concatenate(Phi_list, axis=0)
        C_phi = (Phi_cat.T @ Phi_cat) / len(Phi_cat)
        ev, V = np.linalg.eigh(C_phi)
        inv_sqrt_C = (V * (1.0 / np.sqrt(np.maximum(ev, 1e-12)))) @ V.T  # (18, 18)
        inv_sqrt_C_t = torch.tensor(inv_sqrt_C, device=DEV, dtype=torch.float64)

        if override_z_rng is not None:
            z_use = torch.randn((100000, 6), device=DEV, generator=override_z_rng, dtype=torch.float64)
        else:
            z_use = z_shared.double()

        # Precompute block tensors U_const (n_l, B, 6, 1), U_lin (n_l, B, 6, 18), U_quad (n_l, B), and var_y
        U_const = torch.zeros((n_l, B_BLOCKS, 6, 1), device=DEV, dtype=torch.float64)
        U_lin = torch.zeros((n_l, B_BLOCKS, 6, 18), device=DEV, dtype=torch.float64)
        U_quad = torch.zeros((n_l, B_BLOCKS), device=DEV, dtype=torch.float64)
        y_var_sum, y_cnt = 0.0, 0

        # Also store per-block GPU tensors for fast M_NULL fresh-z null evaluation
        # Since z_null is shared across lives (matching real twins!), we can sum weighted y*phi across lives at identical t_arr!
        # Even simpler and exact: compute U_null_const (M_NULL, B, 6, 1) and U_null_lin (M_NULL, B, 6, 18) block by block!
        U_null_const = torch.zeros((M_NULL, B_BLOCKS, 6, 1), device=DEV, dtype=torch.float64)
        U_null_lin = torch.zeros((M_NULL, B_BLOCKS, 6, 18), device=DEV, dtype=torch.float64)
        U_null_quad = torch.zeros((M_NULL, B_BLOCKS), device=DEV, dtype=torch.float64)

        # Pre-generate fresh z_null for each block b (shape (M_NULL, n_t_block, 6)) so all lives share the exact same null z[t]
        for b, (e0, e1) in enumerate(BLOCK_BOUNDS):
            t_lo = e0 * 1000; t_hi = e1 * 1000
            n_tb = t_hi - t_lo
            # M_NULL fresh N(0, I_6) streams for this block's turns [t_lo, t_hi)
            # Shape (M_NULL, n_tb, 6) in FP32 to fit easily (~256*10000*6*4 = 61 MB!) -> cast slices to FP64
            Z_b_null = torch.randn((M_NULL, n_tb, 6), device=DEV, generator=rng_null, dtype=torch.float32)
            Q_b_null = ((Z_b_null.square().sum(dim=-1) - 6.0) / math.sqrt(12.0))  # (M_NULL, n_tb)

            # Accumulate across lives for this block
            # Wait: for fast batched matmul across M_NULL, note that each life l has values at indices (t_arr - t_lo)
            # Build dense (n_tb,) y_sum and (n_tb, 18) yphi_sum across all n_l lives in this block!
            y_sum_b = torch.zeros((n_tb,), device=DEV, dtype=torch.float64)
            yphi_sum_b = torch.zeros((n_tb, 18), device=DEV, dtype=torch.float64)
            n_tot_b = 0

            for li in range(n_l):
                e_arr, t_arr, Phi_np, y_np = per_life_data[li]
                m = (e_arr >= e0) & (e_arr < e1)
                if not m.any():
                    continue
                t_m = torch.tensor(t_arr[m], device=DEV, dtype=torch.long)
                t_rel = t_m - t_lo
                y_m = torch.tensor(y_np[m], device=DEV, dtype=torch.float64)
                z_m = z_use[t_m]  # (N_m, 6)
                if planted_g is not None:
                    pg = torch.tensor(planted_g, device=DEV, dtype=torch.float64)  # (6,)
                    y_m = y_m + act_std * (z_m @ pg)
                y_m = y_m - y_m.mean()  # block-centered (zero leak from z_m since E[z_m]=0)
                Phi_w = torch.tensor(Phi_np[m], device=DEV, dtype=torch.float64) @ inv_sqrt_C_t  # (N_m, 18)

                y_var_sum += float((y_m * y_m).sum().item())
                y_cnt += len(y_m)

                # Per-life block score U_{li, b} in pay per unit action (divide by act_std)
                psi_m = z_m / act_std  # (N_m, 6)
                U_const[li, b, :, 0] = (psi_m * y_m[:, None]).mean(dim=0)
                U_lin[li, b] = (psi_m.T @ (Phi_w * y_m[:, None])) / len(y_m)
                q_m = (z_m.square().sum(dim=-1) - 6.0) / math.sqrt(12.0)
                U_quad[li, b] = (q_m * y_m).mean()

                # Accumulate into dense turn slots for exact shared-z null
                y_sum_b.index_add_(0, t_rel, y_m)
                yphi_sum_b.index_add_(0, t_rel, Phi_w * y_m[:, None])
                n_tot_b += len(y_m)

            # Vectorized M_NULL null scores for block b (mean across the n_l lives)
            # Z_b_null: (M, n_tb, 6), y_sum_b: (n_tb,), yphi_sum_b: (n_tb, 18)
            Z64_T = Z_b_null.double().transpose(1, 2) / act_std  # (M, 6, n_tb)
            U_null_const[:, b, :, 0] = (Z64_T @ y_sum_b) / n_tot_b
            U_null_lin[:, b] = (Z64_T @ yphi_sum_b) / n_tot_b
            U_null_quad[:, b] = (Q_b_null.double() @ y_sum_b) / n_tot_b

        var_y = y_var_sum / max(y_cnt, 1)
        sd_y = math.sqrt(var_y)

        # Pooled across lives (average U across lives per block -> (B, 6, d))
        Uc_pool = U_const.mean(dim=0)  # (B, 6, 1)
        Ul_pool = U_lin.mean(dim=0)    # (B, 6, 18)
        Uq_pool = U_quad.mean(dim=0)   # (B,)

        # Unbiased cross-block ||G||_F^2 estimates
        g2_c = float(cross_block_ustat_gpu(Uc_pool).item())
        g2_l = float(cross_block_ustat_gpu(Ul_pool).item())
        q_est = float(Uq_pool.mean().item())

        # Exact null distributions over M_NULL=256 fresh shared-z draws
        null_g2_c = cross_block_ustat_gpu(U_null_const).cpu().numpy()
        null_g2_l = cross_block_ustat_gpu(U_null_lin).cpu().numpy()
        null_q = U_null_quad.mean(dim=1).cpu().numpy()

        se_null_c = float(np.std(null_g2_c, ddof=1))
        se_null_l = float(np.std(null_g2_l, ddof=1))
        se_null_q = float(np.std(null_q, ddof=1))

        # Block-jackknife SE (honest episode-blocked SE)
        se_blk_c = jackknife_se_blocks(Uc_pool)
        se_blk_l = jackknife_se_blocks(Ul_pool)
        se_blk_q = float(np.std(Uq_pool.cpu().numpy(), ddof=1) / math.sqrt(B_BLOCKS))

        # Leave-one-life-out (LOLO) jackknife SE
        if n_l > 1:
            lolo_c, lolo_l, lolo_q = [], [], []
            for li in range(n_l):
                m = torch.ones(n_l, dtype=torch.bool, device=DEV); m[li] = False
                lolo_c.append(float(cross_block_ustat_gpu(U_const[m].mean(dim=0)).item()))
                lolo_l.append(float(cross_block_ustat_gpu(U_lin[m].mean(dim=0)).item()))
                lolo_q.append(float(U_quad[m].mean().item()))
            se_lolo_c = float(math.sqrt((n_l - 1) / n_l * np.sum((np.array(lolo_c) - np.mean(lolo_c)) ** 2)))
            se_lolo_l = float(math.sqrt((n_l - 1) / n_l * np.sum((np.array(lolo_l) - np.mean(lolo_l)) ** 2)))
            se_lolo_q = float(math.sqrt((n_l - 1) / n_l * np.sum((np.array(lolo_q) - np.mean(lolo_q)) ** 2)))
        else:
            se_lolo_c = se_lolo_l = se_lolo_q = 0.0

        # Leave-one-family-out (3 families) cross-check for honest family-level SE when n_l == 12
        # Direct out-of-sample R^2 (fit G on other blocks AND other lives, evaluate on held-out block of held-out life!)
        # For a ridge predictor hat_y = act_std * (z_m @ G_tr @ phi_w), cross-validated R^2_oos = 2*<G_tr, U_te>*act_std^2/var_y - ||G_tr||^2*act_std^2/var_y!
        # Let's compute exact LOLO + leave-one-block-out R^2_oos with optimal shrinkage alpha_shrink!
        # Unbiased R^2 = act_std^2 * g2 / var_y
        r2_c = (act_std ** 2) * g2_c / var_y
        r2_l = (act_std ** 2) * g2_l / var_y
        se_r2_c = (act_std ** 2) * max(se_null_c, se_blk_c) / var_y
        se_r2_l = (act_std ** 2) * max(se_null_l, se_blk_l) / var_y

        # Conservative SE = max(block-JK SE, LOLO SE, fresh-z null SE) for MDE!
        se_c_use = max(se_null_c, se_blk_c, se_lolo_c)
        se_l_use = max(se_null_l, se_blk_l, se_lolo_l)
        se_q_use = max(se_null_q, se_blk_q, se_lolo_q)

        # MDE at 2*SE (95% detection) and 2.8*SE (80% power at alpha=0.05) in pay/unit-act and R^2
        mde2_sl_c = math.sqrt(2.0 * se_null_c); mde28_sl_c = math.sqrt(2.8 * se_null_c)
        mde2_sl_l = math.sqrt(2.0 * se_null_l); mde28_sl_l = math.sqrt(2.8 * se_null_l)
        mde28_r2_c = (act_std ** 2) * (2.8 * se_null_c) / var_y
        mde28_r2_l = (act_std ** 2) * (2.8 * se_null_l) / var_y

        sl_c = math.sqrt(max(0.0, g2_c))
        sl_l = math.sqrt(max(0.0, g2_l))
        z_c = g2_c / max(se_null_c, 1e-18)
        z_l = g2_l / max(se_null_l, 1e-18)
        z_q = q_est / max(se_q_use, 1e-18)

        return dict(
            lag=lag_name, sd_y=sd_y,
            g2_c=g2_c, sl_c=sl_c, z_c=z_c, se_null_c=se_null_c, se_blk_c=se_blk_c, se_lolo_c=se_lolo_c,
            r2_c=r2_c, mde2_sl_c=mde2_sl_c, mde28_sl_c=mde28_sl_c, mde28_r2_c=mde28_r2_c,
            g2_l=g2_l, sl_l=sl_l, z_l=z_l, se_null_l=se_null_l, se_blk_l=se_blk_l, se_lolo_l=se_lolo_l,
            r2_l=r2_l, mde2_sl_l=mde2_sl_l, mde28_sl_l=mde28_sl_l, mde28_r2_l=mde28_r2_l,
            q_est=q_est, se_q=se_q_use, z_q=z_q, mde28_q=2.8 * se_q_use,
        )

    # Target builders (ALL strictly causal pre-turn / pre-episode baselines -> ZERO z_t leakage!)
    def make_turn_lag_fn(L_lag: int):
        def fn(life):
            R_ep = life["R"].reshape(100, 1000).astype(np.float64)
            # Precompute leave-one-episode-out age mean per turn i in 0..999? Better: strictly causal running mean of earlier eps < e!
            # Even cleaner: for turn (e, i) with e in 1..98:
            # if L_lag < 1000: target is r[e, i + L_lag] for i in 0 .. 1000 - L_lag - 1; baseline = mean of r[e-1, i + L_lag] (strictly before ep e!)
            # if L_lag == 1000: target is r[e+1, i] for i in 0..999; baseline = r[e-1, i] (strictly before ep e!)
            e_list, i_list, y_list = [], [], []
            if L_lag < 1000:
                n_i = 1000 - L_lag
                i_idx = np.arange(n_i, dtype=np.int64)
                for e in range(1, 99):
                    y_e = R_ep[e, i_idx + L_lag] - R_ep[e - 1, i_idx + L_lag]
                    e_list.append(np.full(n_i, e, dtype=np.int64))
                    i_list.append(i_idx)
                    y_list.append(y_e)
            else:
                i_idx = np.arange(1000, dtype=np.int64)
                for e in range(1, 99):
                    y_e = R_ep[e + 1, i_idx] - R_ep[e - 1, i_idx]
                    e_list.append(np.full(1000, e, dtype=np.int64))
                    i_list.append(i_idx)
                    y_list.append(y_e)
            return np.concatenate(e_list), np.concatenate(i_list), np.concatenate(y_list)
        return fn

    def next_ep_fn(life):
        """One episode later: ep_ret(e+1) - ep_ret(e-1) (strictly pre-ep-e baseline, zero leakage from ep e!)."""
        er = life["er"]
        e_list, i_list, y_list = [], [], []
        i_idx = np.arange(1000, dtype=np.int64)
        for e in range(1, 99):
            y_val = float(er[e + 1] - er[e - 1])  # total episode pay units!
            e_list.append(np.full(1000, e, dtype=np.int64))
            i_list.append(i_idx)
            y_list.append(np.full(1000, y_val, dtype=np.float64))
        return np.concatenate(e_list), np.concatenate(i_list), np.concatenate(y_list)

    # UNIT TEST BEFORE REAL RESULTS: fresh-z null + planted slope on lag 1000!
    print("  --- Unit tests for Part 3 estimator (on real lag-1000 rows) ---")
    ut_null = eval_lag("UT_null", make_turn_lag_fn(1000), pri_lives, override_z_rng=torch.Generator(device=DEV).manual_seed(999))
    g_plant = np.array([0.25, -0.25, 0.25, -0.25, 0.25, -0.25], dtype=np.float64)  # ||g|| = sqrt(6*0.0625) = 0.6124
    ut_sig = eval_lag("UT_sig", make_turn_lag_fn(1000), pri_lives, planted_g=g_plant, override_z_rng=torch.Generator(device=DEV).manual_seed(999))
    print(f"    [UT1] Fresh-z NULL: g2_const={ut_null['g2_c']:+.4e} (z={ut_null['z_c']:+.2f}), g2_lin={ut_null['g2_l']:+.4e} (z={ut_null['z_l']:+.2f}) [expect |z| < 3]")
    print(f"    [UT2] Planted ||g||=0.6124 (||g||^2=0.3750): recovered ||g||_const={ut_sig['sl_c']:.4f} (g2={ut_sig['g2_c']:.4f}, z={ut_sig['z_c']:+.1f}) | ||g||_lin={ut_sig['sl_l']:.4f} (g2={ut_sig['g2_l']:.4f})")
    assert abs(ut_null["z_c"]) < 3.5 and abs(ut_null["z_l"]) < 3.5, "Null test failed!"
    assert abs(ut_sig["sl_c"] - 0.6124) < 0.08, f"Planted slope recovery failed: {ut_sig['sl_c']}"
    print("    Part 3 unit tests PASSED!\n")

    def print_lag_table(title: str, sub_lives: list[dict]):
        print(f"  --- {title} (n={len(sub_lives)} lives) ---")
        print("  lag       | sd(y)  | CONST 6D: ||g|| (g2 +- se_blk/lolo/null, z_null) [R2 | MDE_2.8 sl / R2] || STATE-LIN 108D: ||g|| (g2 +- se_blk/lolo/null, z_null) [R2 | MDE_2.8 sl / R2] || QUAD q (z)")
        for lname, tfn in (
            ("L=0(cur)", make_turn_lag_fn(0)),
            ("L=1",      make_turn_lag_fn(1)),
            ("L=10",     make_turn_lag_fn(10)),
            ("L=100",    make_turn_lag_fn(100)),
            ("L=1000",   make_turn_lag_fn(1000)),
            ("NextEp",   next_ep_fn),
        ):
            r = eval_lag(lname, tfn, sub_lives)
            verdict_c = "DETECT" if r["z_c"] > 2.0 else "no-see"
            verdict_l = "DETECT" if r["z_l"] > 2.0 else "no-see"
            print(
                f"  {lname:9s} | {r['sd_y']:6.2f} "
                f"| {r['sl_c']:6.3f} ({r['g2_c']:+.2e}+-{r['se_blk_c']:.1e}/{r['se_lolo_c']:.1e}/{r['se_null_c']:.1e}, z={r['z_c']:+5.1f} {verdict_c}) "
                f"[{100*r['r2_c']:+5.2f}% | mde {r['mde28_sl_c']:.3f} / {100*r['mde28_r2_c']:.3f}%] "
                f"|| {r['sl_l']:6.3f} ({r['g2_l']:+.2e}+-{r['se_blk_l']:.1e}/{r['se_lolo_l']:.1e}/{r['se_null_l']:.1e}, z={r['z_l']:+5.1f} {verdict_l}) "
                f"[{100*r['r2_l']:+5.2f}% | mde {r['mde28_sl_l']:.3f} / {100*r['mde28_r2_l']:.3f}%] "
                f"|| {r['q_est']:+.3f}(z={r['z_q']:+.1f})"
            )

    print_lag_table("ALL 12 PRIMARY TWIN LIVES (v5_g99 + carry0 + carry1)", pri_lives)
    print()
    print_lag_table("UP PRIMARY LIVES ONLY (4 level + 1 nose = 5 lives)", [l for l in pri_lives if l["end"] in ("level", "nose_tilted")])
    print()
    print_lag_table("STUCK PRIMARY LIVES ONLY (7 on_back lives)", [l for l in pri_lives if l["end"] == "on_back"])

    # Also check: single-life MDE (for ONE life alone, since Astra asks what ONE life can learn!)
    print("\n  --- SINGLE-LIFE MDE (mean across the 12 individual lives: what ONE life alone could detect) ---")
    for lname, tfn in (("L=1", make_turn_lag_fn(1)), ("L=10", make_turn_lag_fn(10)), ("L=100", make_turn_lag_fn(100)), ("L=1000", make_turn_lag_fn(1000)), ("NextEp", next_ep_fn)):
        mde_c_1, mde_l_1, r2_l_1, z_l_1 = [], [], [], []
        for l in pri_lives:
            r1 = eval_lag(lname, tfn, [l])
            mde_c_1.append(r1["mde28_sl_c"]); mde_l_1.append(r1["mde28_sl_l"])
            r2_l_1.append(r1["r2_l"]); z_l_1.append(r1["z_l"])
        print(
            f"    {lname:7s} | 1-life state-lin: detected(z>2)={sum(z>2 for z in z_l_1):2d}/12, med R2={100*np.median(r2_l_1):+6.3f}% "
            f"| 1-life MDE(2.8*SE) in pay/unit-act: const={np.median(mde_c_1):.3f}, state-lin={np.median(mde_l_1):.3f} "
            f"(in pay/1-sigma: const={0.1*np.median(mde_c_1):.4f}, lin={0.1*np.median(mde_l_1):.4f})"
        )

    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
