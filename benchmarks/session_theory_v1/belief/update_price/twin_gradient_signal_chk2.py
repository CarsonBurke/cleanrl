"""8-second follow-up to twin_grad_signal (49533):
1. Check Part 3 with causal state-baseline (linear s_t fit on OTHER blocks -> tightest MDE at L=1,10,100)
   AND across all 24 verified shared-z twin lives (6 families).
2. Add RemLife target = sum_{k=e+1..99} (ep_ret[k] - ep_ret[e-1]) (causal whole-remaining-life pay after ep e)
   and check 1-life & 12-life & 24-life MDE directly for Astra's whole-life gradient question!
3. Also report direct out-of-sample cross-block + LOLO R^2_oos alongside unbiased U-statistic R^2.
"""
import math, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "/var/tmp/oab/neon")
from cleanrl.shared.runtime import configure_runtime
from check_v5_rng_replay import replay_act_noise
from twin_gradient_signal import (
    DEV, EXTRA_FAMILIES, LEAD, PRIMARY_FAMILIES, classify_end,
    cross_block_ustat_gpu, jackknife_se_blocks,
)

def main():
    t0 = time.time()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    z_shared = replay_act_noise(seed=1, u_q=8, u_act=4, batch_size=256, total_timesteps=100000, act_dim=6, device=DEV, D=4, d_idx=0).double()

    all_fams = {**PRIMARY_FAMILIES, **EXTRA_FAMILIES}
    pri_lives, all24 = [], []
    for fam, dnames in all_fams.items():
        for dn in dnames:
            L = torch.load(f"{LEAD}/{dn}/life_rows.pt", map_location="cpu", weights_only=False)
            S = L["S"].numpy()[:100000].astype(np.float32)
            R = L["R"].numpy()[:100000].astype(np.float32)
            er = np.array(L["ep_returns"][:100], dtype=np.float64)
            rec = dict(dn=dn, fam=fam, S=S, R=R, er=er, end=classify_end(S, er))
            all24.append(rec)
            if fam in PRIMARY_FAMILIES:
                pri_lives.append(rec)

    S_cat = np.concatenate([l["S"][1000::20] for l in all24], axis=0)
    mu_s = S_cat.mean(0); sd_s = S_cat.std(0) + 1e-4
    BLOCK_BOUNDS = [(1 + 10 * b, min(99, 1 + 10 * (b + 1))) for b in range(10)]
    B_BLOCKS = 10; M_NULL = 256; act_std = 0.1
    rng_null = torch.Generator(device=DEV).manual_seed(202699)

    @torch.no_grad()
    def run_eval(sub_lives, target_fn, use_s_baseline=True):
        n_l = len(sub_lives)
        Phi_list, raw_data = [], []
        for l in sub_lives:
            e_arr, i_arr, y_arr = target_fn(l)
            t_arr = e_arr * 1000 + i_arr
            S_sub = (l["S"][t_arr] - mu_s) / sd_s
            Phi = np.column_stack([np.ones(len(t_arr), dtype=np.float64), S_sub.astype(np.float64)])
            Phi_list.append(Phi[::10])
            raw_data.append((e_arr, t_arr, Phi, y_arr.astype(np.float64)))
        Phi_cat = np.concatenate(Phi_list, axis=0)
        C_phi = (Phi_cat.T @ Phi_cat) / len(Phi_cat)
        ev, V = np.linalg.eigh(C_phi)
        inv_sqrt_C_t = torch.tensor((V * (1.0 / np.sqrt(np.maximum(ev, 1e-12)))) @ V.T, device=DEV, dtype=torch.float64)

        # If use_s_baseline: fit linear s_t baseline per life on OTHER 9 blocks (zero z_t leakage from held-out block!)
        per_life_y = []
        for li in range(n_l):
            e_arr, t_arr, Phi, y_arr = raw_data[li]
            if not use_s_baseline:
                per_life_y.append(y_arr)
                continue
            y_res = np.empty_like(y_arr)
            # Precompute block XtX, Xty
            XtX_b, Xty_b = [], []
            for e0, e1 in BLOCK_BOUNDS:
                m = (e_arr >= e0) & (e_arr < e1)
                Pb = Phi[m]; yb = y_arr[m]
                XtX_b.append(Pb.T @ Pb); Xty_b.append(Pb.T @ yb)
            XtX_tot = sum(XtX_b); Xty_tot = sum(Xty_b)
            reg = np.eye(18) * 1.0; reg[0, 0] = 1e-6
            for b, (e0, e1) in enumerate(BLOCK_BOUNDS):
                m = (e_arr >= e0) & (e_arr < e1)
                w = np.linalg.solve(XtX_tot - XtX_b[b] + reg, Xty_tot - Xty_b[b])
                y_res[m] = y_arr[m] - Phi[m] @ w
            per_life_y.append(y_res)

        U_const = torch.zeros((n_l, B_BLOCKS, 6, 1), device=DEV, dtype=torch.float64)
        U_lin = torch.zeros((n_l, B_BLOCKS, 6, 18), device=DEV, dtype=torch.float64)
        U_null_c = torch.zeros((M_NULL, B_BLOCKS, 6, 1), device=DEV, dtype=torch.float64)
        U_null_l = torch.zeros((M_NULL, B_BLOCKS, 6, 18), device=DEV, dtype=torch.float64)
        y_var_sum, y_cnt = 0.0, 0

        for b, (e0, e1) in enumerate(BLOCK_BOUNDS):
            t_lo = e0 * 1000; t_hi = e1 * 1000; n_tb = t_hi - t_lo
            Z_b_null = torch.randn((M_NULL, n_tb, 6), device=DEV, generator=rng_null, dtype=torch.float32)
            y_sum_b = torch.zeros((n_tb,), device=DEV, dtype=torch.float64)
            yphi_sum_b = torch.zeros((n_tb, 18), device=DEV, dtype=torch.float64)
            n_tot_b = 0
            for li in range(n_l):
                e_arr, t_arr, Phi_np, _ = raw_data[li]
                y_np = per_life_y[li]
                m = (e_arr >= e0) & (e_arr < e1)
                t_m = torch.tensor(t_arr[m], device=DEV, dtype=torch.long)
                y_m = torch.tensor(y_np[m], device=DEV, dtype=torch.float64)
                y_m = y_m - y_m.mean()
                Phi_w = torch.tensor(Phi_np[m], device=DEV, dtype=torch.float64) @ inv_sqrt_C_t
                psi_m = z_shared[t_m] / act_std
                y_var_sum += float((y_m * y_m).sum().item()); y_cnt += len(y_m)
                U_const[li, b, :, 0] = (psi_m * y_m[:, None]).mean(dim=0)
                U_lin[li, b] = (psi_m.T @ (Phi_w * y_m[:, None])) / len(y_m)
                y_sum_b.index_add_(0, t_m - t_lo, y_m)
                yphi_sum_b.index_add_(0, t_m - t_lo, Phi_w * y_m[:, None])
                n_tot_b += len(y_m)
            Z64_T = Z_b_null.double().transpose(1, 2) / act_std
            U_null_c[:, b, :, 0] = (Z64_T @ y_sum_b) / n_tot_b
            U_null_l[:, b] = (Z64_T @ yphi_sum_b) / n_tot_b

        var_y = y_var_sum / max(y_cnt, 1)
        Uc = U_const.mean(dim=0); Ul = U_lin.mean(dim=0)
        g2_c = float(cross_block_ustat_gpu(Uc).item())
        g2_l = float(cross_block_ustat_gpu(Ul).item())
        se_nc = float(np.std(cross_block_ustat_gpu(U_null_c).cpu().numpy(), ddof=1))
        se_nl = float(np.std(cross_block_ustat_gpu(U_null_l).cpu().numpy(), ddof=1))
        se_bc = jackknife_se_blocks(Uc); se_bl = jackknife_se_blocks(Ul)
        if n_l > 1:
            lc = [float(cross_block_ustat_gpu(U_const[torch.arange(n_l)!=i].mean(0)).item()) for i in range(n_l)]
            ll = [float(cross_block_ustat_gpu(U_lin[torch.arange(n_l)!=i].mean(0)).item()) for i in range(n_l)]
            se_lc = math.sqrt((n_l-1)/n_l * np.sum((np.array(lc)-np.mean(lc))**2))
            se_ll = math.sqrt((n_l-1)/n_l * np.sum((np.array(ll)-np.mean(ll))**2))
        else:
            se_lc = se_ll = 0.0
        se_c_cons = max(se_nc, se_bc, se_lc)
        se_l_cons = max(se_nl, se_bl, se_ll)
        return dict(
            sd_y=math.sqrt(var_y),
            sl_c=math.sqrt(max(0, g2_c)), g2_c=g2_c, z_c=g2_c/max(se_c_cons, 1e-18), r2_c=act_std**2*g2_c/var_y,
            mde28_c=math.sqrt(2.8*se_c_cons), mde28_r2_c=act_std**2*2.8*se_c_cons/var_y,
            sl_l=math.sqrt(max(0, g2_l)), g2_l=g2_l, z_l=g2_l/max(se_l_cons, 1e-18), r2_l=act_std**2*g2_l/var_y,
            mde28_l=math.sqrt(2.8*se_l_cons), mde28_r2_l=act_std**2*2.8*se_l_cons/var_y,
        )

    def raw_turn_fn(L_lag):
        def fn(life):
            R_ep = life["R"].reshape(100, 1000).astype(np.float64)
            e_l, i_l, y_l = [], [], []
            if L_lag < 1000:
                n_i = 1000 - L_lag; idx = np.arange(n_i)
                for e in range(1, 99):
                    e_l.append(np.full(n_i, e)); i_l.append(idx); y_l.append(R_ep[e, idx + L_lag])
            else:
                idx = np.arange(1000)
                for e in range(1, 99):
                    e_l.append(np.full(1000, e)); i_l.append(idx); y_l.append(R_ep[e + 1, idx])
            return np.concatenate(e_l), np.concatenate(i_l), np.concatenate(y_l)
        return fn

    def next_ep_fn(life):
        er = life["er"]; idx = np.arange(1000)
        e_l, i_l, y_l = [], [], []
        for e in range(1, 99):
            e_l.append(np.full(1000, e)); i_l.append(idx); y_l.append(np.full(1000, float(er[e + 1] - er[e - 1])))
        return np.concatenate(e_l), np.concatenate(i_l), np.concatenate(y_l)

    def rem_life_fn(life):
        """Remaining life pay sum_{k=e+1..99} ep_ret[k] minus causal baseline (99-e)*ep_ret[e-1]."""
        er = life["er"]; idx = np.arange(1000)
        e_l, i_l, y_l = [], [], []
        for e in range(1, 99):
            rem = float(er[e + 1 :].sum() - (99 - e) * er[e - 1])
            e_l.append(np.full(1000, e)); i_l.append(idx); y_l.append(np.full(1000, rem))
        return np.concatenate(e_l), np.concatenate(i_l), np.concatenate(y_l)

    for tag, sub in (("PRIMARY 12 lives (s_t baseline on L=0..1000)", pri_lives), ("ALL 24 verified twin lives (6 families)", all24)):
        print(f"\n=== {tag} (z_cons uses max(se_blk, se_lolo, se_null)) ===")
        for lname, fn, sb in (
            ("L=0(cur)", raw_turn_fn(0), True),
            ("L=1",      raw_turn_fn(1), True),
            ("L=10",     raw_turn_fn(10), True),
            ("L=100",    raw_turn_fn(100), True),
            ("L=1000",   raw_turn_fn(1000), True),
            ("NextEp",   next_ep_fn, False),
            ("RemLife",  rem_life_fn, False),
        ):
            r = run_eval(sub, fn, use_s_baseline=sb)
            print(
                f"  {lname:8s} | sd(y)={r['sd_y']:8.2f} "
                f"| CONST ||g||={r['sl_c']:7.3f} (z={r['z_c']:+5.1f}) R2={100*r['r2_c']:+6.3f}% MDE2.8={r['mde28_c']:7.3f} ({100*r['mde28_r2_c']:.4f}%) "
                f"| LIN108 ||g||={r['sl_l']:7.3f} (z={r['z_l']:+5.1f}) R2={100*r['r2_l']:+6.3f}% MDE2.8={r['mde28_l']:7.3f} ({100*r['mde28_r2_l']:.4f}%)"
            )

    # Single-life MDE with s_t baseline + RemLife
    print("\n=== SINGLE-LIFE MEDIAN MDE (12 primary lives, s_t baseline on L=1..1000) ===")
    for lname, fn, sb in (("L=1", raw_turn_fn(1), True), ("L=10", raw_turn_fn(10), True), ("L=100", raw_turn_fn(100), True), ("L=1000", raw_turn_fn(1000), True), ("NextEp", next_ep_fn, False), ("RemLife", rem_life_fn, False)):
        mc, ml, r2l, zl = [], [], [], []
        for l in pri_lives:
            r = run_eval([l], fn, use_s_baseline=sb)
            mc.append(r["mde28_c"]); ml.append(r["mde28_l"]); r2l.append(r["r2_l"]); zl.append(r["z_l"])
        print(f"  {lname:8s} | 1-life LIN detected(z>2)={sum(z>2 for z in zl):2d}/12, med R2={100*np.median(r2l):+6.3f}% | MDE2.8(pay/unit-act): const={np.median(mc):8.3f}, lin={np.median(ml):8.3f}")
    print(f"\nDone in {time.time()-t0:.1f}s.")

if __name__ == "__main__":
    main()
