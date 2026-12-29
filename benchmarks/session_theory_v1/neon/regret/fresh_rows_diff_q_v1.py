"""4-arm frozen-actor falsifier (Lead 063288a0): old-row staleness vs Differential Poisson (no reach, no discount).

Frozen ep-99 actors of 50216 (one_life_shared_q_v2_b256, 8 lives, seeds 1..8) and brand-new critics from
birth weights (3x256, zero_last=True, seeds 601..608, fresh Adam, B=256, lr=3e-4, alpha_copy=0.10, U=124,000,
trailing 25% weight average `avg` over updates 93,001..124,000), four arms side by side in ONE job:
  (a) fin_all  : finite reach H=100 Q(s, a, h), all 100 episodes (rows 0..99,999, exact match to 50221).
  (b) fin_25   : finite reach H=100 Q(s, a, h), last 25 episodes only (rows 75,000..99,999).
  (c) diff_25  : batch-centered Differential Poisson q_tilde(s, a) + rbar on real stream s' = s_{t+1}
                 (resets included, NO h, NO L=1000, NO done flag), last 25 episodes (rows 75,000..99,998).
  (d) diff_all : same Differential Poisson lesson on all 100 episodes (rows 0..99,998).

All four arms are graded against the exact same 1,024 fresh episodes/life from the frozen ep-99 actors at
reaches k in {30, 50, 100, 200, 300} (reporting |g_k|^2 ± SE per life and pooled so truth certainty is
explicit at every reach), for both trailing-25% averaged weights `avg` (primary) and target copy `targ`.

PRE-REGISTERED GUESSES (fixed BEFORE running, 25%-averaged `avg` weights at U=124,000, equal-life resolved / pool8):
  - Neon (registered in 221 + here):
      (b) fin_25   : Q30@30 > .60, Q100@30 > .45 (old rows are the main brake on 50221's .356 / .142).
      (c) diff_25  : beats (d) diff_all at k=30 and k=100; learns faster than (b) at U=4,960;
                     k=30 in [.55, .75], k=100 in [.45, .65], longest reliable k=200 in [.35, .60].
      (d) diff_all : hurt by off-policy staleness; k=30 in [.05, .35], k=100 in [-.10, .25].
  - Lead (registered in 063288a0):
      (b) fin_25   : Q30@30 in [.35, .50], Q100@30 < .30.
      (c) vs (d)   : (c) beats (d); (c) at reach 100 about .25, no better than (b) there.

SCOPE NOTE:
  "Last 25 episodes" is a diagnostic falsifier for whether stale old rows cause 50221's collapse, NOT a
  hand-picked window proposed for the final agent.

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/fresh_rows_diff_q_v1.py
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch._dynamo
from torch.utils.tensorboard import SummaryWriter

torch._dynamo.config.trace_autograd_ops = True

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v1 import BatchMLP  # noqa: E402
from cleanrl.one_life_sobolev_v2 import FlatLayout, adam_flat_1, mlp_fwd_only  # noqa: E402
from cleanrl.shared.graph_step import capture_steps  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from grade_live_shared_q_v1 import (  # noqa: E402
    A, AW, DEV, Dh, H_EP, O, SIG, W, clipped_gauss_rb_score, feat_h, fit_oof_baseline, ip,
)

DEFAULT_DIR = "/var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256"
REACHES = (30, 50, 100, 200, 300)
T_VAL_MAP = {30: 900, 50: 900, 100: 900, 200: 800, 300: 700}


def run_unit_tests(NS_life, NSN_phys, NSN_stream):
    """Verify exact shift invariance, tabular Differential Poisson recovery, and stream reset boundary."""
    # 1. Exact shift/gauge invariance of batch-centered Differential Poisson gradient
    torch.manual_seed(0)
    x = torch.randn(2, 64, 8, requires_grad=True)
    y = torch.randn(2, 64)
    loss0 = 0.5 * ((x.sum(-1) - x.sum(-1).mean(1, keepdim=True)) - (y - y.mean(1, keepdim=True))).square().mean(1).sum()
    (g0,) = torch.autograd.grad(loss0, (x,))
    loss1 = 0.5 * (((x.sum(-1) + 123.45) - (x.sum(-1) + 123.45).mean(1, keepdim=True)) - ((y - 987.6) - (y - 987.6).mean(1, keepdim=True))).square().mean(1).sum()
    (g1,) = torch.autograd.grad(loss1, (x,))
    diff_g = float((g0 - g1).abs().max().item())
    assert diff_g < 1e-5, f"shift invariance failed: {diff_g}"

    # 2. Exact tabular Differential Poisson recovery on a 6-state ergodic chain (with copy=0.1, momentum=0.9)
    rng = np.random.default_rng(7)
    S = 6
    P = rng.dirichlet(np.ones(S), size=S)
    vals, vecs = np.linalg.eig(P.T)
    d_pi = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
    d_pi /= d_pi.sum()
    r = rng.normal(size=S) + 5.0
    rbar_true = float(d_pi @ r)
    q_true = np.linalg.solve(np.eye(S) - P + np.ones((S, 1)) @ d_pi[None, :], r - rbar_true)
    q_true -= float(d_pi @ q_true)
    # Run exact semi-gradient momentum + copy=0.1
    q = np.zeros(S)
    qt = np.zeros(S)
    v = np.zeros(S)
    D = np.diag(d_pi)
    for _ in range(4000):
        qc = q - float(d_pi @ q)
        yc = (r + P @ qt) - float(d_pi @ (r + P @ qt))
        grad = D @ (qc - yc)
        grad -= float(d_pi @ grad)
        v = 0.9 * v + 0.005 * grad
        q = q - v
        qt = 0.9 * qt + 0.1 * q
    q_rec = q - float(d_pi @ q)
    rbar_rec = float(d_pi @ (r + P @ q_rec - q_rec))
    q_err = float(np.max(np.abs(q_rec - q_true)))
    r_err = abs(rbar_rec - rbar_true)
    assert q_err < 1e-5 and r_err < 1e-5, f"tabular Poisson recovery failed: q_err={q_err}, r_err={r_err}"

    # 3. Verify real stream s_{t+1} matches s_next_phys mid-episode and captures reset s_0 at ep end
    mid_err = float((NSN_stream[:, 500] - NSN_phys[:, 500]).abs().max().item())
    bnd_rms = float((NSN_stream[:, 999] - NSN_phys[:, 999]).square().mean().sqrt().item())
    assert mid_err < 1e-6, f"mid-episode stream mismatch: {mid_err}"
    assert bnd_rms > 0.3, f"episode boundary reset missing: {bnd_rms}"
    print(f"[UT] PASS: shift_inv={diff_g:.2e}, tabular_q={q_err:.2e}, tabular_rbar={r_err:.2e}, mid={mid_err:.2e}, bnd_rms={bnd_rms:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=DEFAULT_DIR)
    ap.add_argument("--exp-name", default="fresh_rows_diff_q_v1")
    ap.add_argument("--e-fresh", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--updates", type=int, default=124000)
    ap.add_argument("--chunk-steps", type=int, default=62)
    args = ap.parse_args()

    t0 = time.time()
    configure_runtime()

    run_name = f"HalfCheetah-v4__{args.exp_name}__1__{int(time.time())}"
    writer = SummaryWriter(os.path.join("runs", run_name))
    print(f"TensorBoard dir: runs/{run_name}", flush=True)

    ckpt = torch.load(os.path.join(args.run_dir, "ckpt_ep099.pt"), map_location=DEV, weights_only=False)
    traj = torch.load(os.path.join(args.run_dir, "traj_life.pt"), map_location="cpu", weights_only=False)
    run_args = ckpt["args"]
    H = int(run_args["reach_h"])
    Bq = int(run_args["batch_size_q"])
    lr_q = float(run_args["lr_q"])
    alpha_copy = float(run_args["alpha_copy"])
    max_gn_q = float(run_args["max_grad_norm_q"])

    act_lay = FlatLayout(O, (AW, AW), A)
    act_P = ckpt["act_P"].detach().to(DEV).clone().requires_grad_(True)
    sm = torch.from_numpy(ckpt["s_norms"][:, :O]).to(DEV).unsqueeze(1)
    ss = torch.from_numpy(ckpt["s_norms"][:, O : 2 * O]).to(DEV).unsqueeze(1)

    # Load all 100,000 lived rows per life onto GPU once and pre-normalize under frozen ep-99 s_norms
    life = traj["life"].to(DEV)  # (8, 100000, 41)
    N_ROW = life.shape[1]
    NS_life = ((life[:, :, :O] - sm) / ss).clamp(-10.0, 10.0).contiguous()
    A_life = life[:, :, O : O + A].contiguous()
    NSN_phys = ((life[:, :, O + A : 2 * O + A] - sm) / ss).clamp(-10.0, 10.0).contiguous()
    R_life = life[:, :, 2 * O + A].contiguous()
    # Real continuous life stream s' = s_{t+1} (resets included!) for rows 0..99,998
    NSN_stream = NS_life[:, 1:].contiguous()  # (8, 99999, O)
    with torch.no_grad():
        MU_nx_phys = mlp_fwd_only(*act_lay.unpack(act_P.detach()), NSN_phys).clamp(-1.0, 1.0).contiguous()
        MU_nx_stream = mlp_fwd_only(*act_lay.unpack(act_P.detach()), NSN_stream).clamp(-1.0, 1.0).contiguous()
    del life, traj

    run_unit_tests(NS_life, NSN_phys, NSN_stream)

    def norm_s(s):
        return ((s - sm) / ss).clamp(-10.0, 10.0)

    def mean_act(th, s):
        return mlp_fwd_only(*act_lay.unpack(th), norm_s(s)).clamp(-1.0, 1.0)

    # --- 1. Collect E_FRESH episodes/life ONCE for the 8 frozen ep-99 actors ---
    t_sim = time.time()
    E_FRESH = args.e_fresh
    R_COL = 16
    assert E_FRESH % R_COL == 0 and E_FRESH % 64 == 0
    N_CHUNKS = E_FRESH // R_COL
    EP_BLK = 32
    N_BLK = E_FRESH // EP_BLK
    n_env = Dh * R_COL
    env = make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=args.threads)
    gen_col = torch.Generator(device=DEV).manual_seed(198000)
    S_cpu = torch.empty(Dh, E_FRESH, H_EP, O, dtype=torch.float32)
    A_cpu = torch.empty(Dh, E_FRESH, H_EP, A, dtype=torch.float32)
    R_cpu = torch.empty(Dh, E_FRESH, H_EP, dtype=torch.float32)
    for ch in range(N_CHUNKS):
        obs, _ = env.reset(seed=[198000 + ch * n_env + i for i in range(n_env)])
        env._episode_lengths[:] = 0
        e0, e1 = ch * R_COL, (ch + 1) * R_COL
        with torch.no_grad():
            for t in range(H_EP):
                s_np = obs.astype(np.float32).reshape(Dh, R_COL, O)
                s_t = torch.from_numpy(s_np).to(DEV)
                a_t = (mean_act(act_P, s_t) + SIG * torch.randn(Dh, R_COL, A, generator=gen_col, device=DEV)).clamp(-1.0, 1.0)
                a_np = a_t.cpu().numpy()
                obs, pay, term, trunc, _ = env.step(a_np.reshape(n_env, A))
                if t < H_EP - 1:
                    assert not np.any(term) and not np.any(trunc)
                S_cpu[:, e0:e1, t] = torch.from_numpy(s_np)
                A_cpu[:, e0:e1, t] = torch.from_numpy(a_np)
                R_cpu[:, e0:e1, t] = torch.from_numpy(pay.astype(np.float32).reshape(Dh, R_COL))
    env.close()
    fresh_rets = R_cpu.double().sum(dim=2).mean(dim=1).numpy()
    fresh_rbar = fresh_rets / float(H_EP)
    print(f"Collected {E_FRESH} fresh eps x {Dh} frozen ep-99 actors in {time.time()-t_sim:.1f}s | mean ret {fresh_rets.mean():.0f} (rbar {fresh_rbar.mean():.3f})", flush=True)
    print(f"  per-life fresh ret: {[round(float(x), 0) for x in fresh_rets]}", flush=True)

    # --- 2. Precompute 2-fold OOF baselines and exact fresh truth gradients for k in (30, 50, 100, 200, 300) ---
    t_b = time.time()
    half_e = E_FRESH // 2
    # Group reaches by T_VALID: 900 -> (30, 50, 100), 800 -> (200,), 700 -> (300,)
    bases_900, bases_800, bases_700 = [], [], []
    for f_idx, (e0, e1) in enumerate(((0, half_e), (half_e, E_FRESH))):
        Sf, Rf = S_cpu[:, e0:e1].to(DEV), R_cpu[:, e0:e1].to(DEV)
        pr = torch.zeros(Dh, half_e, H_EP + 1, device=DEV, dtype=torch.float64)
        pr[:, :, 1:] = Rf.double().cumsum(-1)
        y30 = (pr[:, :, 30:930] - pr[:, :, :900]).float().reshape(Dh, -1)
        y50 = (pr[:, :, 50:950] - pr[:, :, :900]).float().reshape(Dh, -1)
        y100 = (pr[:, :, 100:1000] - pr[:, :, :900]).float().reshape(Dh, -1)
        y200 = (pr[:, :, 200:1000] - pr[:, :, :800]).float().reshape(Dh, -1)
        y300 = (pr[:, :, 300:1000] - pr[:, :, :700]).float().reshape(Dh, -1)
        bases_900.append(fit_oof_baseline(Sf[:, :, :900].reshape(Dh, -1, O), torch.stack((y30, y50, y100), -1), sm, ss, seed=19810 + 10 * f_idx))
        bases_800.append(fit_oof_baseline(Sf[:, :, :800].reshape(Dh, -1, O), y200.unsqueeze(-1), sm, ss, seed=19830 + 10 * f_idx))
        bases_700.append(fit_oof_baseline(Sf[:, :, :700].reshape(Dh, -1, O), y300.unsqueeze(-1), sm, ss, seed=19850 + 10 * f_idx))
        del Sf, Rf, pr

    W_act = act_P.shape[1]
    n_k = len(REACHES)
    blk_truth = torch.zeros(N_BLK, n_k, 2, Dh, W_act, dtype=torch.float64)
    blk_rreal = torch.zeros(N_BLK, 3, 2, Dh, W_act, dtype=torch.float64)  # 0: T=900, 1: T=800, 2: T=700
    tval_idx = {30: 0, 50: 0, 100: 0, 200: 1, 300: 2}
    for bi in range(N_BLK):
        e0, e1 = bi * EP_BLK, (bi + 1) * EP_BLK
        s_ep, a_ep, r_ep = S_cpu[:, e0:e1].to(DEV), A_cpu[:, e0:e1].to(DEV), R_cpu[:, e0:e1].to(DEV)
        pr = torch.zeros(Dh, EP_BLK, H_EP + 1, device=DEV, dtype=torch.float64)
        pr[:, :, 1:] = r_ep.double().cumsum(-1)
        f_other = 1 if bi < N_BLK // 2 else 0

        # T = 900 -> k = 30, 50, 100
        for grp_i, (tv, ks, b_pair) in enumerate((
            (900, (30, 50, 100), bases_900[f_other]),
            (800, (200,), bases_800[f_other]),
            (700, (300,), bases_700[f_other]),
        )):
            s_v = s_ep[:, :, :tv].reshape(Dh, -1, O)
            a_v = a_ep[:, :, :tv].reshape(Dh, -1, A)
            r_v = r_ep[:, :, :tv].reshape(Dh, -1)
            ns_v = norm_s(s_v)
            with torch.no_grad():
                mu_v = mean_act(act_P, s_v)
                sc = clipped_gauss_rb_score(a_v, mu_v, SIG)
                b_lay, b_P, b_ym, b_ys = b_pair
                b_pred = mlp_fwd_only(*b_lay.unpack(b_P), ns_v) * b_ys + b_ym
                ys = [
                    (pr[:, :, kh : tv + kh] - pr[:, :, :tv]).float().reshape(Dh, -1) - b_pred[:, :, j]
                    for j, kh in enumerate(ks)
                ]
                rv_c = r_v - r_v.mean(dim=1, keepdim=True)
            hn = (EP_BLK // 2) * tv
            for hi, sl in enumerate((slice(0, hn), slice(hn, EP_BLK * tv))):
                mu_h, sc_h = mean_act(act_P, s_v[:, sl]), sc[:, sl]
                for j, kh in enumerate(ks):
                    ki = REACHES.index(kh)
                    blk_truth[bi, ki, hi] = torch.autograd.grad((mu_h * sc_h * ys[j][:, sl, None]).sum(), act_P, retain_graph=True)[0].detach().double().cpu() / hn
                blk_rreal[bi, grp_i, hi] = torch.autograd.grad((mu_h * sc_h * rv_c[:, sl, None]).sum(), act_P)[0].detach().double().cpu() / hn
    del bases_900, bases_800, bases_700
    print(f"Precomputed fresh truth gradients for k={REACHES} in {time.time()-t_b:.1f}s", flush=True)

    tot_t = blk_truth.sum(0)
    tot_r = blk_rreal.sum(0)
    truth_info = {}
    print("\n=== TRUTH SIGNAL CERTAINTY (1,024 fresh eps/life, 32 jackknife blocks) ===", flush=True)
    for ki, kh in enumerate(REACHES):
        g = tot_t[ki] / N_BLK
        gg = ip(g, g)
        jk = torch.stack([ip((tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1), (tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1)) for b in range(N_BLK)])
        se = ((N_BLK - 1) / N_BLK * (jk - jk.mean(0)).square().sum(0)).sqrt()
        res = gg > 2.0 * se
        pool_v = float(gg.sum())
        jk_pool = jk.sum(1)
        pool_se = float(((N_BLK - 1) / N_BLK * (jk_pool - jk_pool.mean()).square().sum()).sqrt())
        pool_z = pool_v / max(pool_se, 1e-9)
        truth_info[kh] = dict(gg=gg.tolist(), se=se.tolist(), res_n=int(res.sum()), pool_v=pool_v, pool_se=pool_se, pool_z=pool_z)
        per_s = " ".join(f"{float(a):6.1f}±{float(b):5.1f}" for a, b in zip(gg, se))
        print(f"  k={kh:3d} (res {int(res.sum())}/8, pool8={pool_v:7.1f}±{pool_se:5.1f} [{pool_z:4.1f} SE]): {per_s}", flush=True)

    # Also compute true cosine between k=30 and longer reaches k=50, 100, 200, 300 (pooled)
    g30 = tot_t[0] / N_BLK
    for ki, kh in enumerate(REACHES[1:], 1):
        gk = tot_t[ki] / N_BLK
        c_p = float(ip(g30, gk).sum() / (ip(g30, g30).sum().clamp(min=1e-9) * ip(gk, gk).sum().clamp(min=1e-9)).sqrt())
        print(f"  true pooled cos(g_30, g_{kh:3d}) = {c_p:+.3f}", flush=True)

    # --- 3. Batched 16-lane training setup: Pair 1 = (fin_all, fin_25), Pair 2 = (diff_25, diff_all) ---
    Dh2 = 2 * Dh
    l2_16 = torch.arange(Dh, device=DEV).repeat(2)[:, None]  # maps 16 lanes -> 8 lives (0..7, 0..7)
    seeds_8 = [sd + 600 for sd in range(1, Dh + 1)]

    # Pair 1: Finite reach H=100 (lanes 0..7 = fin_all, lanes 8..15 = fin_25)
    q_fin_lay = FlatLayout(O + 3 + A, (W, W, W), 1)
    init_fin_8 = q_fin_lay.pack_from_batch_mlp(BatchMLP(Dh, O + 3 + A, (W, W, W), 1, seeds_8, zero_last=True, device=DEV))
    fin_P = torch.cat((init_fin_8, init_fin_8), dim=0).detach().clone().requires_grad_(True)
    fin_targ_P = fin_P.detach().clone()
    fin_avg_P = fin_P.detach().clone()
    fin_m1, fin_m2 = torch.zeros_like(fin_P), torch.zeros_like(fin_P)
    fin_pow = torch.ones(2, device=DEV)

    # Pair 2: Differential Poisson (lanes 0..7 = diff_25, lanes 8..15 = diff_all)
    q_dif_lay = FlatLayout(O + A, (W, W, W), 1)
    init_dif_8 = q_dif_lay.pack_from_batch_mlp(BatchMLP(Dh, O + A, (W, W, W), 1, seeds_8, zero_last=True, device=DEV))
    dif_P = torch.cat((init_dif_8, init_dif_8), dim=0).detach().clone().requires_grad_(True)
    dif_targ_P = dif_P.detach().clone()
    dif_avg_P = dif_P.detach().clone()
    dif_m1, dif_m2 = torch.zeros_like(dif_P), torch.zeros_like(dif_P)
    dif_pow = torch.ones(2, device=DEV)
    dif_rbar = torch.zeros(Dh2, device=DEV)

    # Pre-allocated chunk buffers for CUDA-graphed chunk updates (K steps per graph replay!)
    K = args.chunk_steps
    assert args.updates % K == 0
    ix_fin_buf = torch.empty(K, Dh2, Bq, device=DEV, dtype=torch.int64)
    h_fin_buf = torch.empty(K, Dh2, Bq, device=DEV, dtype=torch.int64)
    z_fin_buf = torch.empty(K, Dh2, Bq, A, device=DEV, dtype=torch.float32)
    ix_dif_buf = torch.empty(K, Dh2, Bq, device=DEV, dtype=torch.int64)
    z_dif_buf = torch.empty(K, Dh2, Bq, A, device=DEV, dtype=torch.float32)
    avg_w_buf = torch.zeros(K, device=DEV, dtype=torch.float32)
    fin_rms_out = torch.zeros(Dh2, device=DEV)
    dif_rms_out = torch.zeros(Dh2, device=DEV)

    opts = {"triton.cudagraphs": False}

    @torch.compile(fullgraph=True, dynamic=False, options=opts)
    def one_fin_step(ix, h_in, z_n, aw):
        ns = NS_life[l2_16, ix]
        a = A_life[l2_16, ix]
        nsn = NSN_phys[l2_16, ix]
        r = R_life[l2_16, ix]
        mun = MU_nx_phys[l2_16, ix]

        fin_pow[0].mul_(0.9)
        fin_pow[1].mul_(0.999)
        b1_inv = 1.0 / (1.0 - fin_pow[0])
        b2_inv_s = torch.rsqrt(1.0 - fin_pow[1])

        with torch.no_grad():
            an = (mun + SIG * z_n).clamp(-1.0, 1.0)
            hfn = feat_h((h_in - 1).float().unsqueeze(-1), float(H))
            qn = mlp_fwd_only(*q_fin_lay.unpack(fin_targ_P), torch.cat((nsn, hfn, an), dim=-1)).squeeze(-1)
            y = r + (h_in > 1).float() * qn

        hf = feat_h(h_in.float().unsqueeze(-1), float(H))
        pq = mlp_fwd_only(*q_fin_lay.unpack(fin_P), torch.cat((ns, hf, a), dim=-1)).squeeze(-1)
        err = pq - y
        loss = 0.5 * err.square().mean(dim=1).sum()
        (gq,) = torch.autograd.grad(loss, (fin_P,))
        with torch.no_grad():
            adam_flat_1(fin_P, gq, fin_m1, fin_m2, b1_inv, b2_inv_s, lr_q, max_gn_q)
            fin_targ_P.lerp_(fin_P.detach(), alpha_copy)
            fin_avg_P.lerp_(fin_P.detach(), aw)
            return err.detach().square().mean(dim=1).sqrt()

    @torch.compile(fullgraph=True, dynamic=False, options=opts)
    def one_dif_step(ix, z_n, aw):
        ns = NS_life[l2_16, ix]
        a = A_life[l2_16, ix]
        nsn = NSN_stream[l2_16, ix]
        r = R_life[l2_16, ix]
        mun = MU_nx_stream[l2_16, ix]

        dif_pow[0].mul_(0.9)
        dif_pow[1].mul_(0.999)
        b1_inv = 1.0 / (1.0 - dif_pow[0])
        b2_inv_s = torch.rsqrt(1.0 - dif_pow[1])

        with torch.no_grad():
            an = (mun + SIG * z_n).clamp(-1.0, 1.0)
            qn = mlp_fwd_only(*q_dif_lay.unpack(dif_targ_P), torch.cat((nsn, an), dim=-1)).squeeze(-1)
            y_raw = r + qn
            y_c = y_raw - y_raw.mean(dim=1, keepdim=True)

        pq = mlp_fwd_only(*q_dif_lay.unpack(dif_P), torch.cat((ns, a), dim=-1)).squeeze(-1)
        pq_c = pq - pq.mean(dim=1, keepdim=True)
        err = pq_c - y_c
        loss = 0.5 * err.square().mean(dim=1).sum()
        (gq,) = torch.autograd.grad(loss, (dif_P,))
        with torch.no_grad():
            adam_flat_1(dif_P, gq, dif_m1, dif_m2, b1_inv, b2_inv_s, lr_q, max_gn_q)
            dif_targ_P.lerp_(dif_P.detach(), alpha_copy)
            dif_avg_P.lerp_(dif_P.detach(), aw)
            r_batch = (y_raw - pq.detach()).mean(dim=1)
            dif_rbar.lerp_(r_batch, 0.002)
            return err.detach().square().mean(dim=1).sqrt()

    def run_fin_chunk():
        acc = torch.zeros(Dh2, device=DEV)
        for j in range(K):
            acc = acc + one_fin_step(ix_fin_buf[j], h_fin_buf[j], z_fin_buf[j], avg_w_buf[j])
        fin_rms_out.copy_(acc / float(K))

    def run_dif_chunk():
        acc = torch.zeros(Dh2, device=DEV)
        for j in range(K):
            acc = acc + one_dif_step(ix_dif_buf[j], z_dif_buf[j], avg_w_buf[j])
        dif_rms_out.copy_(acc / float(K))

    # Warmup & capture CUDA graphs, then restore exact initial weights/state
    ix_fin_buf.zero_()
    h_fin_buf.fill_(1)
    z_fin_buf.zero_()
    ix_dif_buf.zero_()
    z_dif_buf.zero_()
    avg_w_buf.zero_()

    t_cap = time.time()
    all_state = [
        fin_P, fin_targ_P, fin_avg_P, fin_m1, fin_m2, fin_pow, fin_rms_out,
        dif_P, dif_targ_P, dif_avg_P, dif_m1, dif_m2, dif_pow, dif_rbar, dif_rms_out,
    ]
    g_fin, g_dif = capture_steps([run_fin_chunk, run_dif_chunk], optimizers=[], state_tensors=all_state, warmup=3)
    torch.cuda.synchronize()
    print(f"Captured 16-lane CUDA graphs (K={K} steps/replay) in {time.time()-t_cap:.1f}s", flush=True)

    # --- 4. Unified grader for all 4 arms across k in (30, 50, 100, 200, 300) ---
    hf_30_9 = feat_h(torch.full((Dh, EP_BLK * 900, 1), 30.0, device=DEV), float(H))
    hf_H_9 = feat_h(torch.full((Dh, EP_BLK * 900, 1), float(H), device=DEV), float(H))
    hf_H_8 = feat_h(torch.full((Dh, EP_BLK * 800, 1), float(H), device=DEV), float(H))
    hf_H_7 = feat_h(torch.full((Dh, EP_BLK * 700, 1), float(H), device=DEV), float(H))

    def grade_all_arms(step_u: int, include_avg: bool):
        t_g = time.time()
        # Critics to grade:
        #   fin_all_targ30, fin_all_targ100, fin_25_targ30, fin_25_targ100, diff_25_targ, diff_all_targ
        #   and when include_avg: fin_all_avg30, fin_all_avg100, fin_25_avg30, fin_25_avg100, diff_25_avg, diff_all_avg
        specs = [
            ("fin_all_targ30",  "fin", fin_targ_P[:Dh], 30),
            ("fin_all_targ100", "fin", fin_targ_P[:Dh], 100),
            ("fin_25_targ30",   "fin", fin_targ_P[Dh:], 30),
            ("fin_25_targ100",  "fin", fin_targ_P[Dh:], 100),
            ("diff_25_targ",    "dif", dif_targ_P[:Dh], 0),
            ("diff_all_targ",   "dif", dif_targ_P[Dh:], 0),
        ]
        if include_avg:
            specs += [
                ("fin_all_avg30",  "fin", fin_avg_P[:Dh], 30),
                ("fin_all_avg100", "fin", fin_avg_P[:Dh], 100),
                ("fin_25_avg30",   "fin", fin_avg_P[Dh:], 30),
                ("fin_25_avg100",  "fin", fin_avg_P[Dh:], 100),
                ("diff_25_avg",    "dif", dif_avg_P[:Dh], 0),
                ("diff_all_avg",   "dif", dif_avg_P[Dh:], 0),
            ]
        unpacked = [
            (nm, kind, (q_fin_lay if kind == "fin" else q_dif_lay).unpack(P.detach().contiguous()), h_q)
            for nm, kind, P, h_q in specs
        ]
        n_c = len(unpacked)
        # Store gradients per T_VALID group: 0=900 (k=30,50,100), 1=800 (k=200), 2=700 (k=300)
        blk_c = torch.zeros(N_BLK, 3, n_c, 2, Dh, W_act, dtype=torch.float64)
        # Also track differential q_rms, q_osc, and fresh implied rbar
        dif_stats = {}  # nm -> [sum_rbar, sum_q2, n, min_q, max_q]
        for nm, kind, _, _ in unpacked:
            if kind == "dif":
                dif_stats[nm] = [torch.zeros(Dh, dtype=torch.float64), torch.zeros(Dh, dtype=torch.float64), 0, torch.full((Dh,), 1e9), torch.full((Dh,), -1e9)]

        for bi in range(N_BLK):
            e0, e1 = bi * EP_BLK, (bi + 1) * EP_BLK
            s_ep, a_ep, r_ep = S_cpu[:, e0:e1].to(DEV), A_cpu[:, e0:e1].to(DEV), R_cpu[:, e0:e1].to(DEV)
            for grp_i, tv in enumerate((900, 800, 700)):
                s_v = s_ep[:, :, :tv].reshape(Dh, -1, O)
                a_v = a_ep[:, :, :tv].reshape(Dh, -1, A)
                ns_v = norm_s(s_v)
                with torch.no_grad():
                    mu_v = mean_act(act_P, s_v)
                    sc = clipped_gauss_rb_score(a_v, mu_v, SIG)
                    if grp_i == 0:
                        s_nx = s_ep[:, :, 1:901].reshape(Dh, -1, O)
                        ns_nx = norm_s(s_nx)
                        a_nx = a_ep[:, :, 1:901].reshape(Dh, -1, A)
                        r_v = r_ep[:, :, :900].reshape(Dh, -1)
                    cs = []
                    for nm, kind, u_w, h_q in unpacked:
                        if kind == "fin":
                            if h_q == 30 and grp_i > 0:
                                cs.append(None)
                                continue
                            hf = hf_30_9 if h_q == 30 else (hf_H_9 if grp_i == 0 else (hf_H_8 if grp_i == 1 else hf_H_7))
                            qa = mlp_fwd_only(*u_w, torch.cat((ns_v, hf, a_v), -1)).squeeze(-1)
                            qm = mlp_fwd_only(*u_w, torch.cat((ns_v, hf, mu_v), -1)).squeeze(-1)
                            v = qa - qm
                        else:
                            qa = mlp_fwd_only(*u_w, torch.cat((ns_v, a_v), -1)).squeeze(-1)
                            qm = mlp_fwd_only(*u_w, torch.cat((ns_v, mu_v), -1)).squeeze(-1)
                            v = qa - qm
                            if grp_i == 0:
                                qn = mlp_fwd_only(*u_w, torch.cat((ns_nx, a_nx), -1)).squeeze(-1)
                                st = dif_stats[nm]
                                qa_c = qa - qa.mean(dim=1, keepdim=True)
                                y_f = r_v + qn
                                y_fc = y_f - y_f.mean(dim=1, keepdim=True)
                                st[0] += (qa_c - y_fc).double().square().sum(dim=1).cpu()
                                st[1] += qa_c.double().square().sum(dim=1).cpu()
                                st[2] += qa.shape[1]
                                st[3] = torch.minimum(st[3], qa_c.min(dim=1).values.cpu())
                                st[4] = torch.maximum(st[4], qa_c.max(dim=1).values.cpu())
                        cs.append(v - v.mean(dim=1, keepdim=True))
                hn = (EP_BLK // 2) * tv
                active_ci = [ci for ci, v in enumerate(cs) if v is not None]
                for hi, sl in enumerate((slice(0, hn), slice(hn, EP_BLK * tv))):
                    mu_h, sc_h = mean_act(act_P, s_v[:, sl]), sc[:, sl]
                    for pos, ci in enumerate(active_ci):
                        blk_c[bi, grp_i, ci, hi] = torch.autograd.grad(
                            (mu_h * sc_h * cs[ci][:, sl, None]).sum(), act_P, retain_graph=(pos + 1 < len(active_ci))
                        )[0].detach().double().cpu() / hn

        tot_c = blk_c.sum(0)
        print(f"\n================ [U={step_u}] (grade {time.time()-t_g:.1f}s) ================", flush=True)
        rb_tr = dif_rbar.cpu().numpy()
        for nm, st in dif_stats.items():
            fresh_td_rms = (st[0] / st[2]).sqrt().numpy()
            q_rms = (st[1] / st[2]).sqrt().numpy()
            q_osc = (st[4] - st[3]).numpy()
            sl_r = slice(0, Dh) if "diff_25" in nm else slice(Dh, Dh2)
            rb_est = rb_tr[sl_r]
            rb_err = rb_est - fresh_rbar
            print(f"  [{nm:15s}] replay_rbar={rb_est.mean():.3f} (true {fresh_rbar.mean():.3f}, err {rb_err.mean():+.3f}±{rb_err.std()/math.sqrt(Dh):.3f}) | fresh_td_rms={fresh_td_rms.mean():.2f} | q_rms={q_rms.mean():.1f}, q_osc={q_osc.mean():.1f}", flush=True)
            writer.add_scalar(f"grade_diag/{nm}_rbar_abs_err", float(np.abs(rb_err).mean()), step_u)
            writer.add_scalar(f"grade_diag/{nm}_fresh_td_rms", float(fresh_td_rms.mean()), step_u)
            writer.add_scalar(f"grade_diag/{nm}_q_rms", float(q_rms.mean()), step_u)

        summary = {}
        for ki, kh in enumerate(REACHES):
            grp_i = tval_idx[kh]
            g, h = tot_t[ki] / N_BLK, tot_r[grp_i] / N_BLK
            gg = ip(g, g)
            jk_g = torch.stack([ip((tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1), (tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1)) for b in range(N_BLK)])
            se_g = ((N_BLK - 1) / N_BLK * (jk_g - jk_g.mean(0)).square().sum(0)).sqrt()
            res = gg > 2.0 * se_g
            pool_v = float(gg.sum())
            jk_pool = jk_g.sum(1)
            pool_se = float(((N_BLK - 1) / N_BLK * (jk_pool - jk_pool.mean()).square().sum()).sqrt())
            print(f"\n  [k={kh:3d}] (res {int(res.sum())}/8, pool |g|^2={pool_v:.1f}±{pool_se:.1f} [{pool_v/max(pool_se,1e-9):.1f} SE]):", flush=True)
            for ci, (nm, kind, _, h_q) in enumerate(unpacked):
                if kind == "fin" and h_q == 30 and grp_i > 0:
                    continue
                q = tot_c[grp_i, ci] / N_BLK
                qq, gq = ip(q, q), ip(g, q)
                c_l = torch.where((gg > 1e-6) & (qq > 1e-6), gq / (gg.clamp(min=1e-6) * qq.clamp(min=1e-6)).sqrt(), torch.full_like(gg, float("nan")))
                sz_l = (qq.clamp(min=0.0) / gg.clamp(min=1e-6)).sqrt()
                c_pool = float(gq.sum() / (gg.sum().clamp(min=1e-9) * qq.sum().clamp(min=1e-9)).sqrt()) if gg.sum() > 1e-6 else float("nan")
                # Jackknife SE on pooled cosine
                jk_cp = torch.stack([
                    (ip((tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1), (tot_c[grp_i, ci] - blk_c[b, grp_i, ci]) / (N_BLK - 1)).sum()
                     / (ip((tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1), (tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1)).sum().clamp(min=1e-9)
                        * ip((tot_c[grp_i, ci] - blk_c[b, grp_i, ci]) / (N_BLK - 1), (tot_c[grp_i, ci] - blk_c[b, grp_i, ci]) / (N_BLK - 1)).sum().clamp(min=1e-9)).sqrt())
                    for b in range(N_BLK)
                ])
                c_pool_se = float(((N_BLK - 1) / N_BLK * (jk_cp - jk_cp.mean()).square().sum()).sqrt())
                # Equal-life over resolved lives
                ok = res & torch.isfinite(c_l)
                if ok.any():
                    def _eq_c(ta, ca):
                        return (ip(ta, ca)[ok] / (ip(ta, ta)[ok].clamp(min=1e-9) * ip(ca, ca)[ok].clamp(min=1e-9)).sqrt()).mean()
                    jk_c = torch.stack([_eq_c((tot_t[ki] - blk_truth[b, ki]) / (N_BLK - 1), (tot_c[grp_i, ci] - blk_c[b, grp_i, ci]) / (N_BLK - 1)) for b in range(N_BLK)])
                    c_eq = float(c_l[ok].mean())
                    c_se = float(((N_BLK - 1) / N_BLK * (jk_c - jk_c.mean()).square().sum()).sqrt())
                    m_res = ((2 * ip(g - h, q - h) - ip(q - h, q - h)) / ip(g - h, g - h).clamp(min=1e-9))[ok].mean().item()
                else:
                    c_eq, c_se, m_res = float("nan"), float("nan"), float("nan")
                # Pooled mends (always well-conditioned when pool |g-h|^2 > 0)
                gh_p = ip(g - h, g - h).sum()
                m_pool = float((2 * ip(g - h, q - h).sum() - ip(q - h, q - h).sum()) / gh_p) if gh_p > 1e-6 else float("nan")
                c_str = " ".join(f"{x:+.2f}" if math.isfinite(x) else " n/a " for x in c_l.tolist())
                print(
                    f"    {nm:15s} cos [{c_str}] eq_res={c_eq:+.3f}±{c_se:.3f} pool8={c_pool:+.3f}±{c_pool_se:.3f} | "
                    f"sz={float(sz_l[ok].median()) if ok.any() else float('nan'):.2f} | m_res={m_res:+.2f} m_p8={m_pool:+.2f}",
                    flush=True,
                )
                summary[(kh, nm)] = dict(cos=c_l.tolist(), eq_res=c_eq, eq_se=c_se, pool8=c_pool, pool8_se=c_pool_se, m_res=m_res, m_pool=m_pool)
                if math.isfinite(c_eq):
                    writer.add_scalar(f"grade_k{kh}/{nm}_eq_res", c_eq, step_u)
                if math.isfinite(c_pool):
                    writer.add_scalar(f"grade_k{kh}/{nm}_pool8", c_pool, step_u)
        return summary

    # --- 5. Train all 4 arms for U=124,000 updates with CUDA-graphed K-step chunks ---
    gen_u = torch.Generator(device=DEV).manual_seed(198500)
    t_tr = time.time()
    n_avg = 0
    avg_start = (args.updates * 3) // 4 + 1  # 93,001 for 124,000
    grade_steps = {4960, 37200, args.updates}
    all_results = {}

    for st_end in range(K, args.updates + 1, K):
        # Fill chunk random indices (fin_all: [0, 100k), fin_25: [75k, 100k); diff_25: [75k, 99999), diff_all: [0, 99999))
        ix_fin_buf[:, :Dh, :].random_(0, N_ROW, generator=gen_u)
        ix_fin_buf[:, Dh:, :].random_(75000, N_ROW, generator=gen_u)
        h_fin_buf.random_(1, H + 1, generator=gen_u)
        z_fin_buf.normal_(generator=gen_u)

        ix_dif_buf[:, :Dh, :].random_(75000, N_ROW - 1, generator=gen_u)
        ix_dif_buf[:, Dh:, :].random_(0, N_ROW - 1, generator=gen_u)
        z_dif_buf.normal_(generator=gen_u)

        # Fill exact trailing-25% average weights
        st0 = st_end - K + 1
        if st_end < avg_start:
            avg_w_buf.zero_()
        else:
            ws = []
            for s_i in range(st0, st_end + 1):
                if s_i >= avg_start:
                    n_avg += 1
                    ws.append(1.0 / float(n_avg))
                else:
                    ws.append(0.0)
            avg_w_buf.copy_(torch.tensor(ws, device=DEV, dtype=torch.float32))

        g_fin.replay()
        g_dif.replay()

        if st_end % 2480 == 0:
            torch.cuda.synchronize()
            fr = fin_rms_out.cpu().numpy()
            dr = dif_rms_out.cpu().numpy()
            rb = dif_rbar.cpu().numpy()
            writer.add_scalar("train/fin_all_rms", float(fr[:Dh].mean()), st_end)
            writer.add_scalar("train/fin_25_rms", float(fr[Dh:].mean()), st_end)
            writer.add_scalar("train/diff_25_rms", float(dr[:Dh].mean()), st_end)
            writer.add_scalar("train/diff_all_rms", float(dr[Dh:].mean()), st_end)
            writer.add_scalar("train/diff_25_rbar", float(rb[:Dh].mean()), st_end)
            writer.add_scalar("train/diff_all_rbar", float(rb[Dh:].mean()), st_end)

        if st_end in grade_steps:
            torch.cuda.synchronize()
            el = time.time() - t_tr
            print(f"\n[Train U={st_end}/{args.updates} elapsed={el:.1f}s] fin_rms=({fin_rms_out[:Dh].mean():.2f},{fin_rms_out[Dh:].mean():.2f}) "
                  f"dif_rms=({dif_rms_out[:Dh].mean():.2f},{dif_rms_out[Dh:].mean():.2f}) rbar=({dif_rbar[:Dh].mean():.3f},{dif_rbar[Dh:].mean():.3f})", flush=True)
            all_results[st_end] = grade_all_arms(st_end, include_avg=(st_end == args.updates))

    writer.close()
    out_pt = os.path.join(args.run_dir, f"{args.exp_name}.pt")
    torch.save(dict(args=vars(args), fresh_rets=fresh_rets, truth_info=truth_info, results=all_results), out_pt)
    print(f"\nSaved {out_pt} | total wall time {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
