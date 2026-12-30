"""Test A & Test B (040726a9):
  --mode test_a       : Frozen 100k rows. Exact MacKay / Type-II ML evidence-fitted Bayes mean for
                        the last layer on the (b2) closure trunk g(o, a) (pay, Delta o, AND next
                        landing features z'_now = g(o', a*(o'))). Reports 16-ep returns (continuous
                        and 46-cand) + exact forecast-minus-true pay & landing worth at chosen acts
                        beside 64 random acts in the same 200 rollout states (measurement only).
  --mode solve_check  : Speed & parity check for Test B: compares solve_every=1 vs solve_every=10
                        over 1,000 rows (8 lives, seeds 1..8) to verify whether solving worth less
                        often changes returns.
  --mode test_b       : Live (b2) closure trunk + linear (131) worth updating EVERY ROW, ZERO noise,
                        8 lives (exact seeds 1..8 matching 385), 5,000 rows, TensorBoard in runs/.
                        Arms: --arm b_past_direct | b_now_direct | b_now_facts.
"""
from dataclasses import dataclass
import math
import sys
import time
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

sys.path.insert(0, "benchmarks/session_theory_v1/neon/regret")
from hc_act_v1 import DEV, F32, F64, build_deterministic_starts_flat
from hc_frozen_worth_v1 import fmt_ret, true_step_from_state
from hc_learnt_feat_v1 import (
    ClosureTrunk, build_row_ref, eval_learnt_rollout, get_heldout_2k, load_100k,
    measure_dist_to_rows, solve_best_action_fn,
)


@dataclass
class Args:
    mode: str = "test_a"         # test_a | solve_check | test_b
    arm: str = "b_past_direct"   # b_past_direct | b_now_direct | b_now_facts
    seed: int = 1
    d_trunk: int = 128
    num_lives: int = 8
    total_rows: int = 5000
    solve_every: int = 1         # verified in solve_check!
    replay_batch: int = 64       # deterministic strided lived-row batch for 1 trunk step/row
    lr: float = 1e-3
    lambda0: float = 1.0
    n_eval: int = 16
    exp_name: str = "hc_live_b2_v1"


# ======================================================================
# TEST A: Exact Evidence-Fitted Last-Layer Bayes Mean (MacKay Type-II ML)
# ======================================================================
@torch.no_grad()
def fit_empirical_bayes_linear(Z: torch.Tensor, Y: torch.Tensor, n_iters: int = 30):
    """Exact evidence-maximizing Bayes linear mean Y ~ y_bar + (Z - z_bar) W, W_g ~ N(0, alpha_g^{-1} I),
    noise ~ N(0, beta_g^{-1} I), fitted per output head g purely by marginal likelihood (ZERO hand ridge!).
    Uses one eigendecomposition of Z_c' Z_c -> exact closed-form MacKay updates in O(d * G).
    Returns (W_bayes (d, G) F64, b_bayes (G,) F64, W_ols (d, G) F64, b_ols (G,) F64, stats dict).
    """
    N, d = Z.shape
    G = Y.shape[1]
    z_bar = Z.mean(dim=0)                                              # (d,)
    y_bar = Y.mean(dim=0)                                              # (G,)
    Zc = Z - z_bar[None, :]
    Yc = Y - y_bar[None, :]

    # One Gram eigendecomposition (d x d in FP64 on CPU for max accuracy)
    ZtZ = (Zc.T @ Zc).cpu()
    ZtY = (Zc.T @ Yc).cpu()                                            # (d, G)
    y_sq = (Yc * Yc).sum(dim=0).cpu()                                  # (G,)
    lam, U = torch.linalg.eigh(0.5 * (ZtZ + ZtZ.T))
    lam = lam.clamp(min=1e-12)                                         # (d,)
    UtZtY = U.T @ ZtY                                                  # (d, G)

    # OLS reference (minimal 1e-12 numerical guard only)
    W_ols = U @ (UtZtY / lam[:, None])
    b_ols = y_bar.cpu() - z_bar.cpu() @ W_ols

    # Exact MacKay evidence fixed-point per head g in 0..G-1
    alpha = torch.ones(G, dtype=F64)
    beta = (N / y_sq.clamp(min=1e-12))                                 # init at 1/var(y)
    gamma = torch.zeros(G, dtype=F64)
    for _ in range(n_iters):
        # denom: (d, G) = alpha_g + beta_g * lam_k
        bl = beta[None, :] * lam[:, None]
        denom = alpha[None, :] + bl
        # Posterior mean in eigenbasis: m_eig = (beta_g / denom) * UtZtY
        m_eig = (beta[None, :] / denom) * UtZtY                        # (d, G)
        w_norm2 = (m_eig * m_eig).sum(dim=0).clamp(min=1e-18)          # (G,)
        # Exact residual sum of squares: ||Yc - Zc m||^2 = y_sq - 2 m_eig' UtZtY + sum lam_k m_eig^2
        rss = (y_sq - 2.0 * (m_eig * UtZtY).sum(dim=0) + (lam[:, None] * m_eig * m_eig).sum(dim=0)).clamp(min=1e-18)
        gamma = (bl / denom).sum(dim=0)                                # (G,) effective parameters
        alpha = (gamma.clamp(min=1e-6) / w_norm2).clamp(min=1e-12, max=1e12)
        beta = ((N - gamma).clamp(min=1.0) / rss).clamp(min=1e-12, max=1e12)

    denom = alpha[None, :] + beta[None, :] * lam[:, None]
    W_bayes = U @ ((beta[None, :] / denom) * UtZtY)                    # (d, G)
    b_bayes = y_bar.cpu() - z_bar.cpu() @ W_bayes
    ratio_ab = alpha / beta
    stats = {
        "lam_min": float(lam.min().item()), "lam_max": float(lam.max().item()),
        "ab_med": float(ratio_ab.median().item()), "ab_max": float(ratio_ab.max().item()),
        "gamma_mean": float(gamma.mean().item()), "gamma_min": float(gamma.min().item()),
        "sigma_med": float((1.0 / beta.sqrt()).median().item()),
    }
    return W_bayes.to(DEV), b_bayes.to(DEV), W_ols.to(DEV), b_ols.to(DEV), stats


def run_test_a(args: Args):
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    O, A, R, ON = load_100k()
    Oh, Ah, Rh, ONh = get_heldout_2k()
    N = O.shape[0]; d = args.d_trunk
    R32 = R.to(F32); DO = ON - O
    do_std = DO.std(dim=0).clamp(min=1e-6); r_std = R32.std().clamp(min=1e-6)
    u_ref, a_ref, oa_ref = build_row_ref(O, A)
    bs8 = build_deterministic_starts_flat(8); bs14 = build_deterministic_starts_flat(14)

    # 1. Exact replay of (b2) trunk g(o, a) (seed=1, 12k steps -> ~11s)
    tr_q = ClosureTrunk(23, d, has_action_in=True).to(DEV)
    opt_q = torch.optim.Adam(tr_q.parameters(), lr=1e-3)
    for _ in range(12_000):
        idx = torch.randint(0, N, (512,), device=DEV)
        z_c = tr_q.feat(torch.cat([torch.asinh(O[idx]), A[idx]], dim=-1))
        z_n0 = tr_q.feat(torch.cat([torch.asinh(ON[idx]), torch.zeros_like(A[idx])], dim=-1))
        loss = ((tr_q.head_r(z_c)[..., 0] - R32[idx]) / r_std).pow(2).mean() + ((tr_q.head_do(z_c) - DO[idx]) / do_std[None, :]).pow(2).mean() + (tr_q.head_next(z_c) - z_n0).pow(2).mean()
        opt_q.zero_grad(); loss.backward(); opt_q.step()
    tr_q.eval()

    with torch.no_grad():
        Zq_tr = tr_q.feat(torch.cat([torch.asinh(O), A], dim=-1))
        Zq_ho = tr_q.feat(torch.cat([torch.asinh(Oh), Ah], dim=-1))

    # 2. Exact (131) signed present-way PI on (b2) trunk (12 iters -> identical w_q32 & a_star to 51807/51820!)
    D_m = d + 1
    A_s = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
    A_s[torch.arange(1, D_m, device=DEV), torch.arange(1, D_m, device=DEV)] = 1.0
    b_s = torch.zeros(D_m, device=DEV, dtype=F64)
    with torch.no_grad():
        for s0 in range(0, N, 8192):
            s1 = min(N, s0 + 8192)
            p = torch.cat([torch.ones(s1 - s0, 1, device=DEV, dtype=F64), Zq_tr[s0:s1].to(F64)], dim=1)
            A_s += p.T @ p; b_s += p.T @ R[s0:s1]
    A_s_cpu = A_s.cpu(); b_s_cpu = b_s.cpu()
    a_star = torch.zeros(N, 6, device=DEV, dtype=F32)
    w_q32 = torch.zeros(d, device=DEV, dtype=F32)
    w_q64 = torch.zeros(d, device=DEV, dtype=F64)
    def q_trunk_score(o_exp, a):
        return (tr_q.feat(torch.cat([torch.asinh(o_exp), a], dim=-1)) * w_q32).sum(dim=-1)
    for it in range(12):
        B_s = torch.zeros(D_m, D_m, device=DEV, dtype=F64)
        a_new = torch.empty_like(a_star)
        for s0 in range(0, N, 4096):
            s1 = min(N, s0 + 4096)
            an = a_star[s0:s1] if it == 0 else solve_best_action_fn(ON[s0:s1], a_star[s0:s1], q_trunk_score, 8, 5, bs8)[0]
            a_new[s0:s1] = an
            with torch.no_grad():
                p = torch.cat([torch.ones(s1 - s0, 1, device=DEV, dtype=F64), Zq_tr[s0:s1].to(F64)], dim=1)
                zn = tr_q.feat(torch.cat([torch.asinh(ON[s0:s1]), an], dim=-1)).to(F64)
                B_s += p.T @ torch.cat([torch.zeros(s1 - s0, 1, device=DEV, dtype=F64), zn], dim=1)
        a_star = a_new
        M_cpu = A_s_cpu - B_s.cpu()
        th_q, info = torch.linalg.solve_ex(M_cpu, b_s_cpu[:, None])
        th_q = th_q[:, 0] if int(info.item()) == 0 else torch.linalg.lstsq(M_cpu, b_s_cpu[:, None]).solution[:, 0]
        w_q64 = th_q[1:].to(DEV); w_q32 = w_q64.to(F32)

    # 3. Exact Evidence-Fitted Last-Layer Bayes Mean on (b2) trunk for:
    #    (i) Physical facts [Delta o (17), r (1)]
    #    (ii) Present-way next landing features z'_now = g(o', a_star(o')) (128) AND direct scalar v_now = w_q' z'_now (1)!
    with torch.no_grad():
        ZN_now = torch.cat([tr_q.feat(torch.cat([torch.asinh(ON[s0:s0 + 8192]), a_star[s0:s0 + 8192]], dim=-1)) for s0 in range(0, N, 8192)], dim=0)
        Y_phys = torch.cat([DO.to(F64), R[:, None]], dim=1)            # (N, 18)
        Wb_phys, bb_phys, Wo_phys, bo_phys, st_phys = fit_empirical_bayes_linear(Zq_tr.to(F64), Y_phys)
        Wb_zn, bb_zn, Wo_zn, bo_zn, st_zn = fit_empirical_bayes_linear(Zq_tr.to(F64), ZN_now.to(F64))
        # Scalar v_now Bayes mean vs linear combo w_q' (Wb_zn z + bb_zn)
        V_now = (ZN_now.to(F64) @ w_q64)[:, None]
        Wb_v, bb_v, Wo_v, bo_v, st_v = fit_empirical_bayes_linear(Zq_tr.to(F64), V_now)

        print(f"=== TEST A: EXACT EVIDENCE-FITTED BAYES LAST LAYER ON (b2) TRUNK d={d} ({time.perf_counter()-t0:.1f}s) ===", flush=True)
        print(f"  Gram lam_min={st_phys['lam_min']:.2f} lam_max={st_phys['lam_max']:.1f}", flush=True)
        print(f"  [phys 18]  alpha/beta med={st_phys['ab_med']:.2f} max={st_phys['ab_max']:.1f} | gamma={st_phys['gamma_mean']:.2f}/128 (min {st_phys['gamma_min']:.1f})", flush=True)
        print(f"  [z'_now]   alpha/beta med={st_zn['ab_med']:.2f} max={st_zn['ab_max']:.1f} | gamma={st_zn['gamma_mean']:.2f}/128 (min {st_zn['gamma_min']:.1f})", flush=True)
        print(f"  [v_now 1]  alpha/beta={st_v['ab_med']:.2f} | gamma={st_v['gamma_mean']:.2f}/128 | sigma={st_v['sigma_med']:.4f}", flush=True)

        # Held-out 2k check: Bayes vs OLS on pay & landing
        Yh_phys = torch.cat([(ONh - Oh).to(F64), Rh[:, None]], dim=1)
        eb_h = (Yh_phys - (Zq_ho.to(F64) @ Wb_phys + bb_phys)) ** 2
        eo_h = (Yh_phys - (Zq_ho.to(F64) @ Wo_phys + bo_phys)) ** 2
        vh = Yh_phys.var(dim=0)
        print(
            f"  Held-out 2k L_err/L0: Bayes do={(eb_h[:,:17].mean(0)/vh[:17]).mean():.4f} pay={eb_h[:,17].mean()/vh[17]:.4f} | "
            f"OLS do={(eo_h[:,:17].mean(0)/vh[:17]).mean():.4f} pay={eo_h[:,17].mean()/vh[17]:.4f}",
            flush=True,
        )

    Wb_do32, bb_do32 = Wb_phys[:, :17].to(F32), bb_phys[:17].to(F32)
    Wb_r32, bb_r32 = Wb_phys[:, 17].to(F32), bb_phys[17].to(F32)
    Wo_do32, bo_do32 = Wo_phys[:, :17].to(F32), bo_phys[:17].to(F32)
    Wo_r32, bo_r32 = Wo_phys[:, 17].to(F32), bo_phys[17].to(F32)
    # Exact linear Bayes landing-feature worth: w_q' (z Wb_zn + bb_zn) = z (Wb_zn w_q) + bb_zn' w_q
    w_bz32 = (Wb_zn @ w_q64).to(F32); b_bz32 = (bb_zn @ w_q64).to(F32)
    w_oz32 = (Wo_zn @ w_q64).to(F32); b_oz32 = (bo_zn @ w_q64).to(F32)

    rng_ev = np.random.default_rng(777)
    probe_t = torch.as_tensor(np.vstack([np.zeros((1, 6), np.float32), np.eye(6, dtype=np.float32), -np.eye(6, dtype=np.float32)]), device=DEV, dtype=F32)

    def make_lin_score(wr, br, wv, bv):
        def _sc(o_exp, a):
            z = tr_q.feat(torch.cat([torch.asinh(o_exp), a], dim=-1))
            return (z @ wr + br) + (z @ wv + bv)
        return _sc

    def make_46_phys_act(wr, br, wdo, bdo):
        def _act(o_c, ap):
            E = o_c.shape[0]
            ra = torch.as_tensor(rng_ev.uniform(-1.0, 1.0, size=(E, 32, 6)).astype(np.float32), device=DEV, dtype=F32)
            cands = torch.cat([ap[:, None, :], probe_t[None].expand(E, 13, 6), ra], dim=1)
            with torch.no_grad():
                o_e = o_c[:, None, :].expand(E, 46, 17)
                z = tr_q.feat(torch.cat([torch.asinh(o_e), cands], dim=-1))
                r_h = z @ wr + br
                o_nh = o_e + (z @ wdo + bdo)
            _, v_nh = solve_best_action_fn(o_nh.reshape(E * 46, 17), cands.reshape(E * 46, 6), q_trunk_score, 8, 5, bs8)
            return cands[torch.arange(E, device=DEV), (r_h + v_nh.view(E, 46)).argmax(dim=1)]
        return _act

    def make_46_lin_act(wr, br, wv, bv):
        def _act(o_c, ap):
            E = o_c.shape[0]
            ra = torch.as_tensor(rng_ev.uniform(-1.0, 1.0, size=(E, 32, 6)).astype(np.float32), device=DEV, dtype=F32)
            cands = torch.cat([ap[:, None, :], probe_t[None].expand(E, 13, 6), ra], dim=1)
            with torch.no_grad():
                z = tr_q.feat(torch.cat([torch.asinh(o_c[:, None, :].expand(E, 46, 17)), cands], dim=-1))
                sc = (z @ wr + br) + (z @ wv + bv)
            return cands[torch.arange(E, device=DEV), sc.argmax(dim=1)]
        return _act

    print("  --- 16-EP FROZEN GREEDY ROLLOUTS (Bayes mean vs OLS last layer on SAME (b2) trunk) ---", flush=True)
    # (A1) Physical Bayes (r, Delta o) -> r_hat_B + max Q(o_hat'_B, a')
    eval_learnt_rollout(args.n_eval, make_46_phys_act(Wb_r32, bb_r32, Wb_do32, bb_do32), u_ref, a_ref, oa_ref, "(A1) Bayes(r,do)+Q (46-c)")
    eval_learnt_rollout(args.n_eval, make_46_phys_act(Wo_r32, bo_r32, Wo_do32, bo_do32), u_ref, a_ref, oa_ref, "     OLS(r,do)+Q   (46-c)")
    # (A2) Linear Bayes landing-feature mean: r_hat_B + w_q' z'_hat_B (cont AND 46-cand!)
    eval_learnt_rollout(args.n_eval, lambda o, ap: solve_best_action_fn(o, ap, make_lin_score(Wb_r32, bb_r32, w_bz32, b_bz32), 14, 10, bs14)[0], u_ref, a_ref, oa_ref, "(A2) Bayes(r,z')   (cont)")
    eval_learnt_rollout(args.n_eval, lambda o, ap: solve_best_action_fn(o, ap, make_lin_score(Wo_r32, bo_r32, w_oz32, b_oz32), 14, 10, bs14)[0], u_ref, a_ref, oa_ref, "     OLS(r,z')     (cont)")
    eval_learnt_rollout(args.n_eval, make_46_lin_act(Wb_r32, bb_r32, w_bz32, b_bz32), u_ref, a_ref, oa_ref, "(A2) Bayes(r,z')   (46-c)")
    eval_learnt_rollout(args.n_eval, make_46_lin_act(Wo_r32, bo_r32, w_oz32, b_oz32), u_ref, a_ref, oa_ref, "     OLS(r,z')     (46-c)")

    # 4. Exact forecast-minus-true pay & landing worth at CHOSEN acts beside 64 RANDOM acts (200 rollout states!)
    print("  --- FORECAST MINUS TRUE AT CHOSEN VS 64 RANDOM ACTS (200 rollout states, measurement only) ---", flush=True)
    raw_env = gym.make("HalfCheetah-v4").unwrapped
    rng_m = np.random.default_rng(321)
    for lbl, mode_m, wr, br, wdo, bdo, wz, bz in (
        ("A1_Bayes_phys_46c", "phys46", Wb_r32, bb_r32, Wb_do32, bb_do32, w_bz32, b_bz32),
        ("A2_Bayes_lin_cont", "lin_ct", Wb_r32, bb_r32, Wb_do32, bb_do32, w_bz32, b_bz32),
        ("A2_OLS_lin_cont  ", "lin_ct", Wo_r32, bo_r32, Wo_do32, bo_do32, w_oz32, b_oz32),
    ):
        r_ov_ch, r_ov_rd, v_ov_ch, v_ov_rd, r_tr_ch, r_tr_rd = [], [], [], [], [], []
        for ep in range(4):
            o_s, _ = raw_env.reset(seed=101 + ep)
            ap = torch.zeros(1, 6, device=DEV, dtype=F32)
            for t in range(1000):
                ot = torch.as_tensor(o_s, device=DEV, dtype=F32)[None, :]
                if mode_m == "phys46":
                    a_ch = make_46_phys_act(wr, br, wdo, bdo)(ot, ap)[0].detach().cpu().numpy()
                else:
                    a_ch = solve_best_action_fn(ot, ap, make_lin_score(wr, br, wz, bz), 14, 10, bs14)[0][0].detach().cpu().numpy()
                if t % 20 == 0:
                    qp, qv = raw_env.data.qpos.copy(), raw_env.data.qvel.copy()
                    r_acts = rng_m.uniform(-1.0, 1.0, size=(64, 6)).astype(np.float32)
                    acts = np.vstack([a_ch[None, :], r_acts])
                    o_tr = np.empty((65, 17), np.float32); r_tr = np.empty(65, np.float32)
                    for k in range(65):
                        o_tr[k], r_tr[k] = true_step_from_state(raw_env, qp, qv, acts[k])
                    with torch.no_grad():
                        at = torch.as_tensor(acts, device=DEV, dtype=F32)
                        z = tr_q.feat(torch.cat([torch.asinh(ot.expand(65, 17)), at], dim=-1))
                        r_h = (z @ wr + br).cpu().numpy()
                        if mode_m == "phys46":
                            on_h = ot.expand(65, 17) + (z @ wdo + bdo)
                            _, v_h = solve_best_action_fn(on_h, at, q_trunk_score, 8, 5, bs8)
                            v_h = v_h.cpu().numpy()
                        else:
                            v_h = (z @ wz + bz).cpu().numpy()
                        _, v_t = solve_best_action_fn(torch.as_tensor(o_tr, device=DEV, dtype=F32), at, q_trunk_score, 8, 5, bs8)
                        v_t = v_t.cpu().numpy()
                    r_ov_ch.append(r_h[0] - r_tr[0]); r_ov_rd.append(np.mean(r_h[1:] - r_tr[1:]))
                    v_ov_ch.append(v_h[0] - v_t[0]); v_ov_rd.append(np.mean(v_h[1:] - v_t[1:]))
                    r_tr_ch.append(r_tr[0]); r_tr_rd.append(np.mean(r_tr[1:]))
                    raw_env.set_state(qp, qv)
                o_s, _, _, _, _ = raw_env.step(a_ch)
                ap = torch.as_tensor(a_ch, device=DEV, dtype=F32)[None, :]
        print(
            f"    {lbl}: pay(hat-true) chosen={np.mean(r_ov_ch):+.4f} (r_tr={np.mean(r_tr_ch):+.3f}) vs rand={np.mean(r_ov_rd):+.4f} (r_tr={np.mean(r_tr_rd):+.3f}) | "
            f"worth(hat-true) chosen={np.mean(v_ov_ch):+.4f} vs rand={np.mean(v_ov_rd):+.4f}",
            flush=True,
        )
    raw_env.close()
    print(f"DONE Test A in {time.perf_counter()-t0:.1f}s", flush=True)


# ======================================================================
# TEST B: Live (b2) Shared Closure Trunk + Linear (131) Worth (8 lives, 0 noise!)
# ======================================================================
class BatchedClosureTrunk(nn.Module):
    """E independent (b2) closure trunks g_e(o, a) in R^d, batched cleanly via bmm (ZERO cross-life sharing!)."""

    def __init__(self, E: int, d: int = 128, seed: int = 1):
        super().__init__()
        self.E = E; self.d = d
        torch.manual_seed(seed)
        # Identical initial weights across all E lives (same birth as 385!)
        def _init_w(fan_in, fan_out):
            w = torch.randn(fan_in, fan_out, device=DEV, dtype=F32) / math.sqrt(fan_in)
            return nn.Parameter(w[None].expand(E, fan_in, fan_out).clone())
        def _init_b(fan_out):
            return nn.Parameter(torch.zeros(E, 1, fan_out, device=DEV, dtype=F32))

        self.W1 = _init_w(23, d); self.b1 = _init_b(d)
        self.W2 = _init_w(d, d);  self.b2 = _init_b(d)
        self.g1 = nn.Parameter(torch.ones(E, 1, d, device=DEV, dtype=F32))
        self.bt1 = nn.Parameter(torch.zeros(E, 1, d, device=DEV, dtype=F32))
        self.g2 = nn.Parameter(torch.ones(E, 1, d, device=DEV, dtype=F32))
        self.bt2 = nn.Parameter(torch.zeros(E, 1, d, device=DEV, dtype=F32))

        self.Wr = _init_w(d, 1);   self.br = _init_b(1)
        self.Wdo = _init_w(d, 17); self.bdo = _init_b(17)
        self.Wnx = _init_w(d, d);  self.bnx = _init_b(d)

    def _ln(self, x, g, bt):
        m = x.mean(dim=-1, keepdim=True)
        v = ((x - m) ** 2).mean(dim=-1, keepdim=True)
        return (x - m) * torch.rsqrt(v + 1e-5) * g + bt

    def feat(self, x):
        # x: (E, B, 23)
        h = torch.nn.functional.silu(self._ln(torch.bmm(x, self.W1) + self.b1, self.g1, self.bt1))
        return self._ln(torch.bmm(h, self.W2) + self.b2, self.g2, self.bt2)

    def heads(self, z):
        r_h = (torch.bmm(z, self.Wr) + self.br)[..., 0]                # (E, B)
        do_h = torch.bmm(z, self.Wdo) + self.bdo                       # (E, B, 17)
        zn_h = torch.bmm(z, self.Wnx) + self.bnx                       # (E, B, d)
        return r_h, do_h, zn_h


def solve_best_action_batched_q(o: torch.Tensor, a_hint: torch.Tensor, trunk: BatchedClosureTrunk, w_worth: torch.Tensor, n_starts: int, n_steps: int, base_starts: torch.Tensor):
    """Exact projected BB/backtracking ascent on Q_e(o, a) = w_e' g_e(o, a) for E lives, M queries per life.
    o: (E, M, 17), a_hint: (E, M, 6), w_worth: (E, d) -> returns (a_best (E, M, 6), Q_best (E, M)).
    """
    E, M, _ = o.shape; S = n_starts
    u_exp = torch.asinh(o)[:, :, None, :].expand(E, M, S, 17).reshape(E, M * S, 17)
    a = base_starts[None, None, :, :].expand(E, M, S, 6).clone()
    if S >= 2:
        a[:, :, 1, :] = a_hint
    a = a.reshape(E, M * S, 6)

    def vg(a_in):
        a_v = a_in.detach().requires_grad_(True)
        with torch.enable_grad():
            z = trunk.feat(torch.cat([u_exp, a_v], dim=-1))            # (E, M*S, d)
            q = (z * w_worth[:, None, :]).sum(dim=-1)                  # (E, M*S)
            g = torch.autograd.grad(q.sum(), a_v)[0]
        return q.detach(), g.detach()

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
    q_ms = q.view(E, M, S); a_ms = a.view(E, M, S, 6)
    bi = q_ms.argmax(dim=2)
    return a_ms.gather(2, bi[:, :, None, None].expand(E, M, 1, 6))[:, :, 0, :], q_ms.gather(2, bi[:, :, None])[:, :, 0]


def run_live_b2(args: Args, arm: str, total_rows: int, solve_every: int, write_tb: bool = True, log_every: int = 1000):
    """Run one live (b2) trunk arm (8 lives, seeds 1..8, updating EVERY ROW, ZERO noise!)."""
    L = args.num_lives; d = args.d_trunk
    envs = make_mujoco_vector_env("HalfCheetah-v4", L, num_threads=2)
    obs_np, _ = envs.reset(seed=[args.seed + k for k in range(L)])

    trunk = BatchedClosureTrunk(L, d, seed=args.seed)
    opt = torch.optim.Adam(trunk.parameters(), lr=args.lr)

    # Stored lived rows per life (compact: 5000 x 8 x 47 floats = 7.5 MB!)
    cap = total_rows + 10
    st_o = torch.zeros(L, cap, 17, device=DEV, dtype=F32)
    st_a = torch.zeros(L, cap, 6, device=DEV, dtype=F32)
    st_r = torch.zeros(L, cap, device=DEV, dtype=F32)
    st_on = torch.zeros(L, cap, 17, device=DEV, dtype=F32)
    st_an = torch.zeros(L, cap, 6, device=DEV, dtype=F32)              # stored a*(o') for present-way OR next lived a for past-acts
    st_valid_past = torch.zeros(cap, device=DEV, dtype=torch.bool)     # excludes episode boundary for past-acts (o_i,a_i)->(o_{i+1},a_{i+1})!
    n_stored = 0

    w_worth = torch.zeros(L, d, device=DEV, dtype=F32)
    rho_worth = torch.zeros(L, device=DEV, dtype=F32)
    theta64 = torch.zeros(L, d + 1, device=DEV, dtype=F64)
    eye_dm = torch.zeros(d + 1, d + 1, device=DEV, dtype=F64)
    eye_dm[torch.arange(1, d + 1, device=DEV), torch.arange(1, d + 1, device=DEV)] = float(args.lambda0)

    bs14 = build_deterministic_starts_flat(14)
    bs8 = build_deterministic_starts_flat(8)
    # Deterministic fixed candidate set for b_now_facts lookahead (14 starts + 32 fixed Halton/Sobol-like deterministic interior points!)
    gen_det = torch.Generator(device=DEV).manual_seed(9876)
    det_cands = torch.cat([
        torch.zeros(1, 6, device=DEV, dtype=F32),
        torch.eye(6, device=DEV, dtype=F32), -torch.eye(6, device=DEV, dtype=F32),
        torch.empty(32, 6, device=DEV, dtype=F32).uniform_(-1.0, 1.0, generator=gen_det),
    ], dim=0)  # (45, 6) fixed deterministic, ZERO noise!

    writer = None
    if write_tb:
        run_dir = f"runs/HalfCheetah-v4__{args.exp_name}_{arm}_se{solve_every}__{args.seed}__{int(time.time())}"
        writer = SummaryWriter(run_dir)
        print(f"TB log: {run_dir}", flush=True)

    o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
    a_prev = torch.zeros(L, 6, device=DEV, dtype=F32)
    prev_was_trunc = False

    # Causal running variance stats for normalizing trunk loss (no future leak!)
    r_m1 = torch.zeros(L, device=DEV, dtype=F64); r_m2 = torch.ones(L, device=DEV, dtype=F64)
    do_m1 = torch.zeros(L, 17, device=DEV, dtype=F64); do_m2 = torch.ones(L, 17, device=DEV, dtype=F64)

    # Block diagnostics
    blk_ret = torch.zeros(L, device=DEV, dtype=F64)
    blk_over = torch.zeros(L, device=DEV, dtype=F64)
    blk_bnd = torch.zeros(L, device=DEV, dtype=F64)
    blk_acts = torch.zeros(log_every, L, 6, device=DEV, dtype=F32)
    blk_err_do = torch.zeros(log_every, L, 17, device=DEV, dtype=F32)
    blk_err_r = torch.zeros(log_every, L, device=DEV, dtype=F32)
    blk_targ_do = torch.zeros(log_every, L, 17, device=DEV, dtype=F32)
    blk_targ_r = torch.zeros(log_every, L, device=DEV, dtype=F32)
    blk_wmax = 0.0
    blk_smin = 1e9
    ep_means = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    print(f"START LIVE {arm} (E={L}, rows={total_rows}, solve_every={solve_every}, d={d}, ZERO noise)", flush=True)

    for t in range(total_rows):
        # --- 1. ACT (ZERO NOISE!) ---
        if arm in ("b_past_direct", "b_now_direct"):
            a_b, q_b = solve_best_action_batched_q(o_cur[:, None, :], a_prev[:, None, :], trunk, w_worth, 14, 10, bs14)
            a_t = a_b[:, 0, :]
            F_t = rho_worth + q_b[:, 0]
        elif arm == "b_now_facts":
            # 1-step lookahead on trunk's own (head_r, head_do) + max_{a'} Q(o_hat', a') over 46 deterministic acts
            cands = torch.cat([a_prev[:, None, :], det_cands[None].expand(L, 45, 6)], dim=1)  # (L, 46, 6)
            with torch.no_grad():
                u_c = torch.asinh(o_cur)[:, None, :].expand(L, 46, 17)
                z = trunk.feat(torch.cat([u_c, cands], dim=-1))
                r_h, do_h, _ = trunk.heads(z)
                o_nh = o_cur[:, None, :] + do_h                        # (L, 46, 17)
            _, v_nh = solve_best_action_batched_q(o_nh, cands, trunk, w_worth, 8, 5, bs8)
            sc = r_h + v_nh                                            # (L, 46)
            bi = sc.argmax(dim=1)
            li = torch.arange(L, device=DEV)
            a_t = cands[li, bi]
            F_t = sc[li, bi]
        else:
            raise ValueError(arm)

        a_np = a_t.detach().cpu().numpy()

        # For b_past_direct: fill previous row's next lived action (unless previous row was truncation!)
        if arm == "b_past_direct" and n_stored > 0 and (not prev_was_trunc):
            st_an[:, n_stored - 1] = a_t.detach()
            st_valid_past[n_stored - 1] = True

        # --- 2. STEP ENV (exact pre-reset final_observation on truncation!) ---
        obs_next_np, rew_np, _, trunc_np, info = envs.step(a_np)
        o_real_np = obs_next_np.copy()
        if trunc_np.any():
            for i in np.flatnonzero(trunc_np):
                o_real_np[i] = info["final_observation"][i]
        o_real = torch.as_tensor(o_real_np, device=DEV, dtype=F32)
        o_after = torch.as_tensor(obs_next_np, device=DEV, dtype=F32)
        r_t = torch.as_tensor(rew_np, device=DEV, dtype=F32)
        do_t = o_real - o_cur

        # Pre-update forecast error & overclaim diagnostics
        with torch.no_grad():
            z_now = trunk.feat(torch.cat([torch.asinh(o_cur), a_t], dim=-1)[:, None, :])
            r_pr, do_pr, _ = trunk.heads(z_now)
            bi = t % log_every
            blk_err_r[bi] = r_t - r_pr[:, 0]
            blk_err_do[bi] = do_t - do_pr[:, 0]
            blk_targ_r[bi] = r_t
            blk_targ_do[bi] = do_t
            if arm == "b_past_direct":
                # Lived next worth at (o_real, a_t) proxy -> exact after next step, approximate with current greedy
                _, qn_live = solve_best_action_batched_q(o_real[:, None, :], a_t[:, None, :], trunk, w_worth, 8, 5, bs8)
                h_live = qn_live[:, 0]
            else:
                an_live, qn_live = solve_best_action_batched_q(o_real[:, None, :], a_t[:, None, :], trunk, w_worth, 8, 5, bs8)
                h_live = qn_live[:, 0]
            blk_ret += r_t.to(F64)
            blk_over += (F_t - (r_t + h_live)).to(F64)
            blk_bnd += (a_t.abs() > 0.99).to(F64).mean(dim=1)
            blk_acts[bi] = a_t.detach()

        # Store lived row
        st_o[:, n_stored] = o_cur
        st_a[:, n_stored] = a_t.detach()
        st_r[:, n_stored] = r_t
        st_on[:, n_stored] = o_real
        if arm != "b_past_direct":
            st_an[:, n_stored] = an_live[:, 0, :].detach()
        n_stored += 1

        # Update causal running scale stats
        r_m1 += r_t.to(F64); r_m2 += (r_t.to(F64) ** 2)
        do_m1 += do_t.to(F64); do_m2 += (do_t.to(F64) ** 2)
        r_sd = (r_m2 / n_stored - (r_m1 / n_stored) ** 2).clamp(min=1e-4).sqrt().to(F32)
        do_sd = (do_m2 / n_stored - (do_m1 / n_stored) ** 2).clamp(min=1e-4).sqrt().to(F32)

        # --- 3. UPDATE TRUNK EVERY ROW (1 deterministic strided mini-batch step on lived rows!) ---
        B_r = min(args.replay_batch, n_stored)
        if B_r == n_stored:
            b_idx = torch.arange(n_stored, device=DEV)
        else:
            # Deterministic strided cover + newest row (ZERO random numbers!)
            b_idx = torch.linspace(0, n_stored - 1, B_r, device=DEV).long()
            # Shift interior indices by t % stride so all past rows cycle cleanly
            if n_stored > B_r:
                stride = max(1, (n_stored - 1) // (B_r - 1))
                b_idx[:-1] = (b_idx[:-1] + (t % stride)) % (n_stored - 1)
                b_idx[-1] = n_stored - 1

        bo = st_o[:, b_idx]; ba = st_a[:, b_idx]; br = st_r[:, b_idx]; bon = st_on[:, b_idx]
        x_b = torch.cat([torch.asinh(bo), ba], dim=-1)                 # (L, B_r, 23)
        x_n0 = torch.cat([torch.asinh(bon), torch.zeros_like(ba)], dim=-1)
        z_c = trunk.feat(x_b)
        z_n0 = trunk.feat(x_n0)
        r_h, do_h, zn_h = trunk.heads(z_c)
        l_r = ((r_h - br) / r_sd[:, None]).pow(2).mean()
        l_do = ((do_h - (bon - bo)) / do_sd[:, None, :]).pow(2).mean()
        l_cl = (zn_h - z_n0).pow(2).mean()
        loss = l_r + l_do + l_cl
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
        opt.step()

        # --- 4. SOLVE LINEAR (131) WORTH ON LIVED ROWS ---
        do_solve = (n_stored >= 5) and ((t < 20) or ((t + 1) % solve_every == 0) or ((t + 1) % log_every == 0))
        if do_solve:
            if arm == "b_past_direct":
                v_idx = torch.nonzero(st_valid_past[:n_stored], as_tuple=False)[:, 0]
                if v_idx.numel() >= 4:
                    with torch.no_grad():
                        nv = v_idx.numel()
                        M_m = eye_dm[None].expand(L, d + 1, d + 1).clone()
                        b_m = torch.zeros(L, d + 1, device=DEV, dtype=F64)
                        for s0 in range(0, nv, 1024):
                            sl = v_idx[s0:s0 + 1024]; bs_n = sl.numel()
                            zc = trunk.feat(torch.cat([torch.asinh(st_o[:, sl]), st_a[:, sl]], dim=-1)).to(F64)
                            zn = trunk.feat(torch.cat([torch.asinh(st_on[:, sl]), st_an[:, sl]], dim=-1)).to(F64)
                            ones = torch.ones(L, bs_n, 1, device=DEV, dtype=F64)
                            P = torch.cat([ones, zc], dim=2)
                            Df = torch.cat([ones, zc - zn], dim=2)
                            M_m += torch.bmm(P.transpose(1, 2), Df)
                            b_m += torch.bmm(P.transpose(1, 2), st_r[:, sl].to(F64)[..., None])[..., 0]
                        th, info = torch.linalg.solve_ex(M_m.cpu(), b_m.cpu()[..., None])
                        th = th[..., 0]
                        bad = (info != 0) | (~torch.isfinite(th).all(dim=1))
                        if bad.any():
                            th = th.clone(); th[bad] = torch.linalg.lstsq(M_m.cpu()[bad], b_m.cpu()[bad, :, None]).solution[..., 0]
                        theta64 = th.to(DEV)
                        rho_worth = theta64[:, 0].to(F32); w_worth = theta64[:, 1:].to(F32)
                        blk_wmax = max(blk_wmax, float(theta64[:, 1:].norm(dim=1).max().item()))
            else:
                # Present way: refresh a*(o'_i) on all stored rows (or chunked) and solve exact (131)!
                for s0 in range(0, n_stored, 512):
                    s1 = min(n_stored, s0 + 512)
                    an_u, _ = solve_best_action_batched_q(st_on[:, s0:s1], st_an[:, s0:s1], trunk, w_worth, 8, 5, bs8)
                    st_an[:, s0:s1] = an_u.detach()
                with torch.no_grad():
                    M_m = eye_dm[None].expand(L, d + 1, d + 1).clone()
                    b_m = torch.zeros(L, d + 1, device=DEV, dtype=F64)
                    for s0 in range(0, n_stored, 1024):
                        s1 = min(n_stored, s0 + 1024); bs_n = s1 - s0
                        zc = trunk.feat(torch.cat([torch.asinh(st_o[:, s0:s1]), st_a[:, s0:s1]], dim=-1)).to(F64)
                        zn = trunk.feat(torch.cat([torch.asinh(st_on[:, s0:s1]), st_an[:, s0:s1]], dim=-1)).to(F64)
                        ones = torch.ones(L, bs_n, 1, device=DEV, dtype=F64)
                        P = torch.cat([ones, zc], dim=2)
                        Df = torch.cat([ones, zc - zn], dim=2)
                        M_m += torch.bmm(P.transpose(1, 2), Df)
                        b_m += torch.bmm(P.transpose(1, 2), st_r[:, s0:s1].to(F64)[..., None])[..., 0]
                    th, info = torch.linalg.solve_ex(M_m.cpu(), b_m.cpu()[..., None])
                    th = th[..., 0]
                    bad = (info != 0) | (~torch.isfinite(th).all(dim=1))
                    if bad.any():
                        th = th.clone(); th[bad] = torch.linalg.lstsq(M_m.cpu()[bad], b_m.cpu()[bad, :, None]).solution[..., 0]
                    theta64 = th.to(DEV)
                    rho_worth = theta64[:, 0].to(F32); w_worth = theta64[:, 1:].to(F32)
                    blk_wmax = max(blk_wmax, float(theta64[:, 1:].norm(dim=1).max().item()))

        o_cur = o_after
        prev_was_trunc = bool(trunc_np.any())
        a_prev = torch.zeros_like(a_t) if prev_was_trunc else a_t.detach()

        # --- 5. LOG EVERY 1,000 ROWS ---
        if (t + 1) % log_every == 0:
            step_now = t + 1
            ret_np = blk_ret.cpu().numpy()
            ep_means.append(float(ret_np.mean()))
            se = float(ret_np.std(ddof=1) / math.sqrt(L))
            over_m = float((blk_over / log_every).mean().item())
            bnd_m = float((blk_bnd / log_every).mean().item())
            spr_m = float(blk_acts.std(dim=0).mean().item())
            an_m = float(blk_acts.norm(dim=2).mean().item())
            do_err_rel = float(((blk_err_do ** 2).mean(dim=0) / blk_targ_do.var(dim=0).clamp(min=1e-12)).mean().item())
            r_err_rel = float(((blk_err_r ** 2).mean(dim=0) / blk_targ_r.var(dim=0).clamp(min=1e-12)).mean().item())

            # Residual on newest 1,000 rows & min_sigma of M_m
            with torch.no_grad():
                n1 = min(1000, n_stored); s_st = n_stored - n1
                zc1 = trunk.feat(torch.cat([torch.asinh(st_o[:, s_st:n_stored]), st_a[:, s_st:n_stored]], dim=-1)).to(F64)
                zn1 = trunk.feat(torch.cat([torch.asinh(st_on[:, s_st:n_stored]), st_an[:, s_st:n_stored]], dim=-1)).to(F64)
                r1 = st_r[:, s_st:n_stored].to(F64)
                w64 = theta64[:, 1:]; r64 = theta64[:, 0]
                res1k = ((r1 + (zn1 * w64[:, None, :]).sum(2) - r64[:, None] - (zc1 * w64[:, None, :]).sum(2)) ** 2).mean(1).sqrt()
                sr1k = r1.std(dim=1).clamp(min=1e-12)
                smin_now = float(torch.linalg.svdvals(M_m.cpu())[:, -1].min().item()) if do_solve else float("nan")
            elap = time.perf_counter() - t0
            print(
                f"  [{arm:13s} se={solve_every:2d}] ROW {step_now:5d} ({elap:5.1f}s, {1e3*elap/step_now:5.2f}ms/step) | "
                f"ret={ret_np.mean():+7.1f}±{se:5.1f} (med {np.median(ret_np):+7.1f} min {ret_np.min():+7.1f} max {ret_np.max():+7.1f}) | "
                f"over={over_m:+.3f} bnd={100*bnd_m:4.1f}% spr={spr_m:.3f} ||a||={an_m:.2f} | "
                f"fact_err do={do_err_rel:.3f} r={r_err_rel:.3f} | res1k={res1k.mean():.3f}({(res1k/sr1k).mean():.2f}sr) "
                f"||w||={w64.norm(dim=1).mean():.1f}(pk {blk_wmax:.0f}) min_s={smin_now:.2e} rho={r64.mean():+.3f}",
                flush=True,
            )
            if writer is not None:
                writer.add_scalar("charts/episodic_return", float(ret_np.mean()), step_now)
                writer.add_scalar("charts/episodic_return_median", float(np.median(ret_np)), step_now)
                writer.add_scalar("charts/episodic_return_min", float(ret_np.min()), step_now)
                writer.add_scalar("diag/overclaim", over_m, step_now)
                writer.add_scalar("diag/bound_share", bnd_m, step_now)
                writer.add_scalar("diag/act_spread", spr_m, step_now)
                writer.add_scalar("diag/fact_err_do", do_err_rel, step_now)
                writer.add_scalar("diag/fact_err_r", r_err_rel, step_now)
                writer.add_scalar("diag/worth_res_1k", float(res1k.mean().item()), step_now)
                writer.add_scalar("diag/worth_w_norm", float(w64.norm(dim=1).mean().item()), step_now)
                writer.add_scalar("diag/rho", float(r64.mean().item()), step_now)

            blk_ret.zero_(); blk_over.zero_(); blk_bnd.zero_(); blk_wmax = 0.0

            # Early stop rule from 040726a9: stop if below random (-266.4) with gap growing by row 3,000!
            if step_now >= 3000 and len(ep_means) >= 3:
                if ep_means[-1] < -266.4 and ep_means[-1] < ep_means[-2] - 10.0 and ep_means[-2] < -266.4:
                    print(f"  EARLY STOP at row {step_now}: below random (-266.4) with growing gap ({ep_means[-2]:+.1f} -> {ep_means[-1]:+.1f})", flush=True)
                    break

    if writer is not None:
        writer.close()
    envs.close()
    return ep_means


def run_solve_check(args: Args):
    print("=== SOLVE_EVERY SPEED & RETURN PARITY CHECK (b_past_direct & b_now_direct, 1,000 rows, 8 lives) ===", flush=True)
    for arm in ("b_past_direct", "b_now_direct"):
        for se in (1, 10, 25):
            run_live_b2(args, arm, total_rows=1000, solve_every=se, write_tb=False, log_every=1000)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False, cpu_threads=1)
    args = tyro.cli(Args)
    if args.mode == "test_a":
        run_test_a(args)
    elif args.mode == "solve_check":
        run_solve_check(args)
    elif args.mode == "test_b":
        run_live_b2(args, args.arm, total_rows=args.total_rows, solve_every=args.solve_every, write_tb=True, log_every=1000)
    else:
        raise ValueError(args.mode)
