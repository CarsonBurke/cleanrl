"""Fresh held-out k=10, 30, 100 all-turns RB ruler + best-rescale + a priori lived-row scale test (Lead 235fd310, 2fa8e7a4).

Addresses two goals in one ~1-minute job:
1. Fresh held-out check of Item 163 (job 50126):
   - Collects 1,536 BRAND-NEW episodes/life x 4 frozen actors (50076 ep 99 plain, p0..p3; 6 chunks x 256 envs/life
     = 1,024 parallel envs; env seeds 500000+..., torch seed 500129 — 100% disjoint from 50093's 10000+.../123456
     and 777000+...). Every critic, body_fresh, and V_A_oof baseline is strictly held out on all 1,536 episodes.
   - Evaluates body, Vmc9 (50122), life@500 (50103), and all 18 critic queries from mid_reach_critic_v1.pt (50126)
     at k = 10, 30, 100 using the zero-bias all-turns Rao-Blackwellized clipped-Gaussian score + out-of-fold V_A
     state-only baseline (24 blocks x 64 eps = 32+32 split halves; 1.3824M valid turns/life).
   - Prints EACH life individually with its jackknife SE, PLUS equal-life mean (primary) beside pooled.
   - Grades cross-fitted "best rescale" mends (Lead 235fd310): 1 common scalar multiplier alpha on V (q(a)=h+a(q-h))
     fitted on Fold A (12 blocks) and scored on Fold B (12 blocks) and vice versa, with exact 12-pair jackknife SE
     (both equal-life and pooled; per-life cross-fitted rescale printed as diagnostic).
   - Saves all 24 per-block gradients (blk_truth_va, blk_truth_clk, blk_claims) to disk so later questions need no rerun.

2. A priori theory verification (UT1-UT4) and cold HalfCheetah test of lived-row k-turn scaling (30 -> 100):
   - UT1 (Theorem 1, single eigenmode P_pi u = lam u + white pay noise): GK+, std(V_k), alpha_act, alpha_dir all
     recover exact Lambda_99 / Lambda_29 = (1 - lam^99) / (1 - lam^29).
   - UT2 (Counterexample 1, uncontrollable slow mode + controllable fast mode): GK+ and std(V_k) fail (hijacked
     by slow mode), while alpha_act and alpha_dir stay exact (OnlyContrasts invariance).
   - UT3 (Counterexample 2, chaotic quadratic act term growing as k^2): sqrt(Delta S_A(k)) blows up while
     score-projected alpha_act and alpha_dir stay 100% immune.
   - UT4 (Counterexample 3, 2-state variable remake rate): alpha_act = 2.60 != alpha_grad = 5.00, while
     direction-projected alpha_dir recovers exact 5.00.
   - Cold HalfCheetah test: computes raw (1), linear (99/29=3.414), GK+, std(V_k), score-projected alpha_act,
     unattenuated remake ratio rho_remake, short-lag exponential extrap (lags <= 29 only), and 1-scalar causal
     alpha_dir STRICTLY on 50093's lived episodes (OOF 900..999 for 900k_r30_all; OOF 100..199 & 100..999 for
     100k_r30_all; in-sample diagnostics clearly labelled) and grades them COLD on the 1,536 brand-new fresh eps.
   - Also prints each life's empirical act-effect remake curve psi(j) = E[(d_30 . s_RB) (r_{t+j} - rbar)] across
     lags j = 1..99 to directly inspect how fast later acts remake an act's effect in each life.

SET BY HAND (not derived, explicitly labelled):
  - act noise sigma = 0.1
  - N_FRESH = 1,536 episodes/life (N_BLK = 24 blocks of 64 eps = 32+32 halves), T_VALID = 900
  - M_CENTER = 16 antithetic draws (2 x 4 pairs) for estimating critic action slope d_30(s) in alpha_act

Fixed reading rule (on EQUAL-LIFE MEAN at k = 100, fixed BEFORE running):
  1. Ruler validity: fresh |g_100|^2 > 2 SE on >= 3/4 lives and pooled relSE(|g_100|^2) <= 0.25.
  2. Lesson separation (separately within 900k and 100k): one lesson is ahead of another in equal-life cos or
     mends ONLY IF paired diff > 2 jackknife SE AND same sign on >= 3/4 lives; else "no separation shown".
  3. Best rescale (1 common multiplier): if r30_all@29 gains >= +0.15 equal-life mends (> 2 SE over raw) AND
     reaches within 0.08 of the best raw r100_*@99 equal-life mends, then scale accounts for most of its gap.
  4. Lived-row scale predictor (cold on fresh k=100): works if it beats BOTH raw (1) and linear (99/29) on
     >= 3/4 lives and captures >= 60% of the gain of oracle cross-fitted best-rescale.

Pre-registered guesses (Neon, fixed BEFORE running):
  - G1: Fresh |g_100|^2 matches 50126 within 2 SE on all 4 lives (p2 holds 75-90% of pooled, ~450-800; p0,p1,p3
        in 10-80), pooled relSE in [0.15, 0.24], all 4 lives > 2 SE (75%).
  - G2: 900k critics drop modestly (~0.02-0.08 equal-life cos) from 50126's partially in-sample tape; equal-life
        cos at k=100 sits in [0.52, 0.68] for r30_all@29 and r100_*@99 with NO separation > 2 SE on >= 3/4 lives
        (75%); on p2 alone, 900k_r100_n1@99 still leads 900k_r100_all@99 (65%).
  - G3: Raw 900k_r30_all@29 equal-life mends in [0.25, 0.42]; 1-common cross-fitted rescale lifts equal-life mends
        by +0.05..+0.18 (alpha_eq in [1.4, 2.4]) and pooled mends by +0.18..+0.35 (alpha_pool in [1.8, 3.0]);
        per-life rescale beats 1-common by +0.03..+0.10 (65%); r100_*@99 moves < 0.08 under rescale (70%).
  - G4: linear (3.414) overshoots and hurts equal-life mends (< 0.0, 80%); GK+ and std(V_k) also overshoot
        (2.5-3.4x, hijacked by slow/between-episode modes) and trail alpha_act / alpha_dir (70%); OOF alpha_act
        and alpha_dir detect life-specific remake speed (p2 > p0,p3), land in [1.1, 2.5], and beat both raw and
        linear in equal-life mends (65%).
  - G5: Total wall time in [55s, 95s].

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/fresh_k100_ruler_v1.py
"""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import frozen_actor_abc_v1 as fa  # noqa: E402
import mid_reach_critic_v1 as mrc  # noqa: E402
import one_step_miss_v1 as miss  # noqa: E402
import short_horizon_td_v1 as sh  # noqa: E402

DEV = fa.DEV
L = fa.L_N
T_VALID = 900
KS = (10, 30, 100)
R_COL = 256
N_CHUNKS = 6            # 6 x 256 = 1,536 brand-new fresh episodes/life (SET BY HAND)
E_FRESH = R_COL * N_CHUNKS
EP_BLK = 64             # 4 blocks per chunk -> N_BLK = 24 blocks of 64 eps (32 + 32 split halves)
N_BLK = E_FRESH // EP_BLK
M_CENTER = 16           # 2 x 4 antithetic pairs for unbiased action-slope d_30(s) (SET BY HAND)
OUT_PT = f"{fa.SAVE_ROOT}/fresh_k100_ruler_v1.pt"


def run_theory_unit_tests():
    """Verify Theorems 1 & 2 and Counterexamples 1-3 in exact float64 arithmetic / MC (<0.5s CPU)."""
    rng = np.random.default_rng(164)
    k0, k1 = 30, 100

    # --- UT1 (Theorem 1): Single eigenmode P u = lam u (AR(1) Gaussian chain) + white pay noise ---
    lam, sig_a, sig_eps, b_act, beta = 0.94, 0.1, 0.5, 1.0, 2.0
    # s_{t+1} = lam * s_t + b_act * a_t, a_t = mu + sig_a * z_t (mu=0), r_t = beta * s_t + sig_eps * e_t
    # True future gradient d/dmu E[G_{t+1, k-1}] = beta * b_act * Lambda_{k-1}(lam)
    L29 = (1.0 - lam ** (k0 - 1)) / (1.0 - lam)
    L99 = (1.0 - lam ** (k1 - 1)) / (1.0 - lam)
    true_ratio_1 = L99 / L29
    # Exact stationary variances & covariances:
    var_s = (b_act * sig_a) ** 2 / (1.0 - lam ** 2)
    v0 = beta ** 2 * var_s
    # GK+ = sum_{j=1}^{k-1} Cov(r_t, r_{t+j}) / std(r_t) = (v0 * lam / std_r) * Lambda_{k-1}
    gk_ratio_1 = (v0 * lam * L99) / (v0 * lam * L29)
    # std(V_{k-1}) = sqrt(v0) * Lambda_{k-1}
    sv_ratio_1 = (math.sqrt(v0) * L99) / (math.sqrt(v0) * L29)
    # Empirical MC verification on a single trajectory (N = 200k steps) for alpha_act and alpha_dir:
    N_mc = 200000
    z = rng.standard_normal(N_mc + k1)
    eps = rng.standard_normal(N_mc + k1)
    s = np.zeros(N_mc + k1 + 1)
    for t in range(N_mc + k1):
        s[t + 1] = lam * s[t] + b_act * sig_a * z[t]
    r = beta * s[:-1] + sig_eps * eps
    pr = np.concatenate(([0.0], np.cumsum(r)))
    g29 = pr[1 + (k0 - 1) : N_mc + 1 + (k0 - 1)] - pr[1 : N_mc + 1]
    g99 = pr[1 + (k1 - 1) : N_mc + 1 + (k1 - 1)] - pr[1 : N_mc + 1]
    s_t = s[:N_mc]
    b29 = beta * L29 * lam * s_t
    b99 = beta * L99 * lam * s_t
    d_30 = beta * b_act * L29  # exact reach-30 action slope
    s_rb = z[:N_mc] / sig_a
    # alpha_act = E[(d_30 * s_rb) * (g99 - b99)] / E[d_30^2]; here J_theta = 1 so alpha_dir == alpha_act
    alpha_act_1 = float(np.mean((d_30 * s_rb) * (g99 - b99)) / (d_30 ** 2))
    gk_mc_1 = float(np.cov(r[:N_mc], g99)[0, 1] / np.cov(r[:N_mc], g29)[0, 1])
    assert abs(gk_ratio_1 - true_ratio_1) < 1e-12 and abs(sv_ratio_1 - true_ratio_1) < 1e-12
    assert abs(alpha_act_1 - true_ratio_1) < 0.08 and abs(gk_mc_1 - true_ratio_1) < 0.08

    # --- UT2 (Counterexample 1): Uncontrollable slow mode (lam_s=0.999) + controllable fast mode (lam_f=0.85) ---
    lam_s, lam_f, sig_s, beta_s, beta_f = 0.999, 0.85, 0.25, 1.0, 1.0
    Lf29, Lf99 = (1.0 - lam_f ** 29) / (1.0 - lam_f), (1.0 - lam_f ** 99) / (1.0 - lam_f)
    Ls29, Ls99 = (1.0 - lam_s ** 29) / (1.0 - lam_s), (1.0 - lam_s ** 99) / (1.0 - lam_s)
    true_ratio_2 = Lf99 / Lf29  # ~1.009 (fast mode saturated by k=30!)
    var_us = sig_s ** 2 / (1.0 - lam_s ** 2)
    var_uf = (b_act * sig_a) ** 2 / (1.0 - lam_f ** 2)
    gk_ratio_2 = (beta_s ** 2 * var_us * lam_s * Ls99 + beta_f ** 2 * var_uf * lam_f * Lf99) / (
        beta_s ** 2 * var_us * lam_s * Ls29 + beta_f ** 2 * var_uf * lam_f * Lf29
    )
    sv_ratio_2 = math.sqrt((beta_s ** 2 * var_us * Ls99 ** 2 + beta_f ** 2 * var_uf * Lf99 ** 2) / (
        beta_s ** 2 * var_us * Ls29 ** 2 + beta_f ** 2 * var_uf * Lf29 ** 2
    ))
    # Exact analytical alpha_act = E[d_30 * d_100] / E[d_30^2] = Lf99 / Lf29 (slow mode drops out identically!)
    alpha_act_2 = (beta_f * b_act * Lf29) * (beta_f * b_act * Lf99) / ((beta_f * b_act * Lf29) ** 2)
    assert gk_ratio_2 > 3.0 and sv_ratio_2 > 3.0 and abs(alpha_act_2 - true_ratio_2) < 1e-12

    # --- UT3 (Counterexample 2): Chaotic quadratic act term eta_k = c_k (z^2 - 1) growing as k^2 ---
    # A_k(z) = d_k * (sig_a * z) + c_k * (z^2 - 1); E[z (z^2 - 1)] = 0, E[(z^2 - 1)^2] = 2
    d30_3, d100_3 = 1.0, 1.5
    c30_3, c100_3 = 0.05, 1.0
    true_ratio_3 = d100_3 / d30_3  # 1.50
    rms_A_ratio_3 = math.sqrt((d100_3 ** 2 * sig_a ** 2 + 2.0 * c100_3 ** 2) / (d30_3 ** 2 * sig_a ** 2 + 2.0 * c30_3 ** 2))
    # Score-projected alpha_act = E[(d30 * z / sig_a) * A_100] / d30^2 = d100 / d30 = 1.50 exactly!
    z3 = rng.standard_normal(500000)
    z3 = np.concatenate((z3, -z3))  # antithetic -> exact odd/even separation!
    A100_3 = d100_3 * (sig_a * z3) + c100_3 * (z3 ** 2 - 1.0)
    alpha_act_3 = float(np.mean((d30_3 * z3 / sig_a) * A100_3) / (d30_3 ** 2))
    assert rms_A_ratio_3 > 5.0 and abs(alpha_act_3 - true_ratio_3) < 0.01

    # --- UT4 (Counterexample 3): 2-state variable remake rate (c(1)=3, c(2)=1; mu_theta(s)=theta; d_30=(+2, -1)) ---
    d30_s = np.array([+2.0, -1.0])
    d100_s = np.array([+6.0, -1.0])
    J_s = np.array([1.0, 1.0])
    alpha_act_4 = float(np.mean(d30_s * d100_s) / np.mean(d30_s ** 2))        # 13/5 = 2.60
    q30_4 = float(np.mean(J_s * d30_s))                                        # +0.5
    g100_4 = float(np.mean(J_s * d100_s))                                      # +2.5
    alpha_grad_4 = g100_4 / q30_4                                              # 5.00
    # alpha_dir = E[(u * J_s * s_rb) * A_100] / ||q30|| = g100 / q30 = 5.00
    u_4 = q30_4 / abs(q30_4)
    alpha_dir_4 = float(np.mean((u_4 * J_s) * d100_s) / abs(q30_4))
    assert abs(alpha_act_4 - 2.6) < 1e-12 and abs(alpha_grad_4 - 5.0) < 1e-12 and abs(alpha_dir_4 - 5.0) < 1e-12

    print(
        f"[CHECK] Theory UT1-UT4 passed:\n"
        f"  UT1 (Thm 1, 1-mode lam=0.94): true={true_ratio_1:.3f} | GK+={gk_ratio_1:.3f} (MC {gk_mc_1:.3f}) | stdV={sv_ratio_1:.3f} | a_act(MC)={alpha_act_1:.3f}\n"
        f"  UT2 (Cx 1, exog slow mode):   true={true_ratio_2:.3f} | GK+={gk_ratio_2:.3f} | stdV={sv_ratio_2:.3f} (FAIL) | a_act={alpha_act_2:.3f} (EXACT)\n"
        f"  UT3 (Cx 2, quadratic chaos):  true={true_ratio_3:.3f} | rms(A)={rms_A_ratio_3:.2f} (BLOWUP) | a_act_rb={alpha_act_3:.3f} (EXACT)\n"
        f"  UT4 (Cx 3, 2-state remake):   true_grad={alpha_grad_4:.3f} | a_act={alpha_act_4:.3f} (DIFFERS) | a_dir={alpha_dir_4:.3f} (EXACT)",
        flush=True,
    )


def ip(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Unbiased per-life inner product across split halves (0, 1): shape (..., 2, L, W) -> (..., L)."""
    return 0.5 * ((u[..., 0, :, :] * v[..., 1, :, :]).sum(-1) + (u[..., 1, :, :] * v[..., 0, :, :]).sum(-1))


def eval_critic_stats(x: torch.Tensor, ki: int, n_ks: int):
    """Given averaged block tensor x of shape (n_ks + n_crit, 2, L, W), return per-life/eq/pooled stats per critic."""
    g = x[ki]       # (2, L, W)
    h = x[n_ks]     # body alone (index 0 of critics)
    dg = g - h
    gg = ip(g, g)                       # (L,)
    dgdg = ip(dg, dg)                   # (L,)
    out = []
    for q in x[n_ks:]:
        dq = q - h
        gq = ip(g, q)
        qq = ip(q, q)
        dgdq = ip(dg, dq)
        dqdq = ip(dq, dq)
        cos_l = gq / (gg.clamp(min=1e-9) * qq.clamp(min=1e-9)).sqrt()
        size_l = (qq.clamp(min=0.0) / gg.clamp(min=1e-9)).sqrt()
        mends_l = (2.0 * dgdq - dqdq) / dgdg.clamp(min=1e-9)
        cos_eq = cos_l.mean(0, keepdim=True)
        size_eq = size_l.mean(0, keepdim=True)
        mends_eq = mends_l.mean(0, keepdim=True)
        cos_pool = gq.sum(0, keepdim=True) / (gg.sum(0, keepdim=True).clamp(min=1e-9) * qq.sum(0, keepdim=True).clamp(min=1e-9)).sqrt()
        size_pool = (qq.sum(0, keepdim=True).clamp(min=0.0) / gg.sum(0, keepdim=True).clamp(min=1e-9)).sqrt()
        mends_pool = (2.0 * dgdq.sum(0, keepdim=True) - dqdq.sum(0, keepdim=True)) / dgdg.sum(0, keepdim=True).clamp(min=1e-9)
        # Packed [0:4]=cos_l, [4:8]=mends_l, [8:12]=size_l, [12]=cos_eq, [13]=mends_eq, [14]=size_eq,
        #        [15]=cos_pool, [16]=mends_pool, [17]=size_pool
        out.append(torch.cat((cos_l, mends_l, size_l, cos_eq, mends_eq, size_eq, cos_pool, mends_pool, size_pool)))
    return torch.stack(out)  # (n_crit, 18)


def crossfit_best_rescale(blk_A: torch.Tensor, blk_B: torch.Tensor, ki: int, n_ks: int):
    """2-fold cross-fitted best rescale (q(a)=h+a(q-h)) for 1 common eq/pool alpha AND per-life alpha."""
    def fit_and_score(tr, te):
        g_tr, h_tr = tr[ki], tr[n_ks]
        g_te, h_te = te[ki], te[n_ks]
        dg_tr, dg_te = g_tr - h_tr, g_te - h_te
        dgdg_tr = ip(dg_tr, dg_tr).clamp(min=1e-9)
        dgdg_te = ip(dg_te, dg_te).clamp(min=1e-9)
        rows = []
        for ci in range(n_ks, tr.shape[0]):
            dq_tr, dq_te = tr[ci] - h_tr, te[ci] - h_te
            n_tr, d_tr = ip(dg_tr, dq_tr), ip(dq_tr, dq_tr)
            n_te, d_te = ip(dg_te, dq_te), ip(dq_te, dq_te)
            # 1 common multiplier for equal-life mends:
            a_eq = (n_tr / dgdg_tr).sum() / (d_tr / dgdg_tr).sum().clamp(min=1e-9)
            m_eq = ((2.0 * a_eq * n_te - (a_eq ** 2) * d_te) / dgdg_te).mean()
            # 1 common multiplier for pooled mends:
            a_pool = n_tr.sum() / d_tr.sum().clamp(min=1e-9)
            m_pool = (2.0 * a_pool * n_te.sum() - (a_pool ** 2) * d_te.sum()) / dgdg_te.sum().clamp(min=1e-9)
            # Per-life multiplier (diagnostic):
            a_l = n_tr / d_tr.clamp(min=1e-9)
            m_l = (2.0 * a_l * n_te - (a_l ** 2) * d_te) / dgdg_te
            m_pl_eq = m_l.mean()
            # Packed: [0]=m_eq, [1]=a_eq, [2]=m_pool, [3]=a_pool, [4]=m_pl_eq, [5:9]=a_l
            rows.append(torch.cat((m_eq[None], a_eq[None], m_pool[None], a_pool[None], m_pl_eq[None], a_l)))
        return torch.stack(rows)

    return 0.5 * (fit_and_score(blk_A, blk_B) + fit_and_score(blk_B, blk_A))


def eval_fixed_alpha(blk_all: torch.Tensor, ki: int, n_ks: int, ci: int, alphas: torch.Tensor):
    """Evaluate fixed per-life multiplier alphas (shape (L,)) on critic ci across N_BLK blocks with delete-1 jackknife."""
    tot = blk_all.sum(0)
    n_b = blk_all.shape[0]

    def one(x):
        g, h, q = x[ki], x[n_ks], x[n_ks + ci]
        dg, dq = g - h, q - h
        dgdg = ip(dg, dg).clamp(min=1e-9)
        n = ip(dg, dq)
        d = ip(dq, dq)
        m_l = (2.0 * alphas * n - (alphas ** 2) * d) / dgdg
        m_eq = m_l.mean(0, keepdim=True)
        m_pool = ((2.0 * alphas * n - (alphas ** 2) * d).sum(0, keepdim=True)) / dgdg.sum(0, keepdim=True)
        return torch.cat((m_l, m_eq, m_pool))  # (6,)

    val = one(tot / n_b)
    jk = torch.stack([one((tot - x) / (n_b - 1)) for x in blk_all])
    se = ((n_b - 1) / n_b * (jk - jk.mean(0)).square().sum(0)).sqrt()
    return val, se, jk


def main():
    t0 = time.time()
    fa.configure_runtime()
    run_theory_unit_tests()

    live = miss.live
    act_lay = live["act_lay"]
    theta = live["act_P"].detach().clone().requires_grad_(True)

    def mean_act(P_act, s):
        return fa.mlp_fwd_only(*act_lay.unpack(P_act), miss.norm(s)).clamp(-1.0, 1.0)

    # Load body_fresh, out-of-fold V_A baseline, reference critics (Vmc9, life@500), and all 12 arms from 50126
    load_dev = lambda fn: torch.load(f"{fa.SAVE_ROOT}/{fn}", map_location=DEV, weights_only=False)
    blay = fa.LAY_BODY.unpack(load_dev("frozen_actor_td_1M.pt")["body_fresh"].to(DEV))
    clv = load_dev("frozen_c_level_inv_h2_1M.pt")
    vA0_u = fa.LAY_VA.unpack(clv["vA_f0"].to(DEV))
    vA1_u = fa.LAY_VA.unpack(clv["vA_f1"].to(DEV))
    m50126 = load_dev("mid_reach_critic_v1.pt")
    avg_126 = m50126["avg"].to(DEV)
    arm_specs = m50126["arm_specs"]

    def make_q_126(P_arm, h_q: float, hmax: float):
        lay = sh.LAY_V.unpack(P_arm.contiguous())
        return lambda s: (
            h_q * fa.mlp_fwd_only(*lay, torch.cat((miss.norm(s), mrc.feat_h(torch.full((*s.shape[:2], 1), h_q, device=DEV), hmax)), -1))
        ).squeeze(-1)

    def make_q_short(P_arm, h_q: float):
        lay = sh.LAY_V.unpack(P_arm.contiguous())
        return lambda s: (
            h_q * fa.mlp_fwd_only(*lay, torch.cat((miss.norm(s), sh.feat(torch.full((*s.shape[:2], 1), h_q, device=DEV))), -1))
        ).squeeze(-1)

    P_vmc9 = load_dev("lam_td_shared_v1.pt")["avg"].to(DEV)[3 * L : 4 * L].contiguous()
    P_life = load_dev("scored_td_v1.pt")["avg"].to(DEV)[:L, : fa.LAY_VA.total].contiguous()

    crit = {
        "body": lambda s: 0.0,
        "Vmc9": make_q_short(P_vmc9, 9.0),
        "life@500": lambda s: miss.value("A", P_life, s, 500),
    }
    for ai, (nm, _, hmax, _) in enumerate(arm_specs):
        Pa = avg_126[ai * L : (ai + 1) * L].detach()
        if hmax == 30:
            crit[f"{nm}@29"] = make_q_126(Pa, 29.0, 30.0)
        else:
            crit[f"{nm}@99"] = make_q_126(Pa, 99.0, 100.0)
            crit[f"{nm}@29"] = make_q_126(Pa, 29.0, 100.0)
    crit_names = list(crit.keys())
    n_crit = len(crit_names)

    # Mean training pay/turn for clk baseline (strictly from 50093 train eps 0..899!)
    data_50093 = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False)["data"]
    c_hat_tr = data_50093["R"][:, :900].mean(dim=(1, 2)).to(DEV)  # (L,)

    # === PART (1): COLLECT 1,536 BRAND-NEW FRESH EPISODES/LIFE & COMPUTE ALL-TURNS RB GRADIENTS PER BLOCK ===
    t_col = time.time()
    N_col = L * R_COL
    env = fa.make_mujoco_vector_env("HalfCheetah-v4", N_col, num_threads=8)
    gen_col = torch.Generator(device=DEV).manual_seed(500129)

    W_act = theta.shape[1]
    blk_truth_clk = torch.zeros(N_BLK, len(KS), 2, L, W_act, dtype=torch.float64)
    blk_truth_va = torch.zeros(N_BLK, len(KS), 2, L, W_act, dtype=torch.float64)
    blk_claims = torch.zeros(N_BLK, n_crit, 2, L, W_act, dtype=torch.float64)
    ep_ret_sum = np.zeros(L, dtype=np.float64)
    var_y_clk = {k: [] for k in KS}
    var_y_va = {k: [] for k in KS}

    t_sim_tot, t_grad_tot = 0.0, 0.0
    bi_global = 0
    for ch in range(N_CHUNKS):
        ts0 = time.perf_counter()
        S_ch = torch.empty(L, R_COL, fa.H_EP, fa.O_DIM, dtype=torch.float32)
        A_ch = torch.empty(L, R_COL, fa.H_EP, fa.A_DIM, dtype=torch.float32)
        R_ch = torch.empty(L, R_COL, fa.H_EP, dtype=torch.float32)
        obs, _ = env.reset(seed=[500000 + ch * N_col + i for i in range(N_col)])
        env._episode_lengths[:] = 0
        with torch.no_grad():
            for t in range(fa.H_EP):
                s_np = obs.astype(np.float32).reshape(L, R_COL, fa.O_DIM)
                s_cur = torch.from_numpy(s_np).to(DEV)
                a_cur = (mean_act(theta, s_cur) + fa.SIG * torch.randn(L, R_COL, fa.A_DIM, generator=gen_col, device=DEV)).clamp(-1.0, 1.0)
                a_np = a_cur.cpu().numpy()
                obs, pay, term, trunc, _ = env.step(a_np.reshape(N_col, fa.A_DIM))
                if t < fa.H_EP - 1:
                    assert not np.any(term) and not np.any(trunc)
                S_ch[:, :, t, :] = torch.from_numpy(s_np)
                A_ch[:, :, t, :] = torch.from_numpy(a_np)
                R_ch[:, :, t] = torch.from_numpy(pay.astype(np.float32).reshape(L, R_COL))
        ep_ret_sum += R_ch.double().sum(dim=(1, 2)).numpy()
        t_sim_tot += time.perf_counter() - ts0

        # Process the 4 blocks of 64 episodes in this chunk immediately (zero huge RAM buffer!)
        tg0 = time.perf_counter()
        n_blk_ch = R_COL // EP_BLK
        half_n = (EP_BLK // 2) * T_VALID
        for b_loc in range(n_blk_ch):
            e0 = b_loc * EP_BLK
            e1 = e0 + EP_BLK
            s_ep = S_ch[:, e0:e1].to(DEV)
            a_ep = A_ch[:, e0:e1].to(DEV)
            r_ep = R_ch[:, e0:e1].to(DEV)
            pr_ep = torch.zeros(L, EP_BLK, fa.H_EP + 1, device=DEV, dtype=torch.float64)
            pr_ep[:, :, 1:] = torch.cumsum(r_ep.double(), dim=-1)

            s_v = s_ep[:, :, :T_VALID].reshape(L, EP_BLK * T_VALID, fa.O_DIM)
            a_v = a_ep[:, :, :T_VALID].reshape(L, EP_BLK * T_VALID, fa.A_DIM)
            ns_v = miss.norm(s_v)

            with torch.no_grad():
                mu_det = mean_act(theta, s_v)
                s_rb = mrc.clipped_gauss_rb_score(a_v, mu_det, fa.SIG)
                y_clk_list, y_va_list = [], []
                for kh in KS:
                    g_k = (pr_ep[:, :, kh : T_VALID + kh] - pr_ep[:, :, :T_VALID]).float().reshape(L, EP_BLK * T_VALID)
                    b_clk = c_hat_tr[:, None] * float(kh)
                    hk_f = torch.full((L, EP_BLK * T_VALID, 1), float(kh) / float(fa.H_EP), device=DEV)
                    x_va = torch.cat((ns_v, hk_f), dim=-1)
                    # Strictly OOF on fresh episodes: average of vA_f0 and vA_f1 (trained on 50093 only!)
                    b_va = 0.5 * float(kh) * (fa.mlp_fwd_only(*vA0_u, x_va).squeeze(-1) + fa.mlp_fwd_only(*vA1_u, x_va).squeeze(-1))
                    yc = g_k - b_clk
                    yv = g_k - b_va
                    var_y_clk[kh].append(yc.double().var(dim=1).cpu().numpy())
                    var_y_va[kh].append(yv.double().var(dim=1).cpu().numpy())
                    y_clk_list.append(yc)
                    y_va_list.append(yv)

                yb = fa.mlp_fwd_only(*blay, torch.cat((ns_v, a_v), -1)) * live["ys"] + live["ym"]
                sn_b = s_v + yb[..., : fa.O_DIM]
                rb_b = yb[..., fa.O_DIM]
                q_list = []
                for c_fn in crit.values():
                    qv = (rb_b + c_fn(sn_b)) - c_fn(s_v)
                    q_list.append(qv - qv.mean(dim=1, keepdim=True))

            for hi, sl in enumerate((slice(0, half_n), slice(half_n, EP_BLK * T_VALID))):
                mu_h = mean_act(theta, s_v[:, sl])
                srb_h = s_rb[:, sl]
                for ki in range(len(KS)):
                    wc = srb_h * y_clk_list[ki][:, sl].unsqueeze(-1)
                    wv = srb_h * y_va_list[ki][:, sl].unsqueeze(-1)
                    blk_truth_clk[bi_global, ki, hi] = torch.autograd.grad((mu_h * wc).sum(), theta, retain_graph=True)[0].detach().double().cpu() / half_n
                    blk_truth_va[bi_global, ki, hi] = torch.autograd.grad((mu_h * wv).sum(), theta, retain_graph=True)[0].detach().double().cpu() / half_n
                for ci in range(n_crit):
                    wq = srb_h * q_list[ci][:, sl].unsqueeze(-1)
                    blk_claims[bi_global, ci, hi] = torch.autograd.grad((mu_h * wq).sum(), theta, retain_graph=(ci < n_crit - 1))[0].detach().double().cpu() / half_n
            bi_global += 1
        t_grad_tot += time.perf_counter() - tg0
        print(f"  [chunk {ch+1}/{N_CHUNKS}] {bi_global}/{N_BLK} blocks done | sim={t_sim_tot:.1f}s grad={t_grad_tot:.1f}s", flush=True)
    env.close()

    ep_ret_mean = ep_ret_sum / float(E_FRESH)
    print(
        f"\n=== PART (1): BRAND-NEW FRESH HELD-OUT ALL-TURNS RB RULER ({E_FRESH} eps/life, {N_BLK} blocks, {time.time()-t_col:.1f}s) ===",
        flush=True,
    )
    print(f"Fresh mean ep returns per life: {[round(float(x), 1) for x in ep_ret_mean]} (50093 ref: [3536, 3630, 7233, 3607])", flush=True)

    # |g|^2 +- SE per life and pooled
    part1_g2 = {}
    for ki, kh in enumerate(KS):
        vc = float(np.median(np.mean(var_y_clk[kh], axis=0)))
        vv = float(np.median(np.mean(var_y_va[kh], axis=0)))
        for b_lbl, blk_t in (("clk", blk_truth_clk[:, ki]), ("V_A_oof", blk_truth_va[:, ki])):
            tsum = blk_t.sum(0)
            g2 = ip(tsum / N_BLK, tsum / N_BLK)
            jk_g2 = torch.stack([ip((tsum - x) / (N_BLK - 1), (tsum - x) / (N_BLK - 1)) for x in blk_t])
            se_g2 = ((N_BLK - 1) / N_BLK * (jk_g2 - jk_g2.mean(0)).square().sum(0)).sqrt()
            g2_p = float(g2.sum().item())
            se_p = float((((N_BLK - 1) / N_BLK) * (jk_g2.sum(1) - jk_g2.sum(1).mean()).square().sum()).sqrt().item())
            rel_se = se_p / max(abs(g2_p), 1e-9)
            part1_g2[(kh, b_lbl)] = dict(g2=g2, se_g2=se_g2, g2_pool=g2_p, se_pool=se_p, rel_se=rel_se)
            print(
                f"  k={kh:3d} [{b_lbl:7s}, Var(Y)={vc if b_lbl=='clk' else vv:7.1f}]: |g|^2 = "
                + " ".join(f"{a:.2f}±{b:.2f}" for a, b in zip(g2.tolist(), se_g2.tolist()))
                + f" | pooled={g2_p:.2f}±{se_p:.2f} (relSE={100*rel_se:.1f}%)",
                flush=True,
            )

    # Full critic grades at k = 10, 30, 100 (V_A_oof ruler) + 2-fold cross-fitted best rescale!
    blk_all = torch.cat((blk_truth_va, blk_claims), dim=1)  # (N_BLK, 3 + n_crit, 2, L, W)
    tot_all = blk_all.sum(0)
    n_half = N_BLK // 2  # 12 pairs for exact 2-fold cross-fit jackknife
    tot_A = blk_all[:n_half].sum(0)
    tot_B = blk_all[n_half:].sum(0)

    part1_tables = {}
    for ki, kh in enumerate(KS):
        val = eval_critic_stats(tot_all / N_BLK, ki, len(KS))
        jk = torch.stack([eval_critic_stats((tot_all - x) / (N_BLK - 1), ki, len(KS)) for x in blk_all])
        se = ((N_BLK - 1) / N_BLK * (jk - jk.mean(0)).square().sum(0)).sqrt()

        # Cross-fitted best rescale (exact 12-pair jackknife!)
        br_val = crossfit_best_rescale(tot_A / n_half, tot_B / n_half, ki, len(KS))
        br_jk = torch.stack([
            crossfit_best_rescale((tot_A - blk_all[p]) / (n_half - 1), (tot_B - blk_all[n_half + p]) / (n_half - 1), ki, len(KS))
            for p in range(n_half)
        ])
        br_se = ((n_half - 1) / n_half * (br_jk - br_jk.mean(0)).square().sum(0)).sqrt()
        part1_tables[kh] = dict(val=val, se=se, jk=jk, br_val=br_val, br_se=br_se, br_jk=br_jk)

        print(f"\n=== FRESH HELD-OUT GRADE AT k={kh} (V_A_oof, {E_FRESH} fresh eps/life) ===", flush=True)
        print("  critic             | per-life cos (±SE)                          | eq_cos       | eq_mends     | pool_cos     | pool_sz | pool_mends   | best1_eq(a)        | best1_pool(a)      | bestPL_eq", flush=True)
        for ci, nm in enumerate(crit_names):
            v, e = val[ci].tolist(), se[ci].tolist()
            bv, be = br_val[ci].tolist(), br_se[ci].tolist()
            pl_c = " ".join(f"{v[i]:+.2f}±{e[i]:.2f}" for i in range(4))
            print(
                f"  {nm:18s} | {pl_c} | {v[12]:+.3f}±{e[12]:.3f} | {v[13]:+.3f}±{e[13]:.3f} | "
                f"{v[15]:+.3f}±{e[15]:.3f} | {v[17]:7.2f} | {v[16]:+.3f}±{e[16]:.3f} | "
                f"{bv[0]:+.3f}±{be[0]:.3f}({bv[1]:4.2f}) | {bv[2]:+.3f}±{be[2]:.3f}({bv[3]:4.2f}) | {bv[4]:+.3f}±{be[4]:.3f}",
                flush=True,
            )
        # Also print per-life mends and per-life best alpha for key critics at k=100 (and k=30)
        if kh in (30, 100):
            print(f"  [per-life raw mends & cross-fitted per-life alpha at k={kh}]:", flush=True)
            key_show = ["900k_r30_all@29", "900k_r100_all@99", "900k_r100_n10@99", "900k_r100_n1@99",
                        "100k_r30_all@29", "100k_r100_all@99", "100k_r100_n10@99", "100k_r100_n1@99"]
            for nm in key_show:
                ci = crit_names.index(nm)
                v, e = val[ci].tolist(), se[ci].tolist()
                bv = br_val[ci].tolist()
                pl_m = " ".join(f"{v[4+i]:+.2f}±{e[4+i]:.2f}" for i in range(4))
                pl_sz = " ".join(f"{v[8+i]:.2f}" for i in range(4))
                pl_a = " ".join(f"{bv[5+i]:+.2f}" for i in range(4))
                print(f"    {nm:18s} mends [{pl_m}] | sz [{pl_sz}] | best_a_l [{pl_a}]", flush=True)

    # Paired equal-life separation check at k = 100 (fixed reading rule!)
    print("\n=== PAIRED EQUAL-LIFE SEPARATION CHECK AT k=100 (fixed reading rule: >2 SE AND >=3/4 lives) ===", flush=True)
    jk100 = part1_tables[100]["jk"]   # (N_BLK, n_crit, 18)
    v100 = part1_tables[100]["val"]   # (n_crit, 18)
    br100_v, br100_se, br100_jk = part1_tables[100]["br_val"], part1_tables[100]["br_se"], part1_tables[100]["br_jk"]
    pairs_100 = [
        ("900k_r100_n1@99", "900k_r100_all@99"),
        ("900k_r100_n10@99", "900k_r100_all@99"),
        ("900k_r100_n10@99", "900k_r30_all@29"),
        ("900k_r100_n1@99", "900k_r30_all@29"),
        ("100k_r100_all@99", "100k_r100_n1@99"),
        ("100k_r100_n10@99", "100k_r30_all@29"),
    ]
    for a_nm, b_nm in pairs_100:
        ia, ib = crit_names.index(a_nm), crit_names.index(b_nm)
        for m_lbl, col_eq, col_l0 in (("cos", 12, 0), ("mends", 13, 4)):
            diff = float((v100[ia, col_eq] - v100[ib, col_eq]).item())
            d_jk = jk100[:, ia, col_eq] - jk100[:, ib, col_eq]
            d_se = float((((N_BLK - 1) / N_BLK) * (d_jk - d_jk.mean()).square().sum()).sqrt().item())
            d_l = (v100[ia, col_l0 : col_l0 + 4] - v100[ib, col_l0 : col_l0 + 4]).tolist()
            n_pos = sum(1 for x in d_l if x > 0)
            n_neg = sum(1 for x in d_l if x < 0)
            print(
                f"  {a_nm:17s} - {b_nm:17s} [{m_lbl:5s}]: eq_diff={diff:+.3f} ± {d_se:.3f} (t={diff/max(d_se,1e-9):+.2f}) | lives "
                + " ".join(f"{x:+.2f}" for x in d_l) + f" (+{n_pos}/-{n_neg})",
                flush=True,
            )
    # Check best-rescale gain over raw for r30_all@29 (900k & 100k) using exact 12-pair jackknife on raw too!
    for nm in ("900k_r30_all@29", "100k_r30_all@29"):
        ci = crit_names.index(nm)
        raw_eq = float(v100[ci, 13].item())
        best_eq = float(br100_v[ci, 0].item())
        raw_jk_12 = torch.stack([
            eval_critic_stats((tot_all - blk_all[p] - blk_all[n_half + p]) / (N_BLK - 2), 2, len(KS))[ci, 13]
            for p in range(n_half)
        ])
        d_br = br100_jk[:, ci, 0] - raw_jk_12
        d_se = float((((n_half - 1) / n_half) * (d_br - d_br.mean()).square().sum()).sqrt().item())
        print(
            f"  [best1_eq - raw] {nm:16s}: {best_eq:+.3f} - {raw_eq:+.3f} = {best_eq - raw_eq:+.3f} ± {d_se:.3f} "
            f"(alpha_eq={br100_v[ci, 1]:.2f}, pool: {br100_v[ci, 2]:+.3f} vs {v100[ci, 16]:+.3f}, alpha_pool={br100_v[ci, 3]:.2f})",
            flush=True,
        )

    # === PART (2): A PRIORI LIVED-ROW SCALE PREDICTORS (STRICTLY ON 50093, GRADED COLD ON FRESH k=100!) ===
    t_p2 = time.time()
    print(f"\n=== PART (2): A PRIORI LIVED-ROW SCALE PREDICTORS (computed on 50093 ONLY, graded COLD on fresh k=100) ===", flush=True)
    S_93 = data_50093["S"]  # (L, 1000, 1000, 17)
    A_93 = data_50093["A"]  # (L, 1000, 1000, 6)
    R_93 = data_50093["R"]  # (L, 1000, 1000)

    def compute_lived_predictors(arm_name: str, ep_slice_stat: slice, ep_slice_act: slice, ep_slice_q30: slice, label: str):
        """Compute GK+, std(V_k), score-projected alpha_act, rho_remake, short-lag extrap, and alpha_dir strictly on 50093."""
        c_fn = crit[arm_name]
        # 1. Pure-reward Green-Kubo GK+ on ep_slice_stat (ZERO critic, ZERO simulator!)
        r_st = R_93[:, ep_slice_stat].double()  # (L, E, 1000)
        pr_st = torch.zeros(L, r_st.shape[1], fa.H_EP + 1, dtype=torch.float64)
        pr_st[:, :, 1:] = torch.cumsum(r_st, dim=-1)
        r0 = r_st[:, :, :T_VALID].reshape(L, -1)
        g29_f = (pr_st[:, :, 30 : T_VALID + 30] - pr_st[:, :, 1 : T_VALID + 1]).reshape(L, -1)
        g99_f = (pr_st[:, :, 100 : T_VALID + 100] - pr_st[:, :, 1 : T_VALID + 1]).reshape(L, -1)
        r0c = r0 - r0.mean(dim=1, keepdim=True)
        cov_r29 = (r0c * (g29_f - g29_f.mean(dim=1, keepdim=True))).mean(dim=1)
        cov_r99 = (r0c * (g99_f - g99_f.mean(dim=1, keepdim=True))).mean(dim=1)
        a_gk = (cov_r99 / cov_r29.clamp(min=1e-9)).clamp(min=0.0)

        # 2. Centered state-value spread std(V_k) via OOF Cov(G_{t,k} - k*rho, V_A(s_t, k) - k*rho) on ep_slice_act
        #    (strictly OOF V_A: if ep < 450 use vA1, 450..899 use vA0, >=900 use avg!)
        e_start = ep_slice_act.start or 0
        e_stop = ep_slice_act.stop or 1000
        E_act = e_stop - e_start
        # Process in chunks of 50 episodes to keep VRAM tiny (<2 GB)
        gen_mc = torch.Generator(device=DEV).manual_seed(16400 + e_start)
        num_sv29 = torch.zeros(L, dtype=torch.float64)
        num_sv99 = torch.zeros(L, dtype=torch.float64)
        cnt_sv = 0
        # Accumulators for score-projected alpha_act, rho_remake, and OOF-baselined remake curve bins:
        sum_dd = torch.zeros(L, dtype=torch.float64)      # unbiased E[<d1, d2>]
        sum_d_g29 = torch.zeros(L, dtype=torch.float64)   # E[(d . s_RB) (G_{t+1, 29} - b)]
        sum_d_g99 = torch.zeros(L, dtype=torch.float64)   # E[(d . s_RB) (G_{t+1, 99} - b)]
        sum_bins = torch.zeros(L, 4, dtype=torch.float64) # OOF-baselined bins [1..10, 11..29, 30..59, 60..99]
        sum_sh2 = torch.zeros(L, 2, dtype=torch.float64)  # OOF-baselined short bins [1..14, 15..29] for Regime B
        sum_d_srb = torch.zeros(L, dtype=torch.float64)   # centering sanity check (must be ~0!)
        # Also accumulate 1-scalar causal alpha_dir: g_fut_100 on ep_slice_act (OOF)
        g_fut100_oof = torch.zeros(L, W_act, dtype=torch.float64)
        n_turns_act = 0

        for e0 in range(e_start, e_stop, 50):
            e1 = min(e0 + 50, e_stop)
            eb = e1 - e0
            s_ep = S_93[:, e0:e1].to(DEV)
            a_ep = A_93[:, e0:e1].to(DEV)
            r_ep = R_93[:, e0:e1].to(DEV)
            pr_ep = torch.zeros(L, eb, fa.H_EP + 1, device=DEV, dtype=torch.float64)
            pr_ep[:, :, 1:] = torch.cumsum(r_ep.double(), dim=-1)
            s_v = s_ep[:, :, :T_VALID].reshape(L, eb * T_VALID, fa.O_DIM)
            a_v = a_ep[:, :, :T_VALID].reshape(L, eb * T_VALID, fa.A_DIM)
            ns_v = miss.norm(s_v)
            nt = eb * T_VALID

            with torch.no_grad():
                mu_det = mean_act(theta, s_v)
                s_rb = mrc.clipped_gauss_rb_score(a_v, mu_det, fa.SIG)  # (L, nt, 6)

                def oof_va(kh_val: float):
                    hk_f = torch.full((L, nt, 1), kh_val / float(fa.H_EP), device=DEV)
                    x_va = torch.cat((ns_v, hk_f), dim=-1)
                    if e1 <= 450:
                        return kh_val * fa.mlp_fwd_only(*vA1_u, x_va).squeeze(-1)
                    elif e0 >= 450 and e1 <= 900:
                        return kh_val * fa.mlp_fwd_only(*vA0_u, x_va).squeeze(-1)
                    else:
                        return 0.5 * kh_val * (fa.mlp_fwd_only(*vA0_u, x_va).squeeze(-1) + fa.mlp_fwd_only(*vA1_u, x_va).squeeze(-1))

                va11, va15, va29, va30, va60, va100 = oof_va(11.0), oof_va(15.0), oof_va(29.0), oof_va(30.0), oof_va(60.0), oof_va(100.0)
                b29 = va30 - c_hat_tr[:, None]
                b99 = va100 - c_hat_tr[:, None]
                g29_v = (pr_ep[:, :, 30 : T_VALID + 30] - pr_ep[:, :, 1 : T_VALID + 1]).float().reshape(L, nt)
                g99_v = (pr_ep[:, :, 100 : T_VALID + 100] - pr_ep[:, :, 1 : T_VALID + 1]).float().reshape(L, nt)

                # std(V_k) via OOF Cov(G - k*rho, b_va - k*rho)
                g29_c = g29_v.double() - 29.0 * c_hat_tr[:, None].double()
                b29_c = b29.double() - 29.0 * c_hat_tr[:, None].double()
                g99_c = g99_v.double() - 99.0 * c_hat_tr[:, None].double()
                b99_c = b99.double() - 99.0 * c_hat_tr[:, None].double()
                num_sv29 += ((g29_c - g29_c.mean(1, keepdim=True)) * (b29_c - b29_c.mean(1, keepdim=True))).sum(1).cpu()
                num_sv99 += ((g99_c - g99_c.mean(1, keepdim=True)) * (b99_c - b99_c.mean(1, keepdim=True))).sum(1).cpu()
                cnt_sv += nt

                # Unbiased critic action-slope d_30(s_v) via 2 independent 8-draw (4 antithetic pairs) halves
                def est_d_half():
                    acc = torch.zeros(L, nt, fa.A_DIM, device=DEV, dtype=torch.float32)
                    for _ in range(M_CENTER // 4):  # 4 antithetic pairs = 8 draws
                        z = torch.randn(L, nt, fa.A_DIM, generator=gen_mc, device=DEV)
                        for sgn in (1.0, -1.0):
                            a_p = (mu_det + (sgn * fa.SIG) * z).clamp(-1.0, 1.0)
                            srb_p = mrc.clipped_gauss_rb_score(a_p, mu_det, fa.SIG)
                            yb_p = fa.mlp_fwd_only(*blay, torch.cat((ns_v, a_p), -1)) * live["ys"] + live["ym"]
                            v_p = c_fn(s_v + yb_p[..., : fa.O_DIM]) - c_fn(s_v)
                            acc.add_(srb_p * v_p.unsqueeze(-1))
                    return acc / float(M_CENTER // 2)

                d1 = est_d_half()
                d2 = est_d_half()
                d_avg = 0.5 * (d1 + d2)
                probe = (d_avg * s_rb).sum(dim=-1).double()  # (L, nt), exact conditional mean 0 given s_v!
                sum_dd += (d1.double() * d2.double()).sum(dim=(1, 2)).cpu()
                sum_d_g29 += (probe * (g29_v - b29).double()).sum(dim=1).cpu()
                sum_d_g99 += (probe * (g99_v - b99).double()).sum(dim=1).cpu()
                sum_d_srb += probe.sum(dim=1).cpu()

                # OOF-baselined binned empirical remake curve (8x lower variance, zero bias since baselines depend on s_v only!)
                def bin_sum(j0: int, j1: int, base: torch.Tensor):
                    gb = (pr_ep[:, :, j1 : T_VALID + j1] - pr_ep[:, :, j0 : T_VALID + j0]).float().reshape(L, nt)
                    return (probe * (gb - base).double()).sum(dim=1).cpu()

                sum_bins[:, 0] += bin_sum(1, 11, va11 - c_hat_tr[:, None])
                sum_bins[:, 1] += bin_sum(11, 30, va30 - va11)
                sum_bins[:, 2] += bin_sum(30, 60, va60 - va30)
                sum_bins[:, 3] += bin_sum(60, 100, va100 - va60)
                sum_sh2[:, 0] += bin_sum(1, 15, va15 - c_hat_tr[:, None])
                sum_sh2[:, 1] += bin_sum(15, 29, va29 - va15)

            # Accumulate causal OOF g_fut100_oof on ep_slice_act (single backward per 50-ep chunk!)
            mu_g = mean_act(theta, s_v)
            w_fut = s_rb * (g99_v - b99).unsqueeze(-1)
            g_fut100_oof += torch.autograd.grad((mu_g * w_fut).sum(), theta)[0].detach().double().cpu()
            n_turns_act += nt

        # Compute training-only q30 - h split into two disjoint halves (unbiased ||q30||^2, zero fresh eps touched!)
        q_s, q_e = ep_slice_q30.start or 0, ep_slice_q30.stop or 1000
        q_mid = (q_s + q_e) // 2
        q30_halves = torch.zeros(2, L, W_act, dtype=torch.float64)
        for hi_q, (hs, he) in enumerate(((q_s, q_mid), (q_mid, q_e))):
            nq = 0
            for e0 in range(hs, he, 50):
                e1 = min(e0 + 50, he)
                eb = e1 - e0
                s_v = S_93[:, e0:e1, :T_VALID].to(DEV).reshape(L, eb * T_VALID, fa.O_DIM)
                a_v = A_93[:, e0:e1, :T_VALID].to(DEV).reshape(L, eb * T_VALID, fa.A_DIM)
                ns_v = miss.norm(s_v)
                with torch.no_grad():
                    mu_det = mean_act(theta, s_v)
                    s_rb = mrc.clipped_gauss_rb_score(a_v, mu_det, fa.SIG)
                    yb = fa.mlp_fwd_only(*blay, torch.cat((ns_v, a_v), -1)) * live["ys"] + live["ym"]
                    vf = c_fn(s_v + yb[..., : fa.O_DIM]) - c_fn(s_v)
                    vf = vf - vf.mean(dim=1, keepdim=True)
                mu_g = mean_act(theta, s_v)
                q30_halves[hi_q] += torch.autograd.grad((mu_g * (s_rb * vf.unsqueeze(-1))).sum(), theta)[0].detach().double().cpu()
                nq += eb * T_VALID
            q30_halves[hi_q] /= float(nq)
        q30_tr = 0.5 * (q30_halves[0] + q30_halves[1])
        q30_norm2 = (q30_halves[0] * q30_halves[1]).sum(dim=-1).clamp(min=1e-9)
        g_fut100_oof /= float(n_turns_act)

        a_stdv = ((num_sv99 / cnt_sv).clamp(min=1e-9) / (num_sv29 / cnt_sv).clamp(min=1e-9)).sqrt()
        a_act = sum_d_g99 / sum_dd.clamp(min=1e-9)
        a_rho = sum_d_g99 / sum_d_g29.clamp(min=1e-9)
        bins_mean = sum_bins / float(n_turns_act)  # (L, 4)

        # Short-lag exponential extrapolation (Regime B: lags j <= 28 ONLY; exact ratio of 14-turn bins [15..28]/[1..14] = lam^14!)
        s_early = (sum_sh2[:, 0] / float(n_turns_act)).clamp(min=1e-9)
        s_mid = (sum_sh2[:, 1] / float(n_turns_act)).clamp(min=0.0)
        lam_hat = (s_mid / s_early).clamp(min=1e-4, max=0.985 ** 14).pow(1.0 / 14.0)
        L29_h = (1.0 - lam_hat.pow(29)) / (1.0 - lam_hat)
        L99_h = (1.0 - lam_hat.pow(99)) / (1.0 - lam_hat)
        a_short = L99_h / L29_h

        # 1-scalar causal direction readout alpha_dir = <q30_tr, g_fut100_oof> / <q30_a, q30_b>
        a_dir = (q30_tr * g_fut100_oof).sum(dim=-1) / q30_norm2

        chk_mean = (sum_d_srb / float(n_turns_act)).abs().max().item()
        print(f"\n--- Lived-row predictors for {arm_name} [{label}] (max|mean(d.sRB)|={chk_mean:.4f}) ---", flush=True)
        # Print binned empirical remake curve normalized by sum(j=1..29)
        b_29 = (bins_mean[:, 0] + bins_mean[:, 1]).clamp(min=1e-9)
        print("  Empirical remake curve (OOF-baselined) share of 1..29 sum [1..10 | 11..29 | 30..59 | 60..99] (sum 1..99 / 1..29):", flush=True)
        for li in range(L):
            sh_b = (bins_mean[li] / b_29[li]).tolist()
            tot_r = sum(sh_b)
            print(f"    p{li}: [{sh_b[0]:+.2f} | {sh_b[1]:+.2f} | {sh_b[2]:+.2f} | {sh_b[3]:+.2f}] -> ratio={tot_r:+.2f} (lam_short={lam_hat[li]:.3f})", flush=True)

        ci_arm = crit_names.index(arm_name)
        preds = [
            ("raw (1.0)",           torch.ones(L, dtype=torch.float64)),
            ("linear (99/29)",      torch.full((L,), 99.0 / 29.0, dtype=torch.float64)),
            ("GK+ (pure rewards)",  a_gk),
            ("std(V_k) (OOF V_A)",  a_stdv),
            ("act_short (j<=29)",   a_short),
            ("alpha_act (score)",   a_act),
            ("rho_remake (act)",    a_rho),
            ("alpha_dir (1-scal)",  a_dir),
        ]
        # Grade EVERY predictor COLD on the 1,536 brand-new fresh episodes at k = 100!
        raw_v, _, raw_jk = eval_fixed_alpha(blk_all, 2, len(KS), ci_arm, torch.ones(L, dtype=torch.float64))
        lin_v, _, lin_jk = eval_fixed_alpha(blk_all, 2, len(KS), ci_arm, torch.full((L,), 99.0 / 29.0, dtype=torch.float64))
        print("  predictor          | predicted alpha [p0   p1   p2   p3]   | fresh k=100 per-life mends       | eq_mends     | pool_mends   | vs raw (lives)", flush=True)
        res_dict = {}
        for p_nm, a_vec in preds:
            v, e, jk_p = eval_fixed_alpha(blk_all, 2, len(KS), ci_arm, a_vec)
            d_raw = float((v[4] - raw_v[4]).item())
            d_jk = jk_p[:, 4] - raw_jk[:, 4]
            d_se = float((((N_BLK - 1) / N_BLK) * (d_jk - d_jk.mean()).square().sum()).sqrt().item())
            beats_raw = sum(1 for i in range(4) if v[i] > raw_v[i])
            beats_lin = sum(1 for i in range(4) if v[i] > lin_v[i])
            a_str = " ".join(f"{x:+5.2f}" for x in a_vec.tolist())
            m_str = " ".join(f"{v[i]:+.2f}" for i in range(4))
            print(
                f"  {p_nm:18s} | [{a_str}] | [{m_str}] | {v[4]:+.3f}±{e[4]:.3f} | {v[5]:+.3f}±{e[5]:.3f} | "
                f"{d_raw:+.3f}±{d_se:.3f} ({beats_raw}/4 raw, {beats_lin}/4 lin)",
                flush=True,
            )
            res_dict[p_nm] = dict(alpha=a_vec, val=v, se=e, d_raw=d_raw, d_se=d_se)
        # Print oracle cross-fitted best-rescale reference right below for instant visual comparison!
        bv, be = br100_v[ci_arm], br100_se[ci_arm]
        print(
            f"  [oracle best1_eq]  | [{bv[1]:+5.2f} common]               | eq={bv[0]:+.3f}±{be[0]:.3f} | pool={bv[2]:+.3f}±{be[2]:.3f} (a_pool={bv[3]:.2f}) | bestPL={bv[4]:+.3f}±{be[4]:.3f} a_l={[round(float(x),2) for x in bv[5:9]]}",
            flush=True,
        )
        return dict(preds=res_dict, bins_mean=bins_mean, lam_hat=lam_hat)

    part2_out = {}
    # 900k_r30_all@29: strictly OOF on 50093 eps 900..999 (100 eps = 1 life!), plus in-sample 0..899 diagnostic
    part2_out["900k_oof100"] = compute_lived_predictors("900k_r30_all@29", slice(0, 900), slice(900, 1000), slice(0, 900), "OOF 100 eps [900..999]")
    part2_out["900k_insamp"] = compute_lived_predictors("900k_r30_all@29", slice(0, 900), slice(0, 900), slice(0, 900), "IN-SAMPLE 900 eps [0..899], Item 157 diag")
    # 100k_r30_all@29: strictly OOF on 100..199 (100 eps = 1 life!) AND 100..999 (900 OOF eps, low-variance diag)
    part2_out["100k_oof100"] = compute_lived_predictors("100k_r30_all@29", slice(0, 100), slice(100, 200), slice(0, 100), "OOF 100 eps [100..199]")
    part2_out["100k_oof900"] = compute_lived_predictors("100k_r30_all@29", slice(0, 100), slice(100, 1000), slice(0, 100), "OOF 900 eps [100..999]")
    print(f"Part (2) completed in {time.time()-t_p2:.1f}s", flush=True)

    # Save per-block gradients (float32) + all tables so later questions need no rerun!
    save_obj = dict(
        ks=KS,
        crit_names=crit_names,
        n_fresh=E_FRESH,
        n_blk=N_BLK,
        ep_blk=EP_BLK,
        ep_ret_mean=ep_ret_mean,
        blk_truth_va=blk_truth_va.float(),
        blk_truth_clk=blk_truth_clk.float(),
        blk_claims=blk_claims.float(),
        part1_g2=part1_g2,
        part1_tables={k: {kk: vv for kk, vv in d.items() if kk not in ("jk", "br_jk")} for k, d in part1_tables.items()},
        part2=part2_out,
    )
    torch.save(save_obj, OUT_PT)
    sz_mb = os.path.getsize(OUT_PT) / (1024.0 * 1024.0)
    print(f"\nSaved {OUT_PT} ({sz_mb:.1f} MB) | total wall time {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
