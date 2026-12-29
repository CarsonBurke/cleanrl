"""Item 98 DAE / Z_t signal-to-noise measurement on saved lives (Lead c7431149, steps 1 & 2).

Tests whether the V-free, window-free advantage lesson of item 98,
    Z_t = sum_{j>=t} r_j - sum_{j>t} A_tilde_j,   min sum [A_hat_t^2 - 2 A_hat_t (Z_t - b_t)],
is within reach on HalfCheetah-v4 at act noise sigma = 0.1 over 1,000-turn episodes.

SET BY HAND (not derived, explicitly labelled per c7431149):
  - act noise sigma = 0.1
  - episode horizon H = 1,000 turns

Protocol (23 old lives at ckpt_ep49, strictly causal saved episodes ep 50..54, simulator for
measurement ONLY):
  1. On saved rows of ep 50 (and ep 50..54), compute Z_t with:
       - A_tilde = 0
       - A_tilde = A_saved from ckpt_ep49's WorthNet, centered over a' = clip(m_49(s) + 0.1 z)
         via antithetic Gaussian draws (fixed before the row).
     Measure spread sd(Z_t - b_t) under:
       - b_t = 0 (raw),
       - b_t = b_clock(h) = c_pre * h (causal rate from ep 45..49),
       - b_t = b_crit_raw(s, h) = rho_49 * h + V_49(s) - mean_V_pre (pure ckpt_ep49),
       - b_t = b_crit_ols(s, h) = causal OLS of (1, h, V_49(s)) on ep 45..49 Z0.
     Also check within-episode lag autocorrelation of u_t * (Z_t - b_t) (where u_t = (a_t - m_49)/0.1)
     to verify whether the 1/N i.i.d. OLS variance floor is optimistic or tight on whole tapes.
  2. At 4 stratified turns of saved ep 50 (t in {150, 400, 650, 850}, h in {850, 600, 350, 150};
     23 x 4 = 92 rows), reset the simulator to saved s_t, draw TWO i.i.d. acts
     a_1, a_2 ~ clip(m_49(s_t) + 0.1 z), and roll R = 64 paired-CRN continuations (2 batches x 32)
     under FROZEN m_49 + 0.1 z to t = 999 (full exact episode end):
       - d_r = (G_{1, r} - G_{2, r}) / sqrt(2) has E[d_r | a_1, a_2] = (Q(a_1) - Q(a_2)) / sqrt(2),
         whose second moment over i.i.d. (a_1, a_2) is EXACTLY Var_{a ~ pi_49}(Q^{m_49}(s_t, a)) = E[A_t^2 | s_t].
       - Exact unbiased U-statistic over the R = 64 independent continuations:
           U = d_bar^2 - s_d^2 / R,   E[U | s_t] = E[A_t^2 | s_t]  (zero MC bias, zero drift bias).
       - Partial-horizon returns recorded at k in {1, 3, 10, 30, 50, 150, 350, 600, 850} on the same
         rollouts give both E[(A^{(k)})^2] and the low-noise cross-U-statistic E[A^{(50)} A^{(h)}].
       - Exact oracle-baselined conditional noise Var(Z_t | s_t, a) is read from the R = 64 streams of
         Arm 1 for BOTH A_tilde = 0 and A_tilde = A_saved (centered under exact m_49 + 0.1 z, fresh
         antithetic draws each step).
     What holding m_49 fixed leaves out: during real ep 50..54 the live actor m_t keeps updating, so
     Q^{m_49} omits the effect of turn t's row on subsequent within-episode weight updates (Q^q - Q^{m_49})
     and any policy drift m_t - m_49 (measured directly via rms(a_t - m_49(s_t)) vs 0.1 and mean(A_saved)).
  3. Rows needed to determine the sign of ONE act direction at ONE place to 2 SE (~97.7% confidence):
       - Typical 1-D direction (1/6 of 6-D act space, linear floor): N_1D(2 SE)   = 24 * Var(Z_t - b_t) / E[A_t^2]
       - Best aligned 1-D direction (optimistic floor):              N_best(2 SE) =  4 * Var(Z_t - b_t) / E[A_t^2]

Fixed reading rule (Neon, pre-registered in commit 581f0918; v2 switches E[A^2] from trimmed-mean to exact
unbiased pooled mean after 50079 crashed on a b_clock broadcast bug before Tables 2-3 and exposed negative bias
from trimming the right-skewed chi^2_1 - 1 U-statistic; R increased 64 -> 128; guesses DAE-P1..P4 untouched):
  Primary estimator (exact unbiased E[A^2], zero selection bias across all 23 lives):
    ea2_pool = untrimmed mean across all 23 lives of per-life unbiased E[A_t^2] (averaged over the 4 turns),
    with SE_pool from the 23 per-life values; Var_med = median across all 23 lives of saved ep 50..54 MSE(Z_t - b_crit_ols).
    Let N_1D_main = min_{A~ in {0, A_saved}} [24 * Var_med / ea2_pool].
    (If ea2_pool <= 2 * SE_pool, explicitly report the point estimate as UNRESOLVED and evaluate the
     95% lower bound N_1D_lb = 24 * Var_med / (max(ea2_pool, 0) + 2 * SE_pool) instead.)
    - WITHIN REACH (proceed to step 3 — fit A_hat and grade act slope):
        ea2_pool > 2 * SE_pool AND N_1D_main <= 10,000 rows (<= 10 episodes).
    - OUT OF REACH (stop here — report a clean "no", do NOT run step 3):
        (ea2_pool > 2 * SE_pool AND N_1D_main > 25,000 rows) OR (ea2_pool <= 2 * SE_pool AND N_1D_lb > 25,000 rows).
    - BORDERLINE (10,000 < N_1D_main <= 25,000, or unresolved with N_1D_lb <= 25,000):
        inspect N_best, short horizon t = 850, and lag-inflation before deciding.

Pre-registered guesses (Neon, written before running):
  - DAE-P1 (true advantage RMS s_A = sqrt(ea2_trim)): in [1.5, 8.0] across the 23 old lives (65%).
  - DAE-P2 (oracle-baselined noise sd(Z_0 | s, a) at t=400, h=600): median in [60, 180] (70%).
  - DAE-P3 (effect of A_tilde = A_saved): simulator Var(Z_saved|s,a)/Var(Z_0|s,a) median in [0.85, 1.35]
           (75% — WorthNet's imperfect A_saved does NOT cut variance by >= 30%).
  - DAE-P4 (saved-tape sd(Z_saved - b_crit_ols) & verdict): median sd in [80, 250] and N_1D_main > 25,000
           (70% — OUT OF REACH, clean "no" at sigma=0.1, H=1000).

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/dae_snr_saved.py
"""
import glob
import math
import os
import sys
import time

import mujoco
import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, short_life_name  # noqa: E402
from cleanrl.one_life_neural_v5_lives import ActorNet, WorthNet  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

SKIP = ("natural", "landing", "handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
SIG = 0.1            # SET BY HAND (act noise std)
H_EP = 1000          # SET BY HAND (episode horizon)
DEV = torch.device("cuda")
TURNS = (150, 400, 650, 850)        # h_rem = (850, 600, 350, 150), sum = 1,950 turns
PARTIAL_KS = (1, 3, 10, 30, 50, 150, 350, 600, 850)
R_BATCH = 32         # streams per batch -> N_env = 2 * 23 * 32 = 1,472 envs
N_BATCH = 4          # 4 independent batches -> R = 128 total streams per (life, turn)
R_TOTAL = R_BATCH * N_BATCH
M_CENTER_SAVED = 64  # 32 antithetic pairs for centering A_saved on saved rows
M_CENTER_SIM = 16    # 8 antithetic pairs (drawn fresh each step) during simulated continuations
NUM_THREADS = 8


def trimmed_mean_and_se(x: np.ndarray, trim_k: int = 2):
    """Symmetric trimmed mean (drop trim_k lowest and highest) + Winsorized SE (Tukey-McLaughlin)."""
    xs = np.sort(np.asarray(x, dtype=np.float64))
    n = xs.size
    assert 2 * trim_k < n - 1
    core = xs[trim_k : n - trim_k]
    tmean = float(core.mean())
    # Winsorized variance -> standard SE of trimmed mean: sqrt(s_w^2 / ((1 - 2g)^2 * n))
    w = xs.copy()
    w[:trim_k] = xs[trim_k]
    w[n - trim_k :] = xs[n - trim_k - 1]
    sw2 = float(np.var(w, ddof=1))
    g = trim_k / float(n)
    se = math.sqrt(sw2 / (((1.0 - 2.0 * g) ** 2) * n))
    return tmean, se


def run_unit_tests():
    """Verify paired-acts U-statistic, cross-U-statistic, and exact backward suffix sum Z_t."""
    rng = np.random.default_rng(123)
    # 1. Exact paired-acts U-statistic on nonlinear Q(a) = w.a + 0.5*(a^2 - 1) under heavy common + indep noise
    N_syn, R = 10000, R_TOTAL
    a1 = rng.normal(0.0, 1.0, size=(N_syn, 1))
    a2 = rng.normal(0.0, 1.0, size=(N_syn, 1))
    # True Q_k = 3*a + 0.5*(a^2 - 1) (short, Var = 9 + 0.5 = 9.5); Q_h = Q_k + 1*a (full, Var = 16 + 0.5 = 16.5; Cov = 12.5)
    qk1 = 3.0 * a1 + 0.5 * (a1 ** 2 - 1.0)
    qk2 = 3.0 * a2 + 0.5 * (a2 ** 2 - 1.0)
    qh1 = qk1 + 1.0 * a1
    qh2 = qk2 + 1.0 * a2
    u_common = rng.normal(0.0, 150.0, size=(N_syn, R))
    ek1 = rng.normal(0.0, 20.0, size=(N_syn, R))
    ek2 = rng.normal(0.0, 20.0, size=(N_syn, R))
    eh1 = ek1 + rng.normal(0.0, 100.0, size=(N_syn, R))
    eh2 = ek2 + rng.normal(0.0, 100.0, size=(N_syn, R))
    dk = ((qk1 + u_common + ek1) - (qk2 + u_common + ek2)) / math.sqrt(2.0)
    dh = ((qh1 + u_common + eh1) - (qh2 + u_common + eh2)) / math.sqrt(2.0)

    u_k = dk.mean(axis=1) ** 2 - dk.var(axis=1, ddof=1) / R
    u_h = dh.mean(axis=1) ** 2 - dh.var(axis=1, ddof=1) / R
    cov_kh = np.sum((dk - dk.mean(axis=1, keepdims=True)) * (dh - dh.mean(axis=1, keepdims=True)), axis=1) / (R - 1)
    u_kh = dk.mean(axis=1) * dh.mean(axis=1) - cov_kh / R
    naive_h = float(np.mean(dh.mean(axis=1) ** 2))

    assert abs(u_k.mean() - 9.5) < 0.5, f"UT1 u_k failed: {u_k.mean()}"
    assert abs(u_h.mean() - 16.5) < 4.0 and naive_h > 16.5 + 0.8 * (10400.0 / R), f"UT1 u_h failed: {u_h.mean()}, naive={naive_h}"
    assert abs(u_kh.mean() - 12.5) < 1.5, f"UT1 u_kh failed: {u_kh.mean()}"

    # 2. Exact backward suffix sum identity Z_t = sum_{j>=t} r_j - sum_{j>t} A_tilde_j
    r_s = rng.normal(0.0, 1.0, size=(5, 20))
    at_s = rng.normal(0.0, 1.0, size=(5, 20))
    G_suf = np.cumsum(r_s[:, ::-1], axis=1)[:, ::-1]
    A_suf_strict = np.zeros_like(at_s)
    A_suf_strict[:, :-1] = np.cumsum(at_s[:, :0:-1], axis=1)[:, ::-1]
    Z_vec = G_suf - A_suf_strict
    for t in range(20):
        Z_ref = r_s[:, t:].sum(axis=1) - (at_s[:, t + 1 :].sum(axis=1) if t + 1 < 20 else 0.0)
        assert np.max(np.abs(Z_vec[:, t] - Z_ref)) < 1e-12
    print(f"[CHECK] UTs passed: U_k={u_k.mean():.2f} (9.50), U_h={u_h.mean():.2f} (16.50, naive={naive_h:.1f}), U_kh={u_kh.mean():.2f} (12.50) | suffix Z_t exact (<1e-12)", flush=True)


@torch.no_grad()
def main():
    t0 = time.time()
    configure_runtime()
    run_unit_tests()

    # Load exact 23 old lives at ckpt_ep49 (saved ep 45..49 pre-ckpt, ep 50..54 post-ckpt)
    lives = []
    for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
        rd, bn = os.path.dirname(p), os.path.basename(os.path.dirname(p))
        ck49 = os.path.join(rd, "ckpt_ep49.pt")
        ck39 = os.path.join(rd, "ckpt_ep39.pt")
        if any(k in bn for k in SKIP) or not (os.path.exists(ck49) and os.path.exists(ck39)):
            continue
        D_f = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        er = np.asarray(D_f["ep_returns"], float)
        C49 = torch.load(ck49, map_location=DEV, weights_only=False)
        if len(er) < 95 or er[45:50].mean() < 2000 or C49["args"]["act_width"] != 128:
            continue
        a_net = ActorNet(17, 6, 128).to(DEV)
        a_net.load_state_dict(C49["actor"])
        q_net = WorthNet(17, 6, int(C49["args"]["q_width"])).to(DEV)
        q_net.load_state_dict(C49["worth"])
        n49 = int(C49["step"])
        assert n49 == 50000
        sl = slice(n49 - 5000, n49 + 5000)
        lives.append(dict(
            name=short_life_name(bn),
            act_net=a_net.net,
            q_net=q_net.net,
            rho=float(C49["rho"]),
            om=C49["obs_mean"].float(),
            os=C49["obs_std"].float(),
            er=er,
            rows=[D_f[k][sl].float().clone() for k in ("S", "A", "R")],
        ))
    J = len(lives)
    assert J == 23, f"Expected 23 old lives, got {J}"
    print(f"Loaded J={J} old lives at ckpt_ep49 (saved ep 45..49 pre-ckpt, ep 50..54 post-ckpt; {time.time()-t0:.1f}s)", flush=True)

    one_act, one_q = lives[0]["act_net"], lives[0]["q_net"]
    P_act = stack_module_state([L["act_net"] for L in lives])[0]
    P_q = stack_module_state([L["q_net"] for L in lives])[0]
    call_act = vmap(lambda p, x: functional_call(one_act, (p, {}), (x,)))
    call_q = vmap(lambda p, x: functional_call(one_q, (p, {}), (x,)).squeeze(-1))

    om = torch.stack([L["om"] for L in lives])[:, None]   # (J, 1, 17)
    os_ = torch.stack([L["os"] for L in lives])[:, None]
    rho_49 = torch.tensor([L["rho"] for L in lives], device=DEV, dtype=torch.float32)
    norm = lambda s: ((s - om) / os_).clamp(-10.0, 10.0)
    rule = lambda s: call_act(P_act, norm(s)).clamp(-1.0, 1.0)

    gen_c = torch.Generator(device=DEV).manual_seed(2025)
    z_half64 = torch.randn(M_CENTER_SAVED // 2, 6, generator=gen_c, device=DEV) * SIG
    E_c64 = torch.cat((z_half64, -z_half64), dim=0)  # (64, 6)
    z_half16 = torch.randn(M_CENTER_SIM // 2, 6, generator=gen_c, device=DEV) * SIG
    E_c16_chk = torch.cat((z_half16, -z_half16), dim=0)

    def eval_V_and_A_saved(s_in: torch.Tensor, a_in: torch.Tensor, E_c: torch.Tensor, chunk: int = 200):
        J_, N_ = s_in.shape[0], s_in.shape[1]
        Mc = E_c.shape[0]
        V_out = torch.empty(J_, N_, device=DEV, dtype=torch.float32)
        A_out = torch.empty(J_, N_, device=DEV, dtype=torch.float32)
        for k in range(0, N_, chunk):
            s_c, a_c = s_in[:, k : k + chunk], a_in[:, k : k + chunk]
            nc = s_c.shape[1]
            ns_c = norm(s_c)
            m_c = call_act(P_act, ns_c).clamp(-1.0, 1.0)
            acts_m = (m_c[:, :, None, :] + E_c[None, None, :, :]).clamp(-1.0, 1.0)  # (J, nc, Mc, 6)
            acts_all = torch.cat((a_c[:, :, None, :], acts_m), dim=2)               # (J, nc, Mc+1, 6)
            ns_exp = ns_c[:, :, None, :].expand(J_, nc, Mc + 1, 17)
            q_all = call_q(P_q, torch.cat((ns_exp, acts_all), dim=-1).reshape(J_, nc * (Mc + 1), 23)).reshape(J_, nc, Mc + 1)
            v_c = q_all[:, :, 1:].mean(dim=-1)
            V_out[:, k : k + chunk] = v_c
            A_out[:, k : k + chunk] = q_all[:, :, 0] - v_c
        return V_out, A_out

    # --- PART 1: Saved-tape Z_t spreads on strictly causal post-ckpt ep 50..54 (and ep 50 alone) ---
    tS = torch.stack([L["rows"][0] for L in lives]).to(DEV)  # (J, 10000, 17): [0:5000]=ep45..49, [5000:]=ep50..54
    tA = torch.stack([L["rows"][1] for L in lives]).to(DEV)
    tR = torch.stack([L["rows"][2].reshape(-1) for L in lives]).to(DEV)
    for L in lives:
        del L["rows"]

    t_s0 = time.time()
    V_all64, A_all64 = eval_V_and_A_saved(tS, tA, E_c64, chunk=200)
    _, A_ep50_16 = eval_V_and_A_saved(tS[:, 5000:6000], tA[:, 5000:6000], E_c16_chk, chunk=200)
    mc_diff = float((A_ep50_16 - A_all64[:, 5000:6000]).square().mean().sqrt().item())
    a_rms50 = float(A_all64[:, 5000:6000].square().mean().sqrt().item())
    m_post = torch.cat([rule(tS[:, k : k + 1000]) for k in range(5000, 10000, 1000)], dim=1)
    da_post = tA[:, 5000:] - m_post  # (J, 5000, 6)
    da_ep50_rms = float(da_post[:, :1000].square().mean().sqrt().item())
    da_ep50_med = float(da_post[:, :1000].square().mean(dim=(1, 2)).sqrt().median().item())
    da_ep50_54_rms = float(da_post.square().mean().sqrt().item())
    a_mean_ep50 = float(A_all64[:, 5000:6000].mean(dim=1).abs().median().item())
    a_mean_50_54 = float(A_all64[:, 5000:].mean(dim=1).abs().median().item())
    print(
        f"Saved-row A_saved ({time.time()-t_s0:.1f}s) | A_saved rms(ep50)={a_rms50:.2f}, M16-vs-M64 rms={mc_diff:.3f} | "
        f"|mean(A_saved)| med: ep50={a_mean_ep50:.3f}, ep50..54={a_mean_50_54:.3f} | "
        f"drift rms(a-m49): ep50 med={da_ep50_med:.4f} (pool {da_ep50_rms:.4f}), ep50..54={da_ep50_54_rms:.4f} (act_std=0.1000)",
        flush=True,
    )

    R_np = tR.cpu().numpy().reshape(J, 10, H_EP).astype(np.float64)
    V_np = V_all64.cpu().numpy().reshape(J, 10, H_EP).astype(np.float64)
    A_np = A_all64.cpu().numpy().reshape(J, 10, H_EP).astype(np.float64)
    da_post_np = da_post.cpu().numpy().reshape(J, 5, H_EP, 6).astype(np.float64) / SIG
    rho_np = rho_49.cpu().numpy().astype(np.float64)
    h_vec = (H_EP - np.arange(H_EP, dtype=np.float64))[None, None, :]

    Z0_all = np.cumsum(R_np[:, :, ::-1], axis=2)[:, :, ::-1]
    Asuf_strict = np.zeros_like(A_np)
    Asuf_strict[:, :, :-1] = np.cumsum(A_np[:, :, :0:-1], axis=2)[:, :, ::-1]
    Zs_all = Z0_all - Asuf_strict

    c_pre = R_np[:, :5, :].mean(axis=(1, 2))
    b_clock = c_pre[:, None, None] * h_vec
    v_pre_mean = V_np[:, :5, :].mean(axis=(1, 2), keepdims=True)
    b_crit_raw = rho_np[:, None, None] * h_vec + (V_np - v_pre_mean)
    b_crit_ols = np.zeros_like(Z0_all)
    for j in range(J):
        X_pre = np.stack([np.ones(5 * H_EP), np.broadcast_to(h_vec[0, 0], (5, H_EP)).ravel(), V_np[j, :5].ravel()], axis=1)
        y_pre = Z0_all[j, :5].ravel()
        coef, *_ = np.linalg.lstsq(X_pre, y_pre, rcond=None)
        X_all = np.stack([np.ones(10 * H_EP), np.broadcast_to(h_vec[0, 0], (10, H_EP)).ravel(), V_np[j].ravel()], axis=1)
        b_crit_ols[j] = (X_all @ coef).reshape(10, H_EP)

    # Check within-episode variance inflation factor (VIF) of the score g_t = u_t * (Z_t - b_t) on ep 50!
    # Ratio of Var(sum_{t=0}^{999} g_t) / sum_{t=0}^{999} Var(g_t) across the 23 lives x 6 dims (1.0 = uncorrelated across turns)
    def score_vif_ep50(res_ep50):
        u = da_post_np[:, 0, :, :]
        u_c = u - u.mean(axis=1, keepdims=True)
        g = u_c * res_ep50[:, :, None]  # (J, 1000, 6)
        ep_sum_sq = np.mean(g.sum(axis=1) ** 2, axis=1)     # (J,)
        turn_sum_sq = np.mean(np.sum(g ** 2, axis=1), axis=1)
        return ep_sum_sq / np.maximum(turn_sum_sq, 1e-12)

    vif_z0 = score_vif_ep50(Z0_all[:, 5, :] - b_crit_ols[:, 5, :])
    vif_zs = score_vif_ep50(Zs_all[:, 5, :] - b_crit_ols[:, 5, :])

    # --- PART 2: Exact simulator measurement (K = 2 i.i.d. acts x R = 64 CRN continuations under frozen m_49 + 0.1 z) ---
    t_sim0 = time.time()
    T_K = len(TURNS)
    P_K = len(PARTIAL_KS)
    s_sel = tS[:, [5000 + t_i for t_i in TURNS], :]  # (J, T_K, 17)
    s_sel_np = s_sel.cpu().numpy()

    N_env = 2 * J * R_BATCH  # 2 * 23 * 32 = 1,472 parallel MuJoCo envs
    env = make_mujoco_vector_env("HalfCheetah-v4", N_env, num_threads=NUM_THREADS)
    env.reset(seed=[100 + i for i in range(N_env)])

    obs_chk = np.zeros((J, 17), dtype=np.float64)
    for j in range(J):
        b_ = env._bases[j]
        b_.data.qpos[0] = 0.0
        b_.data.qpos[1:] = s_sel_np[j, 0, :8]
        b_.data.qvel[:] = s_sel_np[j, 0, 8:]
        mujoco.mj_forward(b_.model, b_.data)
        obs_chk[j] = np.concatenate([b_.data.qpos[1:], b_.data.qvel])
    set_err = float(np.max(np.abs(obs_chk - s_sel_np[:, 0, :])))
    assert set_err < 1e-5, f"Simulator state set mismatch: {set_err}"
    print(f"[CHECK] Simulator state set exact (max |obs - s_saved| = {set_err:.2e}); rolling {T_K} turns x K=2 acts x R={R_TOTAL} CRN ({N_BATCH}x{N_env} envs)...", flush=True)

    # Draw the K=2 i.i.d. acts a_1, a_2 ~ clip(m_49(s_t) + 0.1 z) FIXED across all R=64 continuations!
    gen_sim = torch.Generator(device=DEV).manual_seed(9001)
    m_sel = rule(s_sel)  # (J, T_K, 6)
    z_a1 = torch.randn(J, T_K, 6, generator=gen_sim, device=DEV) * SIG
    z_a2 = torch.randn(J, T_K, 6, generator=gen_sim, device=DEV) * SIG
    a1_sel = (m_sel + z_a1).clamp(-1.0, 1.0)
    a2_sel = (m_sel + z_a2).clamp(-1.0, 1.0)
    _, A_sav_a1 = eval_V_and_A_saved(s_sel, a1_sel, E_c64, chunk=T_K)
    _, A_sav_a2 = eval_V_and_A_saved(s_sel, a2_sel, E_c64, chunk=T_K)
    A_sav_diff_np = ((A_sav_a1 - A_sav_a2) / math.sqrt(2.0)).cpu().numpy().astype(np.float64)  # (J, T_K)

    G1_full = np.zeros((J, T_K, R_TOTAL), dtype=np.float64)
    G2_full = np.zeros((J, T_K, R_TOTAL), dtype=np.float64)
    Zs1_full = np.zeros((J, T_K, R_TOTAL), dtype=np.float64)
    # Partial-return differences d_r^{(k)} = (G1^{(k)} - G2^{(k)}) / sqrt(2) for k <= h_rem
    d_part = np.full((J, T_K, P_K, R_TOTAL), np.nan, dtype=np.float64)
    k_to_idx = {k: i for i, k in enumerate(PARTIAL_KS)}

    for ti, t_turn in enumerate(TURNS):
        h_rem = H_EP - t_turn
        a1_t = a1_sel[:, ti : ti + 1, :].expand(J, R_BATCH, 6)
        a2_t = a2_sel[:, ti : ti + 1, :].expand(J, R_BATCH, 6)
        a0_both_np = torch.cat((a1_t, a2_t), dim=0).reshape(N_env, 6).cpu().numpy()

        for bi in range(N_BATCH):
            r_sl = slice(bi * R_BATCH, (bi + 1) * R_BATCH)
            for arm in range(2):
                for j in range(J):
                    st = s_sel_np[j, ti]
                    base_off = (arm * J + j) * R_BATCH
                    for m in range(R_BATCH):
                        b_ = env._bases[base_off + m]
                        b_.data.qpos[0] = 0.0
                        b_.data.qpos[1:] = st[:8]
                        b_.data.qvel[:] = st[8:]
                        mujoco.mj_forward(b_.model, b_.data)
            env._episode_lengths[:] = 0

            ret_both = np.zeros(N_env, dtype=np.float64)
            asum1_gpu = torch.zeros(J, R_BATCH, device=DEV, dtype=torch.float64)

            # Turn 0 (k_done = 1)
            obs_cur, pay, term, trunc, _ = env.step(a0_both_np)
            assert not np.any(term) and not np.any(trunc), f"Unexpected reset at ti={ti}, step 0"
            ret_both += pay
            if 1 in k_to_idx:
                g1_c = ret_both[: J * R_BATCH].reshape(J, R_BATCH)
                g2_c = ret_both[J * R_BATCH :].reshape(J, R_BATCH)
                d_part[:, ti, k_to_idx[1], r_sl] = (g1_c - g2_c) / math.sqrt(2.0)

            for k_step in range(1, h_rem):
                x_t = torch.from_numpy(np.asarray(obs_cur, np.float32)).to(DEV).view(2, J, R_BATCH, 17)
                ns_t = ((x_t - om[None]) / os_[None]).clamp(-10.0, 10.0)
                m_t = call_act(P_act, ns_t.transpose(0, 1).reshape(J, 2 * R_BATCH, 17)).clamp(-1.0, 1.0).view(J, 2, R_BATCH, 6).transpose(0, 1)
                z_k = torch.randn(J, R_BATCH, 6, generator=gen_sim, device=DEV) * SIG
                act_both = (m_t + z_k[None]).clamp(-1.0, 1.0)

                # Evaluate A_saved on Arm 1 continuation turn k_step >= 1 with fresh antithetic centering draws!
                zh = torch.randn(M_CENTER_SIM // 2, 6, generator=gen_sim, device=DEV) * SIG
                ec = torch.cat((zh, -zh), dim=0)  # (16, 6)
                ns_1, m_1, a_1 = ns_t[0], m_t[0], act_both[0]
                acts_c = (m_1[:, :, None, :] + ec[None, None, :, :]).clamp(-1.0, 1.0)
                acts_all = torch.cat((a_1[:, :, None, :], acts_c), dim=2)  # (J, R_BATCH, 17, 6)
                ns_exp = ns_1[:, :, None, :].expand(J, R_BATCH, M_CENTER_SIM + 1, 17)
                q_all = call_q(P_q, torch.cat((ns_exp, acts_all), dim=-1).reshape(J, R_BATCH * (M_CENTER_SIM + 1), 23)).reshape(J, R_BATCH, M_CENTER_SIM + 1)
                asum1_gpu += (q_all[:, :, 0] - q_all[:, :, 1:].mean(dim=-1)).double()

                obs_cur, pay, term, trunc, _ = env.step(act_both.reshape(N_env, 6).cpu().numpy())
                assert not np.any(term) and not np.any(trunc), f"Unexpected reset at ti={ti}, step {k_step}"
                ret_both += pay
                k_done = k_step + 1
                if k_done in k_to_idx:
                    g1_c = ret_both[: J * R_BATCH].reshape(J, R_BATCH)
                    g2_c = ret_both[J * R_BATCH :].reshape(J, R_BATCH)
                    d_part[:, ti, k_to_idx[k_done], r_sl] = (g1_c - g2_c) / math.sqrt(2.0)

            G1_full[:, ti, r_sl] = ret_both[: J * R_BATCH].reshape(J, R_BATCH)
            G2_full[:, ti, r_sl] = ret_both[J * R_BATCH :].reshape(J, R_BATCH)
            Zs1_full[:, ti, r_sl] = G1_full[:, ti, r_sl] - asum1_gpu.cpu().numpy()

    env.close()
    print(f"Simulator finished in {time.time()-t_sim0:.1f}s (total {time.time()-t0:.1f}s)\n", flush=True)

    # --- PART 3: Exact Unbiased U-statistics for E[A^2], Partial-Horizon Curve, and N_1D ---
    d_full = (G1_full - G2_full) / math.sqrt(2.0)  # (J, T_K, R_TOTAL)
    d_bar = d_full.mean(axis=2)                     # (J, T_K)
    d_var = d_full.var(axis=2, ddof=1)              # (J, T_K)
    A_sq_unb = d_bar ** 2 - d_var / R_TOTAL         # (J, T_K), exact unbiased E[A_t^2 | s_t]
    mc_var_U = (2.0 / (R_TOTAL * (R_TOTAL - 1))) * (d_var ** 2) + (4.0 / R_TOTAL) * np.maximum(A_sq_unb, 0.0) * d_var

    var_Z0_cond = G1_full.var(axis=2, ddof=1)       # (J, T_K)
    var_Zs_cond = Zs1_full.var(axis=2, ddof=1)      # (J, T_K)

    # Per-life E[A^2] averaged over the 4 horizons
    ea2_life = A_sq_unb.mean(axis=1)                # (J,)
    ea2_pool = float(ea2_life.mean())
    ea2_pool_se = float(ea2_life.std(ddof=1) / math.sqrt(J))
    ea2_trim, ea2_trim_se = trimmed_mean_and_se(ea2_life, trim_k=2)
    ea2_med = float(np.median(ea2_life))
    ea2_mc_se = math.sqrt(float(mc_var_U.mean()) / (J * T_K))

    # Cross-check with A_saved on (a1, a2)
    cov_As_life = (d_bar * A_sav_diff_np).mean(axis=1)
    cov_As = float(cov_As_life.mean())
    cov_As_se = float(cov_As_life.std(ddof=1) / math.sqrt(J))
    eas2_pool = float(np.mean(A_sav_diff_np ** 2))
    corr_str = f"{cov_As / math.sqrt(ea2_pool * eas2_pool):+.3f}" if (ea2_pool > 0 and eas2_pool > 0) else "UNDEF (E[A^2] <= 0)"

    print(f"=== 1. TRUE ONE-ACT ADVANTAGE SIZE E[A_t^2] (23 lives x 4 turns = 92 rows, K=2 acts x R={R_TOTAL} CRN) ===")
    print(f"  Pooled-mean  (23/23, UNBIASED) E[A^2] = {ea2_pool:+.2f} ± {ea2_pool_se:.2f} -> s_A = {math.sqrt(max(ea2_pool, 0.0)):.2f} (t = {ea2_pool/max(ea2_pool_se,1e-12):+.2f}, within-row MC SE = {ea2_mc_se:.2f}, naive E[d_bar^2] = {float(np.mean(d_bar**2)):.2f})")
    print(f"  Trimmed-mean (19/23, neg-bias) E[A^2] = {ea2_trim:+.2f} ± {ea2_trim_se:.2f} | Median-life = {ea2_med:+.2f} | lives > 0: {int((ea2_life > 0).sum())}/{J}")
    print(f"  A_saved rms (on a1,a2) = {math.sqrt(eas2_pool):.2f} | E[A_true * A_saved] = {cov_As:+.2f} ± {cov_As_se:.2f} (CS LB s_A >= {cov_As/max(math.sqrt(eas2_pool),1e-12):.2f}) | unbiased corr = {corr_str}")

    # Partial-horizon growth curve E[(A^{(k)})^2] and low-noise cross-U E[A^{(k)} A^{(h)}] (UNTRIMMED UNBIASED MEANS!)
    print("\n=== 1b. PARTIAL-HORIZON ADVANTAGE GROWTH CURVE (untrimmed unbiased means over 23 lives, valid turns h_rem >= k) ===")
    print(f"  {'k turns':8s} {'n_rows':6s} | {'E[(A^k)^2] ± SE':18s} {'s_A^k':7s} | {'E[A^k A^h] ± SE':18s} {'LB(s_A^h)':9s} | {'sd(d_r^k) med':13s}")
    for ki, k_val in enumerate(PARTIAL_KS):
        valid = [ti for ti, t_turn in enumerate(TURNS) if H_EP - t_turn >= k_val]
        if not valid:
            continue
        dk_v = d_part[:, valid, ki, :]             # (J, V, R)
        dh_v = d_full[:, valid, :]                 # (J, V, R)
        dk_m, dh_m = dk_v.mean(axis=2), dh_v.mean(axis=2)
        dk_var = dk_v.var(axis=2, ddof=1)
        uk_row = dk_m ** 2 - dk_var / R_TOTAL
        cov_kh = np.sum((dk_v - dk_m[:, :, None]) * (dh_v - dh_m[:, :, None]), axis=2) / (R_TOTAL - 1)
        ukh_row = dk_m * dh_m - cov_kh / R_TOTAL
        uk_life = uk_row.mean(axis=1)
        ukh_life = ukh_row.mean(axis=1)
        uk_m, uk_se = float(uk_life.mean()), float(uk_life.std(ddof=1) / math.sqrt(J))
        ukh_m, ukh_se = float(ukh_life.mean()), float(ukh_life.std(ddof=1) / math.sqrt(J))
        sak = math.sqrt(max(uk_m, 0.0))
        lb_sh = ukh_m / max(sak, 1e-12) if uk_m > 0 else float("nan")
        sdk_med = float(np.median(np.sqrt(dk_var)))
        print(f"  k={k_val:5d}  {J*len(valid):6d} | {uk_m:+8.2f} ± {uk_se:6.2f}  {sak:7.2f} | {ukh_m:+8.2f} ± {ukh_se:6.2f}  {lb_sh:9.2f} | {sdk_med:13.2f}")

    # Horizon table
    Z0_post, Zs_post = Z0_all[:, 5:, :], Zs_all[:, 5:, :]
    bc_post = np.broadcast_to(b_clock, (J, 5, H_EP))
    br_post, bo_post = b_crit_raw[:, 5:, :], b_crit_ols[:, 5:, :]

    print("\n=== 2. SIGNAL & NOISE SPREAD BY HORIZON t (23 lives; unbiased pooled E[A^2], median spreads) ===")
    print(f"  {'turn t':6s} {'h':4s} | {'E[A^2] mean±SE':16s} {'s_A':6s} | {'cond Z0':8s} {'cond Zs':8s} {'Zs/Z0':6s} | {'tape Z0-clk':11s} {'tape Zs-clk':11s} | {'tape Z0-crt':11s} {'tape Zs-crt':11s}")
    for ti, t_turn in enumerate(TURNS):
        h_rem = H_EP - t_turn
        m_t = float(A_sq_unb[:, ti].mean())
        se_t = float(A_sq_unb[:, ti].std(ddof=1) / math.sqrt(J))
        sa_t = math.sqrt(max(m_t, 0.0))
        c0 = float(np.median(np.sqrt(var_Z0_cond[:, ti])))
        cs = float(np.median(np.sqrt(var_Zs_cond[:, ti])))
        rat = float(np.median(var_Zs_cond[:, ti] / np.maximum(var_Z0_cond[:, ti], 1e-8)))
        w_sl = slice(max(0, t_turn - 25), min(H_EP, t_turn + 25))
        t0_clk = float(np.median(np.sqrt(np.mean((Z0_post[:, :, w_sl] - bc_post[:, :, w_sl]) ** 2, axis=(1, 2)))))
        ts_clk = float(np.median(np.sqrt(np.mean((Zs_post[:, :, w_sl] - bc_post[:, :, w_sl]) ** 2, axis=(1, 2)))))
        t0_crt = float(np.median(np.sqrt(np.mean((Z0_post[:, :, w_sl] - bo_post[:, :, w_sl]) ** 2, axis=(1, 2)))))
        ts_crt = float(np.median(np.sqrt(np.mean((Zs_post[:, :, w_sl] - bo_post[:, :, w_sl]) ** 2, axis=(1, 2)))))
        print(f"  t={t_turn:4d} {h_rem:4d} | {m_t:+7.1f} ± {se_t:5.1f}  {sa_t:6.2f} | {c0:8.1f} {cs:8.1f} {rat:6.2f} | {t0_clk:11.1f} {ts_clk:11.1f} | {t0_crt:11.1f} {ts_crt:11.1f}")

    # Rows needed table
    print("\n=== 3. ROWS NEEDED FOR ONE ACT DIRECTION'S SIGN (2 SE = 97.7% conf; 1 SE = 1/4 of this) ===")
    print("  Formula: N_1D(2 SE)   = 24 * Var(Z_t - b_t) / E[A_t^2]   (typical 1/6-share dir; optimistic linear floor)")
    print("           N_best(2 SE) =  4 * Var(Z_t - b_t) / E[A_t^2]   (best aligned dir; 100% of E[A_t^2])")
    print(f"  Within-episode score VIF (ep 50, centered u_t*(Z_t-b_crit_ols)): Z0 med={np.median(vif_z0):.2f} (mean {vif_z0.mean():.2f}), Zs med={np.median(vif_zs):.2f} (mean {vif_zs.mean():.2f}) [1.0 = uncorr across turns]\n")

    resolved = ea2_pool > 2.0 * ea2_pool_se
    ea2_ub95 = max(ea2_pool, 0.0) + 2.0 * ea2_pool_se
    # Also compute k=50 exact signal reference (where U-stat has tiny noise)
    k50_i = k_to_idx[50]
    dk50 = d_part[:, :, k50_i, :]
    ea2_k50_life = (dk50.mean(axis=2) ** 2 - dk50.var(axis=2, ddof=1) / R_TOTAL).mean(axis=1)
    ea2_k50 = float(ea2_k50_life.mean())
    ea2_k50_se = float(ea2_k50_life.std(ddof=1) / math.sqrt(J))
    if not resolved:
        print(f"  [NOTICE] Full-horizon ea2_pool = {ea2_pool:+.2f} ± {ea2_pool_se:.2f} is NOT resolved > 2 SE above 0; 95% upper bound E[A^2] <= {ea2_ub95:.2f} (s_A <= {math.sqrt(ea2_ub95):.2f}).")
        print(f"           (50-turn reference E[(A^50)^2] = {ea2_k50:+.2f} ± {ea2_k50_se:.2f}, s_A^50 = {math.sqrt(max(ea2_k50,0)):.2f}.)")
        print("           Showing N_1D using ea2_pool (if >0), 95% LOWER BOUND (using ea2_ub95), and k=50 reference.\n")

    configs = [
        ("ORACLE b=V_true,  A~=0       (sim cond)",   var_Z0_cond.mean(axis=1)),
        ("ORACLE b=V_true,  A~=A_saved (sim cond)",   var_Zs_cond.mean(axis=1)),
        ("TAPE ep50..54, b=0 (raw),   A~=0",          np.mean(Z0_post ** 2, axis=(1, 2))),
        ("TAPE ep50..54, b=b_clock,   A~=0",          np.mean((Z0_post - bc_post) ** 2, axis=(1, 2))),
        ("TAPE ep50..54, b=b_clock,   A~=A_saved",    np.mean((Zs_post - bc_post) ** 2, axis=(1, 2))),
        ("TAPE ep50..54, b=b_crit_raw,A~=A_saved",    np.mean((Zs_post - br_post) ** 2, axis=(1, 2))),
        ("TAPE ep50..54, b=b_crit_ols,A~=0",          np.mean((Z0_post - bo_post) ** 2, axis=(1, 2))),
        ("TAPE ep50..54, b=b_crit_ols,A~=A_saved",    np.mean((Zs_post - bo_post) ** 2, axis=(1, 2))),
        ("TAPE ep50 only,b=b_crit_ols,A~=0",          np.mean((Z0_post[:, :1, :] - bo_post[:, :1, :]) ** 2, axis=(1, 2))),
        ("TAPE ep50 only,b=b_crit_ols,A~=A_saved",    np.mean((Zs_post[:, :1, :] - bo_post[:, :1, :]) ** 2, axis=(1, 2))),
    ]
    print(f"  {'setting':42s} | {'sd(Z-b) med':11s} {'sd mean':8s} | {'N_best(pool)':12s} {'N_1D(pool)':11s} | {'N_1D(95% LB)':12s} {'N_1D(at k50)':12s}")
    var_med_z0 = None
    var_med_zs = None
    for name, var_life in configs:
        sd_med = float(np.median(np.sqrt(var_life)))
        sd_mean = float(math.sqrt(np.mean(var_life)))
        var_med = float(np.median(var_life))
        nb_p = f"{4.0 * var_med / ea2_pool:12,.0f}" if ea2_pool > 0 else f"{'UNDEF':>12s}"
        n1_p = f"{24.0 * var_med / ea2_pool:11,.0f}" if ea2_pool > 0 else f"{'UNDEF':>11s}"
        n1_lb = 24.0 * var_med / ea2_ub95
        n1_k50 = f"{24.0 * var_med / ea2_k50:12,.0f}" if ea2_k50 > 0 else f"{'UNDEF':>12s}"
        print(f"  {name:42s} | {sd_med:11.1f} {sd_mean:8.1f} | {nb_p} {n1_p} | {n1_lb:12,.0f} {n1_k50}")
        if "ep50..54, b=b_crit_ols,A~=0" in name:
            var_med_z0 = var_med
        if "ep50..54, b=b_crit_ols,A~=A_saved" in name:
            var_med_zs = var_med

    vrat_cond = var_Zs_cond.mean(axis=1) / np.maximum(var_Z0_cond.mean(axis=1), 1e-8)
    vrat_tape = np.mean((Zs_post - bo_post) ** 2, axis=(1, 2)) / np.maximum(np.mean((Z0_post - bo_post) ** 2, axis=(1, 2)), 1e-8)
    print(f"\n  Var(Z_saved) / Var(Z_0): sim_cond med={np.median(vrat_cond):.3f} (mean {vrat_cond.mean():.3f}, <1 in {(vrat_cond<1).sum()}/{J}) | tape(b_crit_ols) med={np.median(vrat_tape):.3f} (<1 in {(vrat_tape<1).sum()}/{J})")

    best_var_med = min(var_med_z0, var_med_zs)
    best_arm = "A~=A_saved" if var_med_zs < var_med_z0 else "A~=0"
    n1_lb_main = 24.0 * best_var_med / ea2_ub95
    if resolved:
        n1_main = 24.0 * best_var_med / ea2_pool
        verdict = ("WITHIN REACH -> proceed to step 3" if n1_main <= 10000
                   else ("OUT OF REACH -> STOP (do not run step 3)" if n1_main > 25000
                         else "BORDERLINE -> inspect short horizons / N_best"))
        print(f"\n--- FIXED READING RULE VERDICT (b_crit_ols, best={best_arm}): N_1D_main={n1_main:,.0f} (95% LB={n1_lb_main:,.0f}), Var_ratio={np.median(vrat_cond):.3f} => {verdict} ---")
    else:
        verdict = "OUT OF REACH (95% LB > 25,000 even though E[A^2] unresolved) -> STOP" if n1_lb_main > 25000 else "UNRESOLVED (E[A^2] <= 2 SE and 95% LB <= 25,000) -> inspect k=50 / short horizons"
        print(f"\n--- FIXED READING RULE VERDICT (b_crit_ols, best={best_arm}): E[A^2] UNRESOLVED ({ea2_pool:+.2f} ± {ea2_pool_se:.2f}), 95% LB N_1D={n1_lb_main:,.0f}, Var_ratio={np.median(vrat_cond):.3f} => {verdict} ---")


if __name__ == "__main__":
    main()
