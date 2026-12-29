"""Item 244-246 Full Audit: Luck-Splits-Signal K_246 vs True K, Heteroskedastic 3-Arm EB Test, & Overshoot (Lead efe4c286, a44ecfe2, 3091fa1d, e5c64e05).

Addresses all four open questions in one clean, ~2-minute job (zero leakage, exact unit tests UT1-UT5):

PART A — Exact Twin-State Simulator Audit of Lead's Item 246 K_246 = 0.5 E[(z^2-1)(YY' - C_hat)] & Per-State Overshoot:
  On S_eval = 64 real states/life x 8 lives = 512 real states (for BOTH ckpt_ep099 and ckpt_ep024 of 50216),
  roll 64 independent 100-turn trajectories per state (split into disjoint 32 + 32 halves) with exact recorded
  pre-clip z_0 ~ N(0, I_6):
    1. Measure exact unbiased K_true = E_{s,c}[a_c(s) a_c(s)'] at delays 1..100 (and cumulative k = 10, 30, 100).
    2. Measure Lead's K_246 = 0.5 E[(z^2-1)(Y Y' - C_hat)] on the EXACT SAME states and rollouts:
         (a) Oracle state (b(s), C(s)) from the other 32 rollouts at state s (zero baseline error);
         (b) Causal global (prev-ep rate, global C_hat) as a real agent has.
    3. Exact unbiased decomposition of K_246_oracle - K_true into:
         - 4 E[h h'] (quadratic mean curvature, measured via split-half h = 0.5 E[(z^2-1) Y]), and
         - Delta V_spread = K_246_oracle - K_true - 4 E[h h'] (act-driven noise spread / chaos, Astra's Y=z*xi fooler).
    4. Exact split-half noise-debiased PER-STATE overshoot RMS(M)/RMS(A) at H = 30 and H = 100 (where RMS(A) ~ 1-3).

PART B — Fixed 3-Arm Delay-Belief Test at n = 1k, 10k, 100k on Mid-Life Learning Actor (ckpt_ep024, ret ~ 5,300):
  Fixes two artifacts caught in 50246 (converged ep-99 actor had grad~0 -> best_k*=1 everywhere; unbounded linear
  state whitening + rare falls on life 2/5 made actual noise 25x larger than homoskedastic V_n):
    - Bounded orthonormal features: [1, whiten(tanh(s_hat))] x u_rb (M = 108, whitened strictly on prior traj_life ep 15..24).
    - Exact heteroskedastic sandwich noise covariance V_n = (1/(E_n L)^2) sum_{e,t} w_{e,t} R_{e,t} R_{e,t}',
      with w_{e,t} = (1/M) sum_j z_{e,t,j}^2 (measured strictly from the same n turns).
    - Evaluates at n = 1k, 10k, 100k (1,100 fresh eps/life = 11 x 100k blocks; strictly independent 500k+500k split-half MSE):
        * best_fixed_k in hindsight + best single fixed k across all three n
        * K_told (other 7 lives, B=24 contiguous bands covering ALL 1..1000) + heteroskedastic V_n
        * K_learnt arms (strictly from the SAME n turns of the SAME life, LOO over directions):
            - K_246_raw  : Lead's 0.5 E[(z^2-1)(G_b G_b' - C_hat)] plugged into (K + V_n) w = K 1
            - 245_invS   : Astra's Item 245 1 - c (V 1)' S^{-1} y
            - eb_mle     : Exact PSD Type-II ML enforcing C = K + V >= V
            - eb_mp      : Exact Marchenko-Pastur / BBP spiked-covariance shrinker (zero free dials)
        * Diagnostics: K_oracle_same, K_246_rescaled (tests shape vs scale), diag_told, K_told weights w_b,
          and state-averaged PG overshoot at H = 30, 100, 200, 1000.

PRE-REGISTERED GUESSES (fixed BEFORE running):
  - Lead (efe4c286, a44ecfe2, 3091fa1d, e5c64e05):
      (L1) K_told beats best fixed k in hindsight at every n in {1k, 10k, 100k}.
      (L2) K_246 learnt is good to delay ~30 at 100k and useless at 100, tying best fixed k at 100k.
      (L3) K_246 is likely fooled by act-dependent spread on HalfCheetah (K_246 >> K_true).
      (L4) Overshoot RMS(M) ~ 1.0x RMS(A) for delays up to 100.
  - Neon (rival predictions):
      (N1) Item 246 K_246 / K_true is ALREADY inflated 1.5x-4x at k=10, and FAILS SEVERELY at k=30 (3x-15x)
           and k=100 (>10x or noise-swamped), driven primarily by act-driven spread Delta V (Astra's Y=z*xi)
           plus curvature 4 E[h h'].
      (N2) Plugging K_246_raw into (K + V_n) w = K 1 for state-averaged gradients LOSES BADLY to best fixed k
           at 10k and 100k (does NOT tie it), because K_246 estimates per-state K_turn (+ spread + curvature),
           which is 20x-200x larger than state-averaged K_write.
      (N3) With bounded tanh(s_hat) + heteroskedastic V_n on ep-24: 50246's 7000x blowup vanishes; K_told beats
           best fixed k at every n (>=15% at 10k, 100k); eb_mp beats both 245_invS and K_246_raw at every n,
           lands within 15%-45% of K_told at 100k, beats any single fixed k across all three n, and loses to
           best fixed k at 1k.
      (N4) Split-half noise-debiased PER-STATE overshoot RMS(M)/RMS(A) at H=100 is MODERATE (0.25-0.65, <0.75,
           smaller than Lead's ~1.0x), while raw un-debiased overshoot looks inflated (~0.8-1.2x).

Usage:
  .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/delay_belief_eb_v2.py
"""
import argparse
import math
import os
import sys
import time

import mujoco
import numpy as np
import torch

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from delay_belief_eb_v1 import (  # noqa: E402
    B_BANDS,
    BAND_EDGES,
    FIXED_KS,
    actor_fwd_with_hidden,
    band_reduce,
    diag_weights,
    eb_weights_from_S,
    fit_intercept_whitener,
    inv_sqrt_psd,
    joint_weights,
    make_band_matrix,
    make_strict_indep_ref,
    psd_project,
    split_half_overshoot,
)
from grade_live_shared_q_v1 import A, AW, DEV, Dh, H_EP, O, SIG, clipped_gauss_rb_score  # noqa: E402

DEFAULT_DIR = "/var/tmp/oab/neon/one_life_shared_q_v2/one_life_shared_q_v2_b256"


def compute_V_hetero_bands(rt_eps: np.ndarray, w_turn: np.ndarray, edges=BAND_EDGES) -> np.ndarray:
    """Exact heteroskedastic sandwich noise covariance V_n = (1/(E_n*L)^2) sum_{e,t} w_{e,t} R_{e,t} R_{e,t}'.

    rt_eps: (E_n, L) causal baselined rewards
    w_turn: (E_n, L) mean squared score weight (1/M) sum_j z_{e,t,j}^2 (pass ones for homoskedastic)
    """
    E_n, L = rt_eps.shape
    B = len(edges) - 1
    cs = np.zeros((E_n, L + 1), dtype=np.float64)
    cs[:, 1:] = np.cumsum(rt_eps, axis=1)
    t_idx = np.arange(L)
    R_blk = np.empty((E_n, L, B), dtype=np.float64)
    for b in range(B):
        d0, d1 = edges[b], edges[b + 1]
        hi = np.minimum(t_idx + d1, L)
        lo = np.minimum(t_idx + d0, L)
        R_blk[:, :, b] = cs[:, hi] - cs[:, lo]
    sw = np.sqrt(np.maximum(w_turn, 0.0)).reshape(E_n * L, 1)
    R_flat = R_blk.reshape(E_n * L, B) * sw
    return (R_flat.T @ R_flat) / float((E_n * L) ** 2)


def compute_K246_bands(rt_eps: np.ndarray, z2_minus_1_mean: np.ndarray, edges=BAND_EDGES) -> np.ndarray:
    """Lead's Item 246 estimator with Astra's C_hat variance reduction:
        K_246 = 0.5 * mean_{e,t}[ (z^2 - 1) * (R_blk R_blk' - C_hat) ]
    where R_blk[e,t,b] is the band-b baselined return after turn (e,t), C_hat is the empirical mean of R_blk R_blk'
    (strictly independent of z_t under the null, since z_t is zero-mean and uncorrelated with C_hat;
    we use leave-one-episode-out C_hat when E_n > 1 and global C_hat when E_n == 1), and z2_minus_1_mean[e,t]
    is the average of (z_{e,t,c}^2 - 1) across the 6 action coordinates (exact mean 0, factor 6 variance reduction).
    """
    E_n, L = rt_eps.shape
    B = len(edges) - 1
    cs = np.zeros((E_n, L + 1), dtype=np.float64)
    cs[:, 1:] = np.cumsum(rt_eps, axis=1)
    t_idx = np.arange(L)
    R_blk = np.empty((E_n, L, B), dtype=np.float64)
    for b in range(B):
        d0, d1 = edges[b], edges[b + 1]
        hi = np.minimum(t_idx + d1, L)
        lo = np.minimum(t_idx + d0, L)
        R_blk[:, :, b] = cs[:, hi] - cs[:, lo]
    # Note: E[0.5 * (z^2 - 1) * (R R' - C_hat)] = E[0.5 * (z^2 - 1) R R'] - 0.5 * E[z^2 - 1] * C_hat = K_turn.
    # For E_n > 1, use LOO-episode C_hat so C_hat is strictly independent of episode e's z!
    # Wait: even simpler, compute per-episode M_e = (1/L) R_e' R_e and mean_w_e = (1/L) sum_t w_t.
    R_flat = R_blk.reshape(E_n * L, B)
    w_flat = z2_minus_1_mean.reshape(E_n * L)
    # Raw weighted outer product:
    K_raw = 0.5 * ((R_flat * w_flat[:, None]).T @ R_flat) / float(E_n * L)
    if E_n > 1:
        M_ep = np.einsum("elb,elc->ebc", R_blk, R_blk) / float(L)  # (E_n, B, B)
        M_tot = M_ep.sum(axis=0)
        w_ep = z2_minus_1_mean.mean(axis=1)  # (E_n,)
        # Subtract 0.5 * mean_e [ w_ep[e] * C_loo[e] ]
        C_sub = np.zeros((B, B), dtype=np.float64)
        for e in range(E_n):
            C_loo = (M_tot - M_ep[e]) / float(E_n - 1)
            C_sub += w_ep[e] * C_loo
        K_est = K_raw - 0.5 * C_sub / float(E_n)
    else:
        C_glob = (R_flat.T @ R_flat) / float(L)
        K_est = K_raw - 0.5 * float(w_flat.mean()) * C_glob
    return psd_project(0.5 * (K_est + K_est.T), floor=0.0)


def run_v2_unit_tests():
    """UT5: Exact verification of Item 246 K_true + 4*E[h h'] + Delta V_spread decomposition & heteroskedastic V_n."""
    rng = np.random.default_rng(246)
    # 5a: Verify exact identity K_246 = K_true + 4 E[h h'] + Delta V_spread on synthetic nonlinear + heteroskedastic body
    # Y = a * z + h * (z^2 - 1) + e, where e | z ~ N(0, V0 + dv * z^2) (so Var(e|z) = (V0+dv) + dv*(z^2 - 1)!)
    n_mc = 400_000
    z = rng.standard_normal(n_mc)
    a = 1.5
    h = -0.7
    v0 = 1.0
    dv = 2.0
    e = rng.standard_normal(n_mc) * np.sqrt(v0 + dv * (z ** 2))
    Y = a * z + h * (z ** 2 - 1.0) + e
    # Exact analytical expectations:
    #   E[z Y] = a -> a^2 = 2.25
    #   0.5 * E[(z^2 - 1) Y] = h -> 4 h^2 = 1.96
    #   0.5 * E[(z^2 - 1) (Y^2 - E[Y^2])] = a^2 + 4 h^2 + dv = 2.25 + 1.96 + 2.0 = 6.21
    a_hat = float(np.mean(z * Y))
    h_hat = float(0.5 * np.mean((z ** 2 - 1.0) * Y))
    C_hat = float(np.mean(Y ** 2))
    k246 = float(0.5 * np.mean((z ** 2 - 1.0) * (Y ** 2 - C_hat)))
    dv_hat = k246 - a_hat ** 2 - 4.0 * h_hat ** 2
    assert abs(a_hat ** 2 - a ** 2) < 0.06, f"UT5a a^2 failed: {a_hat**2}"
    assert abs(4.0 * h_hat ** 2 - 4.0 * h ** 2) < 0.08, f"UT5a 4h^2 failed: {4*h_hat**2}"
    assert abs(k246 - (a ** 2 + 4.0 * h ** 2 + dv)) < 0.15, f"UT5a k246 failed: {k246}"
    assert abs(dv_hat - dv) < 0.15, f"UT5a dv failed: {dv_hat}"

    # 5b: Verify heteroskedastic sandwich V_n matches empirical covariance when extreme turns have 25x weight!
    E_t, L = 4, 1000
    rt = rng.normal(0.0, 1.0, size=(E_t, L))
    # Make turns 0..49 have 10x larger reward AND 5x larger state weight -> massive heteroskedasticity!
    rt[:, :50] *= 10.0
    psi_scale = np.ones((E_t, L))
    psi_scale[:, :50] = 5.0
    P = make_band_matrix()
    V_homo = compute_V_hetero_bands(rt, np.ones_like(rt))
    V_het = compute_V_hetero_bands(rt, psi_scale ** 2)
    n_draws = 3000
    z_mc = rng.normal(size=(n_draws, E_t, L)) * psi_scale[None, :, :]
    F_z = np.fft.rfft(z_mc, n=2048, axis=-1)
    F_r = np.fft.rfft(rt, n=2048, axis=-1)[None, :, :]
    yb = (np.fft.irfft(np.conj(F_z) * F_r, n=2048, axis=-1)[:, :, :L].mean(axis=1) / L) @ P.T
    V_emp = (yb.T @ yb) / n_draws
    rel_het = np.linalg.norm(V_emp - V_het) / np.linalg.norm(V_emp)
    rel_homo = np.linalg.norm(V_emp - V_homo) / np.linalg.norm(V_emp)
    assert rel_het < 0.08 and rel_homo > 0.80, f"UT5b hetero V failed: het={rel_het:.3f} homo={rel_homo:.3f}"
    print(
        f"UT5 PASSED | 246 decomp: true_a2={a_hat**2:.2f}(2.25), 4h2={4*h_hat**2:.2f}(1.96), dv={dv_hat:.2f}(2.00), "
        f"k246={k246:.2f}(6.21) | Hetero V rel={rel_het:.3f} vs homo={rel_homo:.3f}",
        flush=True,
    )


@torch.no_grad()
def run_part_a_twin_audit(ckpt_path: str, traj_life: torch.Tensor, ep_idx: int, label: str, n_states: int = 64, r_roll: int = 64, threads: int = 8):
    """Exact twin-state simulator audit of Item 246 K_246 vs K_true + decomposition + per-state overshoot."""
    t_a = time.time()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    act_lay = FlatLayout(O, (AW, AW), A)
    act_P = ckpt["act_P"].to(DEV)
    lay_u = act_lay.unpack(act_P)
    sm = torch.from_numpy(ckpt["s_norms"][:, :O]).to(DEV).unsqueeze(1)
    ss = torch.from_numpy(ckpt["s_norms"][:, O : 2 * O]).to(DEV).unsqueeze(1)

    # Pick n_states real states spaced evenly from episode ep_idx (t = 50..850) of each life
    t_grid = np.linspace(50, 850, n_states, dtype=int)
    st_all = traj_life[:, ep_idx * 1000 + t_grid, :O].numpy().astype(np.float64)  # (Dh, n_states, 17)
    # Causal prev-ep mean reward rate for realistic causal baseline
    r_prev_rate = traj_life[:, max(ep_idx - 1, 0) * 1000 : max(ep_idx, 1) * 1000, 40].double().mean(dim=1).numpy()  # (Dh,)

    H_SIM = 100
    KS_CHK = (10, 30, 100)
    n_env = Dh * r_roll
    env = make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=threads)
    env.reset(seed=[246000 + ep_idx * 1000 + i for i in range(n_env)])
    gen = torch.Generator(device=DEV).manual_seed(246100 + ep_idx)

    # Accumulators per life across n_states x 6 action coords
    half = r_roll // 2
    # Store split-half per-delay curves a1, a2 for per-state overshoot: (Dh, n_states, A, H_SIM)
    A1_all = np.zeros((Dh, n_states, A, H_SIM), dtype=np.float64)
    A2_all = np.zeros((Dh, n_states, A, H_SIM), dtype=np.float64)
    H1_all = np.zeros((Dh, n_states, A, H_SIM), dtype=np.float64)
    H2_all = np.zeros((Dh, n_states, A, H_SIM), dtype=np.float64)

    # Scalar cumulative k in (10, 30, 100) accumulators per life:
    k_true_l = {k: np.zeros(Dh) for k in KS_CHK}
    k_4h2_l = {k: np.zeros(Dh) for k in KS_CHK}
    k_246_or_z_l = {k: np.zeros(Dh) for k in KS_CHK}     # oracle state b(s), C(s), exact raw z_0
    k_246_or_urb_l = {k: np.zeros(Dh) for k in KS_CHK}   # oracle state b(s), C(s), RB score u_rb
    k_246_cau_l = {k: np.zeros(Dh) for k in KS_CHK}      # causal prev-ep rate b, global C
    clip_frac_acc = 0.0

    # First pass collects per-state causal G_k^2 for global C_hat (strictly LOO across states!)
    G_cau_store = {k: np.zeros((Dh, n_states, r_roll), dtype=np.float64) for k in KS_CHK}
    Z0_store = np.zeros((Dh, n_states, r_roll, A), dtype=np.float64)

    for si in range(n_states):
        st = st_all[:, si, :]  # (Dh, 17)
        for i, b_env in enumerate(env._bases):
            li = i // r_roll
            b_env.data.qpos[0] = 0.0
            b_env.data.qpos[1:] = st[li, :8]
            b_env.data.qvel[:] = st[li, 8:]
            mujoco.mj_forward(b_env.model, b_env.data)
        env._episode_lengths[:] = 0
        obs = np.repeat(st.astype(np.float32), r_roll, axis=0)
        R_seq = np.empty((Dh, r_roll, H_SIM), dtype=np.float64)
        z0_np = None
        urb0_np = None
        for t in range(H_SIM):
            s_t = torch.from_numpy(obs.astype(np.float32)).to(DEV).view(Dh, r_roll, O)
            ns_t = ((s_t - sm) / ss).clamp(-10.0, 10.0)
            mu_t = mlp_fwd_only(*lay_u, ns_t).clamp(-1.0, 1.0)
            z_t = torch.randn(Dh, r_roll, A, generator=gen, device=DEV)
            a_t = (mu_t + SIG * z_t).clamp(-1.0, 1.0)
            if t == 0:
                z0_np = z_t.double().cpu().numpy()
                urb0 = clipped_gauss_rb_score(a_t, mu_t, SIG) * SIG
                urb0_np = urb0.double().cpu().numpy()
                clip_frac_acc += float((a_t.abs() >= 1.0 - 1e-6).float().mean().item()) / n_states
            obs, pay, *_ = env.step(a_t.reshape(n_env, A).cpu().numpy())
            R_seq[:, :, t] = pay.astype(np.float64).reshape(Dh, r_roll)

        Z0_store[:, si] = z0_np
        # Split halves (0..half-1 vs half..r_roll-1)
        R1, R2 = R_seq[:, :half, :], R_seq[:, half:, :]
        Z1, Z2 = z0_np[:, :half, :], z0_np[:, half:, :]
        U1, U2 = urb0_np[:, :half, :], urb0_np[:, half:, :]
        # Cross-half state baseline b(s) -> zero bias!
        b_for_1 = R2.mean(axis=1, keepdims=True)  # (Dh, 1, H_SIM)
        b_for_2 = R1.mean(axis=1, keepdims=True)
        Y1 = R1 - b_for_1
        Y2 = R2 - b_for_2
        # Per-delay true slope a(s, c, d) and curvature h(s, c, d)
        A1_all[:, si] = np.einsum("lrc,lrd->lcd", Z1, Y1) / float(half)
        A2_all[:, si] = np.einsum("lrc,lrd->lcd", Z2, Y2) / float(half)
        H1_all[:, si] = 0.5 * np.einsum("lrc,lrd->lcd", Z1 ** 2 - 1.0, Y1) / float(half)
        H2_all[:, si] = 0.5 * np.einsum("lrc,lrd->lcd", Z2 ** 2 - 1.0, Y2) / float(half)

        # Cumulative k = 10, 30, 100
        cs1 = np.cumsum(Y1, axis=2)
        cs2 = np.cumsum(Y2, axis=2)
        cs_raw = np.cumsum(R_seq, axis=2)
        for k in KS_CHK:
            g1 = cs1[:, :, k - 1]  # (Dh, half)
            g2 = cs2[:, :, k - 1]
            # Cross-half oracle state second moment C(s) = mean(g_other^2)
            c_for_1 = (g2 ** 2).mean(axis=1, keepdims=True)
            c_for_2 = (g1 ** 2).mean(axis=1, keepdims=True)
            # True linear effect squared (unbiased split-half):
            a1k = (Z1 * g1[:, :, None]).mean(axis=1)  # (Dh, A)
            a2k = (Z2 * g2[:, :, None]).mean(axis=1)
            k_true_l[k] += (a1k * a2k).mean(axis=1) / n_states
            # Quadratic curvature 4 E[h^2] (unbiased split-half):
            h1k = 0.5 * ((Z1 ** 2 - 1.0) * g1[:, :, None]).mean(axis=1)
            h2k = 0.5 * ((Z2 ** 2 - 1.0) * g2[:, :, None]).mean(axis=1)
            k_4h2_l[k] += 4.0 * (h1k * h2k).mean(axis=1) / n_states
            # Lead's Item 246 (oracle state b(s) and C(s), raw z_0):
            k246_1 = 0.5 * ((Z1 ** 2 - 1.0) * (g1 ** 2 - c_for_1)[:, :, None]).mean(axis=(1, 2))
            k246_2 = 0.5 * ((Z2 ** 2 - 1.0) * (g2 ** 2 - c_for_2)[:, :, None]).mean(axis=(1, 2))
            k_246_or_z_l[k] += 0.5 * (k246_1 + k246_2) / n_states
            # Same using unit-scaled RB score u_rb:
            # Normalize u_rb per life using state-local variance across rollouts? Use raw z_rb^2 - E[z_rb^2]:
            u1_v = (U1 ** 2).mean(axis=1, keepdims=True).clip(min=1e-6)
            u2_v = (U2 ** 2).mean(axis=1, keepdims=True).clip(min=1e-6)
            k246_u1 = 0.5 * ((U1 ** 2 / u2_v - 1.0) * (g1 ** 2 - c_for_1)[:, :, None]).mean(axis=(1, 2))
            k246_u2 = 0.5 * ((U2 ** 2 / u1_v - 1.0) * (g2 ** 2 - c_for_2)[:, :, None]).mean(axis=(1, 2))
            k_246_or_urb_l[k] += 0.5 * (k246_u1 + k246_u2) / n_states
            # Store causal baseline G_k = sum_{t<k} r_t - k * r_prev_rate
            G_cau_store[k][:, si, :] = cs_raw[:, :, k - 1] - float(k) * r_prev_rate[:, None]

    env.close()

    # Compute causal global-C Item 246 (LOO across states so C_hat is strictly independent of state si!)
    for k in KS_CHK:
        G2 = G_cau_store[k] ** 2  # (Dh, n_states, r_roll)
        G2_mean_st = G2.mean(axis=2)  # (Dh, n_states)
        G2_sum = G2_mean_st.sum(axis=1, keepdims=True)
        C_loo = (G2_sum - G2_mean_st) / float(n_states - 1)  # (Dh, n_states)
        k_246_cau_l[k] = 0.5 * ((Z0_store ** 2 - 1.0) * (G2 - C_loo[:, :, None])[:, :, :, None]).mean(axis=(1, 2, 3))

    print(f"\n================ [PART A: TWIN-STATE ITEM 246 & OVERSHOOT | {label} | {n_states} states x {r_roll} rolls/life, {time.time()-t_a:.1f}s] ================", flush=True)
    print(f"  Clipped-action fraction at t=0: {100*clip_frac_acc:.1f}%", flush=True)
    print("  [1] Item 246 K_246 vs True K_turn = E_{s,c}[A_k(s,c)^2] (per action coord; 8-life mean ± SE):", flush=True)
    part_a_res = {}
    for k in KS_CHK:
        kt = k_true_l[k]; k4h = k_4h2_l[k]; ko = k_246_or_z_l[k]; ku = k_246_or_urb_l[k]; kc = k_246_cau_l[k]
        dv = ko - kt - k4h
        def ms(x): return float(x.mean()), float(x.std(ddof=1) / math.sqrt(Dh))
        kt_m, kt_s = ms(kt); k4h_m, k4h_s = ms(k4h); ko_m, ko_s = ms(ko); ku_m, ku_s = ms(ku); kc_m, kc_s = ms(kc); dv_m, dv_s = ms(dv)
        rat_o = ko_m / max(kt_m, 1e-9)
        rat_c = kc_m / max(kt_m, 1e-9)
        # Per-life ratio median & mean
        rat_l = ko / np.maximum(kt, 1e-6)
        print(
            f"    k={k:3d}: K_true={kt_m:6.3f}±{kt_s:.3f} (RMS={math.sqrt(max(kt_m,0)):.2f}) | "
            f"K_246(oracle)={ko_m:+7.3f}±{ko_s:.3f} ({rat_o:5.2f}x true, med {np.median(rat_l):.2f}x) | "
            f"K_246(causal)={kc_m:+8.2f}±{kc_s:.2f} ({rat_c:6.2f}x)",
            flush=True,
        )
        print(
            f"           Decomp of K_246(or): K_true={kt_m:+.3f} + 4E[h^2]={k4h_m:+.3f}±{k4h_s:.3f} + DeltaV_spread={dv_m:+.3f}±{dv_s:.3f} | "
            f"K_246(u_rb)={ku_m:+.3f}±{ku_s:.3f}",
            flush=True,
        )
        part_a_res[k] = {
            "K_true": kt, "K_4h2": k4h, "K_246_or": ko, "K_246_urb": ku, "K_246_cau": kc, "DeltaV": dv,
        }

    # [2] Per-State Noise-Debiased Split-Half Overshoot at H = 30 and H = 100!
    print("  [2] Per-State Noise-Debiased Split-Half Overshoot M(s, c) (384 state x act curves/life):", flush=True)
    S1 = np.cumsum(A1_all.reshape(Dh, n_states * A, H_SIM), axis=2)
    S2 = np.cumsum(A2_all.reshape(Dh, n_states * A, H_SIM), axis=2)
    ov_res = {}
    for H_read in (10, 30, 100):
        m2_s_l = np.zeros(Dh); a2_s_l = np.zeros(Dh); raw_l = np.zeros(Dh); null_l = np.zeros(Dh)
        for l in range(Dh):
            s1h = S1[l, :, :H_read]; s2h = S2[l, :, :H_read]
            m2_s, _, m2_r = split_half_overshoot(s1h, s2h)
            m2_s_l[l] = m2_s; raw_l[l] = m2_r
            a2_s_l[l] = float((s1h[:, -1] * s2h[:, -1]).mean())
            Dn = 0.5 * (s1h - s2h); Da = Dn[:, -1]
            du = np.max(Dn - np.maximum(0.0, Da)[:, None], axis=1)
            dd = np.max(np.minimum(0.0, Da)[:, None] - Dn, axis=1)
            null_l[l] = float((np.maximum(0.0, np.maximum(du, dd)) ** 2).mean())
        rms_M = math.sqrt(max(float(m2_s_l.mean()), 0.0))
        rms_M_se = 0.5 * float(m2_s_l.std(ddof=1) / math.sqrt(Dh)) / max(rms_M, 1e-9)
        rms_A = math.sqrt(max(float(a2_s_l.mean()), 0.0))
        rms_A_se = 0.5 * float(a2_s_l.std(ddof=1) / math.sqrt(Dh)) / max(rms_A, 1e-9)
        rat_l = np.sqrt(np.maximum(m2_s_l, 0.0)) / np.sqrt(np.maximum(a2_s_l, 1e-9))
        print(
            f"    H={H_read:3d}: RMS(M)_split={rms_M:.3f}±{rms_M_se:.3f} | RMS(A)={rms_A:.3f}±{rms_A_se:.3f} | "
            f"RMS(M)/RMS(A)={rms_M/max(rms_A,1e-9):.3f} (life-mean {rat_l.mean():.3f}±{rat_l.std(ddof=1)/math.sqrt(Dh):.3f}) | "
            f"raw_M={math.sqrt(raw_l.mean()):.3f} (raw/A={math.sqrt(raw_l.mean())/max(rms_A,1e-9):.3f}, null={math.sqrt(null_l.mean()):.3f})",
            flush=True,
        )
        ov_res[H_read] = {"m2_s_l": m2_s_l, "a2_s_l": a2_s_l, "raw_l": raw_l, "null_l": null_l}

    return {"k246": part_a_res, "overshoot": ov_res}


def run_part_b_midlife_3arm(run_dir: str, traj_life: torch.Tensor, ep_idx: int = 24, threads: int = 8):
    """Part B: Bounded tanh(s_hat) + exact heteroskedastic sandwich V_n + K_246 vs eb_mp vs 245_invS vs K_told vs fixed k."""
    t_b = time.time()
    ckpt = torch.load(os.path.join(run_dir, f"ckpt_ep{ep_idx:03d}.pt"), map_location="cpu", weights_only=False)
    act_lay = FlatLayout(O, (AW, AW), A)
    act_P = ckpt["act_P"].to(DEV)
    lay_u = act_lay.unpack(act_P)
    sm = torch.from_numpy(ckpt["s_norms"][:, :O]).to(DEV).unsqueeze(1)
    ss = torch.from_numpy(ckpt["s_norms"][:, O : 2 * O]).to(DEV).unsqueeze(1)

    # Fit strictly PRIOR whitener on bounded tanh(s_hat) from traj_life ep (ep_idx-9)..ep_idx (10,000 turns)
    e_lo = max(ep_idx - 9, 0) * 1000
    e_hi = (ep_idx + 1) * 1000
    S_pr = traj_life[:, e_lo:e_hi, :O].to(DEV)
    with torch.no_grad():
        NS_pr = ((S_pr - sm) / ss).clamp(-10.0, 10.0)
        TH_pr = torch.tanh(NS_pr)  # BOUNDED in (-1, 1) -> zero rare-fall feature explosion!
        mu_pr = mlp_fwd_only(*lay_u, NS_pr).clamp(-1.0, 1.0)
        # Exact theoretical E[u_rb^2 | mu_pr] by Monte Carlo on the frozen actor (zero actor-drift bias!)
        gen_u = torch.Generator(device=DEV).manual_seed(24699)
        z_mc = torch.randn(Dh, NS_pr.shape[1], A, generator=gen_u, device=DEV)
        a_mc = (mu_pr + SIG * z_mc).clamp(-1.0, 1.0)
        u_mc = clipped_gauss_rb_score(a_mc, mu_pr, SIG) * SIG
        u_std_prior = u_mc.double().pow(2).mean(dim=1).sqrt().clamp(min=0.2)  # (8, 6)
        mu_th, W_th, min_e = fit_intercept_whitener(TH_pr.double(), O, eps=1e-3)
    del S_pr, NS_pr, TH_pr, mu_pr, z_mc, a_mc, u_mc
    print(
        f"\n================ [PART B: MID-LIFE ep{ep_idx} 3-ARM TEST | BOUNDED tanh(s_hat) + HETERO V_n] ================\n"
        f"  Prior whitener (ep{e_lo//1000}..{ep_idx}): u_std={u_std_prior.mean().item():.3f} | min_eig(tanh)={min(min_e):.3e}",
        flush=True,
    )

    R_COL = 16
    N_EPS = 1100
    N_CHUNKS = (N_EPS + R_COL - 1) // R_COL
    n_env = Dh * R_COL
    env = make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=threads)
    gen_col = torch.Generator(device=DEV).manual_seed(246500)

    M_lin = (O + 1) * A  # 108 (dirs 0..5 = exact pure-act 1 x u)
    P_band = make_band_matrix()
    P_band_t = torch.from_numpy(P_band).to(DEV, dtype=torch.float32)

    Y_blk_raw = np.zeros((Dh, 11, M_lin, H_EP), dtype=np.float64)
    Y_10k_raw = np.zeros((Dh, 30, M_lin, H_EP), dtype=np.float64)
    Y_1k_raw = np.zeros((Dh, 100, M_lin, H_EP), dtype=np.float32)
    Y_blk_r0 = np.zeros((Dh, 11, M_lin, H_EP), dtype=np.float64)
    Z_blk_rmp = np.zeros((Dh, 11, M_lin, H_EP), dtype=np.float64)

    r_raw_all = np.zeros((Dh, N_EPS, H_EP), dtype=np.float64)
    rt_causal_all = np.zeros((Dh, N_EPS, H_EP), dtype=np.float64)
    w_turn_all = np.zeros((Dh, N_EPS, H_EP), dtype=np.float64)      # (1/M) sum_j z_{t,j}^2 for exact hetero V_n!
    z2m1_all = np.zeros((Dh, N_EPS, H_EP), dtype=np.float64)        # mean_c (z_0^2 - 1) for exact Lead Item 246 K_246!
    prev_ep_mean = np.zeros((Dh, R_COL), dtype=np.float64)

    mu_th_f = mu_th.float().unsqueeze(1)
    W_th_f = W_th.float()
    u_inv_std = (1.0 / u_std_prior).float().unsqueeze(1).unsqueeze(1)
    F_ones = torch.fft.rfft(torch.ones((1, 1, H_EP), device=DEV, dtype=torch.float32), n=2048, dim=-1)

    t_sim = time.time()
    for ch in range(-1, N_CHUNKS):
        obs, _ = env.reset(seed=[246500 + (ch + 1) * n_env + i for i in range(n_env)])
        env._episode_lengths[:] = 0
        S_ch = torch.empty((Dh, R_COL, H_EP, O), device=DEV, dtype=torch.float32)
        A_ch = torch.empty((Dh, R_COL, H_EP, A), device=DEV, dtype=torch.float32)
        Z_ch = torch.empty((Dh, R_COL, H_EP, A), device=DEV, dtype=torch.float32)
        R_ch = torch.empty((Dh, R_COL, H_EP), device=DEV, dtype=torch.float32)
        with torch.no_grad():
            for t in range(H_EP):
                s_t = torch.from_numpy(obs.astype(np.float32).reshape(Dh, R_COL, O)).to(DEV)
                ns_t = ((s_t - sm) / ss).clamp(-10.0, 10.0)
                mu_t = mlp_fwd_only(*lay_u, ns_t).clamp(-1.0, 1.0)
                z_t = torch.randn(Dh, R_COL, A, generator=gen_col, device=DEV)
                a_t = (mu_t + SIG * z_t).clamp(-1.0, 1.0)
                obs, pay, term, trunc, _ = env.step(a_t.cpu().numpy().reshape(n_env, A))
                if t < H_EP - 1:
                    assert not np.any(term) and not np.any(trunc)
                S_ch[:, :, t] = s_t
                A_ch[:, :, t] = a_t
                Z_ch[:, :, t] = z_t
                R_ch[:, :, t] = torch.from_numpy(pay.astype(np.float32).reshape(Dh, R_COL)).to(DEV)

        r_np = R_ch.double().cpu().numpy()
        if ch == -1:
            prev_ep_mean = r_np.mean(axis=2)
            continue

        e0 = ch * R_COL
        n_use = min(R_COL, N_EPS - e0)
        rt_np = r_np[:, :n_use] - prev_ep_mean[:, :n_use, None]
        r_raw_all[:, e0 : e0 + n_use] = r_np[:, :n_use]
        rt_causal_all[:, e0 : e0 + n_use] = rt_np
        prev_ep_mean = r_np.mean(axis=2)

        with torch.no_grad():
            S_u = S_ch[:, :n_use].reshape(Dh, n_use * H_EP, O)
            A_u = A_ch[:, :n_use].reshape(Dh, n_use * H_EP, A)
            NS_u = ((S_u - sm) / ss).clamp(-10.0, 10.0)
            TH_u = torch.tanh(NS_u)
            mu_u = mlp_fwd_only(*lay_u, NS_u).clamp(-1.0, 1.0)
            u_u = (clipped_gauss_rb_score(A_u, mu_u, SIG) * SIG).reshape(Dh, n_use, H_EP, A) * u_inv_std
            ones_u = torch.ones((Dh, n_use * H_EP, 1), device=DEV, dtype=torch.float32)
            psi_l = torch.cat((ones_u, torch.bmm(TH_u - mu_th_f, W_th_f)), dim=-1).reshape(Dh, n_use, H_EP, O + 1)
            # Exact per-turn mean squared score weight: (1/18) sum psi^2 * (1/6) sum u^2
            w_t = (psi_l.square().mean(dim=-1) * u_u.square().mean(dim=-1)).double().cpu().numpy()
            w_turn_all[:, e0 : e0 + n_use] = w_t
            # Exact pre-clip z^2 - 1 averaged over 6 coords for Item 246 K_246
            z2m1_all[:, e0 : e0 + n_use] = (Z_ch[:, :n_use].double().square() - 1.0).mean(dim=-1).cpu().numpy()

            z_lin = (psi_l.unsqueeze(-1) * u_u.unsqueeze(-2)).reshape(Dh, n_use, H_EP, M_lin).permute(0, 1, 3, 2)
            rt_t = torch.from_numpy(rt_np.astype(np.float32)).to(DEV)
            r0_t = R_ch[:, :n_use]
            F_rt = torch.fft.rfft(rt_t, n=2048, dim=-1).unsqueeze(2)
            F_r0 = torch.fft.rfft(r0_t, n=2048, dim=-1).unsqueeze(2)
            F_zl = torch.fft.rfft(z_lin, n=2048, dim=-1)
            y_c = (torch.fft.irfft(torch.conj(F_zl) * F_rt, n=2048, dim=-1)[..., :H_EP] / H_EP).cpu().numpy()
            y_0 = (torch.fft.irfft(torch.conj(F_zl) * F_r0, n=2048, dim=-1)[..., :H_EP] / H_EP).cpu().numpy()
            z_rmp = (torch.fft.irfft(torch.conj(F_zl) * F_ones.unsqueeze(2), n=2048, dim=-1)[..., :H_EP] / H_EP).cpu().numpy()

        for i in range(n_use):
            ep_i = e0 + i
            blk_i = ep_i // 100
            Y_blk_raw[:, blk_i] += y_c[:, i] / 100.0
            Y_blk_r0[:, blk_i] += y_0[:, i] / 100.0
            Z_blk_rmp[:, blk_i] += z_rmp[:, i] / 100.0
            if ep_i < 300:
                Y_10k_raw[:, ep_i // 10] += y_c[:, i] / 10.0
            if ep_i < 100:
                Y_1k_raw[:, ep_i] = y_c[:, i].astype(np.float32)

    env.close()
    ep_rets = r_raw_all.sum(axis=2)
    print(
        f"  Collected {N_EPS} fresh eps x {Dh} lives in {time.time()-t_sim:.1f}s | "
        f"mean ret={ep_rets.mean():.0f} (per-life: {[int(x) for x in ep_rets.mean(1)]}) | "
        f"w_turn mean={w_turn_all.mean():.3f} max={w_turn_all.max():.1f}",
        flush=True,
    )

    blk_rbar = r_raw_all.reshape(Dh, 11, 100, H_EP).mean(axis=(2, 3))
    Y_blk = band_reduce(Y_blk_raw, P_band)
    Y_10k = band_reduce(Y_10k_raw, P_band)
    Y_1k = band_reduce(Y_1k_raw.astype(np.float64), P_band).astype(np.float32)
    Y_blk_r0_b = band_reduce(Y_blk_r0, P_band)
    Z_blk_rmp_b = band_reduce(Z_blk_rmp, P_band)

    # True signal K_life & K_told (other 7 lives)
    K_life = np.zeros((Dh, B_BANDS, B_BANDS), dtype=np.float64)
    A_tot_var_l = np.zeros(Dh)
    A_pure_var_l = np.zeros(Dh)
    for l in range(Dh):
        ya = make_strict_indep_ref(Y_blk_r0_b[l], Z_blk_rmp_b[l], blk_rbar[l], list(range(0, 5)))
        yb = make_strict_indep_ref(Y_blk_r0_b[l], Z_blk_rmp_b[l], blk_rbar[l], list(range(5, 10)))
        K_life[l] = psd_project((ya.T @ yb + yb.T @ ya) / (2.0 * M_lin), floor=0.0)
        ta, tb = ya.sum(axis=1), yb.sum(axis=1)
        A_tot_var_l[l] = float((ta * tb).mean())
        A_pure_var_l[l] = float((ta[:6] * tb[:6]).mean())
    K_told = np.stack([K_life[[j for j in range(Dh) if j != l]].mean(axis=0) for l in range(Dh)])

    # Check heteroskedastic vs homoskedastic V_1ep trace ratio
    het_ratios = []
    for l in range(Dh):
        vh = compute_V_hetero_bands(rt_causal_all[l], w_turn_all[l])
        vo = compute_V_hetero_bands(rt_causal_all[l], np.ones_like(rt_causal_all[l]))
        het_ratios.append(float(np.trace(vh) / max(np.trace(vo), 1e-12)))
    print(
        f"  True E[A_tot^2]={A_tot_var_l.mean():.4f}±{A_tot_var_l.std(ddof=1)/math.sqrt(Dh):.4f} "
        f"(RMS={math.sqrt(max(A_tot_var_l.mean(),0)):.3f}) | pure-act 6-dir RMS={math.sqrt(max(A_pure_var_l.mean(),0)):.3f} | "
        f"tr(V_het)/tr(V_homo)={np.mean(het_ratios):.3f} (max {np.max(het_ratios):.3f})",
        flush=True,
    )

    arm_names = [
        "K_told",
        "K_oracle_same",
        "K_246_raw",
        "K_246_rescaled",
        "245_invS",
        "eb_mle",
        "eb_mp",
        "diag_told",
    ]
    summary = {}
    for n_label, n_eps in (("1k", 1), ("10k", 10), ("100k", 100)):
        n_tr = 100 if n_eps == 1 else (30 if n_eps == 10 else 11)
        mse_arm_l = {a: np.zeros(Dh) for a in arm_names}
        mse_fk_l = np.zeros((Dh, len(FIXED_KS)))
        mse_sfk_l = np.zeros((Dh, len(FIXED_KS)))
        mse_pure_l = {a: np.zeros(Dh) for a in ("K_told", "K_246_raw", "eb_mp", "245_invS")}
        mse_pure_fk_l = np.zeros((Dh, len(FIXED_KS)))
        w_told_acc = np.zeros((Dh, B_BANDS))
        k246_tr_ratio = []

        for l in range(Dh):
            ref_cache = {}
            for blk_id in range(11):
                ob = [b for b in range(11) if b != blk_id]
                yr1 = make_strict_indep_ref(Y_blk_r0_b[l], Z_blk_rmp_b[l], blk_rbar[l], ob[:5])
                yr2 = make_strict_indep_ref(Y_blk_r0_b[l], Z_blk_rmp_b[l], blk_rbar[l], ob[5:])
                K_or = psd_project((yr1.T @ yr2 + yr2.T @ yr1) / (2.0 * M_lin), floor=0.0)
                ref_cache[blk_id] = (yr1.sum(axis=1), yr2.sum(axis=1), K_or)

            for tr in range(n_tr):
                if n_eps == 1:
                    blk_id = 0; Y_tr = Y_1k[l, tr].astype(np.float64); Y_tr_raw = Y_1k_raw[l, tr].astype(np.float64)
                    sl = slice(tr, tr + 1)
                elif n_eps == 10:
                    blk_id = tr // 10; Y_tr = Y_10k[l, tr].astype(np.float64); Y_tr_raw = Y_10k_raw[l, tr].astype(np.float64)
                    sl = slice(tr * 10, (tr + 1) * 10)
                else:
                    blk_id = tr; Y_tr = Y_blk[l, tr].astype(np.float64); Y_tr_raw = Y_blk_raw[l, tr].astype(np.float64)
                    sl = slice(tr * 100, (tr + 1) * 100)

                A_r1, A_r2, K_or = ref_cache[blk_id]
                rt_s = rt_causal_all[l, sl]
                wt_s = w_turn_all[l, sl]
                z2_s = z2m1_all[l, sl]

                V_n = compute_V_hetero_bands(rt_s, wt_s)
                V_fac = inv_sqrt_psd(V_n)

                w_kt = joint_weights(K_told[l], V_n)
                w_ko = joint_weights(K_or, V_n)
                w_dg = diag_weights(K_told[l], V_n)
                w_told_acc[l] += w_kt / n_tr

                # Lead's Item 246 K_246_raw from the SAME n turns (exact pre-clip z^2-1 & C_hat)
                K_246 = compute_K246_bands(rt_s, z2_s)
                tr_246 = float(np.trace(K_246))
                tr_or = float(np.trace(K_or))
                k246_tr_ratio.append(tr_246 / max(tr_or, 1e-9))
                w_246 = joint_weights(K_246, V_n)
                # Diagnostic rescaled K_246 (oracle scalar trace match -> isolates shape from K_turn/K_write scale!)
                K_246_sc = K_246 * (tr_or / max(tr_246, 1e-12)) if tr_246 > 1e-12 else K_246
                w_246_sc = joint_weights(K_246_sc, V_n)

                preds = {
                    "K_told": Y_tr @ w_kt,
                    "K_oracle_same": Y_tr @ w_ko,
                    "K_246_raw": Y_tr @ w_246,
                    "K_246_rescaled": Y_tr @ w_246_sc,
                    "diag_told": Y_tr @ w_dg,
                }

                # Strictly LOO over directions for 245_invS, eb_mle, eb_mp
                S_all = Y_tr.T @ Y_tr
                for mode in ("245_invS", "eb_mle", "eb_mp"):
                    p_vec = np.empty(M_lin, dtype=np.float64)
                    for j in range(M_lin):
                        yj = Y_tr[j]
                        S_sub = S_all - np.outer(yj, yj)
                        w_sub = eb_weights_from_S(S_sub, M_lin - 1, V_n, mode, V_fac=V_fac)
                        p_vec[j] = float(yj @ w_sub)
                    preds[mode] = p_vec

                for a in arm_names:
                    mj = (preds[a] - A_r1) * (preds[a] - A_r2)
                    mse_arm_l[a][l] += float(mj.mean()) / n_tr
                    if a in mse_pure_l:
                        mse_pure_l[a][l] += float(mj[:6].mean()) / n_tr

                cs_y = np.cumsum(Y_tr_raw, axis=1)
                for ki, kv in enumerate(FIXED_KS):
                    pk = cs_y[:, kv - 1]
                    mk = (pk - A_r1) * (pk - A_r2)
                    mse_fk_l[l, ki] += float(mk.mean()) / n_tr
                    mse_pure_fk_l[l, ki] += float(mk[:6].mean()) / n_tr
                    alpha_s = np.clip(0.5 * ((pk * A_r1).mean() + (pk * A_r2).mean()) / max((pk * pk).mean(), 1e-12), 0.0, 2.0)
                    mse_sfk_l[l, ki] += float(((alpha_s * pk - A_r1) * (alpha_s * pk - A_r2)).mean()) / n_tr

        fk_means = mse_fk_l.mean(axis=0)
        best_ki = int(np.argmin(fk_means))
        best_k = FIXED_KS[best_ki]
        bfk_l = mse_fk_l[:, best_ki]
        sfk_means = mse_sfk_l.mean(axis=0)
        best_ski = int(np.argmin(sfk_means))
        pfk_means = mse_pure_fk_l.mean(axis=0)
        best_pki = int(np.argmin(pfk_means))

        def ms(x): return float(x.mean()), float(x.std(ddof=1) / math.sqrt(Dh))
        mu_bfk, se_bfk = ms(bfk_l)
        mu_kt, se_kt = ms(mse_arm_l["K_told"])
        print(f"\n  --- ep{ep_idx} n = {n_label} ({n_tr} trials/life x {Dh} lives) | best fixed k*={best_k} | tr(K_246)/tr(K_write)={np.median(k246_tr_ratio):.1f}x ---", flush=True)
        print(f"    {'best_fixed_k (k=' + str(best_k) + ')':22s}: MSE = {mu_bfk:8.4f} ± {se_bfk:.4f}  (1.000x best_fk)", flush=True)
        print(f"    {'shrunk_fixed_k (k=' + str(FIXED_KS[best_ski]) + ')':22s}: MSE = {sfk_means[best_ski]:8.4f} ± {ms(mse_sfk_l[:, best_ski])[1]:.4f}  ({sfk_means[best_ski]/mu_bfk:.3f}x best_fk) [diag]", flush=True)
        for a in arm_names:
            mu, se = ms(mse_arm_l[a])
            w_bfk = int((mse_arm_l[a] < bfk_l).sum())
            print(
                f"    {a:22s}: MSE = {mu:8.4f} ± {se:.4f}  ({mu/mu_bfk:6.3f}x best_fk, {mu/mu_kt:6.3f}x K_told | beats fk {w_bfk}/8)",
                flush=True,
            )
        print(
            f"    pure-act 6-dir (1xu)  : best_fk(k={FIXED_KS[best_pki]})={pfk_means[best_pki]:.3f} | "
            f"K_told={mse_pure_l['K_told'].mean():.3f} | K_246={mse_pure_l['K_246_raw'].mean():.3f} | "
            f"eb_mp={mse_pure_l['eb_mp'].mean():.3f} | 245={mse_pure_l['245_invS'].mean():.3f}",
            flush=True,
        )
        w_avg = w_told_acc.mean(axis=0)
        print(
            f"    K_told weights w_b    : d1={w_avg[0]:+.3f}, d5={w_avg[4]:+.3f}, d10={w_avg[8]:+.3f}, "
            f"d23-30={w_avg[12]:+.3f}, d76-100={w_avg[16]:+.3f}, d201-300={w_avg[19]:+.3f}, "
            f"d651-850={w_avg[22]:+.3f}, d851-1000={w_avg[23]:+.3f} | min={w_avg.min():+.3f}",
            flush=True,
        )
        snap = "  ".join(f"k={k}:{fk_means[FIXED_KS.index(k)]:.3f}" for k in (1, 3, 10, 30, 100, 300, 1000))
        print(f"    fixed-k curve         : {snap}", flush=True)
        summary[n_label] = {
            "best_k": best_k, "best_fk": bfk_l, "fk_life": mse_fk_l, "arms": mse_arm_l,
            "pure_arms": mse_pure_l, "pure_fk": mse_pure_fk_l, "w_told": w_told_acc,
        }

    # Best SINGLE fixed k across (1k, 10k, 100k)
    fk1, fk10, fk100 = summary["1k"]["fk_life"].mean(0), summary["10k"]["fk_life"].mean(0), summary["100k"]["fk_life"].mean(0)
    best_si = int(np.argmin((fk1 / fk1.min()) * (fk10 / fk10.min()) * (fk100 / fk100.min())))
    bsk = FIXED_KS[best_si]
    print(f"\n  --- Best SINGLE fixed k across (1k, 10k, 100k): k={bsk} ---", flush=True)
    for nl in ("1k", "10k", "100k"):
        sf = float(summary[nl]["fk_life"][:, best_si].mean())
        kt = float(summary[nl]["arms"]["K_told"].mean())
        emp = float(summary[nl]["arms"]["eb_mp"].mean())
        k246 = float(summary[nl]["arms"]["K_246_raw"].mean())
        e245 = float(summary[nl]["arms"]["245_invS"].mean())
        print(f"    n={nl:4s}: single_k={bsk} {sf:.4f} | K_told {kt:.4f} | eb_mp {emp:.4f} ({emp/sf:.3f}x) | K_246 {k246:.4f} | 245 {e245:.4f}", flush=True)

    # Also compute state-averaged PG overshoot on ep24 (bounded features, clean!)
    print(f"\n  --- State-Averaged PG Overshoot on ep{ep_idx} (bounded tanh, 500k vs 500k halves) ---", flush=True)
    Y1 = np.stack([make_strict_indep_ref(Y_blk_r0[l], Z_blk_rmp[l], blk_rbar[l], list(range(0, 5))) for l in range(Dh)])
    Y2 = np.stack([make_strict_indep_ref(Y_blk_r0[l], Z_blk_rmp[l], blk_rbar[l], list(range(5, 10))) for l in range(Dh)])
    S1, S2 = np.cumsum(Y1, axis=2), np.cumsum(Y2, axis=2)
    pg_ov = {}
    for H_read in (30, 100, 200, 1000):
        m2_l = np.zeros(Dh); a2_l = np.zeros(Dh); r_l = np.zeros(Dh); n_l = np.zeros(Dh)
        for l in range(Dh):
            s1h, s2h = S1[l, :, :H_read], S2[l, :, :H_read]
            m2_s, _, m2_r = split_half_overshoot(s1h, s2h)
            m2_l[l] = m2_s; r_l[l] = m2_r; a2_l[l] = float((s1h[:, -1] * s2h[:, -1]).mean())
            Dn = 0.5 * (s1h - s2h); Da = Dn[:, -1]
            du = np.max(Dn - np.maximum(0.0, Da)[:, None], axis=1)
            dd = np.max(np.minimum(0.0, Da)[:, None] - Dn, axis=1)
            n_l[l] = float((np.maximum(0.0, np.maximum(du, dd)) ** 2).mean())
        rm = math.sqrt(max(float(m2_l.mean()), 0.0)); ra = math.sqrt(max(float(a2_l.mean()), 0.0))
        print(
            f"    H={H_read:4d}: RMS(M)_split={rm:.4f} | RMS(A)={ra:.4f} | RMS(M)/RMS(A)={rm/max(ra,1e-9):.3f} | "
            f"raw_M={math.sqrt(r_l.mean()):.4f} (null={math.sqrt(n_l.mean()):.4f})",
            flush=True,
        )
        pg_ov[H_read] = {"m2_l": m2_l, "a2_l": a2_l, "r_l": r_l, "n_l": n_l}

    return {"summary": summary, "pg_ov": pg_ov, "ep_rets": ep_rets.mean(axis=1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=str, default=DEFAULT_DIR)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()

    configure_runtime()
    t0 = time.time()
    run_v2_unit_tests()

    traj = torch.load(os.path.join(args.run_dir, "traj_life.pt"), map_location="cpu", weights_only=False)
    traj_life = traj["life"]  # (8, 100000, 41)
    del traj

    # Part A: Exact twin-state audit of Lead's Item 246 & Per-State Overshoot on BOTH ep99 and ep24!
    pa_99 = run_part_a_twin_audit(os.path.join(args.run_dir, "ckpt_ep099.pt"), traj_life, 99, "ep99 (converged)", n_states=64, r_roll=64, threads=args.threads)
    pa_24 = run_part_a_twin_audit(os.path.join(args.run_dir, "ckpt_ep024.pt"), traj_life, 24, "ep24 (mid-life)", n_states=64, r_roll=64, threads=args.threads)

    # Part B: Full n=1k, 10k, 100k 3-arm test on ep24 (bounded tanh + heteroskedastic V_n + K_246 vs eb_mp vs 245)
    pb_24 = run_part_b_midlife_3arm(args.run_dir, traj_life, ep_idx=24, threads=args.threads)

    out_path = os.path.join(args.run_dir, "delay_belief_eb_v2.pt")
    torch.save({"part_a_ep99": pa_99, "part_a_ep24": pa_24, "part_b_ep24": pb_24}, out_path)
    print(f"\nSaved {out_path} | total wall {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
