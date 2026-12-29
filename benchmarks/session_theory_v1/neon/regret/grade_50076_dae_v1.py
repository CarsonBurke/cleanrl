"""Item 98 martingale-variance critic grade of 50076 plain vs Sobolev (Lead ca476108, 492cf7e8).

In a deterministic body (sure landings and sure pay), under a fixed policy pi(s) = clip(m(s) + sigma z, -1, 1)
from a fixed starting state s_t with h = H - t turns remaining, any claim A_tilde_j centred under the EXACT
acts really drawn satisfies the exact Item 98 variance identities:
    Var(Z_t^{(0)} | s_t)       = sum_{j=t}^{H-1} E[A_j^2 | s_t]                =: S_A
    Var(Z_t^{(A~)} | s_t)      = sum_{j=t}^{H-1} E[(A_j - A_tilde_j)^2 | s_t]  =: C
    C / S_A                    = (1 - rho^2) + (1 - alpha*)^2 * Var(sum A~) / S_A
where alpha* = Cov(Z_t^{(0)}, sum A~) / Var(sum A~) is the diagnostic best single scale (never installed)
and rho = Cov / sqrt(S_A * Var(sum A~)) is the signed correlation (positive-scale floor = 1 - max(rho, 0)^2).

What is graded (50076 checkpoints ckpt_ep099.pt [MAIN] and ckpt_ep049.pt [REPEAT]):
  - 50076 has NO WorthNet Q(s,a). Its actor climbs Q_body(s, a, h) = r_hat(s, a) + V(s + ds_hat(s, a), h - 1)
    with V(., 0) = 0 exact; the critic loss also includes a linear nuisance head h * f_a(s, h) . (a - m).
  - Primary claim:   A_tilde_body(s, a, h) = Q_body(s, a, h) - E_{a' ~ pi(s)}[Q_body(s, a', h)],
                     centred via M_c = 32 fresh antithetic draws per step (clipping included; checked vs 128).
  - Secondary claim: A_tilde_lin(s, a, h) = h * f_a(s, h) . (a - E_{a' ~ pi(s)}[a']),
                     centred via exact closed-form clipped-Gaussian mean (zero MC centering noise).
  - Real places of each life come from rolling each frozen checkpoint under m + 0.1 z (50076 saved ckpts,
    not full state tapes), with common Gaussian draws and common start seeds within each (plain, sobolev) pair.
  - Because plain and sobolev copies have diverged into different policies and states by ep 49 and ep 99
    (with slope pairs 4 & 7 stuck at +655 and -18 vs plain +4184 and +4132), paired differences compare
    diverged lives, NOT the two lessons on matched states/policies.

Three measurements (per 492cf7e8):
  - (1 + 3a) Real episode ends with k turns to go (t = 1000 - k, k in {1, 3, 10, 30, 100, 300, 600, 1000}):
             exact Item 98 ratio C_k / S_{A,k}, alpha*, rho, and Pythagorean split (zero boundary mismatch,
             strictly on-distribution (s, h); at k=1, V(., 0)=0 so A_tilde_body tests pure r_hat).
  - (3b)     Same mid-episode rolls from t = 400 (h = 600), querying V at truncated horizon h_k(j) = t + k - j
             against G^{(k)} for k in {1, 3, 10, 30, 100, 300} (exact Item 98 ratio on the same rolls).
  - (3c)     Same t = 400 (h = 600) rolls, FIXED full-horizon A_tilde_j^{(h)}: lag-decomposed covariance
             (1/(R-1)) sum_r sum_j A_tilde_{j,r}^{(h)} (G_{j,r}^{(L)} - bar_G_j^{(L)}) = sum_j E[A_tilde_j^{(h)} A_j^{(L)}]
             for lags L in {1, 3, 10, 30, 100, 300, 600} (exact, zero boundary bias; shows at what lag L the
             full-horizon critic's covariance with future pay plateaus or reverses).

SET BY HAND (not derived, explicitly labelled):
  - act noise sigma = 0.1
  - episode horizon H = 1,000 turns

Fixed reading rule (pre-registered in reply 71d0aea2 & Lead 492cf7e8):
  - MAIN READING: ep 99, all 8 pairs, full episode h = 1000, A_tilde_body. Ep 49 is a repeat only.
  - Absolute level reported first: median C / S_A across copies (reading bars only: <= 0.70 substantial
    >= 30% explained; >= 0.90 knows < 10%).
  - Per-life main number: L = log(C / S_A). If any copy has S_A <= 1e-12 or C <= 1e-12, print UNDEFINED
    explicitly for that pair. Claim a plain-vs-slope difference only if |mean(L_sob - L_plain)| > 2 SE
    (noting it compares diverged lives, not lessons alone).

Pre-registered guesses (Neon, reply 71d0aea2):
  - G1 (full episode h = 1000, A_tilde_body): median C/S_A in [0.85, 1.30] plain and [0.75, 1.40] slope;
       paired diff undecided (|dL| < 2 SE, 70%).
  - G2 (horizon profile k = 1..1000): k = 1 < 0.20 (pure r_hat); k = 3 in [0.20, 0.60]; by k = 30..100
       climbs >= 0.85; by k = 300..1000 >= 0.90 with |rho| < 0.35 (failure mostly wrong direction).
  - G3 (A_tilde_lin vs A_tilde_body): A_tilde_lin worse at k <= 30 and ~1.0 for k >= 100 (75%).
  - G4 (ep 49 -> ep 99): median full-episode C/S_A shifts < 0.15 (70%).

Saves per-copy, per-start rollout arrays & sufficient statistics to:
  /var/tmp/oab/neon/one_life_sobolev_v2/grade_50076_dae_v1.pt

Usage: .venv/bin/python -u benchmarks/session_theory_v1/neon/regret/grade_50076_dae_v1.py
"""
import math
import os
import sys
import time

import mujoco
import numpy as np
import torch

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_sobolev_v2 import FlatLayout, mlp_fwd_only  # noqa: E402
from cleanrl.shared.mujoco_env import make_mujoco_vector_env  # noqa: E402
from cleanrl.shared.runtime import configure_runtime  # noqa: E402

CKPT_DIR = "/var/tmp/oab/neon/one_life_sobolev_v2/one_life_sobolev_v2"
OUT_PT = "/var/tmp/oab/neon/one_life_sobolev_v2/grade_50076_dae_v1.pt"
SIG = 0.1            # SET BY HAND (act noise std)
H_EP = 1000          # SET BY HAND (episode horizon)
DEV = torch.device("cuda")
KS_3A = (1, 3, 10, 30, 100, 300, 600, 1000)
KS_3B = (1, 3, 10, 30, 100, 300)
LS_3C = (1, 3, 10, 30, 100, 300, 600)
R_ROLL = 64          # rollouts per fixed start state
M_CENTER = 32        # 16 fresh antithetic pairs per step for A_tilde_body
NUM_THREADS = 8
INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def clipped_normal_mean_torch(m: torch.Tensor, sig: float) -> torch.Tensor:
    """Exact E[clip(m + sig * Z, -1, 1)] for Z ~ N(0, 1)."""
    a = (-1.0 - m) / sig
    b = (1.0 - m) / sig
    Phi_a = 0.5 * (1.0 + torch.erf(a * INV_SQRT2))
    Phi_b = 0.5 * (1.0 + torch.erf(b * INV_SQRT2))
    phi_a = INV_SQRT2PI * torch.exp(-0.5 * a * a)
    phi_b = INV_SQRT2PI * torch.exp(-0.5 * b * b)
    return -Phi_a + (1.0 - Phi_b) + m * (Phi_b - Phi_a) - sig * (phi_b - phi_a)


def grade_rollout_stats(Z0: np.ndarray, X: np.ndarray) -> dict:
    """Exact within-start Item 98 stats over (D, K_s, R) arrays.

    Returns dict of (D,) arrays: S_A, C, S_X, Cov_YX, ratio, log_ratio, alpha, rho,
    dir_err, pos_dir_err, scale_err, mean_X, mean_X_z.
    """
    Z0 = np.asarray(Z0, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    D, K_s, R = Z0.shape
    df = float(K_s * (R - 1))
    y = Z0 - Z0.mean(axis=2, keepdims=True)
    x = X - X.mean(axis=2, keepdims=True)
    S_A = np.sum(y * y, axis=(1, 2)) / df
    S_X = np.sum(x * x, axis=(1, 2)) / df
    C = np.sum((y - x) ** 2, axis=(1, 2)) / df
    Cov_YX = np.sum(y * x, axis=(1, 2)) / df
    C_unc = np.sum((y - X) ** 2, axis=(1, 2)) / df  # uncentered X check

    ratio = np.where(S_A > 1e-12, C / np.maximum(S_A, 1e-30), np.nan)
    log_ratio = np.where((S_A > 1e-12) & (C > 1e-12), np.log(np.maximum(C, 1e-30) / np.maximum(S_A, 1e-30)), np.nan)
    alpha = np.where(S_X > 1e-12, Cov_YX / np.maximum(S_X, 1e-30), np.nan)
    rho = np.where((S_A > 1e-12) & (S_X > 1e-12), Cov_YX / np.sqrt(np.maximum(S_A * S_X, 1e-30)), 0.0)
    dir_err = 1.0 - rho * rho
    pos_dir_err = 1.0 - np.maximum(rho, 0.0) ** 2
    scale_err = np.where(
        S_A > 1e-12,
        np.where(S_X > 1e-12, ((1.0 - np.nan_to_num(alpha)) ** 2) * S_X / np.maximum(S_A, 1e-30), 0.0),
        np.nan,
    )
    mean_X = X.mean(axis=(1, 2))
    mean_X_z = mean_X / np.maximum(np.sqrt(S_X / float(K_s * R)), 1e-12)
    return dict(
        S_A=S_A, C=C, C_unc=C_unc, S_X=S_X, Cov_YX=Cov_YX, ratio=ratio, log_ratio=log_ratio,
        alpha=alpha, rho=rho, dir_err=dir_err, pos_dir_err=pos_dir_err, scale_err=scale_err,
        mean_X=mean_X, mean_X_z=mean_X_z,
    )


def compute_3c_lag_cov(r_hist: np.ndarray, A_hist: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    """Exact unbiased lag-decomposed covariance sum_j E[A_tilde_j^{(h)} * A_j^{(L)}].

    r_hist, A_hist: shape (D, K_s, R, H). Returns (D, len(lags)) averaged over K_s starts.
    """
    D, K_s, R, H = r_hist.shape
    r_f = np.asarray(r_hist, dtype=np.float64)
    a_f = np.asarray(A_hist, dtype=np.float64)
    # Prefix sums along time axis: pref[..., t] = sum_{i < t} r_i
    pref = np.zeros((D, K_s, R, H + 1), dtype=np.float64)
    np.cumsum(r_f, axis=3, out=pref[:, :, :, 1:])
    idx_j = np.arange(H)
    out = np.zeros((D, len(lags)), dtype=np.float64)
    for li, L in enumerate(lags):
        end_i = np.minimum(idx_j + L, H)
        G_L = pref[:, :, :, end_i] - pref[:, :, :, idx_j]  # (D, K_s, R, H)
        G_L_c = G_L - G_L.mean(axis=2, keepdims=True)
        # Unbiased (1 / (R - 1)) sum_r sum_j A_{j, r} * (G_{j, r}^{(L)} - bar_G_j^{(L)})
        cov_s = np.sum(a_f * G_L_c, axis=(2, 3)) / float(R - 1)  # (D, K_s)
        out[:, li] = cov_s.mean(axis=1)
    return out


def run_unit_tests():
    """Condition 1: exact critic == 0, zero critic == 1, exact Pythagorean split, 3b & 3c, clipped Gaussian mean."""
    # UT1: Small known deterministic MDP with asymmetric clipping (H=6, 5-point discrete noise -> 5^6 = 15,625 exact paths)
    H = 6
    z_pts = np.array([-0.5, -0.25, 0.0, 0.25, 0.5], dtype=np.float64)
    z_w = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0

    def step_mdp(s, a):
        r = 1.5 * s + 0.8 * a - 0.4 * a * a + 0.3 * s * s
        sn = 0.7 * s + 0.5 * a - 0.1 * s * a
        return r, sn

    def act_law(s):
        m = np.clip(0.65 + 0.25 * s, -1.0, 1.0)
        return np.clip(m + z_pts, -1.0, 1.0)

    # Exact recursive V*(s, h)
    memo_v = {}

    def exact_V(s_val: float, h: int) -> float:
        if h == 0:
            return 0.0
        key = (round(s_val, 13), h)
        if key not in memo_v:
            acts = act_law(s_val)
            tot = 0.0
            for wi, a_i in zip(z_w, acts):
                r_i, sn_i = step_mdp(s_val, a_i)
                tot += wi * (r_i + exact_V(sn_i, h - 1))
            memo_v[key] = tot
        return memo_v[key]

    def exact_A(s_val: float, a_val: float, h: int) -> float:
        r_i, sn_i = step_mdp(s_val, a_val)
        return (r_i + exact_V(sn_i, h - 1)) - exact_V(s_val, h)

    # Sample R_ut = 2048 i.i.d. rollouts from fixed s0 = 0.3 using the exact same grading pipeline!
    rng = np.random.default_rng(42)
    R_ut = 2048
    Z0 = np.zeros((1, 1, R_ut), dtype=np.float64)
    X_ex = np.zeros((1, 1, R_ut), dtype=np.float64)
    Z0_k3 = np.zeros((1, 1, R_ut), dtype=np.float64)
    X_k3 = np.zeros((1, 1, R_ut), dtype=np.float64)
    r_hist = np.zeros((1, 1, R_ut, H), dtype=np.float64)
    a_hist = np.zeros((1, 1, R_ut, H), dtype=np.float64)

    for r_i in range(R_ut):
        s = 0.3
        for j in range(H):
            acts = act_law(s)
            idx_a = rng.choice(5, p=z_w)
            a = acts[idx_a]
            rew, sn = step_mdp(s, a)
            a_star = exact_A(s, a, H - j)
            Z0[0, 0, r_i] += rew
            X_ex[0, 0, r_i] += a_star
            r_hist[0, 0, r_i, j] = rew
            a_hist[0, 0, r_i, j] = a_star
            if j < 3:
                Z0_k3[0, 0, r_i] += rew
                X_k3[0, 0, r_i] += exact_A(s, a, 3 - j)
            s = sn

    st_ex = grade_rollout_stats(Z0, X_ex)
    st_0 = grade_rollout_stats(Z0, np.zeros_like(X_ex))
    st_half = grade_rollout_stats(Z0, 0.5 * X_ex)
    st_neg = grade_rollout_stats(Z0, -0.5 * X_ex)
    st_k3 = grade_rollout_stats(Z0_k3, X_k3)
    # 3a/3b assertions: exact critic == 0, zero critic == 1, exact Pythagorean split
    assert st_ex["ratio"][0] < 1e-12, f"UT1 exact critic ratio={st_ex['ratio'][0]}"
    assert abs(st_ex["alpha"][0] - 1.0) < 1e-12 and abs(st_ex["rho"][0] - 1.0) < 1e-12
    assert abs(st_0["ratio"][0] - 1.0) < 1e-12, f"UT1 zero critic ratio={st_0['ratio'][0]}"
    assert abs(st_half["ratio"][0] - 0.25) < 1e-12 and abs(st_half["alpha"][0] - 2.0) < 1e-12
    assert abs(st_half["dir_err"][0]) < 1e-12 and abs(st_half["scale_err"][0] - 0.25) < 1e-12
    assert abs(st_neg["ratio"][0] - 2.25) < 1e-12 and abs(st_neg["alpha"][0] + 2.0) < 1e-12
    assert abs(st_neg["pos_dir_err"][0] - 1.0) < 1e-12
    assert abs((st_neg["dir_err"][0] + st_neg["scale_err"][0]) - st_neg["ratio"][0]) < 1e-12
    assert st_k3["ratio"][0] < 1e-12, f"UT1 3b k=3 ratio={st_k3['ratio'][0]}"
    # Naive mismatched 3b check: confirm full-horizon X^{(6)} on G^{(3)} is NONZERO even for exact critic!
    st_bad3 = grade_rollout_stats(Z0_k3, a_hist[:, :, :, :3].sum(axis=3))
    assert st_bad3["ratio"][0] > 0.1, f"Expected boundary mismatch > 0.1, got {st_bad3['ratio'][0]}"
    # 3c lag-cov check: at L=H must equal exact Cov(Z0, X) = S_A (within MC noise of pre-j cross terms; verify exact on full tree!)
    lag_c = compute_3c_lag_cov(r_hist, a_hist, (1, 3, 6))[0]
    assert abs(lag_c[2] - st_ex["Cov_YX"][0]) / st_ex["Cov_YX"][0] < 0.05, f"UT1 3c L=H={lag_c[2]} vs Cov={st_ex['Cov_YX'][0]}"

    # UT2: Analytic clipped Gaussian mean vs 2M MC draws
    m_test = torch.tensor([-1.0, -0.95, -0.5, 0.0, 0.9, 0.98, 1.0], dtype=torch.float64)
    g_mc = torch.Generator().manual_seed(7)
    z_mc = torch.randn(2_000_000, 1, generator=g_mc, dtype=torch.float64) * SIG
    mc_mean = (m_test[None, :] + z_mc).clamp(-1.0, 1.0).mean(dim=0)
    an_mean = clipped_normal_mean_torch(m_test, SIG)
    max_cm = float((mc_mean - an_mean).abs().max().item())
    assert max_cm < 3e-4, f"UT2 clipped normal mean err={max_cm}"

    print(
        f"[CHECK] UTs passed (known clipped MDP H=6, S_A={st_ex['S_A'][0]:.4f}): "
        f"exact C/S_A={st_ex['ratio'][0]:.2e} (0), zero={st_0['ratio'][0]:.6f} (1), "
        f"0.5x={st_half['ratio'][0]:.4f} (dir={st_half['dir_err'][0]:.1e}, scl={st_half['scale_err'][0]:.4f}), "
        f"-0.5x={st_neg['ratio'][0]:.4f} (pos_dir={st_neg['pos_dir_err'][0]:.4f}), "
        f"3b(k=3)={st_k3['ratio'][0]:.2e} (naive mismatch={st_bad3['ratio'][0]:.3f}), "
        f"3c(L=1,3,6)={[round(float(x), 4) for x in lag_c]} vs Cov={st_ex['Cov_YX'][0]:.4f} | "
        f"clipped_mean err={max_cm:.2e}",
        flush=True,
    )


def unpack_50076_ckpt(ckpt_path: str):
    """Load 50076 flat-packed checkpoint into fast batched MLP weights for all D=16 copies."""
    ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
    args = ck["args"]
    O, A, W, Wa = 17, 6, int(args["q_width"]), int(args["act_width"])
    D = 2 * int(args["num_pairs"])
    Dh = D // 2

    act_lay = FlatLayout(O, (Wa, Wa), A)
    body_lay = FlatLayout(O + A, (W, W, W), O + 1)
    tr_lay = FlatLayout(O + 1, (W, W, W), None)

    act_P = ck["act_P"].to(DEV, dtype=torch.float32)
    body_P = ck["body_P"].to(DEV, dtype=torch.float32)
    crit_tr_P = ck["crit_tr_P"].to(DEV, dtype=torch.float32)
    crit_hd_P = ck["crit_hd_P"].to(DEV, dtype=torch.float32)
    norms = torch.as_tensor(ck["norms"], device=DEV, dtype=torch.float32)

    aW, ab, alw, alb = act_lay.unpack(act_P)
    bW, bb, blw, blb = body_lay.unpack(body_P)
    v_tr = crit_tr_P[:, 0].reshape(D, -1)
    vW, vb, vlw, vlb = tr_lay.unpack(v_tr)
    f_tr = crit_tr_P[:, 1].reshape(D, -1)
    fW, fb, flw, flb = tr_lay.unpack(f_tr)
    hd = crit_hd_P.reshape(D, -1)
    vW_all = [*vW, hd[:, :W].reshape(D, W, 1)]
    vb_all = [*vb, hd[:, W : W + 1].reshape(D, 1, 1)]
    fW_all = [*fW, hd[:, W + 1 : W + 1 + W * A].reshape(D, W, A)]
    fb_all = [*fb, hd[:, W + 1 + W * A :].reshape(D, 1, A)]

    sm = norms[:, :O].unsqueeze(1)                      # (D, 1, 17)
    ss = norms[:, O : 2 * O].unsqueeze(1)
    ym = norms[:, 2 * O : 2 * O + O + 1].unsqueeze(1)   # (D, 1, 18)
    ys = norms[:, 2 * O + O + 1 :].unsqueeze(1)
    return dict(
        ep=int(ck["ep"]), D=D, Dh=Dh, O=O, A=A, pair_seeds=list(ck["pair_seeds"]), args=args,
        act=(aW, ab, alw, alb), body=(bW, bb, blw, blb),
        v=(vW_all, vb_all, vlw, vlb), fa=(fW_all, fb_all, flw, flb),
        sm=sm, ss=ss, ym=ym, ys=ys,
    )


@torch.no_grad()
def eval_ckpt(ck: dict, env, seed_base: int):
    """Run (1 + 3a), (3b), and (3c) for one 50076 checkpoint (D=16 copies)."""
    t0 = time.time()
    D, Dh, O, A = ck["D"], ck["Dh"], ck["O"], ck["A"]
    aW, ab, alw, alb = ck["act"]
    bW, bb, blw, blb = ck["body"]
    vW, vb, vlw, vlb = ck["v"]
    fW, fb, flw, flb = ck["fa"]
    sm, ss, ym, ys = ck["sm"], ck["ss"], ck["ym"], ck["ys"]

    def norm_s(s):
        return ((s - sm) / ss).clamp(-10.0, 10.0)

    def actor_m(ns):
        return mlp_fwd_only(aW, ab, alw, alb, ns).clamp(-1.0, 1.0)

    def eval_V_flat(ns_flat, h_val: int):
        """ns_flat: (D, N, 17). Returns V(s, h_val) of shape (D, N)."""
        if h_val <= 0:
            return torch.zeros(ns_flat.shape[0], ns_flat.shape[1], device=DEV, dtype=torch.float32)
        h_col = torch.full((D, ns_flat.shape[1], 1), float(h_val) / float(H_EP), device=DEV, dtype=torch.float32)
        return float(h_val) * mlp_fwd_only(vW, vb, vlw, vlb, torch.cat((ns_flat, h_col), dim=-1)).squeeze(-1)

    def eval_step_claims(s_t: torch.Tensor, ns_t: torch.Tensor, m_t: torch.Tensor, a_t: torch.Tensor,
                         h_rem: int, ec: torch.Tensor, trunc_hs: tuple[int, ...] = ()):
        """Compute A_tilde_body and A_tilde_lin (plus optional 3b truncated horizons) for (D, R, .) batch."""
        R_ = s_t.shape[1]
        Mc = ec.shape[0]
        # Build (D, R, 1 + Mc, 6) = [actual a_t, Mc antithetic clipped draws]
        acts_c = (m_t[:, :, None, :] + ec[None, None, :, :]).clamp(-1.0, 1.0)
        acts_all = torch.cat((a_t[:, :, None, :], acts_c), dim=2).reshape(D, R_ * (Mc + 1), A)
        ns_exp = ns_t[:, :, None, :].expand(D, R_, Mc + 1, O).reshape(D, R_ * (Mc + 1), O)
        s_exp = s_t[:, :, None, :].expand(D, R_, Mc + 1, O).reshape(D, R_ * (Mc + 1), O)

        y_raw = mlp_fwd_only(bW, bb, blw, blb, torch.cat((ns_exp, acts_all), dim=-1)) * ys + ym
        r_hat = y_raw[:, :, O]
        ns_land = ((s_exp + y_raw[:, :, :O] - sm) / ss).clamp(-10.0, 10.0)

        q_main = (r_hat + eval_V_flat(ns_land, h_rem - 1)).reshape(D, R_, Mc + 1)
        A_body = q_main[:, :, 0] - q_main[:, :, 1:].mean(dim=-1)

        # Secondary: A_tilde_lin = h * f_a(ns, h/1000) . (a - E[clip(m + sig z)])
        h_col = torch.full((D, R_, 1), float(h_rem) / float(H_EP), device=DEV, dtype=torch.float32)
        fa_val = mlp_fwd_only(fW, fb, flw, flb, torch.cat((ns_t, h_col), dim=-1))
        a_mean = clipped_normal_mean_torch(m_t, SIG)
        A_lin = float(h_rem) * (fa_val * (a_t - a_mean)).sum(dim=-1)

        A_trunc = {}
        for ht in trunc_hs:
            if ht == 1:
                qt = r_hat.reshape(D, R_, Mc + 1)
            else:
                qt = (r_hat + eval_V_flat(ns_land, ht - 1)).reshape(D, R_, Mc + 1)
            A_trunc[ht] = qt[:, :, 0] - qt[:, :, 1:].mean(dim=-1)
        return A_body, A_lin, A_trunc

    # --- Step 1: Collect K_s = 4 real episodes per copy (common reset seeds & noise within each pair) ---
    K_max = 4
    N_env = D * R_ROLL  # 16 * 64 = 1,024
    gen = torch.Generator(device=DEV).manual_seed(seed_base)
    real_states = np.zeros((D, K_max, H_EP, O), dtype=np.float64)
    real_ep_rets = np.zeros((D, K_max), dtype=np.float64)

    # Use first D * K_max = 64 envs of our pool to roll 4 episodes in parallel (common pair reset & noise)
    seeds_col = [seed_base + 1000 + (i % (Dh * K_max)) for i in range(N_env)]
    obs_all, _ = env.reset(seed=seeds_col)
    env._episode_lengths[:] = 0
    obs_c = obs_all[: D * K_max].reshape(D, K_max, O)
    for t_step in range(H_EP):
        real_states[:, :, t_step, :] = obs_c
        x_t = torch.from_numpy(obs_c.astype(np.float32)).to(DEV)
        m_t = actor_m(norm_s(x_t))
        z_h = torch.randn(Dh, K_max, A, generator=gen, device=DEV) * SIG
        z_p = torch.cat((z_h, z_h), dim=0)
        act_c = (m_t + z_p).clamp(-1.0, 1.0).cpu().numpy()
        act_pad = np.zeros((N_env, A), dtype=np.float32)
        act_pad[: D * K_max] = act_c.reshape(D * K_max, A)
        obs_all, pay_all, _, _, _ = env.step(act_pad)
        real_ep_rets += pay_all[: D * K_max].reshape(D, K_max)
        obs_c = obs_all[: D * K_max].reshape(D, K_max, O)

    # Startup centering precision check: M_c=32 vs M_c=128 on real states at t=400 (h=600)
    s_chk = torch.from_numpy(real_states[:, :, 400, :].astype(np.float32)).to(DEV)  # (D, 4, 17)
    ns_chk = norm_s(s_chk)
    m_chk = actor_m(ns_chk)
    z_chk = torch.randn(D, K_max, A, generator=gen, device=DEV) * SIG
    a_chk = (m_chk + z_chk).clamp(-1.0, 1.0)
    ec32_h = torch.randn(M_CENTER // 2, A, generator=gen, device=DEV) * SIG
    ec32 = torch.cat((ec32_h, -ec32_h), dim=0)
    ec128_h = torch.randn(64, A, generator=gen, device=DEV) * SIG
    ec128 = torch.cat((ec128_h, -ec128_h), dim=0)
    ab32, _, _ = eval_step_claims(s_chk, ns_chk, m_chk, a_chk, 600, ec32)
    ab128, _, _ = eval_step_claims(s_chk, ns_chk, m_chk, a_chk, 600, ec128)
    mc_rms_diff = float((ab32 - ab128).square().mean().sqrt().item())
    ab_rms_chk = float(ab128.square().mean().sqrt().item())
    print(f"[ep {ck['ep']:2d}] Collected 4 real eps/copy (plain med ret={np.median(real_ep_rets[:Dh]):+.0f}, sob med ret={np.median(real_ep_rets[Dh:]):+.0f}) | M32-vs-M128 rms={mc_rms_diff:.4f} (A_body rms={ab_rms_chk:.2f})", flush=True)

    # --- Step 2: Roll (1 + 3a) across KS_3A, collecting (3b) & (3c) on the k=600 (t=400) rolls ---
    res_3a = {}
    res_3b = {}
    res_3c = {}

    for k_h in KS_3A:
        t_start = H_EP - k_h
        K_s = 4 if k_h <= 300 else 2
        Z0_k = np.zeros((D, K_s, R_ROLL), dtype=np.float64)
        Xb_k = np.zeros((D, K_s, R_ROLL), dtype=np.float64)
        Xl_k = np.zeros((D, K_s, R_ROLL), dtype=np.float64)
        sum_Ab_step = np.zeros((D, K_s), dtype=np.float64)
        sum_Al_step = np.zeros((D, K_s), dtype=np.float64)

        do_3bc = (k_h == 600)
        if do_3bc:
            G_3b = {kb: np.zeros((D, K_s, R_ROLL), dtype=np.float64) for kb in KS_3B}
            X_3b = {kb: np.zeros((D, K_s, R_ROLL), dtype=np.float64) for kb in KS_3B}
            r_hist_600 = np.zeros((D, K_s, R_ROLL, k_h), dtype=np.float32)
            Ab_hist_600 = np.zeros((D, K_s, R_ROLL, k_h), dtype=np.float32)
            Al_hist_600 = np.zeros((D, K_s, R_ROLL, k_h), dtype=np.float32)

        for si in range(K_s):
            # Set all D * R_ROLL envs to exact real place real_states[d, si, t_start]
            for d in range(D):
                st = real_states[d, si, t_start]
                base = d * R_ROLL
                for r_i in range(R_ROLL):
                    b_ = env._bases[base + r_i]
                    b_.data.qpos[0] = 0.0
                    b_.data.qpos[1:] = st[:8]
                    b_.data.qvel[:] = st[8:]
                    mujoco.mj_forward(b_.model, b_.data)
            env._episode_lengths[:] = 0
            obs_cur = np.repeat(real_states[:, si, t_start, :], R_ROLL, axis=0)  # (N_env, 17)

            ret_acc = np.zeros(N_env, dtype=np.float64)
            xb_gpu = torch.zeros(D, R_ROLL, device=DEV, dtype=torch.float64)
            xl_gpu = torch.zeros(D, R_ROLL, device=DEV, dtype=torch.float64)
            if do_3bc:
                x3b_gpu = {kb: torch.zeros(D, R_ROLL, device=DEV, dtype=torch.float64) for kb in KS_3B}

            for j in range(k_h):
                h_now = k_h - j
                s_t = torch.from_numpy(obs_cur.astype(np.float32)).to(DEV).view(D, R_ROLL, O)
                ns_t = norm_s(s_t)
                m_t = actor_m(ns_t)
                # Common Gaussian noise draws within each (plain, sobolev) pair!
                z_h = torch.randn(Dh, R_ROLL, A, generator=gen, device=DEV) * SIG
                z_p = torch.cat((z_h, z_h), dim=0)
                a_t = (m_t + z_p).clamp(-1.0, 1.0)
                # Fresh antithetic centering draws each step!
                ec_h = torch.randn(M_CENTER // 2, A, generator=gen, device=DEV) * SIG
                ec = torch.cat((ec_h, -ec_h), dim=0)

                trunc_hs = tuple(kb - j for kb in KS_3B if kb > j) if do_3bc else ()
                Ab_j, Al_j, Atr_j = eval_step_claims(s_t, ns_t, m_t, a_t, h_now, ec, trunc_hs)
                xb_gpu += Ab_j.double()
                xl_gpu += Al_j.double()

                obs_cur, pay, term, trunc, _ = env.step(a_t.reshape(N_env, A).cpu().numpy())
                if j < k_h - 1:
                    assert not np.any(term) and not np.any(trunc), f"Unexpected early reset at k_h={k_h}, j={j}"
                else:
                    assert not np.any(term), f"Unexpected termination at k_h={k_h}, j={j}"
                ret_acc += pay

                if do_3bc:
                    r_hist_600[:, si, :, j] = pay.reshape(D, R_ROLL).astype(np.float32)
                    Ab_hist_600[:, si, :, j] = Ab_j.cpu().numpy()
                    Al_hist_600[:, si, :, j] = Al_j.cpu().numpy()
                    for kb in KS_3B:
                        if kb > j:
                            x3b_gpu[kb] += Atr_j[kb - j].double()
                        if j + 1 == kb:
                            G_3b[kb][:, si, :] = ret_acc.reshape(D, R_ROLL)
                            X_3b[kb][:, si, :] = x3b_gpu[kb].cpu().numpy()

            Z0_k[:, si, :] = ret_acc.reshape(D, R_ROLL)
            Xb_np = xb_gpu.cpu().numpy()
            Xl_np = xl_gpu.cpu().numpy()
            Xb_k[:, si, :] = Xb_np
            Xl_k[:, si, :] = Xl_np
            sum_Ab_step[:, si] = Xb_np.mean(axis=1) / float(k_h)
            sum_Al_step[:, si] = Xl_np.mean(axis=1) / float(k_h)

        res_3a[k_h] = dict(
            Z0=Z0_k, X_body=Xb_k, X_lin=Xl_k,
            stats_body=grade_rollout_stats(Z0_k, Xb_k),
            stats_lin=grade_rollout_stats(Z0_k, Xl_k),
            mean_Ab_step=sum_Ab_step.mean(axis=1),
            mean_Al_step=sum_Al_step.mean(axis=1),
        )
        if do_3bc:
            for kb in KS_3B:
                res_3b[kb] = dict(G=G_3b[kb], X_body=X_3b[kb], stats_body=grade_rollout_stats(G_3b[kb], X_3b[kb]))
            res_3c = dict(
                lags=LS_3C,
                cov_body=compute_3c_lag_cov(r_hist_600, Ab_hist_600, LS_3C),
                cov_lin=compute_3c_lag_cov(r_hist_600, Al_hist_600, LS_3C),
                S_A_600=res_3a[600]["stats_body"]["S_A"],
                S_Xb_600=res_3a[600]["stats_body"]["S_X"],
                S_Xl_600=res_3a[600]["stats_lin"]["S_X"],
            )

    print(f"[ep {ck['ep']:2d}] Finished all rolls in {time.time() - t0:.1f}s", flush=True)
    return dict(ep=ck["ep"], real_ep_rets=real_ep_rets, mc_rms_diff=mc_rms_diff, ab_rms_chk=ab_rms_chk,
                res_3a=res_3a, res_3b=res_3b, res_3c=res_3c)


def print_ckpt_report(out: dict, label: str, pair_seeds: list[int]):
    ep = out["ep"]
    Dh = 8
    rets_m = out["real_ep_rets"].mean(axis=1)
    r3a = out["res_3a"]
    print(f"\n==================== {label}: ep {ep} (8 plain vs 8 sobolev, diverged lives) ====================")

    # 1. Headline absolute level & paired log(C / S_A) at h = 1000 for BOTH A_tilde_body (PRIMARY) and A_tilde_lin (SECONDARY)
    for cname, key, mkey in (("PRIMARY: A_tilde_body (r_hat + V(s'_hat, h-1), centred)", "stats_body", "mean_Ab_step"),
                             ("SECONDARY: A_tilde_lin (h * f_a . (a - E[a'|s]), exact)", "stats_lin", "mean_Al_step")):
        st = r3a[1000][key]
        rat, lr = st["ratio"], st["log_ratio"]
        rp, rs = rat[:Dh], rat[Dh:]
        lp, ls = lr[:Dh], lr[Dh:]
        print(f"\n--- {cname} [h = 1000, full episode] ---")
        print(f"  ABSOLUTE C/S_A: plain med={np.nanmedian(rp):.3f} (mean {np.nanmean(rp):.3f}) | sob med={np.nanmedian(rs):.3f} (mean {np.nanmean(rs):.3f})")
        print(f"  Unbiased split: plain dir(1-r^2)={np.nanmedian(st['dir_err'][:Dh]):.3f} pos_dir={np.nanmedian(st['pos_dir_err'][:Dh]):.3f} scl={np.nanmedian(st['scale_err'][:Dh]):.3f} alpha*={np.nanmedian(st['alpha'][:Dh]):+.3f} rho={np.nanmedian(st['rho'][:Dh]):+.3f}")
        print(f"                  sob   dir(1-r^2)={np.nanmedian(st['dir_err'][Dh:]):.3f} pos_dir={np.nanmedian(st['pos_dir_err'][Dh:]):.3f} scl={np.nanmedian(st['scale_err'][Dh:]):.3f} alpha*={np.nanmedian(st['alpha'][Dh:]):+.3f} rho={np.nanmedian(st['rho'][Dh:]):+.3f}")
        print(f"  Centering check: max |mean(A~)/step|={np.max(np.abs(r3a[1000][mkey])):.5f}, med |mean(X)/SE|={np.median(np.abs(st['mean_X_z'])):.2f} | C_unc/C med={np.nanmedian(st['C_unc']/np.maximum(st['C'],1e-30)):.4f}")

        valid_pairs = np.isfinite(lp) & np.isfinite(ls)
        if np.all(valid_pairs):
            dl = ls - lp
            m_dl, se_dl = float(dl.mean()), float(dl.std(ddof=1) / math.sqrt(Dh))
            t_dl = m_dl / max(se_dl, 1e-12)
            vd = "SOB < PLAIN (< -2 SE)" if t_dl < -2.0 else ("PLAIN < SOB (> +2 SE)" if t_dl > 2.0 else "UNDECIDED (within 2 SE)")
            print(f"  PAIRED log(C/S_A) [sob - plain, all 8 pairs]: {m_dl:+.3f} ± {se_dl:.3f} (med {np.median(dl):+.3f}) | t={t_dl:+.2f} | exp={math.exp(m_dl):.3f}x | sob<plain {(ls<lp).sum()}/8 | {vd}")
        else:
            bad = [i for i in range(Dh) if not valid_pairs[i]]
            print(f"  PAIRED log(C/S_A): UNDEFINED on {len(bad)}/8 pair(s) {bad} (S_A or C <= 1e-12)")
        # Descriptive 6 non-stuck pairs (pairs 0,1,2,3,5,6; 4 & 7 stuck on sobolev)
        hl = [i for i in range(Dh) if rets_m[Dh + i] >= 2500.0 and valid_pairs[i]]
        if 2 <= len(hl) < Dh:
            dl_h = ls[hl] - lp[hl]
            print(f"    (descriptive non-stuck sob >=2500, {len(hl)}/8 pairs {hl}: {dl_h.mean():+.3f} ± {dl_h.std(ddof=1)/math.sqrt(len(hl)):.3f}, med {np.median(dl_h):+.3f})")

        if key == "stats_body":
            print("  Per-copy table (h=1000, A_tilde_body):")
            print(f"    {'pair':4s} | {'ret_P':6s} {'sdZ0_P':6s} {'C/SA_P':6s} {'a*_P':6s} {'rho_P':6s} {'log_P':6s} | {'ret_S':6s} {'sdZ0_S':6s} {'C/SA_S':6s} {'a*_S':6s} {'rho_S':6s} {'log_S':6s} | {'dLog':6s}")
            for i in range(Dh):
                j = Dh + i
                dl_i = ls[i] - lp[i] if (np.isfinite(lp[i]) and np.isfinite(ls[i])) else float("nan")
                print(f"    p{i:<3d} | {rets_m[i]:+6.0f} {math.sqrt(st['S_A'][i]):6.1f} {rat[i]:6.3f} {st['alpha'][i]:+6.2f} {st['rho'][i]:+6.2f} {lp[i]:+6.3f} | "
                      f"{rets_m[j]:+6.0f} {math.sqrt(st['S_A'][j]):6.1f} {rat[j]:6.3f} {st['alpha'][j]:+6.2f} {st['rho'][j]:+6.2f} {ls[i]:+6.3f} | {dl_i:+6.3f}")

    # 2. (3a) Breakdown by turns to go k in KS_3A
    print(f"\n--- (3a) REAL EPISODE ENDS BY TURNS TO GO k (medians over 8 copies; A_tilde_body vs A_tilde_lin) ---")
    print(f"  {'k':5s} | {'P rmsA':6s} {'P C/SA':6s} {'P 1-r2':6s} {'P scl':6s} {'P a*':6s} {'P rho':6s} {'P lin':6s} | {'S rmsA':6s} {'S C/SA':6s} {'S 1-r2':6s} {'S scl':6s} {'S a*':6s} {'S rho':6s} {'S lin':6s}")
    for k_h in KS_3A:
        sb = r3a[k_h]["stats_body"]
        sl = r3a[k_h]["stats_lin"]
        p_rmsa = float(np.median(np.sqrt(sb["S_A"][:Dh] / float(k_h))))
        s_rmsa = float(np.median(np.sqrt(sb["S_A"][Dh:] / float(k_h))))
        print(
            f"  {k_h:5d} | {p_rmsa:6.2f} {np.nanmedian(sb['ratio'][:Dh]):6.3f} {np.nanmedian(sb['dir_err'][:Dh]):6.3f} {np.nanmedian(sb['scale_err'][:Dh]):6.3f} {np.nanmedian(sb['alpha'][:Dh]):+6.2f} {np.nanmedian(sb['rho'][:Dh]):+6.2f} {np.nanmedian(sl['ratio'][:Dh]):6.3f} | "
            f"{s_rmsa:6.2f} {np.nanmedian(sb['ratio'][Dh:]):6.3f} {np.nanmedian(sb['dir_err'][Dh:]):6.3f} {np.nanmedian(sb['scale_err'][Dh:]):6.3f} {np.nanmedian(sb['alpha'][Dh:]):+6.2f} {np.nanmedian(sb['rho'][Dh:]):+6.2f} {np.nanmedian(sl['ratio'][Dh:]):6.3f}"
        )

    # 3. (3b) Same rolls from t=400 (h=600) with V queried at truncated horizon h_k = t + k - j
    r3b = out["res_3b"]
    print(f"\n--- (3b) SAME t=400 ROLLS, V QUERIED AT TRUNCATED HORIZON k (medians over 8 copies; A_tilde_body) ---")
    print(f"  {'k':5s} | {'P C/SA':6s} {'P 1-r2':6s} {'P a*':6s} {'P rho':6s} | {'S C/SA':6s} {'S 1-r2':6s} {'S a*':6s} {'S rho':6s}")
    for kb in KS_3B:
        sb = r3b[kb]["stats_body"]
        print(
            f"  {kb:5d} | {np.nanmedian(sb['ratio'][:Dh]):6.3f} {np.nanmedian(sb['dir_err'][:Dh]):6.3f} {np.nanmedian(sb['alpha'][:Dh]):+6.2f} {np.nanmedian(sb['rho'][:Dh]):+6.2f} | "
            f"{np.nanmedian(sb['ratio'][Dh:]):6.3f} {np.nanmedian(sb['dir_err'][Dh:]):6.3f} {np.nanmedian(sb['alpha'][Dh:]):+6.2f} {np.nanmedian(sb['rho'][Dh:]):+6.2f}"
        )

    # 4. (3c) Same t=400 rolls, FIXED full-horizon A_tilde_j^{(h)} lag-decomposed covariance
    r3c = out["res_3c"]
    cb, sa6, sxb = r3c["cov_body"], r3c["S_A_600"], r3c["S_Xb_600"]
    print(f"\n--- (3c) SAME t=400 ROLLS, FIXED FULL-HORIZON A_tilde_body LAG COVARIANCE (medians over 8 copies) ---")
    print("  alpha*(L) = sum_j E[A~_j^{(h)} A_j^{(L)}] / Var(sum A~);  cov/S_A = sum_j E[A~_j^{(h)} A_j^{(L)}] / S_A")
    print(f"  {'lag L':6s} | {'P cov/SA':8s} {'P a*(L)':8s} | {'S cov/SA':8s} {'S a*(L)':8s}")
    for li, L in enumerate(r3c["lags"]):
        p_cs = float(np.nanmedian(cb[:Dh, li] / np.maximum(sa6[:Dh], 1e-12)))
        p_al = float(np.nanmedian(cb[:Dh, li] / np.maximum(sxb[:Dh], 1e-12)))
        s_cs = float(np.nanmedian(cb[Dh:, li] / np.maximum(sa6[Dh:], 1e-12)))
        s_al = float(np.nanmedian(cb[Dh:, li] / np.maximum(sxb[Dh:], 1e-12)))
        print(f"  L={L:4d} | {p_cs:+8.4f} {p_al:+8.3f} | {s_cs:+8.4f} {s_al:+8.3f}")


def main():
    t_all = time.time()
    configure_runtime()
    run_unit_tests()

    ck99 = unpack_50076_ckpt(os.path.join(CKPT_DIR, "ckpt_ep099.pt"))
    ck49 = unpack_50076_ckpt(os.path.join(CKPT_DIR, "ckpt_ep049.pt"))

    N_env = ck99["D"] * R_ROLL  # 16 * 64 = 1,024 parallel MuJoCo envs
    env = make_mujoco_vector_env("HalfCheetah-v4", N_env, num_threads=NUM_THREADS)
    env.reset(seed=[100 + i for i in range(N_env)])

    # Run ep 99 (MAIN) and ep 49 (REPEAT)
    out99 = eval_ckpt(ck99, env, seed_base=99000)
    out49 = eval_ckpt(ck49, env, seed_base=49000)
    env.close()

    # Save full per-copy, per-start sums, arrays, and sufficient stats to disk (Condition 5)
    os.makedirs(os.path.dirname(OUT_PT), exist_ok=True)
    torch.save(dict(
        pair_seeds=ck99["pair_seeds"], args=ck99["args"],
        SIG=SIG, H_EP=H_EP, R_ROLL=R_ROLL, M_CENTER=M_CENTER,
        ep99=out99, ep49=out49,
    ), OUT_PT)

    print_ckpt_report(out99, "MAIN READING", ck99["pair_seeds"])
    print_ckpt_report(out49, "REPEAT READING (not a second chance to claim)", ck49["pair_seeds"])
    print(f"\nSaved full per-copy/per-start data to {OUT_PT} | total wall time {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
