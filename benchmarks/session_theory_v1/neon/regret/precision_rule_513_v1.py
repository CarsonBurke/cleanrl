"""
Decisive test of 508/513/516 continuous-memory rules on stationary linear-Gaussian streams
(known A, Q, C, R, H = C A so all scored outcomes are fed back as the next row):
- Form (1): Exact 508 convex optimum (precision price nu*X, with rigorous primal duality-gap
  certificate from barrier multipliers) vs 1-row forward rule fwd_513 (started from strictly
  full-rank stationary-feasible J_0 in (P, B(J_0)); marked explicitly).
- Form (2): Exact 516 stationary DC step (written bits: tangent ONLY of concave ld J and
  ld(B-P), exact convex -ld(B-J), J_prev = J; exact ker(C_exact) formula for noiseless rows,
  no ridge) from 3 starts (end of fwd_513, near-no-mem, high/skewed) + 1-row forward fwd_516.
- Comparisons on the EXACT SAME penalized objective Obj = Loss + nu_bit * WriteBits at the
  SAME nu_bit (Lead cure 4: no matching/bisection error, no infeasible fallback):
  full Kalman (ref, inf write bits), no-memory (ref), exact K-number recurrence (ref, inf
  write bits, exact analytical adjoint-Lyapunov gradient), and plain noisy linear recurrence
  trained by exact analytical adjoint-Lyapunov gradient directly on Loss + nu_bit * WriteBits.
- Assertions:
  (1) Analytical adjoint-Lyapunov gradient matches central finite differences (<1e-6).
  (2) 511 whitened realization reproduces J^{-1} with consistent active cutoff u > 1e-6.
  (3) 511 U written bits matches exact 516 / ker(C_exact) log-det formula.
  (4) Every convex subproblem start & solution is strictly interior (no 1e30 fallback).
  (5) 516 stationary DC objective Loss + nu_bit * WriteBits never rises (all 3 starts).
  (6) 508 primal duality-gap certificate < 1e-3 * max(1, Loss) on every stream.

Pre-registered guesses (written before running):
1. Form (1) fwd_513 (zero rate, zero replay, full-rank feasible start) settles at cvx_508
   (<1% excess loss gap) on sharp_514 and well-conditioned mixing streams; may show small
   gap or slow settling on ar2_506 / mix_d12 / trap_517_d3.
2. Scored on Obj = Loss + nu_bit * WriteBits at the same nu_bit, Form (1) loses severely on
   Astra's sharp_514_t8 (~4.06x excess loss at 6 bits, Obj ~1052 vs ~660), and trails Form (2)
   and noisy_rnn on skewed mixing streams.
3. Form (2) exact stationary 516 DC never rises at any step (asserted), recovers the exact
   1-register optimum on sharp_514_t8, beats Form (1) on Obj on every stream, and matches or
   beats plain noisy_rnn on Obj. On trap_517_d3 (nu_bit = 2 ln 2), nearZero start will trap
   at Astra's exact local rest (x=1, y=80/9, Obj ~15.02) while fromF1/highSkew escape to the
   global optimum (Obj ~12.27, -2.75 better), testing 517 directly; fwd_516 from Form (1)
   should settle near stat_516(fromF1).

Chosen items (marked explicitly):
- 5 streams: ar2_506 (D=2, Q11=45/64, P22=16/15, noiseless obs, H=CA), mix_d6/d8 (D=6,8,
  skewed C, H=CA so all scored outcomes feed back), sharp_514_t8 (D=2, t=8), trap_517_d3 (D=3).
- One stated (rho, nu_bit) pair per stream (exact analytic nu_bit on sharp_514_t8 and trap_517_d3;
  on ar2_506 and mix_d6..12, fixed rho and fixed nu_bit chosen in nontrivial middle regime).
- Internal log-barrier path mu in [1e-1..1e-8] for exact convex solves; active cutoff u > 1e-6.
- 5 random starts per recurrence baseline (10 on ar2_506 to expose 506's two local bests).
"""

import math
import time
import warnings
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, solve_discrete_are, eigh, null_space, LinAlgWarning
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=LinAlgWarning)


LN2 = math.log(2.0)
U_ACTIVE_CUT = 1e-6  # Consistent threshold for both 511 encoding and k_eff


def sym(M):
    return 0.5 * (M + M.T)


def spd_sqrt_inv(M, tol=1e-12):
    w, V = eigh(sym(M))
    w_clip = np.maximum(w, tol)
    M_half = (V * np.sqrt(w_clip)) @ V.T
    M_invhalf = (V / np.sqrt(w_clip)) @ V.T
    M_inv = (V / w_clip) @ V.T
    return sym(M_half), sym(M_invhalf), sym(M_inv)


def spd_pinv_half(M, tol=1e-11):
    w, V = eigh(sym(M))
    mask = w > tol
    w_pos = w[mask]
    V_pos = V[:, mask]
    L = (V_pos * np.sqrt(w_pos)) @ V_pos.T
    L_pinv = (V_pos / np.sqrt(w_pos)) @ V_pos.T
    return sym(L), sym(L_pinv), V_pos, w_pos


def pack_sym(M):
    idx = np.triu_indices(M.shape[0])
    return M[idx]


def unpack_sym(v, D):
    M = np.zeros((D, D), dtype=np.float64)
    idx = np.triu_indices(D)
    M[idx] = v
    M[(idx[1], idx[0])] = v
    return M


def grad_to_pack(G):
    G = sym(G)
    idx = np.triu_indices(G.shape[0])
    g = G[idx].copy()
    g[idx[0] != idx[1]] *= 2.0
    return g


class Stream:
    def __init__(self, name, A, Q, C, R, H, obs_mode="noisy", I_noisy=None):
        """
        obs_mode:
          - "noisy": R > 0, finite observation information I_row = C' R^{-1} C.
          - "noiseless_partial": exact noiseless obs C_exact (R_ii=0) plus optional finite I_noisy,
            using exact ker(C_exact) formula (399c66d1, no ridge!).
          - "exact_full": R = 0, rank(C) = D, exact full state observation (E = 0).
        """
        self.name = name
        self.A = np.array(A, dtype=np.float64)
        self.Q = sym(np.array(Q, dtype=np.float64))
        self.C = np.array(C, dtype=np.float64)
        self.R = sym(np.array(R, dtype=np.float64))
        self.H = np.array(H, dtype=np.float64)
        self.D = self.A.shape[0]
        self.p = self.C.shape[0]
        self.obs_mode = obs_mode

        self.X = sym(solve_discrete_lyapunov(self.A, self.Q))
        self.X_half, self.X_invhalf, self.P = spd_sqrt_inv(self.X)
        self.HH = sym(self.H.T @ self.H)
        _, self.logdet_P = np.linalg.slogdet(self.P)

        if obs_mode == "exact_full":
            self.I_row = None
            self.N_ker = np.zeros((self.D, 0))
            self.E_kf = np.zeros((self.D, self.D))
            self.J_kf = None
            self.loss_kf = 0.0
        elif obs_mode == "noiseless_partial":
            self.I_row = np.zeros((self.D, self.D)) if I_noisy is None else sym(np.array(I_noisy, dtype=np.float64))
            exact_rows = np.diag(self.R) < 1e-14
            C_ex = self.C[exact_rows]
            self.N_ker = null_space(C_ex)
            assert self.N_ker.shape[1] > 0, "noiseless_partial requires nonempty ker(C_exact)"
            # Exact Kalman covariance recursion (handles singular E_kf cleanly without inverting zero!)
            E = self.X.copy()
            for _ in range(300):
                Pp = sym(self.A @ E @ self.A.T + self.Q)
                # General Schur update for [C_ex; C_noisy] with noise R:
                # S = C Pp C' + R; E_new = Pp - Pp C' S^+ C Pp
                S = sym(self.C @ Pp @ self.C.T + self.R)
                K = Pp @ self.C.T @ np.linalg.pinv(S, rcond=1e-13)
                E_new = sym((np.eye(self.D) - K @ self.C) @ Pp)
                if np.max(np.abs(E_new - E)) < 1e-14:
                    E = E_new
                    break
                E = E_new
            self.E_kf = E
            self.J_kf = None  # Infinite precision on observed axes (never pinv of zero!)
            self.loss_kf = max(0.0, float(np.trace(self.HH @ self.E_kf)))
        else:
            self.I_row = sym(self.C.T @ np.linalg.inv(self.R) @ self.C)
            self.N_ker = None
            P_pred = sym(solve_discrete_are(self.A.T, self.C.T, self.Q, self.R))
            S_inn = sym(self.C @ P_pred @ self.C.T + self.R)
            K_g = P_pred @ self.C.T @ np.linalg.inv(S_inn)
            self.E_kf = sym((np.eye(self.D) - K_g @ self.C) @ P_pred)
            _, _, self.J_kf = spd_sqrt_inv(self.E_kf)
            self.loss_kf = max(0.0, float(np.trace(self.HH @ self.E_kf)))

        self.loss_nomem = float(np.trace(self.HH @ self.X))

    def phi_and_grad_factor(self, J):
        """Return Phi(J) = (A J^{-1} A' + Q)^{-1} and smoother gain G = J^{-1} A' Phi(J)."""
        J_inv = sym(np.linalg.inv(J))
        P_pred = sym(self.A @ J_inv @ self.A.T + self.Q)
        Phi = sym(np.linalg.inv(P_pred))
        G = J_inv @ self.A.T @ Phi
        return Phi, G, J_inv

    def pre_error_and_B(self, J):
        """Return pre-drop error covariance E and finite-part precision B(J)."""
        if self.obs_mode == "exact_full":
            return np.zeros((self.D, self.D)), None
        Phi, _, _ = self.phi_and_grad_factor(J)
        if self.obs_mode == "noiseless_partial":
            N = self.N_ker
            B0 = sym(Phi + self.I_row)
            M_ker = sym(N.T @ B0 @ N)
            E = sym(N @ np.linalg.inv(M_ker) @ N.T)
            return E, B0
        B = sym(Phi + self.I_row)
        E = sym(np.linalg.inv(B))
        return E, B

    def written_bits_formula(self, J, B_prev=None):
        """
        Exact written bits I(q; z) by 516 / 399c66d1 formula (no clipping; inf on boundary):
        - noisy: 1/(2 ln 2) [ld J - ld P + ld(B - P) - ld(B - J)]
        - noiseless_partial: 1/(2 ln 2) [ld J - ld P + ld(N'(B0 - P)N) - ld(N'(B0 - J)N)]
        - exact_full: 1/(2 ln 2) [ld J - ld P]
        """
        J = sym(J)
        s_j, ld_j = np.linalg.slogdet(J)
        if s_j <= 0:
            return float("nan")
        if self.obs_mode == "exact_full":
            return 0.5 * (ld_j - self.logdet_P) / LN2

        B = self.pre_error_and_B(J)[1] if B_prev is None else sym(B_prev)
        if self.obs_mode == "noiseless_partial":
            N = self.N_ker
            K_bp = sym(N.T @ (B - self.P) @ N)
            K_bj = sym(N.T @ (B - J) @ N)
            w_bp = eigh(K_bp, eigvals_only=True)
            w_bj = eigh(K_bj, eigvals_only=True)
            if np.min(w_bp) <= 1e-11:
                if np.max(np.abs(N.T @ (J - self.P) @ N)) <= 1e-9:
                    return 0.5 * (ld_j - self.logdet_P) / LN2
                return float("inf")
            if np.min(w_bj) <= 1e-12:
                return float("inf")
            _, ld_bp = np.linalg.slogdet(K_bp)
            _, ld_bj = np.linalg.slogdet(K_bj)
            return 0.5 * (ld_j - self.logdet_P + ld_bp - ld_bj) / LN2

        w_bp = eigh(B - self.P, eigvals_only=True)
        w_bj = eigh(B - J, eigvals_only=True)
        if np.min(w_bj) <= 1e-12:
            return float("inf")
        if np.min(w_bp) <= 1e-12:
            return float("nan")
        _, ld_bp = np.linalg.slogdet(B - self.P)
        _, ld_bj = np.linalg.slogdet(B - J)
        return 0.5 * (ld_j - self.logdet_P + ld_bp - ld_bj) / LN2

    def metrics_and_assert_511(self, J, E_prev=None, B_prev=None, assert_realization=True):
        """
        Compute exact loss, total precision rho_prec, written bits I(q; z) via 511's U,
        state bits 1/2 log2 det(X J), active numbers k_eff (using U_ACTIVE_CUT consistently
        for both k_eff and the 511 encoder), and assert:
        (1) 511 whitened realization reproduces J^{-1},
        (2) 511 written bits matches exact 516 / ker(C_exact) log-det formula.
        """
        J = sym(J)
        C_post = sym(np.linalg.inv(J))
        loss = max(0.0, float(np.trace(self.HH @ C_post)))
        rho_prec = float(np.trace(self.X @ (J - self.P)))

        sign_xj, logdet_xj = np.linalg.slogdet(self.X @ J)
        state_bits = 0.5 * logdet_xj / LN2 if sign_xj > 0 else float("nan")

        if E_prev is None:
            E, B = self.pre_error_and_B(J)
        else:
            E = sym(E_prev)
            B = B_prev
        M_pre = sym(self.X - E)
        M_post = sym(self.X - C_post)

        L, L_pinv, V_pos, w_pos = spd_pinv_half(M_pre, tol=1e-11)
        if V_pos.shape[1] == 0:
            return loss, rho_prec, 0.0, state_bits, 0, np.zeros((0, 0))

        L_sup_inv = V_pos / np.sqrt(w_pos)
        U_sup = sym(L_sup_inv.T @ M_post @ L_sup_inv)
        u_vals, Q_u = eigh(U_sup)

        assert np.min(u_vals) >= -1e-5, f"U min eig {np.min(u_vals)} < 0 on {self.name}"
        assert np.max(u_vals) <= 1.0 + 1e-5, f"U max eig {np.max(u_vals)} > 1 on {self.name}"
        u_clean = np.clip(u_vals, 0.0, 1.0)

        act = u_clean > U_ACTIVE_CUT
        k_eff = int(np.sum(act))
        if assert_realization:
            if k_eff > 0:
                u_a = u_clean[act]
                W_z = (np.sqrt(u_a)[:, None]) * (Q_u[:, act].T @ L_sup_inv.T)
                Cov_z = sym(W_z @ M_pre @ W_z.T + np.diag(1.0 - u_a))
                Cov_xz = M_pre @ W_z.T
                C_realized = sym(self.X - Cov_xz @ np.linalg.inv(Cov_z) @ Cov_xz.T)
            else:
                C_realized = self.X.copy()
            err = float(np.max(np.abs(C_realized - C_post)))
            scale = max(1.0, float(np.max(np.abs(C_post))))
            assert err < 1e-4 * scale, f"511 realization mismatch {err:.2e} (scale {scale:.2e}) on {self.name}"

        if np.any(u_vals >= 1.0 - 1e-11):
            write_bits = float("inf")
        else:
            write_bits = float(-0.5 * np.sum(np.log2(1.0 - np.maximum(u_vals, 0.0))))

        if assert_realization and math.isfinite(write_bits) and (B is not None or self.obs_mode == "exact_full"):
            wb_form = self.written_bits_formula(J, B_prev=B)
            if math.isfinite(wb_form):
                # When 1 - u ~ 1e-15 (high bits > 15), 1 - u loses float64 digits while det(B-J) stays accurate
                rel_tol = 1e-5 if wb_form < 15.0 else 1e-3
                assert abs(write_bits - wb_form) < rel_tol * max(1.0, abs(wb_form)), (
                    f"Written-bits formula mismatch on {self.name}: U={write_bits:.8f} vs form={wb_form:.8f}"
                )

        return loss, rho_prec, write_bits, state_bits, k_eff, U_sup

    def is_strictly_stationary_feasible(self, J, rho=None, tol=1e-12):
        if np.min(eigh(J - self.P, eigvals_only=True)) <= tol:
            return False
        if rho is not None and float(np.trace(self.X @ (J - self.P))) >= rho - tol:
            return False
        if self.obs_mode == "noisy":
            _, B = self.pre_error_and_B(J)
            if np.min(eigh(B - J, eigvals_only=True)) <= tol:
                return False
        elif self.obs_mode == "noiseless_partial":
            _, B0 = self.pre_error_and_B(J)
            N = self.N_ker
            if np.min(eigh(N.T @ (B0 - J) @ N, eigvals_only=True)) <= tol:
                return False
        return True

    def make_interior_start(self, kind="low", rho=None):
        """Construct strictly full-rank stationary-feasible J with P < J < B(J) (and rho if given)."""
        D = self.D
        P = self.P
        X = self.X
        if self.obs_mode == "exact_full":
            if kind == "low":
                s = 0.05 if rho is None else min(0.1, 0.25 * rho / D)
                J = sym(P + s * P)
            elif kind == "high_skew":
                w = np.array([1.0, 200.0]) if D == 2 else np.linspace(1.0, 20.0, D)
                J = sym(P + np.diag(w))
            else:
                s = 0.5 if rho is None else min(0.4, 0.5 * rho / D)
                J = sym(P + s * P)
            assert self.is_strictly_stationary_feasible(J, rho=rho), f"Bad start {kind} on {self.name}"
            return J

        if self.obs_mode == "noiseless_partial":
            N = self.N_ker
            C_proj = sym(np.eye(D) - N @ N.T)
            if kind == "low":
                # Keep small precision on observed axis (near x=1 on trap_517_d3 to test 517 trap!)
                s_obs = 0.02 if rho is None else min(0.05, 0.1 * rho / max(float(np.trace(X @ C_proj)), 1e-6))
            elif kind == "high_skew":
                s_obs = 10.0 if rho is None else min(4.0, 0.6 * rho / max(float(np.trace(X @ C_proj)), 1e-6))
            else:
                s_obs = 1.0 if rho is None else min(1.0, 0.4 * rho / max(float(np.trace(X @ C_proj)), 1e-6))
            J_base = sym(P + s_obs * C_proj)
            Phi_b, _, _ = self.phi_and_grad_factor(J_base)
            B0_b = sym(Phi_b + self.I_row)
            gap_n = sym(N.T @ (B0_b - P) @ N)
            frac = 0.25 if kind == "low" else (0.7 if kind == "high_skew" else 0.5)
            J = sym(J_base + frac * (N @ gap_n @ N.T))
            for _ in range(40):
                if self.is_strictly_stationary_feasible(J, rho=rho):
                    return J
                J = sym(0.5 * J + 0.5 * P)
            assert self.is_strictly_stationary_feasible(J, rho=rho), f"Bad start {kind} on {self.name}"
            return J

        # "noisy": convex combination P + alpha*(J_kf - P) is strictly full-rank stationary feasible!
        diff = sym(self.J_kf - P)
        tr_kf = float(np.trace(X @ diff))
        if kind == "low":
            alpha = 0.05 if rho is None else min(0.08, 0.2 * rho / max(tr_kf, 1e-9))
        elif kind == "high_skew":
            alpha = 0.75 if rho is None else min(0.75, 0.7 * rho / max(tr_kf, 1e-9))
        else:
            alpha = 0.35 if rho is None else min(0.35, 0.5 * rho / max(tr_kf, 1e-9))
        J = sym(P + alpha * diff)
        for _ in range(40):
            if self.is_strictly_stationary_feasible(J, rho=rho):
                return J
            J = sym(0.5 * J + 0.5 * P)
        assert self.is_strictly_stationary_feasible(J, rho=rho), f"Bad start {kind} on {self.name}"
        return J


def certify_508_gap(st: Stream, J, mu_last: float, rho: float):
    """
    Rigorous primal duality-gap certificate for 508 (Astra eb8799b8):
      For feasible J and PSD Gamma, Lambda, nu >= 0,
      E_kkt = -J^{-1} HH J^{-1} + Lambda - G Lambda G' - Gamma + nu X,
      loss(J) - loss*_508 <= tr(Gamma (J-P)) + tr(Lambda (B-J)) + nu*(rho - tr(X(J-P)))
                             + rho * span_0(X^{-1/2} E_kkt X^{-1/2}),
      where span_0(M) = max(0, lmax(M)) - min(0, lmin(M)).
    """
    assert st.is_strictly_stationary_feasible(J, rho=rho, tol=1e-13), f"508 solution infeasible on {st.name}"
    P = st.P
    X = st.X
    J_inv = sym(np.linalg.inv(J))
    V = sym(J_inv @ st.HH @ J_inv)
    Gamma = sym(mu_last * np.linalg.inv(J - P))
    slack_r = rho - float(np.trace(X @ (J - P)))
    nu = mu_last / slack_r

    comp = float(np.trace(Gamma @ (J - P))) + nu * slack_r
    if st.obs_mode == "exact_full":
        Lambda = np.zeros((st.D, st.D))
        E_kkt = sym(-V - Gamma + nu * X)
    elif st.obs_mode == "noisy":
        Phi, G, _ = st.phi_and_grad_factor(J)
        Mc = sym(Phi + st.I_row - J)
        Lambda = sym(mu_last * np.linalg.inv(Mc))
        comp += float(np.trace(Lambda @ Mc))
        E_kkt = sym(-V + Lambda - G @ Lambda @ G.T - Gamma + nu * X)
    else:
        Phi, G, _ = st.phi_and_grad_factor(J)
        N = st.N_ker
        Mn = sym(N.T @ (Phi + st.I_row - J) @ N)
        Lambda = sym(mu_last * (N @ np.linalg.inv(Mn) @ N.T))
        comp += float(np.trace(Lambda @ (Phi + st.I_row - J)))
        E_kkt = sym(-V + Lambda - G @ Lambda @ G.T - Gamma + nu * X)

    E_white = sym(st.X_invhalf @ E_kkt @ st.X_invhalf)
    w_e = eigh(E_white, eigvals_only=True)
    span0 = max(0.0, float(np.max(w_e))) - min(0.0, float(np.min(w_e)))
    return comp + rho * span0, nu


def minimize_barrier_bfgs(obj_grad, v0, maxiter=300, gtol=1e-10):
    """Damped BFGS with strict domain-respecting backtracking (never aborts on barrier boundary)."""
    v = v0.copy()
    m = v.size
    val, g = obj_grad(v)
    assert math.isfinite(val), "minimize_barrier_bfgs called from infeasible start"
    H = np.eye(m)
    for _ in range(maxiter):
        gnorm = float(np.max(np.abs(g)))
        if gnorm < gtol:
            break
        d = -H @ g
        gd = float(g @ d)
        if gd >= 0.0 or not math.isfinite(gd):
            H = np.eye(m)
            d = -g
            gd = float(g @ d)
        alpha = min(1.0, 1.0 / max(1.0, float(np.max(np.abs(d)))))
        accepted = False
        for _ in range(60):
            v_try = v + alpha * d
            val_try, g_try = obj_grad(v_try)
            if math.isfinite(val_try) and val_try <= val + 1e-4 * alpha * gd:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            # Retry steepest descent once if H was poorly scaled
            if not np.allclose(H, np.eye(m)):
                H = np.eye(m)
                continue
            break
        s = v_try - v
        y = g_try - g
        ys = float(y @ s)
        v, val, g = v_try, val_try, g_try
        if ys > 1e-14 * float(np.linalg.norm(y) * np.linalg.norm(s)):
            rho = 1.0 / ys
            Hy = H @ y
            H = H + (ys + float(y @ Hy)) * (rho * rho) * np.outer(s, s) - rho * (np.outer(Hy, s) + np.outer(s, Hy))
            H = 0.5 * (H + H.T)
    return v


def solve_cvx_508(st: Stream, rho: float, start_kind="low"):
    """
    Globally solve 508 stationary convex program:
      min_J  tr(H J^{-1} H')  s.t.  P <= J <= B(J),  tr(X (J - P)) <= rho.
    Returns (J_opt, certified_primal_gap, nu_508).
    """
    D = st.D
    P = st.P
    X = st.X
    HH = st.HH
    J0 = st.make_interior_start(kind=start_kind, rho=rho)
    v = pack_sym(J0)

    mu_list = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    for mu in mu_list:
        def obj_grad(v_cur):
            Jc = unpack_sym(v_cur, D)
            if np.min(eigh(Jc - P, eigvals_only=True)) <= 1e-13:
                return float("inf"), np.zeros_like(v_cur)
            slack_r = rho - float(np.trace(X @ (Jc - P)))
            if slack_r <= 1e-13:
                return float("inf"), np.zeros_like(v_cur)

            J_inv = sym(np.linalg.inv(Jc))
            val = float(np.trace(HH @ J_inv))
            grad = -sym(J_inv @ HH @ J_inv)

            _, ld_jp = np.linalg.slogdet(Jc - P)
            Jp_inv = sym(np.linalg.inv(Jc - P))
            val = val - mu * ld_jp - mu * math.log(slack_r)
            grad = grad - mu * Jp_inv + (mu / slack_r) * X

            if st.obs_mode == "noisy":
                Phi, G, _ = st.phi_and_grad_factor(Jc)
                Mc = sym(Phi + st.I_row - Jc)
                if np.min(eigh(Mc, eigvals_only=True)) <= 1e-13:
                    return float("inf"), np.zeros_like(v_cur)
                _, ld_c = np.linalg.slogdet(Mc)
                Mc_inv = sym(np.linalg.inv(Mc))
                val -= mu * ld_c
                grad = grad + mu * Mc_inv - mu * sym(G @ Mc_inv @ G.T)
            elif st.obs_mode == "noiseless_partial":
                Phi, G, _ = st.phi_and_grad_factor(Jc)
                N = st.N_ker
                Mn = sym(N.T @ (Phi + st.I_row - Jc) @ N)
                if np.min(eigh(Mn, eigvals_only=True)) <= 1e-13:
                    return float("inf"), np.zeros_like(v_cur)
                _, ld_n = np.linalg.slogdet(Mn)
                Wn = sym(N @ np.linalg.inv(Mn) @ N.T)
                val -= mu * ld_n
                grad = grad + mu * Wn - mu * sym(G @ Wn @ G.T)

            return val, grad_to_pack(grad)

        v = minimize_barrier_bfgs(obj_grad, v, maxiter=400, gtol=1e-9)

    J_opt = unpack_sym(v, D)
    cert_gap, nu_508 = certify_508_gap(st, J_opt, mu_list[-1], rho)
    return J_opt, cert_gap, nu_508


def solve_1step_convex(st: Stream, B_fixed, L_fut, rho: float, J_init, bit_mode=None, nu_bit=0.0, J_lin=None, mu_list=None):
    """
    Zero-rate 1-step convex subproblem at FIXED ceiling B_fixed and carried net future worth L_fut.
    Asserts strict feasibility at start and finish (never 1e30 fallback!).
    """
    D = st.D
    P = st.P
    X = st.X
    HH = st.HH
    if mu_list is None:
        mu_list = [1e-2, 1e-4, 1e-6, 1e-7]

    def is_feas(Jc, tol=1e-9):
        if np.min(eigh(Jc - P, eigvals_only=True)) <= tol:
            return False
        if bit_mode is None and float(np.trace(X @ (Jc - P))) >= rho - tol:
            return False
        if st.obs_mode == "noisy":
            if np.min(eigh(B_fixed - Jc, eigvals_only=True)) <= tol:
                return False
        elif st.obs_mode == "noiseless_partial":
            N = st.N_ker
            if np.min(eigh(N.T @ (B_fixed - Jc) @ N, eigvals_only=True)) <= tol:
                return False
        return True

    J0 = None
    if is_feas(J_init):
        J0 = J_init.copy()
    else:
        if st.obs_mode == "exact_full":
            anchor = sym(P + (0.25 * rho / D if bit_mode is None else 0.25) * P)
        elif st.obs_mode == "noiseless_partial":
            N = st.N_ker
            C_proj = sym(np.eye(D) - N @ N.T)
            gap_n = sym(N.T @ (B_fixed - P) @ N)
            w_g = np.min(eigh(gap_n, eigvals_only=True))
            gn_full = sym(N @ gap_n @ N.T)
            s_obs = 0.2 if bit_mode is not None else min(0.2, 0.2 * rho / max(float(np.trace(X @ C_proj)), 1e-6))
            f_n = 0.5 if bit_mode is not None else min(0.5, 0.4 * rho / max(float(np.trace(X @ gn_full)), 1e-6))
            anchor = sym(P + s_obs * C_proj + (f_n * gn_full if w_g > 1e-9 else 0.0))
        else:
            diff = sym(B_fixed - P)
            a = 0.5 if bit_mode is not None else min(0.5, 0.5 * rho / max(float(np.trace(X @ diff)), 1e-9))
            anchor = sym(P + a * diff)
        for mix in [0.8, 0.5, 0.2, 0.0]:
            cand = sym(mix * J_init + (1.0 - mix) * anchor)
            if is_feas(cand):
                J0 = cand
                break
        if J0 is None:
            J0 = anchor
    assert is_feas(J0, tol=1e-12), f"solve_1step_convex could not find strictly interior start on {st.name}"

    J_lin_inv = sym(np.linalg.inv(J_lin)) if bit_mode == "dc" else None
    v = pack_sym(J0)

    for mu in mu_list:
        def obj_grad(v_cur):
            Jc = unpack_sym(v_cur, D)
            if np.min(eigh(Jc - P, eigvals_only=True)) <= 1e-13:
                return float("inf"), np.zeros_like(v_cur)

            J_inv = sym(np.linalg.inv(Jc))
            val = float(np.trace(HH @ J_inv)) - float(np.trace(L_fut @ Jc))
            grad = -sym(J_inv @ HH @ J_inv) - L_fut

            _, ld_jp = np.linalg.slogdet(Jc - P)
            Jp_inv = sym(np.linalg.inv(Jc - P))
            val -= mu * ld_jp
            grad = grad - mu * Jp_inv

            if st.obs_mode == "noisy":
                Mc = sym(B_fixed - Jc)
                if np.min(eigh(Mc, eigvals_only=True)) <= 1e-13:
                    return float("inf"), np.zeros_like(v_cur)
                _, ld_c = np.linalg.slogdet(Mc)
                Mc_inv = sym(np.linalg.inv(Mc))
                c_wt = (0.5 * nu_bit / LN2) if bit_mode == "dc" else mu
                val -= c_wt * ld_c
                grad = grad + c_wt * Mc_inv
            elif st.obs_mode == "noiseless_partial":
                N = st.N_ker
                Mn = sym(N.T @ (B_fixed - Jc) @ N)
                if np.min(eigh(Mn, eigvals_only=True)) <= 1e-13:
                    return float("inf"), np.zeros_like(v_cur)
                _, ld_n = np.linalg.slogdet(Mn)
                Wn = sym(N @ np.linalg.inv(Mn) @ N.T)
                c_wt = (0.5 * nu_bit / LN2) if bit_mode == "dc" else mu
                val -= c_wt * ld_n
                grad = grad + c_wt * Wn

            if bit_mode is None:
                slack_r = rho - float(np.trace(X @ (Jc - P)))
                if slack_r <= 1e-13:
                    return float("inf"), np.zeros_like(v_cur)
                val -= mu * math.log(slack_r)
                grad = grad + (mu / slack_r) * X
            elif bit_mode == "dc":
                wt = 0.5 * nu_bit / LN2
                val += wt * float(np.trace(J_lin_inv @ Jc))
                grad = grad + wt * J_lin_inv

            return val, grad_to_pack(grad)

        v = minimize_barrier_bfgs(obj_grad, v, maxiter=150, gtol=1e-8)

    J_opt = unpack_sym(v, D)
    assert is_feas(J_opt, tol=1e-13), f"solve_1step_convex final infeasible on {st.name}"
    mu_last = mu_list[-1]
    if st.obs_mode == "exact_full":
        Lambda_opt = np.zeros((D, D))
    elif st.obs_mode == "noisy":
        if bit_mode == "dc":
            wt = 0.5 * nu_bit / LN2
            Lambda_opt = sym(wt * (np.linalg.inv(B_fixed - J_opt) - np.linalg.inv(B_fixed - P)))
        else:
            Lambda_opt = sym(mu_last * np.linalg.inv(B_fixed - J_opt))
    else:
        N = st.N_ker
        if bit_mode == "dc":
            wt = 0.5 * nu_bit / LN2
            Mn_j = sym(N.T @ (B_fixed - J_opt) @ N)
            Mn_p = sym(N.T @ (B_fixed - P) @ N)
            Lambda_opt = sym(wt * (N @ (np.linalg.inv(Mn_j) - np.linalg.inv(Mn_p)) @ N.T))
        else:
            Mn_j = sym(N.T @ (B_fixed - J_opt) @ N)
            Lambda_opt = sym(mu_last * (N @ np.linalg.inv(Mn_j) @ N.T))
    return J_opt, Lambda_opt


def run_fwd_513(st: Stream, rho: float, steps=30):
    """
    Form (1) one-row-at-a-time forward rule of 513 (zero rate, zero replay),
    explicitly initialized from a strictly full-rank stationary-feasible J_0 in (P, B(J_0)).
    """
    J = st.make_interior_start(kind="low", rho=rho)
    J_prev = J.copy()
    Lambda = np.zeros((st.D, st.D))
    hist_loss = []
    hist_dJ = []
    for t in range(steps):
        if st.obs_mode == "exact_full":
            B_fixed = None
            L_fut = np.zeros((st.D, st.D))
        else:
            Phi, G, _ = st.phi_and_grad_factor(J)
            B_fixed = sym(Phi + st.I_row)
            L_fut = sym(G @ Lambda @ G.T)
        mu_l = [1e-2, 1e-4, 1e-6] if t == 0 else [1e-6]
        J_new, Lambda_new = solve_1step_convex(st, B_fixed, L_fut, rho, J, bit_mode=None, mu_list=mu_l)
        dJ = float(np.linalg.norm(J_new - J, "fro") / max(1.0, np.linalg.norm(J, "fro")))
        J_prev, J, Lambda = J, J_new, Lambda_new
        hist_loss.append(max(0.0, float(np.trace(st.HH @ np.linalg.inv(J)))))
        hist_dJ.append(dJ)
        if t >= 5 and dJ < 1e-6:
            break
    return J, J_prev, Lambda, hist_loss, hist_dJ


def solve_stat_516_step(st: Stream, J_k, nu_bit: float, mu_list=None):
    """
    One exact stationary 516 DC majorization step from J_k (J_prev = J):
      min_{P <= J < B(J)}  tr(H' H J^{-1}) + nu/(2 ln 2) [ tr(C_lin J) - ld_ceil(B(J) - J) ]
    where C_lin = J_k^{-1} + G_k Z_k G_k' is the exact tangent of concave ld J + ld_ceil(B(J) - P).
    """
    D = st.D
    P = st.P
    HH = st.HH
    wt = 0.5 * nu_bit / LN2
    if mu_list is None:
        mu_list = [1e-3, 1e-5, 1e-7, 1e-8]

    assert st.is_strictly_stationary_feasible(J_k, tol=1e-13), f"516 step start infeasible on {st.name}"
    J_k_inv = sym(np.linalg.inv(J_k))
    if st.obs_mode == "exact_full":
        C_lin = J_k_inv
    elif st.obs_mode == "noisy":
        Phi_k, G_k, _ = st.phi_and_grad_factor(J_k)
        B_k = sym(Phi_k + st.I_row)
        Z_k = sym(np.linalg.inv(B_k - P))
        C_lin = sym(J_k_inv + G_k @ Z_k @ G_k.T)
    else:
        Phi_k, G_k, _ = st.phi_and_grad_factor(J_k)
        N = st.N_ker
        Kn = sym(N.T @ (Phi_k + st.I_row - P) @ N)
        Zn = sym(N @ np.linalg.inv(Kn) @ N.T)
        C_lin = sym(J_k_inv + G_k @ Zn @ G_k.T)

    v = pack_sym(J_k)
    for mu in mu_list:
        def obj_grad(v_cur):
            Jc = unpack_sym(v_cur, D)
            if np.min(eigh(Jc - P, eigvals_only=True)) <= 1e-13:
                return float("inf"), np.zeros_like(v_cur)

            J_inv = sym(np.linalg.inv(Jc))
            val = float(np.trace(HH @ J_inv)) + wt * float(np.trace(C_lin @ Jc))
            grad = -sym(J_inv @ HH @ J_inv) + wt * C_lin

            _, ld_jp = np.linalg.slogdet(Jc - P)
            Jp_inv = sym(np.linalg.inv(Jc - P))
            val -= mu * ld_jp
            grad = grad - mu * Jp_inv

            if st.obs_mode == "noisy":
                Phi, G, _ = st.phi_and_grad_factor(Jc)
                Mc = sym(Phi + st.I_row - Jc)
                if np.min(eigh(Mc, eigvals_only=True)) <= 1e-13:
                    return float("inf"), np.zeros_like(v_cur)
                _, ld_c = np.linalg.slogdet(Mc)
                Mc_inv = sym(np.linalg.inv(Mc))
                val -= wt * ld_c
                grad = grad + wt * (Mc_inv - sym(G @ Mc_inv @ G.T))
            elif st.obs_mode == "noiseless_partial":
                Phi, G, _ = st.phi_and_grad_factor(Jc)
                N = st.N_ker
                Mn = sym(N.T @ (Phi + st.I_row - Jc) @ N)
                if np.min(eigh(Mn, eigvals_only=True)) <= 1e-13:
                    return float("inf"), np.zeros_like(v_cur)
                _, ld_n = np.linalg.slogdet(Mn)
                Wn = sym(N @ np.linalg.inv(Mn) @ N.T)
                val -= wt * ld_n
                grad = grad + wt * (Wn - sym(G @ Wn @ G.T))

            return val, grad_to_pack(grad)

        v = minimize_barrier_bfgs(obj_grad, v, maxiter=150, gtol=1e-8)

    J_opt = unpack_sym(v, D)
    assert st.is_strictly_stationary_feasible(J_opt, tol=1e-13), f"516 step final infeasible on {st.name}"
    return J_opt


def run_stat_516(st: Stream, J_start, nu_bit: float, steps=35, check_assert=True):
    """Run exact stationary 516 DC steps from J_start; assert stationary Loss + nu*WriteBits never rises."""
    J = J_start.copy()
    loss0 = max(0.0, float(np.trace(st.HH @ np.linalg.inv(J))))
    wb0 = st.written_bits_formula(J)
    obj_prev = loss0 + nu_bit * wb0
    max_rise = -1e9
    mu_l = [1e-3, 1e-5, 1e-7, 1e-8]

    n_done = 0
    for it in range(steps):
        mu_step = [1e-3, 1e-5, 1e-7] if it == 0 else [1e-4, 1e-6, 1e-7]
        J_new = solve_stat_516_step(st, J, nu_bit, mu_list=mu_step)
        loss_new = max(0.0, float(np.trace(st.HH @ np.linalg.inv(J_new))))
        wb_new = st.written_bits_formula(J_new)
        obj_new = loss_new + nu_bit * wb_new
        rise = obj_new - obj_prev
        if rise > max_rise:
            max_rise = rise
        if check_assert:
            tol = 1e-5 * max(1.0, abs(obj_prev))
            assert rise <= tol, (
                f"516 stationary DC rose on {st.name} iter {it}: {obj_prev:.8f} -> {obj_new:.8f} (rise={rise:.2e})"
            )
        dJ = float(np.linalg.norm(J_new - J, "fro") / max(1.0, np.linalg.norm(J, "fro")))
        J = J_new
        obj_prev = obj_new
        n_done = it + 1
        if dJ < 1e-6:
            break

    loss_f, rho_f, wb_f, sb_f, k_f, _ = st.metrics_and_assert_511(J, assert_realization=check_assert)
    return J, loss_f, rho_f, wb_f, sb_f, k_f, obj_prev, max_rise, n_done


def run_fwd_516(st: Stream, J_start, nu_bit: float, steps=30):
    """Form (2) one-row-at-a-time forward rule (fixed B_t = Phi(J_{t-1}) + row, carried Lambda_bit)."""
    J = J_start.copy()
    J_prev = J.copy()
    if st.obs_mode == "exact_full":
        Lambda = np.zeros((st.D, st.D))
    else:
        Phi0, _, _ = st.phi_and_grad_factor(J)
        B0 = sym(Phi0 + st.I_row)
        wt = 0.5 * nu_bit / LN2
        if st.obs_mode == "noisy":
            Lambda = sym(wt * (np.linalg.inv(B0 - J) - np.linalg.inv(B0 - st.P)))
        else:
            N = st.N_ker
            Lambda = sym(wt * (N @ (np.linalg.inv(N.T @ (B0 - J) @ N) - np.linalg.inv(N.T @ (B0 - st.P) @ N)) @ N.T))

    hist_dJ = []
    for t in range(steps):
        if st.obs_mode == "exact_full":
            B_fixed = None
            L_fut = np.zeros((st.D, st.D))
        else:
            Phi, G, _ = st.phi_and_grad_factor(J)
            B_fixed = sym(Phi + st.I_row)
            L_fut = sym(G @ Lambda @ G.T)
        J_new, Lambda_new = solve_1step_convex(
            st, B_fixed, L_fut, rho=1e9, J_init=J, bit_mode="dc", nu_bit=nu_bit, J_lin=J,
            mu_list=[1e-4, 1e-6] if t == 0 else [1e-6]
        )
        dJ = float(np.linalg.norm(J_new - J, "fro") / max(1.0, np.linalg.norm(J, "fro")))
        J_prev, J, Lambda = J, J_new, Lambda_new
        hist_dJ.append(dJ)
        if t >= 5 and dJ < 1e-6:
            break

    E_p, B_p = st.pre_error_and_B(J_prev)
    loss_f, rho_f, wb_f, sb_f, k_f, _ = st.metrics_and_assert_511(J, E_prev=E_p, B_prev=B_p, assert_realization=True)
    obj_f = loss_f + nu_bit * wb_f
    stat_ok = st.is_strictly_stationary_feasible(J, tol=1e-12)
    return J, loss_f, rho_f, wb_f, sb_f, k_f, obj_f, hist_dJ[-1], len(hist_dJ), stat_ok


def eval_recurrence_and_grad(st: Stream, Am, Bm, noisy=True, nu_bit=0.0):
    """
    Exact stationary covariance and EXACT analytical adjoint-Lyapunov gradient of
      Obj = Loss + nu_bit * WriteBits   (for noisy=True)
      Obj = Loss                        (for noisy=False, exact K-number ref)
    for plain linear recurrence m_t = Am m_{t-1} + Bm y_t + eta_t.
    """
    D = st.D
    K = Am.shape[0]
    if np.max(np.abs(np.linalg.eigvals(Am))) >= 0.998:
        return 1e12, np.zeros_like(Am), np.zeros_like(Bm), (1e12, 0.0, 0.0, 0.0, K, False)

    F_j = np.zeros((D + K, D + K))
    F_j[:D, :D] = st.A
    F_j[D:, :D] = Bm @ st.C @ st.A
    F_j[D:, D:] = Am

    CQC_R = sym(st.C @ st.Q @ st.C.T + st.R)
    Q_j = np.zeros((D + K, D + K))
    Q_j[:D, :D] = st.Q
    Q_j[:D, D:] = st.Q @ st.C.T @ Bm.T
    Q_j[D:, :D] = Bm @ st.C @ st.Q
    noise_m = np.eye(K) if noisy else np.zeros((K, K))
    Q_j[D:, D:] = Bm @ CQC_R @ Bm.T + noise_m
    Q_j = sym(Q_j)

    try:
        S_j = sym(solve_discrete_lyapunov(F_j, Q_j))
    except Exception:
        return 1e12, np.zeros_like(Am), np.zeros_like(Bm), (1e12, 0.0, 0.0, 0.0, K, False)

    S_xx = sym(S_j[:D, :D])
    S_xm = S_j[:D, D:]
    S_mm = sym(S_j[D:, D:])

    w_m = eigh(S_mm, eigvals_only=True)
    if np.min(w_m) <= 1e-12:
        if not noisy:
            S_mm_inv = np.linalg.pinv(S_mm, rcond=1e-11)
        else:
            return 1e12, np.zeros_like(Am), np.zeros_like(Bm), (1e12, 0.0, 0.0, 0.0, K, False)
    else:
        S_mm_inv = sym(np.linalg.inv(S_mm))

    W = S_xm @ S_mm_inv  # D x K
    C_post = sym(S_xx - W @ S_xm.T)
    loss = max(0.0, float(np.trace(st.HH @ C_post)))

    w_c = eigh(C_post, eigvals_only=True)
    if np.min(w_c) <= 1e-12:
        rho_prec = float("inf")
        state_bits = float("inf")
    else:
        J = sym(np.linalg.inv(C_post))
        rho_prec = float(np.trace(st.X @ (J - st.P)))
        _, ld_xj = np.linalg.slogdet(st.X @ J)
        state_bits = 0.5 * ld_xj / LN2

    if noisy:
        sign_m, ld_m = np.linalg.slogdet(S_mm)
        if sign_m <= 0:
            return 1e12, np.zeros_like(Am), np.zeros_like(Bm), (1e12, 0.0, 0.0, 0.0, K, False)
        write_bits = 0.5 * ld_m / LN2
        obj = loss + nu_bit * write_bits
    else:
        write_bits = float("inf")
        obj = loss

    # Exact analytical gradient via adjoint discrete Lyapunov equation P_j = F_j' P_j F_j + G_S
    HH_W = st.HH @ W
    G_S = np.zeros((D + K, D + K))
    G_S[:D, :D] = st.HH
    G_S[:D, D:] = -HH_W
    G_S[D:, :D] = -HH_W.T
    G_mm = sym(W.T @ HH_W)
    if noisy and nu_bit != 0.0:
        G_mm = sym(G_mm + (0.5 * nu_bit / LN2) * S_mm_inv)
    G_S[D:, D:] = G_mm

    try:
        P_j = sym(solve_discrete_lyapunov(F_j.T, G_S))
    except Exception:
        return 1e12, np.zeros_like(Am), np.zeros_like(Bm), (1e12, 0.0, 0.0, 0.0, K, False)

    M_F = 2.0 * (P_j @ F_j @ S_j)
    g_Am = M_F[D:, D:]
    g_Bm = (
        M_F[D:, :D] @ (st.C @ st.A).T
        + 2.0 * P_j[D:, :D] @ st.Q @ st.C.T
        + 2.0 * P_j[D:, D:] @ Bm @ CQC_R
    )
    return obj, g_Am, g_Bm, (loss, rho_prec, write_bits, state_bits, K, True)


def assert_recurrence_grad(st: Stream):
    """Verify analytical adjoint-Lyapunov gradient against central finite differences."""
    rng = np.random.default_rng(777)
    K = 2
    Am = rng.normal(0.0, 0.2, size=(K, K))
    Bm = rng.normal(0.0, 0.3, size=(K, st.p))
    obj0, g_Am, g_Bm, info = eval_recurrence_and_grad(st, Am, Bm, noisy=True, nu_bit=1.7)
    assert info[5], "Grad check point infeasible"
    eps = 1e-6
    max_rel = 0.0
    for name, M, gM in [("Am", Am, g_Am), ("Bm", Bm, g_Bm)]:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                M_p = M.copy(); M_p[i, j] += eps
                M_m = M.copy(); M_m[i, j] -= eps
                op = eval_recurrence_and_grad(st, M_p if name == "Am" else Am, Bm if name == "Am" else M_p, noisy=True, nu_bit=1.7)[0]
                om = eval_recurrence_and_grad(st, M_m if name == "Am" else Am, Bm if name == "Am" else M_m, noisy=True, nu_bit=1.7)[0]
                fd = (op - om) / (2.0 * eps)
                rel = abs(fd - gM[i, j]) / max(1.0, abs(fd), abs(gM[i, j]))
                max_rel = max(max_rel, rel)
    assert max_rel < 1e-6, f"Recurrence analytical gradient error {max_rel:.2e}!"


def fit_recurrence_exact_grad(st: Stream, K: int, noisy=True, nu_bit=0.0, n_starts=5, seed=0):
    """
    Fit plain linear recurrence directly on Obj = Loss + nu_bit * WriteBits (or Loss for exact_K)
    using exact analytical adjoint-Lyapunov gradients from n_starts random starts.
    Returns (best_tuple, worst_tuple, n_converged_ok).
    """
    rng = np.random.default_rng(seed)
    p = st.p
    y_std = np.sqrt(np.maximum(np.diag(st.C @ st.X @ st.C.T + st.R), 1e-9))

    def unpack(theta):
        Am = theta[:K * K].reshape(K, K)
        Bm_n = theta[K * K:].reshape(K, p)
        return Am, Bm_n / y_std[None, :]

    def obj_and_grad(theta):
        Am, Bm = unpack(theta)
        obj, g_Am, g_Bm, info = eval_recurrence_and_grad(st, Am, Bm, noisy=noisy, nu_bit=nu_bit)
        if not info[5]:
            return 1e12, np.zeros_like(theta)
        g_Bm_n = g_Bm / y_std[None, :]
        return obj, np.concatenate([g_Am.ravel(), g_Bm_n.ravel()])

    valid = []
    for s in range(n_starts):
        Am0 = rng.normal(0.0, 0.35 / max(1, K), size=(K, K))
        sr = np.max(np.abs(np.linalg.eigvals(Am0)))
        if sr > 0.85:
            Am0 *= 0.85 / sr
        if st.name == "ar2_506" and K == 1 and s < 2:
            Am0 = np.array([[0.5 if s == 0 else -0.7]])
        Bm0_n = rng.normal(0.0, 0.8, size=(K, p))
        th0 = np.concatenate([Am0.ravel(), Bm0_n.ravel()])
        res = minimize(obj_and_grad, th0, method="L-BFGS-B", jac=True,
                       options={"maxiter": 250, "ftol": 1e-13, "gtol": 1e-9})
        Am, Bm = unpack(res.x)
        obj, _, _, info = eval_recurrence_and_grad(st, Am, Bm, noisy=noisy, nu_bit=nu_bit)
        if info[5]:
            valid.append((obj, *info))

    assert len(valid) > 0, f"No feasible recurrence solution found on {st.name} K={K}"
    valid.sort(key=lambda x: x[0])
    return valid[0], valid[-1], len(valid)


def make_random_mixing_stream(name, D, seed):
    """Random stable mixing stream with H = C A (predict next row: all scored outcomes fed back!)."""
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.normal(size=(D, D)))
    B_blk = np.zeros((D, D))
    i = 0
    while i < D:
        if i + 1 < D and rng.random() < 0.6:
            r = rng.uniform(0.55, 0.90)
            ang = rng.uniform(0.2, 1.2)
            B_blk[i:i + 2, i:i + 2] = r * np.array([[math.cos(ang), -math.sin(ang)],
                                                    [math.sin(ang),  math.cos(ang)]])
            i += 2
        else:
            B_blk[i, i] = rng.uniform(0.4, 0.92)
            i += 1
    A = U @ B_blk @ U.T
    F_q = rng.normal(size=(D, D))
    Q = sym(0.2 * (F_q @ F_q.T) / D + 0.1 * np.eye(D))
    # Skewed observation loadings across 3 rows, H = C A so every scored target is the next row!
    C_raw = rng.normal(size=(3, D)) / math.sqrt(D)
    C = np.diag([3.0, 1.0, 0.3]) @ C_raw
    R = 0.5 * np.eye(3)
    H = C @ A
    return Stream(name, A, Q, C, R, H, obs_mode="noisy")


def main():
    t0 = time.time()
    streams = []

    # 1. Astra's AR(2) (506/399c66d1): y' = y/8 + y_/2 + e, Var(e) = 45/64 => Var(y) = 1, P_22 = 16/15, H = C A
    A_ar2 = np.array([[1 / 8, 1 / 2], [1.0, 0.0]])
    Q_ar2 = np.array([[45 / 64, 0.0], [0.0, 0.0]])
    C_ar2 = np.array([[1.0, 0.0]])
    R_ar2 = np.array([[0.0]])
    H_ar2 = C_ar2 @ A_ar2
    st_ar2 = Stream("ar2_506", A_ar2, Q_ar2, C_ar2, R_ar2, H_ar2, obs_mode="noiseless_partial")
    assert abs(st_ar2.P[1, 1] - 16.0 / 15.0) < 1e-12
    assert abs(st_ar2.loss_nomem - 19.0 / 64.0) < 1e-12
    assert abs(st_ar2.loss_kf) < 1e-12
    streams.append((st_ar2, 2.0, 0.04))

    # 2-3. Random mixing streams D = 6, 8 (H = C A, all scored outcomes fed back!)
    st_d6 = make_random_mixing_stream("mix_d6", 6, seed=101)
    assert_recurrence_grad(st_d6)  # Verify exact analytical adjoint-Lyapunov gradient once
    streams.append((st_d6, 4.0, 0.15))
    streams.append((make_random_mixing_stream("mix_d8", 8, seed=202), 5.0, 0.15))

    # 5. Astra's matched stationary break (514/988e38d1): t = 8, exact full sight, H = C A
    t_val = 8.0
    a2 = 1.0 - t_val ** (-6)
    a = math.sqrt(a2)
    A_sh = a * np.eye(2)
    Q_sh = (1.0 - a2) * np.eye(2)
    C_sh = np.diag([t_val ** 3, t_val])
    R_sh = np.zeros((2, 2))
    H_sh = C_sh @ A_sh
    rho_sh = t_val ** 3 + t_val - 2.0
    nu_sh = 2.0 * LN2 * a2 * (t_val ** 2)  # Exact multiplier where 1-reg optimum sits at 6.000 bits!
    streams.append((Stream("sharp_514_t8", A_sh, Q_sh, C_sh, R_sh, H_sh, obs_mode="exact_full"), rho_sh, nu_sh))

    # 6. Astra's stationary tied-precision 517 trap (8ab50b17): exact U_t, noisy U_{t-1} (+9), noisy U_{t-2} (+80), H = C_noisy A
    A_tr = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    Q_tr = np.diag([1.0, 0.0, 0.0])
    C_tr = np.diag([1.0, math.sqrt(0.1), math.sqrt(80.0)])
    R_tr = np.diag([0.0, 0.1 / 9.0, 1.0])
    I_tr = np.diag([0.0, 9.0, 80.0])
    H_tr = C_tr @ A_tr  # Predict next report: row 0 zero (fresh U_{t+1}), row 1 sqrt(.1) U_t, row 2 sqrt(80) U_{t-1}!
    st_tr = Stream("trap_517_d3", A_tr, Q_tr, C_tr, R_tr, H_tr, obs_mode="noiseless_partial", I_noisy=I_tr)
    streams.append((st_tr, 60.0, 2.0 * LN2))

    hdr = (
        f"{'Stream':12s} | {'Method':20s} | {'Obj(L+nuB)':10s} | {'Loss':10s} | "
        f"{'ExcessKF':9s} | {'RhoPrec':8s} | {'WriteBits':9s} | {'StateBits':9s} | {'k':2s}"
    )
    print("=" * len(hdr))
    print(hdr)
    print("=" * len(hdr))

    for st, rho, nu_bit in streams:
        ts = time.time()
        kf_rho = float("inf") if st.obs_mode != "noisy" else float(np.trace(st.X @ (st.J_kf - st.P)))
        kf_sb = float("inf") if st.obs_mode != "noisy" else 0.5 * np.linalg.slogdet(st.X @ st.J_kf)[1] / LN2
        print(f"{st.name:12s} | {'kalman (ref)':20s} | {'inf':>10s} | {st.loss_kf:10.5f} | {0.0:9.5f} | {kf_rho:8.2f} | {'inf':>9s} | {kf_sb:9.3f} | {st.D:2d}")
        print(f"{st.name:12s} | {'no_mem (ref)':20s} | {st.loss_nomem:10.5f} | {st.loss_nomem:10.5f} | {st.loss_nomem - st.loss_kf:9.5f} | {0.0:8.2f} | {0.0:9.3f} | {0.0:9.3f} | {0:2d}")

        # Form (1): Exact 508 convex optimum with rigorous duality-gap certificate
        J_cvx, cert_gap, nu_508 = solve_cvx_508(st, rho, start_kind="low")
        l1, rp1, wb1, sb1, k1, _ = st.metrics_and_assert_511(J_cvx, assert_realization=True)
        assert cert_gap <= 1e-3 * max(1.0, l1), f"508 cert gap too large {cert_gap:.2e} on {st.name}"
        obj1 = l1 + nu_bit * wb1
        print(f"{st.name:12s} | {'cvx_508 (Form 1)':20s} | {obj1:10.5f} | {l1:10.5f} | {l1 - st.loss_kf:9.5f} | {rp1:8.2f} | {wb1:9.3f} | {sb1:9.3f} | {k1:2d}  [certGap={cert_gap:.1e}]")

        # Form (1): One-row-at-a-time forward rule (513) from strictly full-rank feasible start
        J_fwd, J_fwd_prev, _, h_loss, h_dJ = run_fwd_513(st, rho, steps=30)
        Ef_p, Bf_p = st.pre_error_and_B(J_fwd_prev)
        lf, rpf, wbf, sbf, kf, _ = st.metrics_and_assert_511(J_fwd, E_prev=Ef_p, B_prev=Bf_p, assert_realization=True)
        objf = lf + nu_bit * wbf
        fwd_stat_ok = st.is_strictly_stationary_feasible(J_fwd, tol=1e-12)
        tag_f = f"fwd_513({'ok' if h_dJ[-1] < 1e-4 else 'osc'})"
        print(f"{st.name:12s} | {tag_f:20s} | {objf:10.5f} | {lf:10.5f} | {lf - st.loss_kf:9.5f} | {rpf:8.2f} | {wbf:9.3f} | {sbf:9.3f} | {kf:2d}  [dL={lf - l1:+.2e},dJ={h_dJ[-1]:.1e},stat={fwd_stat_ok}]")

        # Form (2): Exact stationary 516 DC at nu_bit from 3 starts (end of Form 1 cvx_508, nearZero, highSkew)
        s_a = run_stat_516(st, J_cvx, nu_bit, steps=35, check_assert=True)
        s_b = run_stat_516(st, st.make_interior_start("low"), nu_bit, steps=35, check_assert=True)
        s_c = run_stat_516(st, st.make_interior_start("high_skew"), nu_bit, steps=35, check_assert=True)
        for label, s_r in [("stat_516(fromCvx1)", s_a), ("stat_516(nearZero)", s_b), ("stat_516(highSkew)", s_c)]:
            _, ls, rps, wbs, sbs, ks, objs, mr, nd = s_r
            print(f"{st.name:12s} | {label:20s} | {objs:10.5f} | {ls:10.5f} | {ls - st.loss_kf:9.5f} | {rps:8.2f} | {wbs:9.3f} | {sbs:9.3f} | {ks:2d}  [maxR={mr:+.1e},it={nd}]")

        # Form (2): One-row-at-a-time forward rule (fwd_516) at same nu_bit, started from J_cvx
        f2 = run_fwd_516(st, J_cvx, nu_bit, steps=30)
        _, lf2, rpf2, wbf2, sbf2, kf2, objf2, dj2, it2, st2 = f2
        tag_f2 = f"fwd_516({'ok' if dj2 < 1e-4 else 'osc'})"
        print(f"{st.name:12s} | {tag_f2:20s} | {objf2:10.5f} | {lf2:10.5f} | {lf2 - st.loss_kf:9.5f} | {rpf2:8.2f} | {wbf2:9.3f} | {sbf2:9.3f} | {kf2:2d}  [dObj={objf2 - s_a[6]:+.2e},dJ={dj2:.1e},stat={st2}]")

        # Exact K-number deterministic references (inf write bits, exact analytical grad)
        n_st_ex = 10 if st.name == "ar2_506" else 5
        for K_ex in [1, 2]:
            if K_ex >= st.D:
                continue
            best_ex, worst_ex, n_ok = fit_recurrence_exact_grad(st, K_ex, noisy=False, nu_bit=0.0, n_starts=n_st_ex, seed=10 + K_ex)
            print(f"{st.name:12s} | {f'exact_K{K_ex} (ref)':20s} | {'inf':>10s} | {best_ex[1]:10.5f} | {best_ex[1] - st.loss_kf:9.5f} | {best_ex[2]:8.2f} | {'inf':>9s} | {best_ex[4]:9.3f} | {K_ex:2d}  [worstL={worst_ex[1]:.5f}]")

        # Plain noisy linear recurrence trained DIRECTLY on Obj = Loss + nu_bit * WriteBits (exact analytical grad!)
        K_list = sorted(set([1, min(max(k1, 2), 3)] + ([st.D] if st.D <= 6 else [6])))
        for K_rn in K_list:
            best_r, worst_r, n_ok = fit_recurrence_exact_grad(st, K_rn, noisy=True, nu_bit=nu_bit, n_starts=5, seed=50 + K_rn)
            print(f"{st.name:12s} | {f'noisy_K{K_rn} (sameObj)':20s} | {best_r[0]:10.5f} | {best_r[1]:10.5f} | {best_r[1] - st.loss_kf:9.5f} | {best_r[2]:8.2f} | {best_r[3]:9.3f} | {best_r[4]:9.3f} | {K_rn:2d}  [worstObj={worst_r[0]:.5f},ok={n_ok}/5]")

        spread = max(s_a[6], s_b[6], s_c[6]) - min(s_a[6], s_b[6], s_c[6])
        print(f"  [{st.name} done in {time.time() - ts:.2f}s | rho={rho}, nu_bit={nu_bit:.5g} | 516 3-start Obj spread={spread:.2e}]")
        print("-" * len(hdr))

    print(f"ALL ASSERTIONS PASSED (adjoint grad, 508 cert, 511 realization, exact written-bits formula, 516 monotone DC). Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
