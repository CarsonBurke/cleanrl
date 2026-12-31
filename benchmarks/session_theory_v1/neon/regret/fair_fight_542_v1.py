"""
THE FAIR FIGHT (response to Lead b9e5410e): 542 (shared_plane_belief_v2.py) vs
  (1) Tuned online Adam (best fixed rate + best 1/sqrt(t) rate from a 7-point grid, picked afterwards)
  (2) Tuned online Plain SGD (best fixed rate + best 1/sqrt(t) rate from a 7-point grid, picked afterwards)
  (3) Refit-all (batch MAP over ALL past tasks at checkpoints, near-best empirical floor)
on the EXACT same tasks, initialization, and excess measure as shared_plane_belief_v2.py.

Within-task prediction for gradient learners: exact ridge solve in learnt features H = X L with
learned residual variance sig2 = r + exp(alpha), differentiated through ALL R = K + 1 rows'
sequential next-row log loss (exact chain rule: 1/2 log det(H H' + sig2 I) + 1/2 y'(H H' + sig2 I)^{-1} y).

Pre-registered guesses (written before running):
1. Equal spreads (a = 0): tuned Adam will be competitive (within ~1.2-2.5x of 542 at 12 d k ln k)
   and may match or slightly beat 542 when K > d and r = 0.1; plain SGD will trail both (~2-4x).
2. Uneven spreads (a = 2, i^-2, cond 1600): plain SGD will be crushed (5-20x); Adam's diagonal
   preconditioning will rescue it from collapse, but 542 will still beat tuned Adam by ~1.5-4x
   (especially at r = 0.01 and 6-12 d k ln k) via exact per-input+per-direction covariance and
   feature uncertainty q X diag(w) X' inside the ridge solve (vs Adam's single scalar sig2).
3. Refit-all (batch MAP with exact prior k/2 ||L||_F^2) will beat both 542 and Adam (~1.5-4x),
   establishing the empirical floor.

Usage: python fair_fight_542_v1.py <d> <K>
Runs all 4 (a, r) cells in {(0, 0.1), (0, 0.01), (2, 0.1), (2, 0.01)} for k = 40.
Chosen items (marked explicitly):
- 7-point LR grid {3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1} for Adam & SGD (fixed and 1/sqrt(t)),
  best picked afterwards per cell (giving gradient methods their strongest shot).
- Adam betas=(0.9, 0.999), eps=1e-8; initial log-scale alpha_0 = 0 (sig2_0 = r + 1).
- Refit-all uses exact isotropic prior (k/2)||L||_F^2 (matching E[U_ij^2] = 1/k) at 11 checkpoints
  evaluated on 200 fresh tasks per checkpoint (trapezoidal cumulative excess + exact checkpoint risk).
"""

import math
import sys
import time
import numpy as np
from scipy.optimize import minimize


T = lambda A: np.swapaxes(A, -1, -2)
tr = lambda A: np.trace(A, axis1=-2, axis2=-1)
orth = lambda A: np.linalg.qr(A)[0]


def make_stream(k, d, K, a, r, lives, seed=1):
    """Generate exact shared_plane_belief_v2.py stream (shared across all learners!)."""
    tasks = int(12 * d * k * np.log(k))
    rng = np.random.default_rng(seed)
    s = np.arange(1, k + 1.0) ** -a
    s *= k / s.sum()
    U = orth(rng.standard_normal((lives, k, d)))
    M0 = orth(rng.standard_normal((lives, k, K))) * np.sqrt(K / k)
    return tasks, s, U, M0, rng


def plane_error(M, U, s):
    Us = np.sqrt(s)[:, None] * U
    P = orth(np.sqrt(s)[:, None] * M)
    return (Us ** 2).sum((1, 2)) - ((T(P) @ Us) ** 2).sum((1, 2))


def task_logloss_and_grad(X, y, L, alpha, r):
    """
    Exact marginal task negative log-likelihood (= sum of sequential next-row log losses through
    the exact ridge solve in H = X L with variance sig2 = r + exp(alpha)):
      loss = 0.5 log det(H H' + sig2 I_R) + 0.5 y' (H H' + sig2 I_R)^{-1} y
    Batched over lives: X (B, R, k), y (B, R, 1), L (B, k, K), alpha (B,).
    Returns: (loss (B,), grad_L (B, k, K), grad_alpha (B,)).
    """
    B, R, k = X.shape
    H = X @ L                                                # (B, R, K)
    ea = np.exp(np.clip(alpha, -20.0, 10.0))                 # (B,)
    sig2 = r + ea                                            # (B,)
    C = H @ T(H) + sig2[:, None, None] * np.eye(R)[None]     # (B, R, R)
    C = 0.5 * (C + T(C))
    # Cholesky for stable logdet & inverse
    Lc = np.linalg.cholesky(C)
    logdet = 2.0 * np.sum(np.log(np.diagonal(Lc, axis1=-2, axis2=-1)), axis=-1)
    # Solve C^{-1} y and C^{-1}
    eye_R = np.broadcast_to(np.eye(R), (B, R, R))
    Lc_inv = np.linalg.solve(Lc, eye_R)
    A = T(Lc_inv) @ Lc_inv                                   # C^{-1}: (B, R, R)
    beta = A @ y                                             # (B, R, 1)
    quad = (T(y) @ beta)[:, 0, 0]
    loss = 0.5 * (logdet + quad)

    # Exact gradients:
    # dL/dH = (A - beta beta') H => dL/dL = X' (A - beta beta') H
    # dL/dalpha = 0.5 * exp(alpha) * (tr(A) - ||beta||^2)
    M_err = A - beta @ T(beta)                               # (B, R, R)
    grad_L = T(X) @ (M_err @ H)                              # (B, k, K)
    grad_alpha = 0.5 * ea * (tr(A) - np.sum(beta * beta, axis=(-1, -2)))
    return loss, grad_L, grad_alpha


def assert_grad_exact():
    """Assert analytical gradient of task_logloss_and_grad matches central FD to < 1e-7."""
    rng = np.random.default_rng(123)
    B, R, k, K = 3, 5, 8, 4
    X = rng.standard_normal((B, R, k))
    y = rng.standard_normal((B, R, 1))
    L = rng.standard_normal((B, k, K)) * 0.3
    alpha = rng.standard_normal(B) * 0.5
    r = 0.1
    _, gL, ga = task_logloss_and_grad(X, y, L, alpha, r)
    eps = 1e-6
    max_rel = 0.0
    for i in range(k):
        for j in range(K):
            Lp = L.copy(); Lp[:, i, j] += eps
            Lm = L.copy(); Lm[:, i, j] -= eps
            fd = (task_logloss_and_grad(X, y, Lp, alpha, r)[0] - task_logloss_and_grad(X, y, Lm, alpha, r)[0]) / (2 * eps)
            rel = float(np.max(np.abs(fd - gL[:, i, j]) / np.maximum(1.0, np.abs(fd))))
            max_rel = max(max_rel, rel)
    fd_a = (task_logloss_and_grad(X, y, L, alpha + eps, r)[0] - task_logloss_and_grad(X, y, L, alpha - eps, r)[0]) / (2 * eps)
    rel_a = float(np.max(np.abs(fd_a - ga) / np.maximum(1.0, np.abs(fd_a))))
    assert max(max_rel, rel_a) < 1e-7, f"Grad check failed: L={max_rel:.2e}, alpha={rel_a:.2e}"


def run_542(k, d, K, a, r, lives, seed=1):
    """Exact shared_plane_belief_v2.py ('each') on the shared stream."""
    t0 = time.time()
    tasks, s, U, M0, rng = make_stream(k, d, K, a, r, lives, seed)
    M = M0.copy()
    Sig = np.broadcast_to(np.eye(K), (lives, K, K)).copy()
    w = np.full((lives, k), (1.0 - K / k) / k)
    excess = np.zeros(lives)
    marks = [tasks // 6, tasks // 2, tasks]
    curves = {}
    I_d = np.eye(d)

    def weights(X, y):
        H, C = X @ M, (X * w[:, None]) @ T(X)
        q, I = tr(Sig)[:, None, None], np.eye(X.shape[1])
        for _ in range(4):
            A = np.linalg.inv(H @ T(H) + q * C + r * I)
            m, S = T(H) @ A @ y, np.eye(K) - T(H) @ A @ H
            q = np.maximum(tr(Sig @ (m @ T(m) + S)), 1e-30)[:, None, None]
        return H, np.linalg.inv(q * C + r * I), m, S

    for t in range(1, tasks + 1):
        X = rng.standard_normal((lives, K + 1, k)) * np.sqrt(s)
        XU = X @ U
        clean = XU @ rng.standard_normal((lives, d, 1))
        y = clean + np.sqrt(r) * rng.standard_normal(clean.shape)

        m = weights(X[:, :d], y[:, :d])[2]
        aim = clean[:, d, 0]
        miss = (aim - (X[:, d:d + 1] @ M @ m)[:, 0, 0]) ** 2
        Z = XU[:, :d]
        told = (XU[:, d:d + 1] @ T(Z) @ np.linalg.solve(Z @ T(Z) + r * I_d, y[:, :d]))[:, 0, 0]
        excess += miss - (aim - told) ** 2

        H, V, m, S = weights(X, y)
        G = m @ T(m) + S
        u = V @ X
        step = w[..., None] * (T(u) @ (y @ T(m) - H @ G)) @ Sig
        h, c = T(u) @ H, (T(u) @ (y - H @ m))[..., 0]
        hS, mm = h @ S, m[:, None, :, 0]
        cross = hS[..., None] * mm[:, :, None, :]
        F = (c ** 2 + (hS * h).sum(-1))[..., None, None] * G[:, None] + 2 * hS[..., None] * hS[..., None, :] \
            - 2 * c[..., None, None] * (cross + T(cross))
        Sg = Sig[:, None]
        lost = ((u * X).sum(1) * w ** 2)[..., None, None] * (Sig @ G @ Sig)[:, None]
        C = w[..., None, None] * Sg - lost + (w ** 2)[..., None, None] * (Sg @ F @ Sg) - step[..., None] * step[..., None, :]
        M = M + step
        for _ in range(2):
            w = np.maximum((np.linalg.inv(Sig)[:, None] * C).sum((-1, -2)) / K, 1e-30)
            Sig = (C / w[..., None, None]).mean(1)
            e, Q = np.linalg.eigh((Sig + T(Sig)) / 2)
            Sig = (Q * np.maximum(e, 1e-12 * e[:, -1:])[:, None]) @ T(Q)
        e, Q = np.linalg.eigh((Sig + T(Sig)) / 2)
        Sig = (Q * np.maximum(e, 1e-12 * np.maximum(e[:, -1:], 1e-15))[:, None]) @ T(Q)

        if t in marks:
            curves[t] = (float(excess.mean()), float(excess.std() / math.sqrt(lives)))

    left = float(np.median(plane_error(M, U, s)))
    return curves, left, time.time() - t0


def run_grad_online(k, d, K, a, r, lives, opt="adam", lr=1e-2, decay="fixed", seed=1):
    """Online Adam or Plain SGD through exact ridge solve on the exact same stream."""
    t0 = time.time()
    tasks, s, U, M0, rng = make_stream(k, d, K, a, r, lives, seed)
    L = M0.copy()
    alpha = np.zeros(lives, dtype=np.float64)  # sig2_0 = r + 1.0
    mL = np.zeros_like(L); vL = np.zeros_like(L)
    ma = np.zeros_like(alpha); va = np.zeros_like(alpha)
    b1, b2, eps_a = 0.9, 0.999, 1e-8
    excess = np.zeros(lives)
    marks = [tasks // 6, tasks // 2, tasks]
    curves = {}
    I_d = np.eye(d)

    for t in range(1, tasks + 1):
        X = rng.standard_normal((lives, K + 1, k)) * np.sqrt(s)
        XU = X @ U
        clean = XU @ rng.standard_normal((lives, d, 1))
        y = clean + np.sqrt(r) * rng.standard_normal(clean.shape)

        # Prediction of row d+1 from rows 1..d via EXACT ridge solve in H = X L with sig2 = r + exp(alpha)
        sig2 = r + np.exp(np.clip(alpha, -20.0, 10.0))
        Hd = X[:, :d] @ L                                    # (B, d, K)
        h_next = X[:, d:d + 1] @ L                           # (B, 1, K)
        Cd = Hd @ T(Hd) + sig2[:, None, None] * I_d[None]    # (B, d, d)
        yhat = (h_next @ T(Hd) @ np.linalg.solve(Cd, y[:, :d]))[:, 0, 0]

        aim = clean[:, d, 0]
        Z = XU[:, :d]
        told = (XU[:, d:d + 1] @ T(Z) @ np.linalg.solve(Z @ T(Z) + r * I_d, y[:, :d]))[:, 0, 0]
        excess += (aim - yhat) ** 2 - (aim - told) ** 2

        # Exact gradient of task log loss through the solve
        _, gL, ga = task_logloss_and_grad(X, y, L, alpha, r)
        if not (np.all(np.isfinite(gL)) and np.all(np.isfinite(ga))):
            return {m: (float("inf"), 0.0) for m in marks}, float("nan"), time.time() - t0

        step_lr = lr if decay == "fixed" else lr / math.sqrt(t)
        if opt == "adam":
            mL = b1 * mL + (1.0 - b1) * gL
            vL = b2 * vL + (1.0 - b2) * (gL * gL)
            ma = b1 * ma + (1.0 - b1) * ga
            va = b2 * va + (1.0 - b2) * (ga * ga)
            bc1 = 1.0 - b1 ** t
            bc2 = 1.0 - b2 ** t
            L = L - step_lr * (mL / bc1) / (np.sqrt(vL / bc2) + eps_a)
            alpha = alpha - step_lr * (ma / bc1) / (np.sqrt(va / bc2) + eps_a)
        else:
            L = L - step_lr * gL
            alpha = alpha - step_lr * ga
        alpha = np.clip(alpha, -18.0, 8.0)
        if np.max(np.abs(L)) > 1e4:
            return {m: (float("inf"), 0.0) for m in marks}, float("nan"), time.time() - t0

        if t in marks:
            curves[t] = (float(excess.mean()), float(excess.std() / math.sqrt(lives)))

    left = float(np.median(plane_error(L, U, s)))
    return curves, left, time.time() - t0


def run_refit_all(k, d, K, a, r, lives_ref=8, seed=1):
    """
    Memory of ALL past tasks refitted from scratch (exact batch MAP with prior (k/2)||L||_F^2)
    at 10 checkpoints (including 2, 6, 12 d k ln k). Evaluates exact per-task excess risk on
    250 fresh held-out tasks at each checkpoint and integrates trapezoidal cumulative excess.
    """
    t0 = time.time()
    tasks, s, U, M0, rng = make_stream(k, d, K, a, r, lives_ref, seed)
    # Generate full task history for lives_ref lives
    X_all = rng.standard_normal((tasks, lives_ref, K + 1, k)) * np.sqrt(s)
    XU_all = np.einsum("tlrk,lkd->tlrd", X_all, U)
    g_all = rng.standard_normal((tasks, lives_ref, d, 1))
    y_all = XU_all @ g_all + np.sqrt(r) * rng.standard_normal((tasks, lives_ref, K + 1, 1))

    # Held-out evaluation batch (250 tasks per life, independent of training tasks!)
    rng_ev = np.random.default_rng(seed + 9999)
    N_ev = 250
    X_ev = rng_ev.standard_normal((N_ev, lives_ref, K + 1, k)) * np.sqrt(s)
    XU_ev = np.einsum("nlrk,lkd->nlrd", X_ev, U)
    clean_ev = XU_ev @ rng_ev.standard_normal((N_ev, lives_ref, d, 1))
    y_ev = clean_ev + np.sqrt(r) * rng_ev.standard_normal(clean_ev.shape)
    I_d = np.eye(d)
    Z_ev = XU_ev[:, :, :d]
    told_ev = (XU_ev[:, :, d:d + 1] @ T(Z_ev) @ np.linalg.solve(Z_ev @ T(Z_ev) + r * I_d, y_ev[:, :, :d]))[:, :, 0, 0]
    aim_ev = clean_ev[:, :, d, 0]
    told_mse = (aim_ev - told_ev) ** 2

    m2, m6, m12 = tasks // 6, tasks // 2, tasks
    ckpts = sorted(set([0, 30, 120, m2 // 2, m2, m6, m12]))
    ckpts = [c for c in ckpts if c <= tasks]

    # Exact prior risk at t = 0 (predict 0):
    risk_by_c = np.zeros((len(ckpts), lives_ref))
    left_final = np.zeros(lives_ref)

    for ci, tc in enumerate(ckpts):
        if tc == 0:
            # Predict 0 on row d+1
            risk_by_c[ci] = np.mean(aim_ev ** 2 - told_mse, axis=0)
            continue
        for lv in range(lives_ref):
            X_tr = X_all[:tc, lv]      # (tc, R, k)
            y_tr = y_all[:tc, lv]      # (tc, R, 1)
            th0 = np.concatenate([M0[lv].ravel(), [0.0]])

            def batch_obj_grad(th):
                Lm = th[:-1].reshape(k, K)
                al = th[-1]
                ea = math.exp(max(-20.0, min(10.0, al)))
                sig2 = r + ea
                H = X_tr @ Lm                                # (tc, R, K)
                R_sz = K + 1
                C = H @ T(H) + sig2 * np.eye(R_sz)[None]
                C = 0.5 * (C + T(C))
                try:
                    Lc = np.linalg.cholesky(C)
                except np.linalg.LinAlgError:
                    return 1e12, np.zeros_like(th)
                logdet = 2.0 * np.sum(np.log(np.diagonal(Lc, axis1=-2, axis2=-1)))
                eye_R = np.broadcast_to(np.eye(R_sz), (tc, R_sz, R_sz))
                Lc_inv = np.linalg.solve(Lc, eye_R)
                A = T(Lc_inv) @ Lc_inv
                beta = A @ y_tr
                quad = float(np.sum((T(y_tr) @ beta)[:, 0, 0]))
                # Exact MAP: sum_t L_t + (k/2) ||L||_F^2 (divided by tc for well-scaled L-BFGS-B)
                val = (0.5 * (logdet + quad) + 0.5 * k * float(np.sum(Lm * Lm))) / tc
                M_err = A - beta @ T(beta)
                MH = M_err @ H
                gL = (X_tr.reshape(-1, k).T @ MH.reshape(-1, K) + k * Lm) / tc
                ga = (0.5 * ea * float(np.sum(tr(A) - np.sum(beta * beta, axis=(-1, -2))))) / tc
                return val, np.concatenate([gL.ravel(), [ga]])

            res = minimize(batch_obj_grad, th0, method="L-BFGS-B", jac=True,
                           options={"maxiter": 80, "ftol": 1e-10, "gtol": 1e-6})
            Lf = res.x[:-1].reshape(k, K)
            sig2_f = r + math.exp(max(-20.0, min(10.0, float(res.x[-1]))))
            # Score on held-out N_ev tasks
            Xe = X_ev[:, lv]           # (N_ev, R, k)
            ye = y_ev[:, lv]
            Hd = Xe[:, :d] @ Lf
            hn = Xe[:, d:d + 1] @ Lf
            Cd = Hd @ T(Hd) + sig2_f * I_d[None]
            yhat = (hn @ T(Hd) @ np.linalg.solve(Cd, ye[:, :d]))[:, 0, 0]
            risk_by_c[ci, lv] = float(np.mean((aim_ev[:, lv] - yhat) ** 2 - told_mse[:, lv]))
            if tc == m12:
                left_final[lv] = float(plane_error(Lf[None], U[lv:lv + 1], s)[0])

    # Trapezoidal integration of per-task excess risk over checkpoints
    cum = np.zeros((len(ckpts), lives_ref))
    for ci in range(1, len(ckpts)):
        dt_c = ckpts[ci] - ckpts[ci - 1]
        cum[ci] = cum[ci - 1] + 0.5 * (risk_by_c[ci - 1] + risk_by_c[ci]) * dt_c
    idx_map = {c: i for i, c in enumerate(ckpts)}
    curves = {m: (float(cum[idx_map[m]].mean()), float(cum[idx_map[m]].std() / math.sqrt(lives_ref))) for m in [m2, m6, m12]}
    inst = {m: float(risk_by_c[idx_map[m]].mean()) for m in [m2, m6, m12]}
    return curves, inst, float(np.median(left_final)), time.time() - t0


def run_setting(k, d, K, a, r):
    lives = 40 if d == 2 else 24
    lives_ref = 6
    tasks = int(12 * d * k * np.log(k))
    m2, m6, m12 = tasks // 6, tasks // 2, tasks
    lr_grids = {
        "fixed": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
        "invsqrt": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0],
    }

    print(f"\n=== k={k} d={d} K={K} a={a} (i^-{a}) r={r} | tasks={tasks} (marks {m2}, {m6}, {m12}) | L={lives} (refit L={lives_ref}) ===", flush=True)

    c542, l542, t542 = run_542(k, d, K, a, r, lives, seed=1)
    print(f"  542 (kK+k+K^2={k*K+k+K*K:3d})   | 2/6/12: {c542[m2][0]:6.1f}+-{c542[m2][1]:3.1f} / {c542[m6][0]:6.1f}+-{c542[m6][1]:3.1f} / {c542[m12][0]:6.1f}+-{c542[m12][1]:3.1f} | left={l542:.1e} | {t542:.1f}s", flush=True)

    for opt in ["adam", "sgd"]:
        for decay in ["fixed", "invsqrt"]:
            best = None
            t_g = time.time()
            for lr in lr_grids[decay]:
                cg, lg, _ = run_grad_online(k, d, K, a, r, lives, opt=opt, lr=lr, decay=decay, seed=1)
                score = cg[m12][0]
                if best is None or score < best[0]:
                    best = (score, lr, cg, lg)
            _, blr, cg, lg = best
            mem = (3 * k * K + 3) if opt == "adam" else (k * K + 1)
            label = f"{opt}_{decay} (lr={blr:g},m={mem})"
            print(f"  {label:24s} | 2/6/12: {cg[m2][0]:6.1f}+-{cg[m2][1]:3.1f} / {cg[m6][0]:6.1f}+-{cg[m6][1]:3.1f} / {cg[m12][0]:6.1f}+-{cg[m12][1]:3.1f} | left={lg:.1e} | {time.time()-t_g:.1f}s", flush=True)

    cref, iref, lref, tref = run_refit_all(k, d, K, a, r, lives_ref=lives_ref, seed=1)
    print(f"  refit_all (O(t k K) mem) | 2/6/12: {cref[m2][0]:6.1f}+-{cref[m2][1]:3.1f} / {cref[m6][0]:6.1f}+-{cref[m6][1]:3.1f} / {cref[m12][0]:6.1f}+-{cref[m12][1]:3.1f} | left={lref:.1e} | inst={iref[m2]:.3f}/{iref[m6]:.3f}/{iref[m12]:.3f} | {tref:.1f}s", flush=True)


def main():
    assert_grad_exact()
    d, K = int(sys.argv[1]), int(sys.argv[2])
    k = 40
    t_all = time.time()
    for a in [0, 2]:
        for r in [0.1, 0.01]:
            run_setting(k, d, K, a, r)
    print(f"\nDONE (d={d}, K={K}). Gradient assertion passed. Total elapsed: {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
