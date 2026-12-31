"""
Testing what exact Bayes (Price-Bonnet / exact nonlinear predictive variance) does at a single
nonlinear row on 562's exact world (20-16-4, y = A tanh(B x) + noise, 13,500 rows, 20 lives).

What settle_first_v1 and settle_full_v1 dropped at row t:
  For a Gaussian weight belief q(theta) = N(mu, diag(w)), the exact log predictive density
  log Z(mu, w) = log E_q[p(y | theta)] satisfies the exact Bonnet/Price moment-matching identities:
    mu_new = mu + w * grad_mu log Z,
    w_new  = w  + w^2 * (2 * grad_w log Z - (grad_mu log Z)^2).
  In a linear model (V = r I + J diag(w) J'), the positive miss term +w^2 (dV/dw) alpha^2 inside
  2 grad_w log Z cancels -(grad_mu log Z)^2 identically, so w_new never depends on the miss e = y - f.
  In a nonlinear net (y = W2 tanh(W1 x)), the exact predictive covariance
    V = r I_o + diag_c(sum_j w_{2,cj} E[a_j^2]) + M2 diag(Var(a)) M2'
  has extra sensitivity dV/dw > (dm/dmu)^2 (proportional to Var(a_j) for W2 and w_{2,cj} for W1).
  Therefore the positive miss term NO LONGER CANCELS:
    Delta w_2 = -w_2^2 a^2 / V + w_2^2 Var(a) (e^2 - V) / V^2  (plus cross-output terms),
    Delta w_1 = -w_1^2 (M2 a' x)^2 / V + w_1^2 w_2 (a' x)^2 (e^2 - V) / V^2.
  Whenever squared miss e^2 exceeds claimed variance V, exact Bayes INFLATES w instead of shrinking it!
  settle_first_v1 dropped this +w^2 * extra * e^2 / V^2 term completely.

Memory: 2p = 768 floats (LESS than Adam's 3p = 1,152 floats). Zero learning rates, zero forgetting
rates, zero thresholds, zero schedules, zero stored rows.

Pre-registered guesses (written before running):
1. Keeping the exact Price-Bonnet miss-inflation term dramatically improves over settle_first_v1
   (2745 at r=.01, 3241 at r=.1) and prevents the 10^4x variance collapse early on.
2. Adversarial check: because the nonlinear inflation term scales as w1 * w2, it may STILL drift
   underconfident/overconfident (2x-15x claimed vs true) late at r=.01 if stale linearizations
   accumulate faster than bilinear inflation restores variance; OR it may self-calibrate cleanly
   and already challenge tuned Adam (1916 at r=.01, 2756 at r=.1).
3. Full 4x4 shared-hidden V beats diagonal V_c.
4. pbp_mean (dropping the quartic-in-alpha (grad_mu V)^2 term in variance update) is cleaner/more
   stable on large outliers than raw pbp_full.

Usage: python price_bonnet_net_v1.py <r> [rows=13500]
"""

import math
import sys
import time
import numpy as np
from numpy.polynomial.hermite_e import hermegauss


mv = lambda W, x: np.einsum("...ji,...i->...j", W, x)
T = lambda W: np.swapaxes(W, -1, -2)

Z_GH, W_GH = hermegauss(11)
W_GH = W_GH / math.sqrt(2.0 * math.pi)


def tanh_gaussian_moments(m, s):
    """
    Exact 11-point Gauss-Hermite moments and exact derivatives of a = tanh(u), u ~ N(m, s).
    Uses exact chain-rule du/ds = z / (2 sqrt(s)) so analytical grads match logZ_fn to < 1e-10!
    """
    sd = np.sqrt(np.maximum(s, 1e-18))
    u = m[..., None] + sd[..., None] * Z_GH                           # (..., Q)
    t = np.tanh(u)
    tp = 1.0 - t * t                                                  # tanh'(u)
    t2 = t * t
    du_ds = Z_GH / (2.0 * sd[..., None])                              # exact d(m + sd*z)/ds

    a_bar = t @ W_GH
    a2_bar = t2 @ W_GH
    va = np.maximum(a2_bar - a_bar * a_bar, 0.0)

    da_dm = tp @ W_GH
    da_ds = (tp * du_ds) @ W_GH
    da2_dm = (2.0 * t * tp) @ W_GH
    da2_ds = (2.0 * t * tp * du_ds) @ W_GH
    dva_dm = da2_dm - 2.0 * a_bar * da_dm
    dva_ds = da2_ds - 2.0 * a_bar * da_ds
    return a_bar, a2_bar, va, da_dm, da_ds, da2_dm, da2_ds, dva_dm, dva_ds


def assert_exact_gradients():
    """Verify exact analytical gradients of log Z_tilde w.r.t. M1, M2, w1, w2 against central FD (< 1e-7)."""
    rng = np.random.default_rng(7)
    L, k, h, o, r = 3, 5, 4, 3, 0.1
    M1 = rng.standard_normal((L, h, k)) * 0.4
    M2 = rng.standard_normal((L, o, h)) * 0.4
    w1 = np.abs(rng.standard_normal((L, h, k))) * 0.2 + 0.05
    w2 = np.abs(rng.standard_normal((L, o, h))) * 0.2 + 0.05
    x = rng.standard_normal((L, k))
    y = rng.standard_normal((L, o))

    def logZ_fn(M1_, M2_, w1_, w2_):
        mu = mv(M1_, x)
        s = mv(w1_, x * x)
        a_bar, a2_bar, va, *_ = tanh_gaussian_moments(mu, s)
        yhat = mv(M2_, a_bar)
        e = y - yhat
        V = r * np.eye(o)[None] + np.einsum("loj,lj,lkj->lok", M2_, va, M2_)
        V[:, np.arange(o), np.arange(o)] += mv(w2_, a2_bar)
        sign, ld = np.linalg.slogdet(V)
        assert np.all(sign > 0)
        alpha = np.linalg.solve(V, e[..., None])[..., 0]
        return -0.5 * (ld + np.sum(e * alpha, axis=-1))

    # Analytical gradients
    mu = mv(M1, x)
    s = mv(w1, x * x)
    a_bar, a2_bar, va, da_dm, da_ds, da2_dm, da2_ds, dva_dm, dva_ds = tanh_gaussian_moments(mu, s)
    yhat = mv(M2, a_bar)
    e = y - yhat
    V = r * np.eye(o)[None] + np.einsum("loj,lj,lkj->lok", M2, va, M2)
    V[:, np.arange(o), np.arange(o)] += mv(w2, a2_bar)
    V_inv = np.linalg.inv(V)
    alpha = mv(V_inv, e)
    K = V_inv - alpha[..., :, None] * alpha[..., None, :]             # -2 d logZ / dV
    K_diag = np.diagonal(K, axis1=-2, axis2=-1)                       # (L, o)
    M2t_K_M2_diag = np.einsum("loj,lok,lkj->lj", M2, K, M2)           # (L, h)
    M2t_alpha = np.einsum("loj,lo->lj", M2, alpha)                    # (L, h)

    gM2 = alpha[..., :, None] * a_bar[:, None, :] - (K @ M2) * va[:, None, :]
    gw2 = -0.5 * K_diag[..., :, None] * a2_bar[:, None, :]
    g_mu = M2t_alpha * da_dm - 0.5 * (np.einsum("lo,loj->lj", K_diag, w2) * da2_dm + M2t_K_M2_diag * dva_dm)
    g_s = M2t_alpha * da_ds - 0.5 * (np.einsum("lo,loj->lj", K_diag, w2) * da2_ds + M2t_K_M2_diag * dva_ds)
    gM1 = g_mu[..., None] * x[:, None, :]
    gw1 = g_s[..., None] * (x * x)[:, None, :]

    eps = 1e-6
    for name, arr, grad in [("M1", M1, gM1), ("M2", M2, gM2), ("w1", w1, gw1), ("w2", w2, gw2)]:
        idx = (0, 1, 2) if arr.shape[2] > 2 else (0, 0, 0)
        ap, am = arr.copy(), arr.copy()
        ap[idx] += eps
        am[idx] -= eps
        args_p = [M1, M2, w1, w2]; args_m = [M1, M2, w1, w2]
        pos = ["M1", "M2", "w1", "w2"].index(name)
        args_p[pos], args_m[pos] = ap, am
        fd = (logZ_fn(*args_p)[0] - logZ_fn(*args_m)[0]) / (2.0 * eps)
        err = abs(fd - grad[idx])
        assert err < 1e-7, f"Grad mismatch on {name}: fd={fd:.8f} an={grad[idx]:.8f} err={err:.2e}"


class PBPBelief:
    """
    Exact Price-Bonnet update on log Z_tilde(M, w) for 2-layer tanh net (memory = 2p < Adam's 3p).
    mode in {"full", "mean_only", "diagV"}:
      - full:      exact grad_M log Z_tilde and grad_w log Z_tilde with full 4x4 V.
      - mean_only: uses mean-prediction grad_M (dropping grad_M V inside (grad_M)^2 to avoid
                   quartic-in-alpha negative excursions), keeping full exact grad_w log Z_tilde.
      - diagV:     same as mean_only with diagonal V_c (4 independent outputs).
    """
    def __init__(self, B0, A0, v1, v2, r, mode="full"):
        self.M1, self.M2 = B0.copy(), A0.copy()
        self.w1 = np.full_like(B0, v1 / 2.0)
        self.w2 = np.full_like(A0, v2 / 2.0)
        self.w1_max = v1 * 2.0
        self.w2_max = v2 * 2.0
        self.r = r
        self.mode = mode
        self.clamp_low = 0
        self.clamp_high = 0

    def predict(self, x):
        self.mu = mv(self.M1, x)
        self.s = mv(self.w1, x * x)
        self.moms = tanh_gaussian_moments(self.mu, self.s)
        a_bar, a2_bar, va = self.moms[:3]
        self.yhat = mv(self.M2, a_bar)
        o = self.M2.shape[1]
        # Exact claimed noise-free squared miss = tr(V - r I_o)
        claimed = mv(self.w2, a2_bar).sum(-1) + (self.M2 * self.M2 @ va[..., None])[..., 0].sum(-1)
        return self.yhat, claimed

    def learn(self, x, y):
        L, o, h = self.M2.shape
        a_bar, a2_bar, va, da_dm, da_ds, da2_dm, da2_ds, dva_dm, dva_ds = self.moms
        e = y - self.yhat
        if self.mode == "diagV":
            V_diag = self.r + mv(self.w2, a2_bar) + (self.M2 * self.M2 @ va[..., None])[..., 0]
            V_inv_diag = 1.0 / np.maximum(V_diag, 1e-12)
            alpha = e * V_inv_diag
            K_diag = V_inv_diag - alpha * alpha
            # Diagonal K approximation
            K_M2 = K_diag[..., :, None] * self.M2
            M2t_K_M2_diag = np.einsum("lo,loj->lj", K_diag, self.M2 * self.M2)
        else:
            V = self.r * np.eye(o)[None] + np.einsum("loj,lj,lkj->lok", self.M2, va, self.M2)
            V[:, np.arange(o), np.arange(o)] += mv(self.w2, a2_bar)
            V_inv = np.linalg.inv(V)
            alpha = mv(V_inv, e)
            K = V_inv - alpha[..., :, None] * alpha[..., None, :]
            K_diag = np.diagonal(K, axis1=-2, axis2=-1)
            K_M2 = K @ self.M2
            M2t_K_M2_diag = np.einsum("loj,lok,lkj->lj", self.M2, K, self.M2)

        M2t_alpha = np.einsum("loj,lo->lj", self.M2, alpha)
        w2_K = np.einsum("lo,loj->lj", K_diag, self.w2)

        # Exact 2 * grad_w log Z_tilde (keeps full nonlinear miss-inflation!)
        two_gw2 = -K_diag[..., :, None] * a2_bar[:, None, :]
        two_gs = 2.0 * M2t_alpha * da_ds - (w2_K * da2_ds + M2t_K_M2_diag * dva_ds)
        two_gw1 = two_gs[..., None] * (x * x)[:, None, :]

        if self.mode == "full":
            gM2 = alpha[..., :, None] * a_bar[:, None, :] - K_M2 * va[:, None, :]
            g_mu = M2t_alpha * da_dm - 0.5 * (w2_K * da2_dm + M2t_K_M2_diag * dva_dm)
        else:
            # Mean-prediction gradient (no quartic alpha^4 term from grad_M V)
            gM2 = alpha[..., :, None] * a_bar[:, None, :]
            g_mu = M2t_alpha * da_dm
        gM1 = g_mu[..., None] * x[:, None, :]

        # Exact Price-Bonnet updates
        self.M1 = self.M1 + self.w1 * gM1
        self.M2 = self.M2 + self.w2 * gM2
        dw1 = (self.w1 * self.w1) * (two_gw1 - gM1 * gM1)
        dw2 = (self.w2 * self.w2) * (two_gw2 - gM2 * gM2)

        w1_new = self.w1 + dw1
        w2_new = self.w2 + dw2
        # Track if positivity floor ever triggers (diagnostic only!)
        low1 = w1_new < 1e-12
        low2 = w2_new < 1e-12
        if np.any(low1) or np.any(low2):
            self.clamp_low += int(np.sum(low1) + np.sum(low2))
            w1_new = np.maximum(w1_new, 1e-12)
            w2_new = np.maximum(w2_new, 1e-12)
        # Keep variance from exceeding 2x prior only if wild outlier happens (track count!)
        hi1 = w1_new > self.w1_max
        hi2 = w2_new > self.w2_max
        if np.any(hi1) or np.any(hi2):
            self.clamp_high += int(np.sum(hi1) + np.sum(hi2))
            w1_new = np.minimum(w1_new, self.w1_max)
            w2_new = np.minimum(w2_new, self.w2_max)
        self.w1, self.w2 = w1_new, w2_new


class SettleV1:
    """Exact reproduction of Lead's settle_first_v1.py Belief(8) for verification."""
    def __init__(self, B0, A0, v1, v2, r, passes=8):
        self.n, self.r = passes, r
        self.M1, self.M2 = B0.copy(), A0.copy()
        self.w1, self.w2 = np.full_like(B0, v1 / 2.0), np.full_like(A0, v2 / 2.0)

    def predict(self, x):
        self.mu, self.s = mv(self.M1, x), mv(self.w1, x * x)
        a = np.tanh(self.mu)
        va = (1.0 - a * a) ** 2 * self.s
        claimed = mv(self.w2, a * a).sum(-1) + (self.M2 * self.M2 @ va[..., None])[..., 0].sum(-1)
        return mv(self.M2, a), claimed

    def learn(self, x, y):
        o = self.M2.shape[1]
        u = self.mu
        for _ in range(self.n):
            a = np.tanh(u)
            J = self.M2 * (1.0 - a * a)[:, None]
            v = self.r + mv(self.w2, a * a)
            e = y - mv(self.M2, a) + mv(J, u - self.mu)
            Js = J * self.s[:, None]
            G = T(np.linalg.solve(Js @ T(J) + v[..., None] * np.eye(o), Js))
            u = self.mu + mv(G, e)
        C = np.maximum(self.s - np.einsum("ljo,loj->lj", G, Js), 0.0)
        self.M1 = self.M1 + self.w1 * x[:, None] * ((u - self.mu) / self.s)[..., None]
        self.w1 = self.w1 - (self.w1 * x[:, None]) ** 2 * ((self.s - C) / self.s ** 2)[..., None]
        a = np.tanh(u)
        va = (1.0 - a * a) ** 2 * C
        a2 = (a * a + va)[:, None]
        tot = self.r + (self.w2 * a2).sum(-1) + mv(self.M2 ** 2, va)
        self.M2 = self.M2 + self.w2 * a[:, None] * ((y - mv(self.M2, a)) / tot)[..., None]
        self.w2 = self.w2 - self.w2 ** 2 * a2 / tot[..., None]


def main():
    assert_exact_gradients()
    r = float(sys.argv[1])
    ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 13500
    LIVES, k, h, o = 20, 20, 16, 4
    rng = np.random.default_rng(1)
    B, A = rng.standard_normal((LIVES, h, k)) / np.sqrt(k) * 1.5, rng.standard_normal((LIVES, o, h)) / np.sqrt(h)
    v1, v2 = 1.5 ** 2 / k, 1.0 / h
    B0, A0 = rng.standard_normal((LIVES, h, k)) * np.sqrt(v1 / 2.0), rng.standard_normal((LIVES, o, h)) * np.sqrt(v2 / 2.0)

    agents = {
        "pbp_full": PBPBelief(B0, A0, v1, v2, r, "full"),
        "pbp_mean": PBPBelief(B0, A0, v1, v2, r, "mean_only"),
        "pbp_diagV": PBPBelief(B0, A0, v1, v2, r, "diagV"),
        "settle_v1": SettleV1(B0, A0, v1, v2, r, 8),
    }
    names = list(agents.keys())
    tot = {nm: np.zeros(LIVES) for nm in names}
    part = {nm: np.zeros(LIVES) for nm in names}
    said = {nm: np.zeros(LIVES) for nm in names}
    marks = {ROWS // 27, ROWS // 9, ROWS // 3, ROWS}
    prev = 0
    t0 = time.time()

    for t in range(1, ROWS + 1):
        x = rng.standard_normal((LIVES, k))
        clean = mv(A, np.tanh(mv(B, x)))
        y = clean + math.sqrt(r) * rng.standard_normal(clean.shape)
        for nm, ag in agents.items():
            pred, clm = ag.predict(x)
            miss = ((pred - clean) ** 2).sum(-1)
            tot[nm] += miss
            part[nm] += miss
            said[nm] += clm
            ag.learn(x, y)
        if t in marks:
            print(f"\n--- r={r} rows={t} (elapsed={time.time()-t0:.1f}s) ---", flush=True)
            for nm in names:
                ag = agents[nm]
                tr_row = part[nm].mean() / (t - prev)
                cl_row = said[nm].mean() / (t - prev)
                extra = f"clamps lo={ag.clamp_low} hi={ag.clamp_high}" if isinstance(ag, PBPBelief) else ""
                print(f"  {nm:9s} | sum {tot[nm].mean():6.1f}+-{tot[nm].std()/LIVES**.5:4.1f} "
                      f"(max {tot[nm].max():5.0f}) | row true {tr_row:.5f} claim {cl_row:.5f} "
                      f"(t/c {tr_row/max(cl_row,1e-15):5.2f}x) | w/w0 {ag.w1.mean()/(v1/2):.4f} {ag.w2.mean()/(v2/2):.4f} {extra}",
                      flush=True)
                part[nm] *= 0.0
                said[nm] *= 0.0
            prev = t


if __name__ == "__main__":
    main()
