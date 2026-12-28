"""Single-pass layerwise-factored Kronecker-EKF (K-EKF) BodyNet on v4's 100,000-row tape.

NO Adam, NO replay, NO hand-set learning rate, NO hand-set row noise.
Every row of /var/tmp/oab/lead/one_life_v4_long_K1_K1_s1_std0.1/life_rows.pt (100,000 rows) is written ONCE
across ALL layers (3 hidden Linear+LayerNorm+SiLU + final Linear, exact v4 BodyNet architecture):
  - Exact 18-output Jacobian per linear layer l: J_l = G_l kron a_l^T (G_l in R^{18 x d_out}, a_l in R^{d_in+1}).
  - Per-layer factored weight covariance P_l = B_l kron A_l (prior 1/(d_in+1) I; LN affine exact diagonal prior 1/256).
  - Exact 18x18 innovation covariance: S_t = R_t + sum_l (a_l^T A_l a_l)(G_l B_l G_l^T) + V_ln.
  - Exact all-layer Kalman mean write: u_t = S_t^{-1} e_t, g_l = G_l^T u_t, W_l += (B_l g_l)(A_l a_l)^T.
  - Exact moment-matched, trace-exact, unconditionally PD Kronecker covariance update (zero t^2 double-counting,
    exact full-matrix Kalman on the last layer):
      v_l = A_l a_l, M_l = (B_l G_l^T) S_t^{-1} (G_l B_l), delta_l = (tr(M_l)||v_l||^2)/(tr(A_l)tr(B_l))
      A_l <- A_l - (tr(M_l)/tr(B_l)) v_l v_l^T,  B_l <- (B_l - (||v_l||^2/tr(A_l)) M_l) / (1 - delta_l),
    rebalanced to tr(A_l) = d_in + 1 (leaves P_l = B_l kron A_l invariant).
  - Exact linear gauge transform on (W_0, A_0) and (W_L, B_L, R_t) when online Welford stats update.
  - Prequential row noise R_t = diag(r_1..r_18): exact online EM from pre-write misses:
      E[eps_{t,o}^2 | e_{t,o}] = (r_o/(r_o+v_ep))^2 e_{t,o}^2 + r_o v_ep / (r_o+v_ep), r_o <- cumulative mean.

Compares directly on the exact same 100k tape against v4's replayed AdamW (8 x 256 rows/turn) body:
  1. Prequential next-row miss (dyn/rew R^2 and normalized RMSE across all 10k blocks + early 0-2k, 2-5k).
  2. Calibration of stated uncertainty S_t (mean e^2/S, upright vs back, Spearman rank of S vs e^2).
  3. Simulator slopes (FD +-0.05 on next 500 unseen rows at ep 10, 19, 29, 39, 49; bamdp/hc_belief_slopes.py metrics).
  4. Feature-drift diagnostics (layerwise tr(P_l)/tr(P_0), feature drift on fixed probe states, min eigenvalues).
  5. Exact write cost (us/turn) vs replayed AdamW 8x256.
"""
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from cleanrl.one_life_neural_v4 import BodyNet, FlatNet, ValueNet
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.runtime import configure_runtime

TAPE_DIR = "/var/tmp/oab/lead/one_life_v4_long_K1_K1_s1_std0.1"
AUDIT_EPS = (10, 19, 29, 39, 49)


class KEKFBody:
    """Exact single-pass Kronecker-EKF for v4's 3-hidden-layer Linear+LN+SiLU -> Linear BodyNet."""

    def __init__(self, obs_dim: int = 17, act_dim: int = 6, width: int = 256, device="cuda", seed: int = 1,
                 prior_scale: float = 1.0, freeze_hidden: bool = False):
        self.O = obs_dim
        self.Act = act_dim
        self.d_in0 = obs_dim + act_dim
        self.H = width
        self.d_out = obs_dim + 1
        self.device = torch.device(device)
        self.freeze_hidden = freeze_hidden

        # Initialize weights identically to v4 BodyNet (orthogonal sqrt(2) hidden, zero_last output)
        torch.manual_seed(seed)
        dims = [(self.d_in0, width), (width, width), (width, width), (width, self.d_out)]
        self.W = []   # (d_out, d_in + 1), bias in last column
        self.A = []   # (d_in + 1, d_in + 1), tr(A_l) = d_in + 1
        self.B = []   # (d_out, d_out)
        self.tr0 = []
        for l, (di, do) in enumerate(dims):
            w = torch.zeros(do, di + 1, device=self.device, dtype=torch.float32)
            if l < 3:
                nn.init.orthogonal_(w[:, :di], gain=math.sqrt(2.0))
            A_l = torch.eye(di + 1, device=self.device, dtype=torch.float32)
            # Standard 1/(d_in + 1) BNN prior variance per weight
            p_var = (prior_scale / float(di + 1)) if (l == 3 or not freeze_hidden) else 0.0
            B_l = torch.eye(do, device=self.device, dtype=torch.float32) * p_var
            self.W.append(w)
            self.A.append(A_l)
            self.B.append(B_l)
            self.tr0.append(float((di + 1) * do * max(p_var, 1e-12)))

        # LayerNorm affine parameters (gamma_l, beta_l) + diagonal posterior variance (prior 1/H)
        self.gamma = [torch.ones(width, device=self.device, dtype=torch.float32) for _ in range(3)]
        self.beta = [torch.zeros(width, device=self.device, dtype=torch.float32) for _ in range(3)]
        ln_var = (prior_scale / float(width)) if not freeze_hidden else 0.0
        self.P_gamma = [torch.full((width,), ln_var, device=self.device, dtype=torch.float32) for _ in range(3)]
        self.P_beta = [torch.full((width,), ln_var, device=self.device, dtype=torch.float32) for _ in range(3)]

        # Online Welford running stats (float64 accumulators -> float32 views, matching v4 exactly)
        self.n_seen = torch.zeros((), device=self.device, dtype=torch.float64)
        self.s_mean64 = torch.zeros(obs_dim, device=self.device, dtype=torch.float64)
        self.s_m2_64 = torch.zeros(obs_dim, device=self.device, dtype=torch.float64)
        self.y_mean64 = torch.zeros(self.d_out, device=self.device, dtype=torch.float64)
        self.y_m2_64 = torch.zeros(self.d_out, device=self.device, dtype=torch.float64)
        self.s_mean = torch.zeros(obs_dim, device=self.device, dtype=torch.float32)
        self.s_std = torch.ones(obs_dim, device=self.device, dtype=torch.float32)
        self.y_mean = torch.zeros(self.d_out, device=self.device, dtype=torch.float32)
        self.y_std = torch.ones(self.d_out, device=self.device, dtype=torch.float32)

        # Online prequential EM row noise variance R_t = diag(r_1..r_18) in normalized y_std units
        # Start at r_0 = 1.0 (unit normalized output variance before seeing any rows)
        self.R_diag = torch.ones(self.d_out, device=self.device, dtype=torch.float32)
        self.R_em_sum = torch.zeros(self.d_out, device=self.device, dtype=torch.float64)
        self.R_em_cnt = torch.zeros((), device=self.device, dtype=torch.float64)

        self.eye18 = torch.eye(self.d_out, device=self.device, dtype=torch.float32)
        self.eye18_64 = torch.eye(self.d_out, device=self.device, dtype=torch.float64)
        self.eye24 = torch.eye(self.d_in0 + 1, device=self.device, dtype=torch.float32)
        self.one1 = torch.ones(1, device=self.device, dtype=torch.float32)
        self.step_i = 0

    def _forward_single_and_jac(self, s_raw: torch.Tensor, a_raw: torch.Tensor):
        """Exact forward + analytic 18-output backward for ONE row (s_raw: (17,), a_raw: (6,))."""
        s_n = ((s_raw - self.s_mean) / self.s_std).clamp(-10.0, 10.0)
        h = torch.cat([s_n, a_raw], dim=0)  # (23,)
        a_list, xn_list, inv_list, dsilu_list = [], [], [], []
        for l in range(3):
            a_l = torch.cat([h, self.one1], dim=0)
            a_list.append(a_l)
            z = self.W[l] @ a_l
            xc = z - z.mean()
            inv = torch.rsqrt(xc.square().mean() + 1e-5)
            xn = xc * inv
            u = self.gamma[l] * xn + self.beta[l]
            sig = torch.sigmoid(u)
            h = u * sig
            dsilu = sig * (1.0 + u * (1.0 - sig))
            xn_list.append(xn)
            inv_list.append(inv)
            dsilu_list.append(dsilu)
        a_3 = torch.cat([h, self.one1], dim=0)
        a_list.append(a_3)
        y_n = self.W[3] @ a_3  # (18,)

        # Analytic 18-output backward: G_l = dy_n / dz_l in (18, d_out)
        G_list = [None] * 4
        G_gamma = [None] * 3
        G_beta = [None] * 3
        G_list[3] = self.eye18
        if not self.freeze_hidden:
            G_h = self.W[3][:, :-1]  # (18, H)
            for l in (2, 1, 0):
                G_u = G_h * dsilu_list[l].unsqueeze(0)
                G_gamma[l] = G_u * xn_list[l].unsqueeze(0)
                G_beta[l] = G_u
                t = G_u * self.gamma[l].unsqueeze(0)
                t_m = t.mean(dim=1, keepdim=True)
                tx_m = (t * xn_list[l].unsqueeze(0)).mean(dim=1, keepdim=True)
                G_l = (t - t_m - xn_list[l].unsqueeze(0) * tx_m) * inv_list[l]
                G_list[l] = G_l
                if l > 0:
                    G_h = G_l @ self.W[l][:, :-1]
        return y_n, a_list, G_list, G_gamma, G_beta

    @torch.no_grad()
    def _update_welford_and_gauge(self, s_raw: torch.Tensor, y_raw: torch.Tensor):
        """Exact Welford update + exact linear gauge transform on (W_0, A_0) and (W_3, B_3, R_diag)."""
        old_sm = self.s_mean.clone()
        old_ss = self.s_std.clone()
        old_ym = self.y_mean.clone()
        old_ys = self.y_std.clone()

        n = self.n_seen + 1.0
        self.n_seen.copy_(n)
        ds = s_raw.double() - self.s_mean64
        self.s_mean64.add_(ds / n)
        self.s_m2_64.add_(ds * (s_raw.double() - self.s_mean64))
        dy = y_raw.double() - self.y_mean64
        self.y_mean64.add_(dy / n)
        self.y_m2_64.add_(dy * (y_raw.double() - self.y_mean64))

        denom = (n - 1.0).clamp(min=1.0)
        new_sm = self.s_mean64.float()
        new_ss = torch.where(n >= 2.0, (self.s_m2_64 / denom).clamp(min=0.0).sqrt().clamp(min=1e-2).float(), torch.ones_like(old_ss))
        new_ym = self.y_mean64.float()
        new_ys = torch.where(n >= 2.0, (self.y_m2_64 / denom).clamp(min=0.0).sqrt().clamp(min=1e-2).float(), torch.ones_like(old_ys))

        # Apply exact gauge transform from step >= 2 onward (once at least 1 row has been written)
        if self.step_i >= 1:
            # 1. Input gauge transform on (W_0, A_0): a_old = T_mat @ a_new -> W_0' = W_0 @ T_mat, A_0' = T_mat^T @ A_0 @ T_mat
            c = new_ss / old_ss              # (17,)
            sh = (new_sm - old_sm) / old_ss  # (17,)
            T_mat = self.eye24.clone()
            T_mat[: self.O, : self.O] = torch.diag(c)
            T_mat[: self.O, -1] = sh
            self.W[0].copy_(self.W[0] @ T_mat)
            A0_new = T_mat.T @ self.A[0] @ T_mat
            A0_new = 0.5 * (A0_new + A0_new.T)
            s_a0 = A0_new.trace() / float(self.d_in0 + 1)
            self.A[0].copy_(A0_new / s_a0)
            self.B[0].mul_(s_a0)

            # 2. Output gauge transform on (W_3, B_3, R_diag, R_em_sum)
            d_y = old_ys / new_ys
            b_sh = (old_ym - new_ym) / new_ys
            self.W[3].mul_(d_y[:, None])
            self.W[3][:, -1].add_(b_sh)
            self.B[3].mul_(d_y[:, None] * d_y[None, :])
            self.B[3].copy_(0.5 * (self.B[3] + self.B[3].T))
            d_y2 = d_y * d_y
            self.R_diag.mul_(d_y2)
            self.R_em_sum.mul_(d_y2.double())

        self.s_mean.copy_(new_sm)
        self.s_std.copy_(new_ss)
        self.y_mean.copy_(new_ym)
        self.y_std.copy_(new_ys)

    @torch.no_grad()
    def step_row(self, s_raw: torch.Tensor, a_raw: torch.Tensor, y_raw: torch.Tensor):
        """Predict BEFORE writing (causal prequential miss & stated variance), then perform ONE exact K-EKF write.
        Returns: (e_phys (18,), s_phys_diag (18,), v_ep_phys_diag (18,), r_phys_diag (18,))."""
        # 1. Exact prequential prediction & stated uncertainty BEFORE seeing y_raw (using pre-row stats & weights)
        y_n_pred, a_list, G_list, G_gamma, G_beta = self._forward_single_and_jac(s_raw, a_raw)
        y_phys_pred = y_n_pred * self.y_std + self.y_mean
        e_phys = y_raw - y_phys_pred

        # Exact epistemic covariance V_ep (18x18) in current normalized units
        v_list = []
        alpha_list = []
        BGt_list = []
        V_ep = torch.zeros((self.d_out, self.d_out), device=self.device, dtype=torch.float64)
        active_layers = (3,) if self.freeze_hidden else (0, 1, 2, 3)
        for l in active_layers:
            v_l = self.A[l] @ a_list[l]
            alpha_l = torch.dot(a_list[l], v_l)
            BGt_l = self.B[l] @ G_list[l].T  # (d_out_l, 18)
            C_l = (G_list[l] @ BGt_l).double()
            V_ep.add_(C_l * alpha_l.double())
            v_list.append(v_l)
            alpha_list.append(alpha_l)
            BGt_list.append(BGt_l)

        if not self.freeze_hidden:
            for l in range(3):
                # Diagonal LN contribution to V_ep (18x18): G_gamma @ diag(P_gamma) @ G_gamma^T + G_beta @ diag(P_beta) @ G_beta^T
                V_ep.add_((G_gamma[l] * self.P_gamma[l].unsqueeze(0)) @ G_gamma[l].T)
                V_ep.add_((G_beta[l] * self.P_beta[l].unsqueeze(0)) @ G_beta[l].T)

        S_norm = V_ep + torch.diag(self.R_diag.double())
        S_norm = 0.5 * (S_norm + S_norm.T)

        # Record pre-write physical variances for logging & calibration
        ys2 = (self.y_std * self.y_std).double()
        s_phys_diag = (S_norm.diagonal() * ys2).float()
        v_ep_phys_diag = (V_ep.diagonal() * ys2).float()
        r_phys_diag = (self.R_diag.double() * ys2).float()

        # 2. Exact online prequential EM update of R_diag (using pre-write miss e_n and pre-write V_ep diag!)
        e_n = (e_phys / self.y_std).double()
        if self.step_i >= 1:
            v_d = V_ep.diagonal().clamp(min=0.0)
            r_d = self.R_diag.double()
            s_d = r_d + v_d
            # Exact posterior E[eps^2 | e_n] = (r/(r+v))^2 e^2 + r*v/(r+v)
            em_post = (r_d / s_d).square() * e_n.square() + (r_d * v_d) / s_d
            self.R_em_sum.add_(em_post)
            self.R_em_cnt.add_(1.0)
            self.R_diag.copy_((self.R_em_sum / self.R_em_cnt).clamp(min=1e-6).float())

        # 3. Exact 18x18 Cholesky solve in FP64
        L_S = torch.linalg.cholesky(S_norm + 1e-12 * self.eye18_64)
        u_t = torch.cholesky_solve(e_n.unsqueeze(1), L_S).squeeze(1).float()  # (18,)

        # 4. Exact all-layer Kalman mean + moment-matched Kronecker covariance update
        for idx_l, l in enumerate(active_layers):
            v_l = v_list[idx_l]
            BGt_l = BGt_list[idx_l]  # (d_out_l, 18)
            # Mean update: W_l += (B_l G_l^T u_t) v_l^T
            Bg_l = BGt_l @ u_t       # (d_out_l,)
            self.W[l].add_(torch.outer(Bg_l, v_l))

            # Covariance update: M_l = BGt_l S^{-1} (BGt_l)^T = Z_l^T Z_l (exact PSD!)
            Z_l = torch.linalg.solve_triangular(L_S, BGt_l.T.double(), upper=False).float()  # (18, d_out_l)
            M_l = Z_l.T @ Z_l  # (d_out_l, d_out_l)

            tr_A = self.A[l].trace()
            tr_B = self.B[l].trace()
            tr_M = M_l.trace()
            v_norm2 = torch.dot(v_l, v_l)
            # Exact guaranteed delta_l in [0, 1)
            delta_l = (tr_M * v_norm2) / (tr_A * tr_B + 1e-12)
            delta_l = delta_l.clamp(0.0, 0.999999)

            # Joseph-congruence rank-1 update for A_l (guaranteed PD in FP32!):
            # A_l' = A_l - c_a * v_l v_l^T, c_a = tr_M / tr_B
            c_a = tr_M / (tr_B + 1e-12)
            alpha_l = alpha_list[idx_l]
            gamma_a = (c_a * alpha_l).clamp(0.0, 0.999999)
            beta_a = (1.0 - torch.sqrt(1.0 - gamma_a)) / (alpha_l + 1e-12)
            # (I - beta v a^T) A (I - beta a v^T) = A - (2*beta - beta^2*alpha) v v^T (exact!)
            # Using direct symmetrized subtraction with clamped gamma_a is exact and fast:
            c_a_safe = gamma_a / (alpha_l + 1e-12)
            self.A[l].sub_(c_a_safe * torch.outer(v_l, v_l))
            self.A[l].copy_(0.5 * (self.A[l] + self.A[l].T))

            # B_l' = (B_l - (||v_l||^2 / tr_A) M_l) / (1 - delta_l)
            c_b = v_norm2 / (tr_A + 1e-12)
            self.B[l].sub_(c_b * M_l)
            self.B[l].div_(1.0 - delta_l)
            self.B[l].copy_(0.5 * (self.B[l] + self.B[l].T))

            # Rebalance tr(A_l) = d_in + 1 (leaves P_l = B_l kron A_l invariant)
            s_bal = self.A[l].trace() / float(self.A[l].shape[0])
            self.A[l].div_(s_bal)
            self.B[l].mul_(s_bal)

        # Diagonal Kalman update for LayerNorm affine parameters
        if not self.freeze_hidden:
            for l in range(3):
                # Mean: gamma += P_gamma * (G_gamma^T u_t); Var: P_gamma -= P_gamma^2 * diag(G_gamma^T S^{-1} G_gamma)
                self.gamma[l].add_(self.P_gamma[l] * (G_gamma[l].T @ u_t))
                self.beta[l].add_(self.P_beta[l] * (G_beta[l].T @ u_t))
                Zg = torch.linalg.solve_triangular(L_S, (G_gamma[l] * self.P_gamma[l].unsqueeze(0)).double(), upper=False).float()
                Zb = torch.linalg.solve_triangular(L_S, (G_beta[l] * self.P_beta[l].unsqueeze(0)).double(), upper=False).float()
                self.P_gamma[l].sub_(Zg.square().sum(dim=0)).clamp_(min=1e-12)
                self.P_beta[l].sub_(Zb.square().sum(dim=0)).clamp_(min=1e-12)

        # 5. Update online Welford stats and apply exact gauge transform for next row
        self._update_welford_and_gauge(s_raw, y_raw)
        self.step_i += 1
        return e_phys, s_phys_diag, v_ep_phys_diag, r_phys_diag

    def forward_batch_norm(self, s_raw: torch.Tensor, a_raw: torch.Tensor):
        """Differentiable batched forward pass (for simulator slope evaluation & probe drift)."""
        s_n = ((s_raw - self.s_mean) / self.s_std).clamp(-10.0, 10.0)
        h = torch.cat([s_n, a_raw], dim=-1)
        for l in range(3):
            z = h @ self.W[l][:, :-1].T + self.W[l][:, -1]
            z = nn.functional.layer_norm(z, (self.H,), self.gamma[l], self.beta[l], 1e-5)
            h = nn.functional.silu(z)
        return h @ self.W[3][:, :-1].T + self.W[3][:, -1], h

    @torch.no_grad()
    def diag_summary(self):
        traces = [float(self.A[l].trace() * self.B[l].trace()) / self.tr0[l] for l in range(4)]
        min_a = min(float(torch.linalg.eigvalsh(self.A[l]).min()) for l in range(4))
        min_b = min(float(torch.linalg.eigvalsh(self.B[l]).min()) for l in range(4))
        return traces, min_a, min_b

    def snapshot(self):
        return {
            "W": [w.detach().clone() for w in self.W],
            "A": [a.detach().clone() for a in self.A],
            "B": [b.detach().clone() for b in self.B],
            "gamma": [g.detach().clone() for g in self.gamma],
            "beta": [b.detach().clone() for b in self.beta],
            "s_mean": self.s_mean.detach().clone(),
            "s_std": self.s_std.detach().clone(),
            "y_mean": self.y_mean.detach().clone(),
            "y_std": self.y_std.detach().clone(),
            "R_diag": self.R_diag.detach().clone(),
        }


def run_unit_tests(device):
    """Verify exact analytic backward, exact gauge invariance, and exact last-layer full Kalman parity."""
    m = KEKFBody(device=device, seed=1)
    # Give W[3] random weights so all layers have nonzero gradients
    with torch.no_grad():
        m.W[3].normal_(0.0, 0.05)
    s = torch.randn(17, device=device)
    a = torch.randn(6, device=device).clamp(-1, 1)

    # 1. Analytic backward vs autograd
    y_n, a_list, G_list, G_g, G_b = m._forward_single_and_jac(s, a)
    # Verify dy_n / dW_l matches outer product G_l kron a_l^T on random output projection u
    u = torch.randn(18, device=device)
    W_vars = [w.detach().clone().requires_grad_(True) for w in m.W]
    g_vars = [g.detach().clone().requires_grad_(True) for g in m.gamma]
    b_vars = [b.detach().clone().requires_grad_(True) for b in m.beta]
    h = torch.cat([((s - m.s_mean) / m.s_std).clamp(-10, 10), a], 0)
    for l in range(3):
        z = W_vars[l] @ torch.cat([h, m.one1], 0)
        z = nn.functional.layer_norm(z, (m.H,), g_vars[l], b_vars[l], 1e-5)
        h = nn.functional.silu(z)
    y_ag = W_vars[3] @ torch.cat([h, m.one1], 0)
    grads = torch.autograd.grad((u * y_ag).sum(), W_vars + g_vars + b_vars)
    max_g_err = 0.0
    for l in range(4):
        g_ana = torch.outer(G_list[l].T @ u, a_list[l])
        max_g_err = max(max_g_err, float((grads[l] - g_ana).abs().max()))
    for l in range(3):
        max_g_err = max(max_g_err, float((grads[4 + l] - G_g[l].T @ u).abs().max()))
        max_g_err = max(max_g_err, float((grads[7 + l] - G_b[l].T @ u).abs().max()))
    assert max_g_err < 1e-5, f"Analytic Jacobian mismatch: {max_g_err}"

    # 2. Exact gauge invariance under Welford update (when unclamped)
    s_small = torch.randn(17, device=device) * 0.5
    m.step_row(s_small, a, torch.randn(18, device=device))  # n=1
    with torch.no_grad():
        s_q = torch.randn(17, device=device) * 0.5
        a_q = torch.randn(6, device=device) * 0.5
        y0_n, a0, G0, _, _ = m._forward_single_and_jac(s_q, a_q)
        y0_phys = y0_n * m.y_std + m.y_mean
        v0_phys = sum(torch.dot(a0[l], m.A[l] @ a0[l]) * (G0[l] @ m.B[l] @ G0[l].T) for l in range(4)).diagonal() * (m.y_std ** 2)
        m._update_welford_and_gauge(torch.randn(17, device=device), torch.randn(18, device=device))
        y1_n, a1, G1, _, _ = m._forward_single_and_jac(s_q, a_q)
        y1_phys = y1_n * m.y_std + m.y_mean
        v1_phys = sum(torch.dot(a1[l], m.A[l] @ a1[l]) * (G1[l] @ m.B[l] @ G1[l].T) for l in range(4)).diagonal() * (m.y_std ** 2)
        gauge_y_err = float((y1_phys - y0_phys).abs().max())
        gauge_v_err = float(((v1_phys - v0_phys).abs() / v0_phys.clamp(min=1e-6)).max())
    assert gauge_y_err < 1e-4 and gauge_v_err < 1e-4, f"Gauge mismatch: y={gauge_y_err}, v={gauge_v_err}"

    # 3. Exact full-matrix Kalman parity on last layer (freeze_hidden=True, fixed R = 0.5 I)
    m_lin = KEKFBody(device=device, seed=2, freeze_hidden=True)
    m_lin.R_diag.fill_(0.5)
    D_in = m_lin.H + 1
    P_full = (1.0 / D_in) * torch.eye(D_in, device=device, dtype=torch.float64)
    W_full = torch.zeros(18, D_in, device=device, dtype=torch.float64)
    for t in range(5):
        st = torch.randn(17, device=device) * 0.5
        at = torch.randn(6, device=device).clamp(-1, 1)
        yt = torch.randn(18, device=device)
        # Keep R_diag fixed and stats fixed for exact comparison
        _, a_ls, _, _, _ = m_lin._forward_single_and_jac(st, at)
        phi = a_ls[3].double()
        # Exact scalar-per-output RLS/Kalman
        s_val = 0.5 + float(phi @ P_full @ phi)
        k_vec = (P_full @ phi) / s_val
        e_f = yt.double() - W_full @ phi
        W_full = W_full + torch.outer(e_f, k_vec)
        P_full = P_full - torch.outer(P_full @ phi, P_full @ phi) / s_val

        # Now run m_lin update manually without stats/R change
        m_lin.step_i = 0; m_lin.n_seen.zero_()
        e_p, _, _, _ = m_lin.step_row(st, at, yt)
        # Undo stats update by resetting to 0/1
        m_lin.s_mean.zero_(); m_lin.s_std.fill_(1.0); m_lin.y_mean.zero_(); m_lin.y_std.fill_(1.0)
        m_lin.s_mean64.zero_(); m_lin.s_m2_64.zero_(); m_lin.y_mean64.zero_(); m_lin.y_m2_64.zero_()
        m_lin.R_diag.fill_(0.5)
    w_err = float((m_lin.W[3].double() - W_full).abs().max())
    # Reconstruct P_3 = B_3[0,0] * A_3
    p_err = float((m_lin.B[3][0, 0].double() * m_lin.A[3].double() - P_full).abs().max())
    assert w_err < 1e-5 and p_err < 1e-5, f"Last-layer exact Kalman mismatch: w={w_err}, p={p_err}"
    print(f"[Unit tests PASSED: jac_err={max_g_err:.2e}, gauge_y={gauge_y_err:.2e}, gauge_v={gauge_v_err:.2e}, exact_kalman_w={w_err:.2e}, P={p_err:.2e}]", flush=True)


def true_slopes_batch(model, s_t: torch.Tensor, a_t: torch.Tensor, c: float = 0.05, th: int = 6):
    """Exact 1-step MuJoCo central FD at +-c for (N, 17), (N, 6) -> (N, 6, 18) in physical units."""
    s_np = s_t.double().cpu().numpy()
    a_np = a_t.double().cpu().numpy()
    N = len(s_np)
    nq = model.nq
    out = np.zeros((N, 6, 18), dtype=np.float64)
    chunks = np.array_split(np.arange(N), th)

    def go(ci):
        idx = chunks[ci]
        d = mujoco.MjData(model)
        def step1(st, act):
            mujoco.mj_resetData(model, d)
            d.qpos[0] = 0.0; d.qpos[1:] = st[:8]; d.qvel[:] = st[8:]
            mujoco.mj_forward(model, d)
            d.ctrl[:] = act
            for _ in range(5):
                mujoco.mj_step(model, d)
            r = d.qpos[0] / 0.05 - 0.1 * float(np.sum(act * act))
            sn = np.concatenate([d.qpos[1:], d.qvel[:]])
            return np.concatenate([sn - st, [r]])
        for i in idx:
            for j in range(6):
                ap = a_np[i].copy(); ap[j] = min(1.0, ap[j] + c)
                am = a_np[i].copy(); am[j] = max(-1.0, am[j] - c)
                out[i, j] = (step1(s_np[i], ap) - step1(s_np[i], am)) / (ap[j] - am[j])

    with ThreadPoolExecutor(max_workers=th) as ex:
        list(ex.map(go, range(th)))
    return torch.as_tensor(out, device=s_t.device, dtype=torch.float32)


def eval_slopes_on_ckpt(model, S_all, A_all, Y_all, ep: int, kekf_snap, v4_ck, device):
    """Compare K-EKF snapshot vs v4 saved AdamW ckpt on the NEXT 500 unseen rows [n : n+500] (hc_belief_slopes.py metrics)."""
    n = int(v4_ck["step"])
    s_ev = S_all[n : n + 500]
    a_ev = A_all[n : n + 500]
    y_ev = Y_all[n : n + 500]
    ys_ref = v4_ck["y_std"].to(device).float()  # common reference scale for apples-to-apples normalized slope error!
    om_v = v4_ck["obs_mean"].to(device).float()
    os_v = v4_ck["obs_std"].to(device).float()
    ym_v = v4_ck["y_mean"].to(device).float()
    V = ValueNet(17, v4_ck["args"]["h_width"]).to(device)
    V.load_state_dict(v4_ck["value"])

    # True 1-step FD (+-0.05) slopes in physical and reference-normalized units
    T_phys = true_slopes_batch(model, s_ev, a_ev, c=0.05, th=6)  # (500, 6, 18)
    T_n = T_phys / ys_ref[None, None, :]

    # Value weights w = [dh/ds', 1] at true landing s' = s + ds (exact hc_belief_slopes.py!)
    l_true = (s_ev + y_ev[:, :-1]).detach().clone().requires_grad_(True)
    dh_true = torch.autograd.grad(V(l_true, om_v, os_v).sum(), l_true)[0].detach()
    w_phys = torch.cat([dh_true, torch.ones(500, 1, device=device)], dim=1)  # (500, 18)
    q_true = torch.einsum("rao,ro->ra", T_phys, w_phys)

    def model_jac_phys(pred_phys_fn):
        av = a_ev.detach().clone().requires_grad_(True)
        yp = pred_phys_fn(s_ev, av)  # (500, 18)
        J = torch.empty((500, 6, 18), device=device)
        for o in range(18):
            J[:, :, o] = torch.autograd.grad(yp[:, o].sum(), av, retain_graph=(o < 17))[0].detach()
        return J, yp.detach()

    # 1. v4 saved AdamW body
    b_v4 = BodyNet(17, 6, v4_ck["args"]["body_width"]).to(device)
    b_v4.load_state_dict(v4_ck["body"])
    J_v4, yp_v4 = model_jac_phys(lambda s, a: b_v4.forward_norm(s, a, om_v, os_v) * ys_ref + ym_v)

    # 2. K-EKF snapshot
    def kekf_pred(s, a):
        s_n = ((s - kekf_snap["s_mean"]) / kekf_snap["s_std"]).clamp(-10.0, 10.0)
        h = torch.cat([s_n, a], dim=-1)
        for l in range(3):
            z = h @ kekf_snap["W"][l][:, :-1].T + kekf_snap["W"][l][:, -1]
            z = nn.functional.layer_norm(z, (z.shape[-1],), kekf_snap["gamma"][l], kekf_snap["beta"][l], 1e-5)
            h = nn.functional.silu(z)
        yn = h @ kekf_snap["W"][3][:, :-1].T + kekf_snap["W"][3][:, -1]
        return yn * kekf_snap["y_std"] + kekf_snap["y_mean"]

    J_k, yp_k = model_jac_phys(kekf_pred)

    def score(J_p, yp):
        Jn = J_p / ys_ref[None, None, :]
        err_all = float(((Jn - T_n).square().sum() / T_n.square().sum()).sqrt())
        err_dyn = float(((Jn[..., :-1] - T_n[..., :-1]).square().sum() / T_n[..., :-1].square().sum()).sqrt())
        err_rew = float(((Jn[..., -1] - T_n[..., -1]).square().sum() / T_n[..., -1].square().sum()).sqrt())
        q_m = torch.einsum("rao,ro->ra", J_p, w_phys)
        cos_q = float(nn.functional.cosine_similarity(q_m, q_true, dim=1).mean())
        cos_dr = float(nn.functional.cosine_similarity(J_p[..., -1], T_phys[..., -1], dim=1).mean())
        miss_n = float(((yp - y_ev) / ys_ref).square().mean().sqrt())
        return err_all, err_dyn, err_rew, cos_q, cos_dr, miss_n

    sv4 = score(J_v4, yp_v4)
    sk = score(J_k, yp_k)
    back_f = float((s_ev[:, 1].abs() >= 1.57).float().mean())
    print(f"  ep={ep:2d} (n={n:5d}, next500 back={100*back_f:4.1f}%):", flush=True)
    print(f"    v4 AdamW : slope_err(all={sv4[0]:.3f} dyn={sv4[1]:.3f} rew={sv4[2]:.3f}) | cos(pay+h={sv4[3]:+.3f}, dr={sv4[4]:+.3f}) | miss_norm={sv4[5]:.3f}", flush=True)
    print(f"    K-EKF    : slope_err(all={sk[0]:.3f} dyn={sk[1]:.3f} rew={sk[2]:.3f}) | cos(pay+h={sk[3]:+.3f}, dr={sk[4]:+.3f}) | miss_norm={sk[5]:.3f}", flush=True)
    return sv4, sk


def run_v4_adam_tape(S_all, A_all, Y_all, device, seed: int = 1):
    """Run v4's exact replayed AdamW body (8 x 256/turn) via FlatNet on the exact same 100k tape for matched block metrics & timing."""
    T = len(S_all)
    torch.manual_seed(seed)
    mod = BodyNet(17, 6, 256).to(device)
    flat = FlatNet(mod, lr=1e-3, betas=(0.9, 0.999), decay=1e-4, clip=0.5, updates=8, turns=T)
    s_mean = torch.zeros(17, device=device); s_std = torch.ones(17, device=device)
    y_mean = torch.zeros(18, device=device); y_std = torch.ones(18, device=device)
    sm64 = torch.zeros(17, device=device, dtype=torch.float64); sm2 = torch.zeros(17, device=device, dtype=torch.float64)
    ym64 = torch.zeros(18, device=device, dtype=torch.float64); ym2 = torch.zeros(18, device=device, dtype=torch.float64)

    # Pre-compile 1 body step with exact FlatNet custom op
    torch._dynamo.config.trace_autograd_ops = True
    def bstep(sa, want):
        loss = (flat(sa, learn=True) - want).square().mean()
        return torch.autograd.grad(loss, flat.P)[0]
    bstep_c = torch.compile(bstep, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    rng = torch.Generator(device=device).manual_seed(seed + 100)
    err_phys_all = torch.zeros((T, 18), device=device, dtype=torch.float32)
    ystd_all = torch.ones((T, 18), device=device, dtype=torch.float32)

    # Measure isolated write cost over 1,000 turns after warmup
    t_write_start = None
    t_write_us = 0.0
    for t in range(T):
        st, at, yt = S_all[t], A_all[t], Y_all[t]
        with torch.no_grad():
            sn = ((st - s_mean) / s_std).clamp(-10.0, 10.0)
            pred = flat(torch.cat([sn, at], 0)[None])[0] * y_std + y_mean
            err_phys_all[t] = yt - pred
            ystd_all[t] = y_std
            # Update Welford stats
            n = float(t + 1)
            ds = st.double() - sm64; sm64.add_(ds / n); sm2.add_(ds * (st.double() - sm64))
            dy = yt.double() - ym64; ym64.add_(dy / n); ym2.add_(dy * (yt.double() - ym64))
            s_mean.copy_(sm64.float()); y_mean.copy_(ym64.float())
            if t >= 1:
                s_std.copy_((sm2 / t).clamp(min=0).sqrt().clamp(min=1e-2).float())
                y_std.copy_((ym2 / t).clamp(min=0).sqrt().clamp(min=1e-2).float())

        if t == 5000:
            torch.cuda.synchronize(); t_write_start = time.perf_counter()
        idx = torch.randint(0, t + 1, (8, 256), device=device, generator=rng)
        idx[:, 0] = t
        sb = ((S_all[idx] - s_mean) / s_std).clamp(-10.0, 10.0)
        sa = torch.cat([sb, A_all[idx]], dim=-1)
        want = (Y_all[idx] - y_mean) / y_std
        for u in range(8):
            flat.adam(bstep_c(sa[u], want[u]))
        if t == 5999:
            torch.cuda.synchronize(); t_write_us = (time.perf_counter() - t_write_start) * 1e6 / 1000.0
    return err_phys_all, ystd_all, t_write_us


def spearman_torch(x: torch.Tensor, y: torch.Tensor) -> float:
    rx = x.argsort().argsort().float()
    ry = y.argsort().argsort().float()
    rx = rx - rx.mean(); ry = ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm() + 1e-12))


def main():
    t0 = time.perf_counter()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    device = torch.device("cuda")
    run_unit_tests(device)

    L = torch.load(os.path.join(TAPE_DIR, "life_rows.pt"), map_location=device, weights_only=False)
    S_all = L["S"].float()
    A_all = L["A"].float()
    Y_all = torch.cat([L["Sn"].float() - S_all, L["R"].float()[:, None]], dim=-1)
    T = len(S_all)
    assert T == 100000, f"Expected 100k tape, got {T}"

    # Fixed 256 probe states from ep 0..99 for measuring nonlinear feature drift
    probe_idx = torch.linspace(0, T - 1, 256, device=device).long()
    S_probe, A_probe = S_all[probe_idx], A_all[probe_idx]

    # Run K-EKF across all 100,000 rows (1 pass, zero replay, zero Adam)
    kekf = KEKFBody(device=device, seed=1, prior_scale=1.0, freeze_hidden=False)
    e_k = torch.zeros((T, 18), device=device, dtype=torch.float32)
    s_k = torch.ones((T, 18), device=device, dtype=torch.float32)
    vep_k = torch.zeros((T, 18), device=device, dtype=torch.float32)
    r_k = torch.ones((T, 18), device=device, dtype=torch.float32)
    ys_k = torch.ones((T, 18), device=device, dtype=torch.float32)

    snaps = {}
    prev_feat = None
    block_drift = {}
    block_traces = {}

    t_k0 = time.perf_counter()
    # Run first 2 rows eagerly (t=0 sets n=1; t=1 activates EM & gauge transform)
    for t in range(2):
        ys_k[t] = kekf.y_std
        e_k[t], s_k[t], vep_k[t], r_k[t] = kekf.step_row(S_all[t], A_all[t], Y_all[t])

    # Try capturing steady-state (t >= 2) K-EKF write into a single CUDAGraph for true GPU write timing & speed
    idx_t = torch.tensor([2], device=device, dtype=torch.long)
    def steady_step():
        i = idx_t[0]
        ys_k.index_copy_(0, idx_t, kekf.y_std[None])
        ep_t, sp_t, vp_t, rp_t = kekf.step_row(S_all[i], A_all[i], Y_all[i])
        e_k.index_copy_(0, idx_t, ep_t[None])
        s_k.index_copy_(0, idx_t, sp_t[None])
        vep_k.index_copy_(0, idx_t, vp_t[None])
        r_k.index_copy_(0, idx_t, rp_t[None])
        idx_t.add_(1)

    state_tensors = [
        *kekf.W, *kekf.A, *kekf.B, *kekf.gamma, *kekf.beta, *kekf.P_gamma, *kekf.P_beta,
        kekf.n_seen, kekf.s_mean64, kekf.s_m2_64, kekf.y_mean64, kekf.y_m2_64,
        kekf.s_mean, kekf.s_std, kekf.y_mean, kekf.y_std, kekf.R_diag, kekf.R_em_sum, kekf.R_em_cnt,
        idx_t, ys_k, e_k, s_k, vep_k, r_k,
    ]
    used_graph = False
    try:
        step_fn = capture_steps([steady_step], optimizers=[], state_tensors=state_tensors)[0].replay
        used_graph = True
    except Exception as exc:
        print(f"[CUDAGraph capture skipped ({exc}); using eager]", flush=True)
        step_fn = steady_step

    t_prof0 = None
    kekf_us = 0.0
    for t in range(2, T):
        if t == 5000:
            torch.cuda.synchronize(); t_prof0 = time.perf_counter()
        step_fn()
        if t == 5999:
            torch.cuda.synchronize(); kekf_us = (time.perf_counter() - t_prof0) * 1e6 / 1000.0

        step1 = t + 1
        if step1 % 1000 == 0:
            ep_idx = step1 // 1000 - 1
            if ep_idx in AUDIT_EPS:
                snaps[ep_idx] = kekf.snapshot()
        if step1 % 10000 == 0:
            blk = step1 // 10000
            with torch.no_grad():
                _, feat = kekf.forward_batch_norm(S_probe, A_probe)
                drift = float((feat - prev_feat).norm() / (feat.norm() + 1e-12)) if prev_feat is not None else float("nan")
                prev_feat = feat.clone()
            block_drift[blk] = drift
            block_traces[blk] = kekf.diag_summary()

    torch.cuda.synchronize()
    t_kekf_tot = time.perf_counter() - t_k0
    print(f"\n== K-EKF 100k pass (graph={used_graph}) finished in {t_kekf_tot:.1f}s ({T/t_kekf_tot:.0f} writes/s, measured {kekf_us:.1f} us/write) ==", flush=True)

    # Also run exact v4 replayed AdamW (8 x 256) on the same 100k tape for matched block-by-block prequential comparison
    t_a0 = time.perf_counter()
    e_adam, ys_adam, adam_us = run_v4_adam_tape(S_all, A_all, Y_all, device, seed=1)
    torch.cuda.synchronize()
    t_adam_tot = time.perf_counter() - t_a0
    print(f"== v4 Replayed AdamW (8x256) 100k finished in {t_adam_tot:.1f}s ({T/t_adam_tot:.0f} turns/s, measured {adam_us:.1f} us/turn) ==", flush=True)

    # ---- 1. Block-by-block prequential miss & calibration table ----
    back_all = S_all[:, 1].abs() >= 1.57
    print("\n================ PREQUENTIAL NEXT-ROW MISS & CALIBRATION (100k tape) ================", flush=True)
    windows = [(1, 2000, "0-2k"), (2000, 5000, "2-5k"), (5000, 10000, "5-10k")] + [
        (b * 10000, (b + 1) * 10000, f"{b*10}-{(b+1)*10}k") for b in range(1, 10)
    ] + [(50000, 100000, "50-100k")]
    for a, b, lbl in windows:
        yk = Y_all[a:b]
        dyn_var = float((yk[:, :-1] - yk[:, :-1].mean(0)).square().sum(1).mean())
        rew_var = float((yk[:, -1] - yk[:, -1].mean()).square().mean())
        ek, ea, ysr = e_k[a:b], e_adam[a:b], ys_adam[a:b]
        r2_kd = 1.0 - float(ek[:, :-1].square().sum(1).mean()) / max(dyn_var, 1e-12)
        r2_kr = 1.0 - float(ek[:, -1].square().mean()) / max(rew_var, 1e-12)
        r2_ad = 1.0 - float(ea[:, :-1].square().sum(1).mean()) / max(dyn_var, 1e-12)
        r2_ar = 1.0 - float(ea[:, -1].square().mean()) / max(rew_var, 1e-12)
        rmse_k = float((ek / ysr).square().mean().sqrt())
        rmse_a = float((ea / ysr).square().mean().sqrt())
        ratio = rmse_k / max(rmse_a, 1e-12)

        z2 = ek.square() / s_k[a:b].clamp(min=1e-12)
        cal_all = float(z2.mean())
        bk = back_all[a:b]
        cal_up = float(z2[~bk].mean()) if (~bk).any() else float("nan")
        cal_bk = float(z2[bk].mean()) if bk.any() else float("nan")
        ep_share = float((vep_k[a:b] / s_k[a:b].clamp(min=1e-12)).mean())
        rk_norm = float((r_k[a:b] / (ysr * ysr)).mean())
        rk_sp = spearman_torch(s_k[a:b].sum(1), ek.square().sum(1))
        print(
            f"  {lbl:7s} | normRMSE KEKF={rmse_k:.3f} vs Adam={rmse_a:.3f} ({ratio:.2f}x) | "
            f"R2(d/r) KEKF={r2_kd:.3f}/{r2_kr:.3f} Adam={r2_ad:.3f}/{r2_ar:.3f} | "
            f"cal e2/S={cal_all:.2f} (up={cal_up:.2f}, bk={cal_bk:.2f}) sp(S,e2)={rk_sp:+.2f} ep_sh={ep_share:.2f} R_n={rk_norm:.4f}",
            flush=True,
        )

    # ---- 2. Layerwise uncertainty trace & feature drift diagnostics ----
    print("\n================ LAYERWISE TRACE & FEATURE DRIFT ================", flush=True)
    for blk in range(1, 11):
        trs, min_a, min_b = block_traces[blk]
        print(
            f"  t={blk*10:3d}k | tr(P)/tr(P0): L0={trs[0]:.4f} L1={trs[1]:.4f} L2={trs[2]:.4f} L3={trs[3]:.4f} "
            f"| feat_drift={block_drift[blk]:.4f} | min_eig(A={min_a:.2e}, B={min_b:.2e})",
            flush=True,
        )

    # ---- 3. Simulator slopes against v4 saved ckpts at ep 10, 19, 29, 39, 49 ----
    print("\n================ SIMULATOR SLOPES (FD +-0.05 on next 500 unseen rows) ================", flush=True)
    env = gym.make("HalfCheetah-v4")
    model = env.unwrapped.model
    for ep in AUDIT_EPS:
        v4_ck = torch.load(os.path.join(TAPE_DIR, f"ckpt_ep{ep:02d}.pt"), map_location=device, weights_only=False)
        eval_slopes_on_ckpt(model, S_all, A_all, Y_all, ep, snaps[ep], v4_ck, device)
    env.close()

    print(f"\n== Total runtime: {time.perf_counter()-t0:.1f}s | Write speed: K-EKF {kekf_us:.1f} us/row vs Adam 8x256 {adam_us:.1f} us/turn ==", flush=True)


if __name__ == "__main__":
    main()
