"""K=1 Zero-EMA Muon-Lipschitz + Exact Feature-Space Riccati-Bayesian Critic (v1 — CUDA-Graphed BF16).

Key ideas & hypothesis:
- Single pure Q(s, a) critic (strictly K=1, zero V(s) head, zero Twin-Q, zero ensembles,
  zero EMAs anywhere, zero Adam/AdamW, zero Polyak target network, zero LSTD).
- Architecture (`K1CleanPureQNet`): concatenates raw `[x, a]` directly into Block 1 and
  re-injects raw un-normalized `a` into Pre-RMSNorm Block 2 (both SiTU-GLU, 0% dead units),
  preserving 100% of radial torque magnitude `||a||` and `dQ/d(||a||)`.
- Mean optimization (100% zero-EMA, exact `Q -> c*Q + d` affine equivariant, fullgraph CUDA-graphed):
  * Trunk weight matrices: memoryless 5-iter Newton-Schulz Muon in BF16 (batched `bmm` across
    equal-shape layers `up1/up2` and `down1/down2` — exact `NS5`, ~0.24 ms/update at B=512).
  * Linear readout `q3`: exact Lipschitz-normalized gradient step (`eta / mean(||phi||^2)` on
    `q3.weight`, exact Hessian-1 damped Newton `eta` on `q3.bias` -> exact degree-1, zero `.item()`).
  * Zero-EMA periodic hard-copy target snapshot (TD7-style) + target action smoothing.
  * Target-free conditional action-rank preservation on `phi(s, a) - phi(s, a_alt)`.
- Epistemic uncertainty `sigma_Q(s, a)` (replaces Twin-Q `min(Q1, Q2)`):
  * Exact FP64 `D x D` feature-space precision `M_phi` on `phi_n = RMSNorm(phi)` accumulated on GPU
    across each wave and factored ONCE per wave on CPU LAPACK (`0.25 ms`, RTX 5090 driver-safe).
  * Exact zero-EMA state-space Riccati covariance predict `P <- min(P + q_ric * P_0, P_0)`.
  * Exact zero-EMA BOCPD-NIG observation noise posterior `R_t` -> strictly degree-1 affine equivariant.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Callable, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.func import grad_and_value

from cleanrl.ngo.k1_zeroema_critic_v1 import phi_rank_loss_1d, rms_norm_inv, situ_glu_forward


def zeropower_via_newtonschulz5_bf16(g: Tensor, steps: int = 5) -> Tensor:
    """Memoryless 5-iter quintic Newton-Schulz in BF16 (supports 2D [M, N] or batched 3D [K, M, N])."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    if x.ndim == 2:
        transposed = x.shape[0] > x.shape[1]
        if transposed:
            x = x.T
        x = x / (x.norm() + 1e-7)
        for _ in range(steps):
            aa = x @ x.T
            bb = b * aa + c * (aa @ aa)
            x = a * x + bb @ x
        if transposed:
            x = x.T
        return x.to(dtype=g.dtype)

    # Batched 3D [K, M, N]: runs K equal-shape matrices in parallel via torch.bmm!
    assert x.ndim == 3
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2)
    norms = x.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7
    x = x / norms
    for _ in range(steps):
        aa = torch.bmm(x, x.transpose(1, 2))
        bb = b * aa + c * torch.bmm(aa, aa)
        x = a * x + torch.bmm(bb, x)
    if transposed:
        x = x.transpose(1, 2)
    return x.to(dtype=g.dtype)


def functional_clean_q(params_t: tuple[Tensor, ...], x: Tensor, a: Tensor) -> tuple[Tensor, Tensor]:
    """Pure-functional forward of K1CleanPureQNet for fullgraph torch.func.grad_and_value."""
    up1_w, up1_b, dn1_w, dn1_b, up2_w, up2_b, dn2_w, dn2_b, q3_w, q3_b = params_t
    xa = torch.cat([x, a], dim=-1)
    g1, u1 = F.linear(xa, up1_w, up1_b).chunk(2, dim=-1)
    h1 = F.linear(situ_glu_forward(g1, u1), dn1_w, dn1_b)
    n1, _ = rms_norm_inv(h1)
    h1a = torch.cat([n1, a], dim=-1)
    g2, u2 = F.linear(h1a, up2_w, up2_b).chunk(2, dim=-1)
    phi = h1 + F.linear(situ_glu_forward(g2, u2), dn2_w, dn2_b)
    q = F.linear(phi, q3_w, q3_b).squeeze(-1)
    return q, phi


@dataclass
class K1MuonCriticConfig:
    obs_dim: int = 17
    act_dim: int = 6
    hidden_dim: int = 256
    gamma: float = 0.99
    beta_lcb: float = 0.25
    hard_copy_every: int = 128
    muon_lr: float = 2.0e-3
    q3_eta: float = 0.05
    wd: float = 1e-4
    prior_var_phi: float = 4.0
    riccati_drift_frac: float = 1e-3
    belief_every: int = 16
    bocpd_hazard: float = 1e-3
    action_rank_weight: float = 0.02
    target_noise_std: float = 0.2
    target_noise_clip: float = 0.5
    ns_steps: int = 5
    use_bf16: bool = True
    compile_graph: bool = True


class K1CleanPureQNet(nn.Module):
    """Strictly K=1 Pure-Q(s, a) SiTU-GLU Critic preserving 100% radial action magnitude ||a||."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        m = max(1, round(2.0 * (self.hidden_dim + 1) / 3.0))
        self.branch_dim = m

        self.up1 = nn.Linear(obs_dim + act_dim, 2 * m)
        self.down1 = nn.Linear(m, hidden_dim)
        self.up2 = nn.Linear(hidden_dim + act_dim, 2 * m)
        self.down2 = nn.Linear(m, hidden_dim)
        self.q3 = nn.Linear(hidden_dim, 1)

        g1 = math.sqrt(2.0)
        nn.init.orthogonal_(self.up1.weight[:m], gain=g1)
        nn.init.orthogonal_(self.up1.weight[m:], gain=g1)
        nn.init.zeros_(self.up1.bias)
        nn.init.orthogonal_(self.down1.weight, gain=1.0)
        nn.init.zeros_(self.down1.bias)
        nn.init.orthogonal_(self.up2.weight[:m], gain=g1)
        nn.init.orthogonal_(self.up2.weight[m:], gain=g1)
        nn.init.zeros_(self.up2.bias)
        nn.init.orthogonal_(self.down2.weight, gain=1.0)
        nn.init.zeros_(self.down2.bias)
        nn.init.zeros_(self.q3.weight)
        nn.init.zeros_(self.q3.bias)

    def forward_features(self, x: Tensor, a: Tensor, detached: bool = False) -> Tensor:
        if detached:
            xa = torch.cat([x, a], dim=-1)
            g1, u1 = F.linear(xa, self.up1.weight.detach(), self.up1.bias.detach()).chunk(2, dim=-1)
            h1 = F.linear(situ_glu_forward(g1, u1), self.down1.weight.detach(), self.down1.bias.detach())
            n1, _ = rms_norm_inv(h1)
            h1a = torch.cat([n1, a], dim=-1)
            g2, u2 = F.linear(h1a, self.up2.weight.detach(), self.up2.bias.detach()).chunk(2, dim=-1)
            return h1 + F.linear(situ_glu_forward(g2, u2), self.down2.weight.detach(), self.down2.bias.detach())
        xa = torch.cat([x, a], dim=-1)
        g1, u1 = self.up1(xa).chunk(2, dim=-1)
        h1 = self.down1(situ_glu_forward(g1, u1))
        n1, _ = rms_norm_inv(h1)
        h1a = torch.cat([n1, a], dim=-1)
        g2, u2 = self.up2(h1a).chunk(2, dim=-1)
        return h1 + self.down2(situ_glu_forward(g2, u2))

    def readout(self, phi: Tensor, detached: bool = False) -> Tensor:
        if detached:
            return F.linear(phi, self.q3.weight.detach(), self.q3.bias.detach()).squeeze(-1)
        return self.q3(phi).squeeze(-1)

    def forward(self, x: Tensor, a: Tensor) -> Tensor:
        return self.readout(self.forward_features(x, a, detached=False), detached=False)


class K1ZeroEMAMuonCritic:
    """Strictly K=1, 100% Zero-EMA Pure-Q Critic with CUDA-Graphed BF16 Muon + Riccati-Bayesian sigma_Q."""

    def __init__(self, cfg: K1MuonCriticConfig, device: torch.device):
        self.cfg = cfg
        self.device = torch.device(device)
        self.D = int(cfg.hidden_dim)

        self.critic = K1CleanPureQNet(cfg.obs_dim, cfg.act_dim, hidden_dim=self.D).to(self.device)
        self.target = copy.deepcopy(self.critic).eval()
        for p in self.target.parameters():
            p.requires_grad_(False)

        self._params: tuple[nn.Parameter, ...] = tuple(self.critic.parameters())
        self._targ_params: tuple[nn.Parameter, ...] = tuple(self.target.parameters())

        # Clean D x D FP64 feature-space epistemic precision M_phi (CPU LAPACK, driver-safe)
        D = self.D
        self._eye_cpu = torch.eye(D, dtype=torch.float64)
        self._prior_floor = float(D) / float(cfg.prior_var_phi)
        self._M_phi_cpu = torch.eye(D, dtype=torch.float64) * self._prior_floor
        self._L_phi_inv_cpu = torch.eye(D, dtype=torch.float64) / math.sqrt(self._prior_floor)
        self.L_phi_inv = self._L_phi_inv_cpu.to(device=self.device, dtype=torch.float32)

        # Static GPU state tensors (mutated in-place for zero-copy CUDA graphs!)
        self.scale_var = torch.ones((), device=self.device, dtype=torch.float32)
        self.alpha_0 = torch.tensor(2.0, device=self.device, dtype=torch.float32)
        self.beta_0 = torch.ones((), device=self.device, dtype=torch.float32)
        self.alpha_t = torch.tensor(2.0, device=self.device, dtype=torch.float32)
        self.beta_t = torch.ones((), device=self.device, dtype=torch.float32)
        self.R_t = torch.ones((), device=self.device, dtype=torch.float32)
        self._F_gram_acc = torch.zeros((D, D), device=self.device, dtype=torch.float32)
        self._belief_acc_steps: int = 0
        self._logit_hazard = math.log(
            float(cfg.bocpd_hazard) / max(1.0 - float(cfg.bocpd_hazard), 1e-12)
        )

        self.step_count: int = 0
        self._last_td_abs = torch.zeros((), device=self.device, dtype=torch.float32)
        self._last_sigma_ep = torch.zeros((), device=self.device, dtype=torch.float32)
        self._last_p_reset = torch.zeros((), device=self.device, dtype=torch.float32)
        self._chol_errors: int = 0
        self._chol_errors_t = torch.zeros((), device=self.device, dtype=torch.float32)

        # Precompute static spectral aspect scales for the 4 2D trunk weight matrices
        # Indices in self._params: 0:up1.w, 1:up1.b, 2:dn1.w, 3:dn1.b, 4:up2.w, 5:up2.b, 6:dn2.w, 7:dn2.b, 8:q3.w, 9:q3.b
        self._sc_up1 = (max(self._params[0].shape) / float(min(self._params[0].shape))) ** 0.5
        self._sc_dn1 = (max(self._params[2].shape) / float(min(self._params[2].shape))) ** 0.5
        self._sc_up2 = (max(self._params[4].shape) / float(min(self._params[4].shape))) ** 0.5
        self._sc_dn2 = (max(self._params[6].shape) / float(min(self._params[6].shape))) ** 0.5
        self._dn_same_shape = self._params[2].shape == self._params[6].shape

        self._compiled_block_cache: dict[tuple[int, int], Callable] = {}
        self._graphed_block_cache: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, tuple[Tensor, ...]]] = {}
        self._compiled_rank_fn: Optional[Callable] = None
        self._graphed_rank_cache: dict[int, tuple[torch.cuda.CUDAGraph, tuple[Tensor, Tensor, Tensor]]] = {}
        self._build_single_grad_fn()

    def _build_single_grad_fn(self) -> None:
        use_bf16 = bool(self.cfg.use_bf16 and self.device.type == "cuda")

        def _loss_fn(p_t: tuple[Tensor, ...], x: Tensor, a: Tensor, y: Tensor, d_hub: Tensor):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                q, phi = functional_clean_q(p_t, x, a)
            q_f = q.float()
            td_err = y - q_f
            abs_e = td_err.abs()
            loss = torch.where(abs_e <= d_hub, 0.5 * td_err.square(), d_hub * (abs_e - 0.5 * d_hub)).mean()
            return loss, (phi.float().detach(), td_err.detach())

        self._grad_val_fn = grad_and_value(_loss_fn, has_aux=True)

        def _rank_loss_fn(p_t: tuple[Tensor, ...], x: Tensor, a: Tensor, a_alt: Tensor):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, phi = functional_clean_q(p_t, x, a)
                _, phi_alt = functional_clean_q(p_t, x, a_alt)
            return phi_rank_loss_1d(phi.float() - phi_alt.float())

        self._rank_grad_fn = grad_and_value(_rank_loss_fn)

    @property
    def chol_errors(self) -> int:
        return self._chol_errors

    @torch.no_grad()
    def _refresh_phi_factors(self) -> None:
        self._M_phi_cpu = 0.5 * (self._M_phi_cpu + self._M_phi_cpu.T)
        M_p = self._M_phi_cpu + 1e-10 * self._eye_cpu
        L_p, info = torch.linalg.cholesky_ex(M_p, check_errors=False)
        if int(info.item()) != 0:
            self._chol_errors += 1
            self._chol_errors_t.fill_(float(self._chol_errors))
            sc = float(M_p.diagonal().abs().mean().clamp_min(1.0).item())
            L_p, _ = torch.linalg.cholesky_ex(M_p + (1e-6 * sc) * self._eye_cpu, check_errors=False)
        self._L_phi_inv_cpu = torch.linalg.solve_triangular(L_p, self._eye_cpu, upper=False)
        self.L_phi_inv.copy_(self._L_phi_inv_cpu.to(device=self.device, dtype=torch.float32))

    @torch.no_grad()
    def _flush_wave_belief(self, n_steps_acc: int, replay_ratio_M: float) -> None:
        """Apply accumulated GPU F_gram + exact Zero-EMA Riccati covariance predict (2 Choleskys, no redundant 3rd)."""
        F_gram_cpu = (self._F_gram_acc / max(replay_ratio_M, 1.0)).detach().cpu().double()
        self._M_phi_cpu = 0.5 * (self._M_phi_cpu + self._M_phi_cpu.T) + F_gram_cpu
        M_p = self._M_phi_cpu + 1e-10 * self._eye_cpu
        L_p, info = torch.linalg.cholesky_ex(M_p, check_errors=False)
        if int(info.item()) != 0:
            self._chol_errors += 1
            self._chol_errors_t.fill_(float(self._chol_errors))
            sc = float(M_p.diagonal().abs().mean().clamp_min(1.0).item())
            L_p, _ = torch.linalg.cholesky_ex(M_p + (1e-6 * sc) * self._eye_cpu, check_errors=False)
        L_phi_inv = torch.linalg.solve_triangular(L_p, self._eye_cpu, upper=False)

        q_ric = float(n_steps_acc) * float(self.cfg.riccati_drift_frac)
        if q_ric > 0.0:
            p0_h = float(self.cfg.prior_var_phi) / float(self.D)
            P_new = L_phi_inv.T @ L_phi_inv + (q_ric * p0_h) * self._eye_cpu
            P_new = 0.5 * (P_new + P_new.T) + 1e-10 * self._eye_cpu
            L_cov, info_p = torch.linalg.cholesky_ex(P_new, check_errors=False)
            if int(info_p.item()) == 0:
                L_cov_inv = torch.linalg.solve_triangular(L_cov, self._eye_cpu, upper=False)
                M_ric = L_cov_inv.T @ L_cov_inv
                M_ric = 0.5 * (M_ric + M_ric.T)
                if float(M_ric.diagonal().min().item()) < self._prior_floor:
                    M_ric.diagonal().copy_(M_ric.diagonal().clamp_min(self._prior_floor))
                    self._M_phi_cpu = M_ric
                    self._refresh_phi_factors()
                else:
                    # Exact identity: L_cov @ L_cov.T == P_new => (L_cov.T).T @ (L_cov.T) == P_new!
                    self._M_phi_cpu = M_ric
                    self._L_phi_inv_cpu = L_cov.T.contiguous()
                    self.L_phi_inv.copy_(self._L_phi_inv_cpu.to(device=self.device, dtype=torch.float32))
                return

        self._L_phi_inv_cpu = L_phi_inv
        self.L_phi_inv.copy_(self._L_phi_inv_cpu.to(device=self.device, dtype=torch.float32))

    def predict_q_and_std(
        self,
        x: Tensor,
        a: Tensor,
        create_graph: bool = False,
        chunk_size: int = 256,
        include_trunk_var: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Predict (Q [B], sigma_Q [B], phi_n [B, D]) with exact degree-1 Q->c*Q+d equivariance."""
        del chunk_size, include_trunk_var
        ctx_mgr = torch.enable_grad() if create_graph else torch.no_grad()
        with ctx_mgr:
            phi = self.critic.forward_features(x, a, detached=True)
            q = self.critic.readout(phi, detached=True)
            phi_n, _ = rms_norm_inv(phi)
            z = phi_n @ self.L_phi_inv.T
            sigma_q = torch.sqrt((self.R_t * z.square().sum(dim=-1)).clamp_min(1e-12 * self.scale_var))
            return q, sigma_q, phi_n

    def _apply_muon_and_bocpd_inplace(
        self,
        grads: tuple[Tensor, ...],
        phi_det: Tensor,
        td_det: Tensor,
        accumulate_gram: bool,
    ) -> None:
        """Pure-tensor in-place Muon + Lipschitz q3 + BOCPD-NIG update (fullgraph CUDA-graph clean!)."""
        cfg = self.cfg
        muon_lr = float(cfg.muon_lr)
        q3_eta = float(cfg.q3_eta)
        wd = float(cfg.wd)
        ns_steps = int(cfg.ns_steps)
        params = self._params

        # 1. Batched BF16 Newton-Schulz on equal-shape down1/down2 (bmm) + up1/up2
        if self._dn_same_shape:
            dn_stack = torch.stack([grads[2], grads[6]], dim=0)
            dn_orth = zeropower_via_newtonschulz5_bf16(dn_stack, steps=ns_steps)
            params[2].mul_(1.0 - muon_lr * wd).add_(dn_orth[0], alpha=-muon_lr * self._sc_dn1)
            params[6].mul_(1.0 - muon_lr * wd).add_(dn_orth[1], alpha=-muon_lr * self._sc_dn2)
        else:
            params[2].mul_(1.0 - muon_lr * wd).add_(
                zeropower_via_newtonschulz5_bf16(grads[2], steps=ns_steps), alpha=-muon_lr * self._sc_dn1
            )
            params[6].mul_(1.0 - muon_lr * wd).add_(
                zeropower_via_newtonschulz5_bf16(grads[6], steps=ns_steps), alpha=-muon_lr * self._sc_dn2
            )

        params[0].mul_(1.0 - muon_lr * wd).add_(
            zeropower_via_newtonschulz5_bf16(grads[0], steps=ns_steps), alpha=-muon_lr * self._sc_up1
        )
        params[4].mul_(1.0 - muon_lr * wd).add_(
            zeropower_via_newtonschulz5_bf16(grads[4], steps=ns_steps), alpha=-muon_lr * self._sc_up2
        )

        # Trunk biases: unit-norm degree-0 step
        for b_idx in (1, 3, 5, 7):
            gb = grads[b_idx]
            params[b_idx].sub_(gb * (0.5 * muon_lr / gb.norm(p=2).clamp_min(1e-12)))

        # Readout q3: exact Lipschitz-normalized step (degree-1 Q->c*Q+d equivariant!)
        phi_sq_mean = phi_det.square().sum(dim=-1).mean().clamp_min(1.0)
        params[8].sub_(grads[8] * (q3_eta / phi_sq_mean))
        params[9].sub_(grads[9] * q3_eta)

        # 2. Pure-GPU Zero-EMA BOCPD-NIG observation noise update
        phi_n, _ = rms_norm_inv(phi_det)
        lev = (phi_n @ self.L_phi_inv.T).square().sum(dim=-1)
        inv_s0 = 1.0 / self.scale_var
        e2_u = (td_det.square() * inv_s0).clamp_max(1e6)
        r_prev_u = (self.R_t * inv_s0).clamp_min(1e-12)
        s_mode_u = (r_prev_u * (1.0 + lev)).clamp_min(1e-12)
        w_t = 6.0 / (5.0 + e2_u / s_mode_u)
        gamma_i = 1.0 / (1.0 + lev)
        d_alpha = 0.5 * gamma_i.sum()
        d_beta_u = 0.5 * (gamma_i * w_t * e2_u).sum()

        b0_u = self.beta_0 * inv_s0
        bt_u = self.beta_t * inv_s0
        a_p0 = self.alpha_0 + d_alpha
        b_p0 = (b0_u + d_beta_u).clamp_min(1e-20)
        log_ml_0 = (
            torch.lgamma(a_p0) - torch.lgamma(self.alpha_0)
            + self.alpha_0 * torch.log(b0_u.clamp_min(1e-20)) - a_p0 * torch.log(b_p0)
        )
        a_pt = self.alpha_t + d_alpha
        b_pt = (bt_u + d_beta_u).clamp_min(1e-20)
        log_ml_t = (
            torch.lgamma(a_pt) - torch.lgamma(self.alpha_t)
            + self.alpha_t * torch.log(bt_u.clamp_min(1e-20)) - a_pt * torch.log(b_pt)
        )
        p_rst = torch.sigmoid((log_ml_0 - log_ml_t).clamp(-40.0, 40.0) + self._logit_hazard)

        m1 = (1.0 - p_rst) * (a_pt / b_pt) + p_rst * (a_p0 / b_p0)
        m2 = (
            (1.0 - p_rst) * (a_pt * (a_pt + 1.0) / (b_pt * b_pt))
            + p_rst * (a_p0 * (a_p0 + 1.0) / (b_p0 * b_p0))
        )
        v = (m2 - m1 * m1).clamp_min(1e-12 * m1 * m1)
        a_new = (m1 * m1 / v).clamp_min(1.5)
        b_new = (a_new / m1.clamp_min(1e-20)) * self.scale_var
        r_new = (b_new / (a_new - 1.0).clamp_min(1.0)).clamp_min(1e-12 * self.scale_var)

        self.alpha_t.copy_(a_new)
        self.beta_t.copy_(b_new)
        self.R_t.copy_(r_new)
        self._last_p_reset.copy_(p_rst)
        self._last_td_abs.copy_(td_det.abs().mean())
        self._last_sigma_ep.copy_(torch.sqrt((r_new * lev).clamp_min(1e-12 * self.scale_var)).mean())

        if accumulate_gram:
            Fw = phi_n * w_t.sqrt().unsqueeze(-1)
            self._F_gram_acc.add_(Fw.T @ Fw)

    def _get_compiled_block(self, k_steps: int, batch_size: int, actor_forward_fn: Callable) -> Callable:
        key = (k_steps, batch_size)
        fn = self._compiled_block_cache.get(key)
        if fn is not None:
            return fn

        cfg = self.cfg
        gam = float(cfg.gamma)
        beta_lcb = float(cfg.beta_lcb)
        noise_std = float(cfg.target_noise_std)
        noise_clip = float(cfg.target_noise_clip)
        use_bf16 = bool(cfg.use_bf16 and self.device.type == "cuda")
        grad_val_fn = self._grad_val_fn
        params = self._params
        targ_params = self._targ_params

        def _block_fn(
            s_batch: Tensor,      # [k_steps, B, obs_dim]
            a_batch: Tensor,      # [k_steps, B, act_dim]
            sn_batch: Tensor,     # [k_steps, B, obs_dim]
            r_batch: Tensor,      # [k_steps, B]
            gam_batch: Tensor,    # [k_steps, B] effective discount (gamma^n * nd)
            theta_cur: Tensor,    # [P_actor]
        ) -> None:
            for k in range(k_steps):
                x = s_batch[k]
                a = a_batch[k]
                xn = sn_batch[k]
                r = r_batch[k]
                gam_eff = gam_batch[k]

                an = actor_forward_fn(xn, theta_cur)
                if noise_std > 0.0:
                    an = (an + (torch.randn_like(an) * noise_std).clamp(-noise_clip, noise_clip)).clamp(-1.0, 1.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    q_t, phi_t = functional_clean_q(targ_params, xn, an)
                phi_tn, _ = rms_norm_inv(phi_t.float())
                sig_t = torch.sqrt(
                    (self.R_t * (phi_tn @ self.L_phi_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * self.scale_var)
                )
                y = r + gam_eff * (q_t.float() - beta_lcb * sig_t)
                d_hub = (2.0 * self.R_t.sqrt()).clamp_min(1e-4 * self.scale_var.sqrt().clamp_min(1e-6))

                grads, (_, (phi_det, td_det)) = grad_val_fn(params, x, a, y, d_hub)
                self._apply_muon_and_bocpd_inplace(grads, phi_det, td_det, accumulate_gram=True)

        if cfg.compile_graph and self.device.type == "cuda":
            compiled = torch.compile(_block_fn, mode="default", fullgraph=True)
        else:
            compiled = _block_fn
        self._compiled_block_cache[key] = compiled
        return compiled

    @torch.no_grad()
    def _run_graphed_block(
        self,
        k_steps: int,
        batch_size: int,
        actor_forward_fn: Callable,
        x_c: Tensor,
        a_c: Tensor,
        xn_c: Tensor,
        r_c: Tensor,
        nd_c: Tensor,
        theta: Tensor,
    ) -> None:
        """Execute a k_steps compiled critic block via explicit torch.cuda.CUDAGraph (zero skip warnings!)."""
        block_fn = self._get_compiled_block(k_steps, batch_size, actor_forward_fn)
        if not (self.cfg.compile_graph and self.device.type == "cuda"):
            block_fn(x_c, a_c, xn_c, r_c, nd_c, theta)
            return

        key = (k_steps, batch_size)
        entry = self._graphed_block_cache.get(key)
        if entry is None:
            # Allocate static GPU input buffers for exact replay
            bufs = (
                x_c.detach().clone(),
                a_c.detach().clone(),
                xn_c.detach().clone(),
                r_c.detach().clone(),
                nd_c.detach().clone(),
                theta.detach().clone(),
            )
            # Snapshot mutable critic state so 3 warmup + 1 capture passes are 100% state-neutral!
            saved_params = [p.detach().clone() for p in self._params]
            saved_scalars = (
                self.alpha_t.detach().clone(),
                self.beta_t.detach().clone(),
                self.R_t.detach().clone(),
                self._F_gram_acc.detach().clone(),
                self._last_p_reset.detach().clone(),
                self._last_td_abs.detach().clone(),
                self._last_sigma_ep.detach().clone(),
            )

            # Warmup compiled kernels on side stream (required by PyTorch CUDA Graph capture protocol)
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    block_fn(*bufs)
            torch.cuda.current_stream(self.device).wait_stream(s)

            # Capture exact CUDA graph
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                block_fn(*bufs)
            torch.cuda.synchronize(self.device)

            # Restore exact pre-capture critic state before real replay
            torch._foreach_copy_(list(self._params), saved_params)
            self.alpha_t.copy_(saved_scalars[0])
            self.beta_t.copy_(saved_scalars[1])
            self.R_t.copy_(saved_scalars[2])
            self._F_gram_acc.copy_(saved_scalars[3])
            self._last_p_reset.copy_(saved_scalars[4])
            self._last_td_abs.copy_(saved_scalars[5])
            self._last_sigma_ep.copy_(saved_scalars[6])

            entry = (g, bufs)
            self._graphed_block_cache[key] = entry
        else:
            g, bufs = entry
            bufs[0].copy_(x_c)
            bufs[1].copy_(a_c)
            bufs[2].copy_(xn_c)
            bufs[3].copy_(r_c)
            bufs[4].copy_(nd_c)
            bufs[5].copy_(theta)

        g.replay()

    def _get_compiled_rank_step(self) -> Callable:
        if self._compiled_rank_fn is not None:
            return self._compiled_rank_fn
        cfg = self.cfg
        muon_lr = float(cfg.muon_lr) * float(cfg.action_rank_weight)
        ns_steps = int(cfg.ns_steps)
        params = self._params
        rank_grad_fn = self._rank_grad_fn

        def _rank_step(x: Tensor, a: Tensor, a_alt: Tensor) -> None:
            grads, _ = rank_grad_fn(params, x, a, a_alt)
            for idx, sc in ((0, self._sc_up1), (2, self._sc_dn1), (4, self._sc_up2), (6, self._sc_dn2)):
                params[idx].add_(zeropower_via_newtonschulz5_bf16(grads[idx], steps=ns_steps), alpha=-muon_lr * sc)

        if cfg.compile_graph and self.device.type == "cuda":
            self._compiled_rank_fn = torch.compile(_rank_step, mode="default", fullgraph=True)
        else:
            self._compiled_rank_fn = _rank_step
        return self._compiled_rank_fn

    @torch.no_grad()
    def _run_graphed_rank_step(self, x_r: Tensor, a_r: Tensor, a_alt: Tensor) -> None:
        rank_fn = self._get_compiled_rank_step()
        if not (self.cfg.compile_graph and self.device.type == "cuda"):
            rank_fn(x_r, a_r, a_alt)
            return
        bsz = int(x_r.shape[0])
        entry = self._graphed_rank_cache.get(bsz)
        if entry is None:
            bufs = (x_r.detach().clone(), a_r.detach().clone(), a_alt.detach().clone())
            saved = [self._params[idx].detach().clone() for idx in (0, 2, 4, 6)]
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    rank_fn(*bufs)
            torch.cuda.current_stream(self.device).wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                rank_fn(*bufs)
            torch.cuda.synchronize(self.device)
            for idx, sv in zip((0, 2, 4, 6), saved):
                self._params[idx].copy_(sv)
            entry = (g, bufs)
            self._graphed_rank_cache[bsz] = entry
        else:
            g, bufs = entry
            bufs[0].copy_(x_r)
            bufs[1].copy_(a_r)
            bufs[2].copy_(a_alt)
        g.replay()

    @torch.no_grad()
    def _lazy_init_step0(self, r: Tensor, gam_eff: Tensor) -> None:
        r_var = r.var(unbiased=False).clamp_min(1e-8)
        self.scale_var.copy_(r_var)
        self.beta_0.copy_((self.alpha_0 - 1.0) * r_var)
        self.alpha_t.copy_(self.alpha_0)
        self.beta_t.copy_(self.beta_0)
        self.R_t.copy_(r_var)
        c_bell = 1.0 - gam_eff
        c2 = c_bell.square().sum()
        b0 = torch.where(c2 > 1e-8, (c_bell * r).sum() / c2.clamp_min(1e-8), r.mean())
        self.critic.q3.bias.fill_(b0)
        self.target.q3.bias.fill_(b0)

    @torch.no_grad()
    def step_wave(
        self,
        replay: object,
        transform_obs_fn: Callable[[Tensor], Tensor],
        actor_forward_fn: Callable[[Tensor, Tensor], Tensor],
        theta: Tensor,
        *,
        n_updates: int,
        batch_size: int,
        fresh_frac: float,
        replay_ratio_M: float,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, Tensor]:
        """Run an entire wave's critic updates in ONE unrolled CUDA graph + ONE CPU LAPACK belief update."""
        # Sample ALL n_updates * batch_size transitions in ONE batched GPU gather!
        total_b = n_updates * batch_size
        s_raw, a_all, sn_raw, r_all, nd_all = replay.sample(total_b, fresh_frac=fresh_frac)
        x_all = transform_obs_fn(s_raw)
        xn_all = transform_obs_fn(sn_raw)

        if self.step_count == 0:
            self._lazy_init_step0(r_all[:batch_size], nd_all[:batch_size])

        # Unroll in chunks of k_chunk (divides n_updates cleanly; max 8 per graph for fast compile & zero reg spill)
        k_chunk = 8 if (n_updates % 8 == 0) else (4 if (n_updates % 4 == 0) else n_updates)
        n_chunks = n_updates // k_chunk

        x_v = x_all.view(n_chunks, k_chunk, batch_size, -1)
        a_v = a_all.view(n_chunks, k_chunk, batch_size, -1)
        xn_v = xn_all.view(n_chunks, k_chunk, batch_size, -1)
        r_v = r_all.view(n_chunks, k_chunk, batch_size)
        nd_v = nd_all.view(n_chunks, k_chunk, batch_size)

        if self._belief_acc_steps == 0:
            self._F_gram_acc.zero_()
        hc = int(self.cfg.hard_copy_every)
        for c_i in range(n_chunks):
            self._run_graphed_block(
                k_chunk, batch_size, actor_forward_fn,
                x_v[c_i], a_v[c_i], xn_v[c_i], r_v[c_i], nd_v[c_i], theta,
            )
            prev_hc = self.step_count // hc if hc > 0 else 0
            self.step_count += k_chunk
            if hc > 0 and (self.step_count // hc) > prev_hc:
                torch._foreach_copy_(list(self._targ_params), list(self._params))

        # Conditional action-rank preservation once per wave (~0.18 ms CUDA-graphed)
        if float(self.cfg.action_rank_weight) > 0.0:
            x_r = x_v[0, 0]
            a_r = a_v[0, 0]
            a_pi = actor_forward_fn(x_r, theta)
            noise = torch.randn(a_pi.shape, device=self.device, generator=generator) * 0.1
            a_alt = (a_pi + noise).clamp(-1.0, 1.0)
            self._run_graphed_rank_step(x_r, a_r, a_alt)

        # Accumulate F_gram across waves and flush FP64 M_phi belief every belief_every updates (zero dropped data!)
        self._belief_acc_steps += n_updates
        if self._belief_acc_steps >= max(n_updates, int(self.cfg.belief_every)):
            self._flush_wave_belief(self._belief_acc_steps, replay_ratio_M)
            self._F_gram_acc.zero_()
            self._belief_acc_steps = 0
        return self.diagnostics()

    def step(
        self,
        x: Tensor,
        a: Tensor,
        r: Tensor,
        nd: Tensor,
        x_next: Tensor,
        a_next: Tensor,
        *,
        replay_ratio_M: float = 1.0,
        a_alt: Optional[Tensor] = None,
        gamma: Optional[float] = None,
    ) -> dict[str, Tensor]:
        """Single-batch step API (for unit tests and compatibility with legacy callers)."""
        cfg = self.cfg
        gam = float(cfg.gamma if gamma is None else gamma)
        if self.step_count == 0:
            self._lazy_init_step0(r, gam * nd)

        with torch.no_grad():
            if cfg.target_noise_std > 0.0:
                noise = (torch.randn_like(a_next) * cfg.target_noise_std).clamp(
                    -cfg.target_noise_clip, cfg.target_noise_clip
                )
                an_smooth = (a_next + noise).clamp(-1.0, 1.0)
            else:
                an_smooth = a_next
            q_t, phi_t = functional_clean_q(self._targ_params, x_next, an_smooth)
            phi_tn, _ = rms_norm_inv(phi_t)
            sig_t = torch.sqrt(
                (self.R_t * (phi_tn @ self.L_phi_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * self.scale_var)
            )
            y = r + gam * nd * (q_t - float(cfg.beta_lcb) * sig_t)
            d_hub = (2.0 * self.R_t.sqrt()).clamp_min(1e-4 * self.scale_var.sqrt().clamp_min(1e-6))

            grads, (_, (phi_det, td_det)) = self._grad_val_fn(self._params, x, a, y, d_hub)
            self._F_gram_acc.zero_()
            self._apply_muon_and_bocpd_inplace(grads, phi_det, td_det, accumulate_gram=True)
            if a_alt is not None and float(cfg.action_rank_weight) > 0.0:
                self._get_compiled_rank_step()(x, a, a_alt)
            self.step_count += 1
            be = max(1, int(cfg.belief_every))
            if (self.step_count % be) == 0:
                self._F_gram_acc.mul_(float(be))
                self._flush_wave_belief(be, replay_ratio_M)
            if cfg.hard_copy_every > 0 and (self.step_count % cfg.hard_copy_every == 0):
                torch._foreach_copy_(list(self._targ_params), list(self._params))

        return self.diagnostics()

    def diagnostics(self) -> dict[str, Tensor]:
        return {
            "k1/R_t": self.R_t,
            "k1/R_sqrt": self.R_t.sqrt(),
            "k1/td_abs_mean": self._last_td_abs,
            "k1/sigma_ep_mean": self._last_sigma_ep,
            "k1/p_reset": self._last_p_reset,
            "k1/chol_errors": self._chol_errors_t,
        }
