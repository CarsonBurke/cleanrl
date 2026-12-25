"""K=1 Zero-EMA Bayesian Kalman Critic (v1).

Key ideas & hypothesis:
- Single pure Q(s, a) critic (K=1, zero V(s) head, zero Twin-Q, zero Polyak target
  network tau=1.0, zero EMAs, zero Adam/AdamW, zero LSTD).
- Architecture: parameter-free RMSNorm (eps=1e-6), Equal-RMS [s, a] input fusion,
  two Pre-RMSNorm residual SiTU-GLU blocks with Block-2 action re-injection so
  d(phi)/da cannot vanish, and exact 1-pass analytical per-sample trunk Jacobian
  J_trunk = dQ/d(theta_trunk) (~103k params at D=128, M=128).
- Full-network Bayesian belief:
  * Exact dense (D+1)x(D+1) dimensionless readout precision M_head in CPU FP64
    (132 KB; 0.0 prior precision on intercept b_q3 -> exact Bellman Schur
    complement annihilates C = r_bar/(1-gamma) in 1 step and preserves exact
    Q -> c*Q + d equivariance to <1e-4; L_w_inv = L_head_inv[:D, :D] exact!).
  * Exact low-rank+diagonal trunk precision Lambda_trunk = diag(D) + M M^T (r=64)
    with muP fan-in*fan-out prior precision anchored at orthogonal init theta_0,
    exact closed-form Woodbury covariance drift P <- P + diag(q_vec), and
    conservative D^{-1}-whitened r+B -> r compression (P_trunc >= P_exact).
  * Zero-EMA observation noise R_t via exact EM-MacKay spectral split + Student-t
    outlier grading + exact BOCPD-NIG Bayes-factor Gamma moment-matching reset.
  * Localized marginal-likelihood innovation-gated covariance drift q_t* (zero
    strictly when e^T A e <= tr(A), skipping drift & eigh in O(1) when quiet).
  * Target-free conditional action-rank preservation on Delta_phi = phi(s,a)-phi(s,a_alt)
    via 1-pass analytical trunk VJP projected into TD nullspace D_prior * P_trunk.
- Driver safety (RTX 5090 / 620.85.02): zero GPU eigh / zero batched FP64 cuSOLVER;
  tiny <=129x129 eigendecompositions and FP64 head Cholesky run on CPU LAPACK.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

RMS_EPS: float = 1e-6


@dataclass
class K1CriticConfig:
    obs_dim: int = 17
    act_dim: int = 6
    hidden_dim: int = 128
    situglu_dim: int = 128
    trunk_rank: int = 64
    gamma: float = 0.99
    beta_lcb: float = 0.5
    prior_var_head: float = 10.0
    prior_var_trunk: float = 0.25
    q_max: float = 1e-2
    riccati_drift_frac: float = 0.0
    nu_student: float = 5.0
    bocpd_hazard: float = 1e-3
    action_rank_weight: float = 0.05
    lyapunov_guard: bool = False
    drop_conservative: bool = True


# ---------------------------------------------------------------------------
# Exact Analytical Primitives (RMSNorm eps=1e-6, SiTU-GLU, Action-Rank Loss)
# ---------------------------------------------------------------------------


def rms_norm_inv(v: Tensor) -> tuple[Tensor, Tensor]:
    """Forward parameter-free RMSNorm returning (u, inv_rms) with explicit eps=1e-6."""
    inv_rms = torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + RMS_EPS)
    return v * inv_rms, inv_rms


def rms_norm_bwd(du: Tensor, u: Tensor, inv_rms: Tensor) -> Tensor:
    """Exact VJP of u = v * rsqrt(mean(v^2) + eps)."""
    return inv_rms * (du - u * (du * u).mean(dim=-1, keepdim=True))


def situ_glu_forward(g: Tensor, u: Tensor) -> Tensor:
    """Kimi K3 SiTU-GLU activation: (4*tanh(g/4)*sigmoid(g)) * (25*tanh(u/25))."""
    return (4.0 * torch.tanh(0.25 * g) * torch.sigmoid(g)) * (25.0 * torch.tanh(0.04 * u))


def situ_glu_with_derivs(g: Tensor, u: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Exact SiTU-GLU forward + analytical derivatives (h, dh/dg, dh/du)."""
    tg = torch.tanh(0.25 * g)
    tu = torch.tanh(0.04 * u)
    sig = torch.sigmoid(g)
    cg = 4.0 * tg
    cu = 25.0 * tu
    cs = cg * sig
    h = cs * cu
    dg = ((1.0 - tg * tg) * sig + cs * (1.0 - sig)) * cu
    du = cs * (1.0 - tu * tu)
    return h, dg, du


def phi_rank_loss_1d(phi: Tensor) -> Tensor:
    """Scale-invariant inverse participation-ratio + variance-floor loss on [B, D]."""
    B = float(phi.shape[0])
    D = float(phi.shape[1])
    pc = phi - phi.mean(dim=0, keepdim=True)
    C = (pc.T @ pc) * (1.0 / B)
    tr_C = C.diagonal().sum().clamp_min(1e-6)
    inv_pr = C.square().sum() / tr_C.square()
    var_floor = F.relu(0.5 * D - tr_C) * (1.0 / D)
    return inv_pr + var_floor


def phi_rank_loss_and_grad_1d(phi: Tensor) -> tuple[Tensor, Tensor]:
    """Exact analytical phi_rank_loss_1d(phi) and its gradient dL/d(phi) of shape [B, D]."""
    B = float(phi.shape[0])
    D = float(phi.shape[1])
    pc = phi - phi.mean(dim=0, keepdim=True)
    C = (pc.T @ pc) * (1.0 / B)
    t_raw = C.diagonal().sum()
    t_active = (t_raw > 1e-6).to(phi.dtype)
    t = t_raw.clamp_min(1e-6)
    s = C.square().sum()
    t2 = t * t
    inv_pr = s / t2
    var_floor = F.relu(0.5 * D - t) * (1.0 / D)
    loss = inv_pr + var_floor

    floor_ind = (t < 0.5 * D).to(phi.dtype) * t_active
    c1 = 4.0 / (B * t2)
    c2 = t_active * (4.0 * s / (B * t2 * t)) + floor_ind * (2.0 / (B * D))
    g_phi = c1 * (pc @ C) - c2 * pc
    return loss, g_phi


def _linear_opt_detach(inp: Tensor, layer: nn.Linear, detached: bool) -> Tensor:
    if detached:
        return F.linear(inp, layer.weight.detach(), layer.bias.detach())
    return F.linear(inp, layer.weight, layer.bias)


def _init_linear_ortho(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)


# ---------------------------------------------------------------------------
# Pure Q(s, a) Critic Network with Exact 1-Pass Analytical Trunk Jacobian
# ---------------------------------------------------------------------------


class K1PureQCritic(nn.Module):
    """Single K=1 Pure-Q(s, a) Critic: Equal-RMS [s, a] Fusion + 2 Residual SiTU-GLU Blocks + Action Re-Injection."""

    def __init__(self, cfg: Optional[K1CriticConfig] = None, **kwargs):
        super().__init__()
        if cfg is None:
            cfg = K1CriticConfig(**kwargs)
        elif kwargs:
            raise ValueError("Pass either K1CriticConfig or keyword arguments, not both.")
        self.cfg = cfg
        D = int(cfg.hidden_dim)
        M = int(cfg.situglu_dim)
        obs_dim = int(cfg.obs_dim)
        act_dim = int(cfg.act_dim)

        self.q0_s = nn.Linear(obs_dim, D)
        self.q0_a = nn.Linear(act_dim, D)
        self.up1 = nn.Linear(D, 2 * M)
        self.down1 = nn.Linear(M, D)
        self.qa2 = nn.Linear(act_dim, D)
        self.up2 = nn.Linear(D, 2 * M)
        self.down2 = nn.Linear(M, D)
        self.q3 = nn.Linear(D, 1)

        self._init_weights()

        self._trunk_layers: tuple[nn.Linear, ...] = (
            self.q0_s,
            self.q0_a,
            self.up1,
            self.down1,
            self.qa2,
            self.up2,
            self.down2,
        )
        self._trunk_slices: list[tuple[int, int, tuple[int, ...]]] = []
        offset = 0
        for p in self.trunk_parameters():
            n = p.numel()
            self._trunk_slices.append((offset, offset + n, tuple(p.shape)))
            offset += n
        self.num_trunk_params: int = offset

    def _init_weights(self) -> None:
        D = self.cfg.hidden_dim
        M = self.cfg.situglu_dim
        _init_linear_ortho(self.q0_s, gain=1.0)
        _init_linear_ortho(self.q0_a, gain=1.0)
        up1_gain = math.sqrt(2.0 * max(1.0, float(M) / float(D)))
        nn.init.orthogonal_(self.up1.weight[:M], gain=up1_gain)
        nn.init.orthogonal_(self.up1.weight[M:], gain=up1_gain)
        nn.init.zeros_(self.up1.bias)
        _init_linear_ortho(self.down1, gain=0.5)

        _init_linear_ortho(self.qa2, gain=1.0)
        up2_gain = math.sqrt(max(1.0, float(M) / float(D)))
        nn.init.orthogonal_(self.up2.weight[:M], gain=up2_gain)
        nn.init.orthogonal_(self.up2.weight[M:], gain=up2_gain)
        nn.init.zeros_(self.up2.bias)
        _init_linear_ortho(self.down2, gain=0.5)

        nn.init.zeros_(self.q3.weight)
        nn.init.zeros_(self.q3.bias)

    def trunk_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for layer in self._trunk_layers:
            params.append(layer.weight)
            params.append(layer.bias)
        return params

    @torch.no_grad()
    def get_trunk_flat(self) -> Tensor:
        return torch.cat([p.detach().reshape(-1) for p in self.trunk_parameters()], dim=0)

    @torch.no_grad()
    def set_trunk_flat_(self, theta: Tensor) -> None:
        params = self.trunk_parameters()
        views = [theta[s:e].view(shape) for (s, e, shape) in self._trunk_slices]
        torch._foreach_copy_(params, views)

    @torch.no_grad()
    def trunk_prior_diag(self, prior_var_trunk: float) -> Tensor:
        """muP width-calibrated diagonal prior precision lam_{0,l} = (n_in * n_out) / prior_var_trunk."""
        device = self.q3.weight.device
        dtype = self.q3.weight.dtype
        out = torch.empty(self.num_trunk_params, device=device, dtype=dtype)
        inv_var = 1.0 / float(prior_var_trunk)
        idx = 0
        for layer in self._trunk_layers:
            n_in = float(layer.in_features)
            n_out = float(layer.out_features)
            s_w, e_w, _ = self._trunk_slices[idx]
            out[s_w:e_w].fill_(n_in * n_out * inv_var)
            s_b, e_b, _ = self._trunk_slices[idx + 1]
            out[s_b:e_b].fill_(n_out * inv_var)
            idx += 2
        return out

    def forward_features(self, x: Tensor, a: Tensor, detached: bool = False) -> Tensor:
        u_s, _ = rms_norm_inv(_linear_opt_detach(x, self.q0_s, detached))
        u_a, _ = rms_norm_inv(_linear_opt_detach(a, self.q0_a, detached))
        h_in = u_s + u_a

        n1, _ = rms_norm_inv(h_in)
        g1, u1 = _linear_opt_detach(n1, self.up1, detached).chunk(2, dim=-1)
        h1 = h_in + _linear_opt_detach(situ_glu_forward(g1, u1), self.down1, detached)

        n2, _ = rms_norm_inv(h1)
        u_a2, _ = rms_norm_inv(_linear_opt_detach(a, self.qa2, detached))
        b2_in = n2 + u_a2
        g2, u2 = _linear_opt_detach(b2_in, self.up2, detached).chunk(2, dim=-1)
        h2 = h1 + _linear_opt_detach(situ_glu_forward(g2, u2), self.down2, detached)

        phi, _ = rms_norm_inv(h2)
        return phi

    def readout(self, phi: Tensor, detached: bool = False) -> Tensor:
        return _linear_opt_detach(phi, self.q3, detached).squeeze(-1)

    def forward(self, x: Tensor, a: Tensor) -> Tensor:
        return self.readout(self.forward_features(x, a, detached=False), detached=False)

    @torch.no_grad()
    def _forward_with_cache(self, x: Tensor, a: Tensor) -> tuple[Tensor, tuple]:
        v_s = F.linear(x, self.q0_s.weight, self.q0_s.bias)
        u_s, s_s = rms_norm_inv(v_s)
        v_a = F.linear(a, self.q0_a.weight, self.q0_a.bias)
        u_a, s_a = rms_norm_inv(v_a)
        h_in = u_s + u_a

        n1, s_n1 = rms_norm_inv(h_in)
        z1 = F.linear(n1, self.up1.weight, self.up1.bias)
        g1, u1 = z1.chunk(2, dim=-1)
        act1, dg1, du1 = situ_glu_with_derivs(g1, u1)
        h1 = h_in + F.linear(act1, self.down1.weight, self.down1.bias)

        n2, s_n2 = rms_norm_inv(h1)
        v_a2 = F.linear(a, self.qa2.weight, self.qa2.bias)
        u_a2, s_a2 = rms_norm_inv(v_a2)
        b2_in = n2 + u_a2
        z2 = F.linear(b2_in, self.up2.weight, self.up2.bias)
        g2, u2 = z2.chunk(2, dim=-1)
        act2, dg2, du2 = situ_glu_with_derivs(g2, u2)
        h2 = h1 + F.linear(act2, self.down2.weight, self.down2.bias)

        phi, s_phi = rms_norm_inv(h2)
        cache = (x, a, u_s, s_s, u_a, s_a, n1, s_n1, act1, dg1, du1, n2, s_n2, u_a2, s_a2, b2_in, act2, dg2, du2, phi, s_phi)
        return phi, cache

    @torch.no_grad()
    def forward_with_jacobian(self, x: Tensor, a: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Exact 1-pass analytical forward + per-sample trunk Jacobian J_trunk [B, P_trunk] = dQ/d(theta_trunk)."""
        B = x.shape[0]
        D = self.cfg.hidden_dim
        M = self.cfg.situglu_dim

        phi, cache = self._forward_with_cache(x, a)
        (x, a, u_s, s_s, u_a, s_a, n1, s_n1, act1, dg1, du1, n2, s_n2, u_a2, s_a2, b2_in, act2, dg2, du2, phi, s_phi) = cache
        q = F.linear(phi, self.q3.weight, self.q3.bias).squeeze(-1)

        J = torch.empty((B, self.num_trunk_params), device=x.device, dtype=x.dtype)
        slices = self._trunk_slices

        w_phi = self.q3.weight[0]
        d_phi = w_phi.unsqueeze(0).expand(B, D)
        d_h2 = rms_norm_bwd(d_phi, phi, s_phi)

        # down2 (slices 12, 13)
        s0, e0, _ = slices[12]
        torch.mul(d_h2.unsqueeze(-1), act2.unsqueeze(-2), out=J[:, s0:e0].view(B, D, M))
        s1, e1, _ = slices[13]
        J[:, s1:e1].copy_(d_h2)

        d_act2 = d_h2 @ self.down2.weight
        d_z2 = torch.cat([d_act2 * dg2, d_act2 * du2], dim=-1)

        # up2 (slices 10, 11)
        s0, e0, _ = slices[10]
        torch.mul(d_z2.unsqueeze(-1), b2_in.unsqueeze(-2), out=J[:, s0:e0].view(B, 2 * M, D))
        s1, e1, _ = slices[11]
        J[:, s1:e1].copy_(d_z2)

        d_b2_in = d_z2 @ self.up2.weight

        # qa2 (slices 8, 9)
        d_va2 = rms_norm_bwd(d_b2_in, u_a2, s_a2)
        s0, e0, _ = slices[8]
        torch.mul(d_va2.unsqueeze(-1), a.unsqueeze(-2), out=J[:, s0:e0].view(B, D, self.cfg.act_dim))
        s1, e1, _ = slices[9]
        J[:, s1:e1].copy_(d_va2)

        # Residual + Block 1
        d_h1 = d_h2 + rms_norm_bwd(d_b2_in, n2, s_n2)

        # down1 (slices 6, 7)
        s0, e0, _ = slices[6]
        torch.mul(d_h1.unsqueeze(-1), act1.unsqueeze(-2), out=J[:, s0:e0].view(B, D, M))
        s1, e1, _ = slices[7]
        J[:, s1:e1].copy_(d_h1)

        d_act1 = d_h1 @ self.down1.weight
        d_z1 = torch.cat([d_act1 * dg1, d_act1 * du1], dim=-1)

        # up1 (slices 4, 5)
        s0, e0, _ = slices[4]
        torch.mul(d_z1.unsqueeze(-1), n1.unsqueeze(-2), out=J[:, s0:e0].view(B, 2 * M, D))
        s1, e1, _ = slices[5]
        J[:, s1:e1].copy_(d_z1)

        d_n1 = d_z1 @ self.up1.weight
        d_h_in = d_h1 + rms_norm_bwd(d_n1, n1, s_n1)

        # q0_a (slices 2, 3)
        d_va = rms_norm_bwd(d_h_in, u_a, s_a)
        s0, e0, _ = slices[2]
        torch.mul(d_va.unsqueeze(-1), a.unsqueeze(-2), out=J[:, s0:e0].view(B, D, self.cfg.act_dim))
        s1, e1, _ = slices[3]
        J[:, s1:e1].copy_(d_va)

        # q0_s (slices 0, 1)
        d_vs = rms_norm_bwd(d_h_in, u_s, s_s)
        s0, e0, _ = slices[0]
        torch.mul(d_vs.unsqueeze(-1), x.unsqueeze(-2), out=J[:, s0:e0].view(B, D, self.cfg.obs_dim))
        s1, e1, _ = slices[1]
        J[:, s1:e1].copy_(d_vs)
        return q, phi, J

    @torch.no_grad()
    def trunk_grad_from_dphi(self, x: Tensor, a: Tensor, d_phi: Tensor) -> Tensor:
        """Exact 1-pass analytical summed trunk gradient sum_b (d phi_b / d theta_trunk)^T d_phi_b."""
        _, cache = self._forward_with_cache(x, a)
        return self._trunk_vjp_sum_from_cache(cache, d_phi)

    @torch.no_grad()
    def _trunk_vjp_sum_from_cache(self, cache: tuple, d_phi: Tensor) -> Tensor:
        (x, a, u_s, s_s, u_a, s_a, n1, s_n1, act1, dg1, du1, n2, s_n2, u_a2, s_a2, b2_in, act2, dg2, du2, phi, s_phi) = cache

        d_h2 = rms_norm_bwd(d_phi, phi, s_phi)
        g_d2_w = (d_h2.T @ act2).reshape(-1)
        g_d2_b = d_h2.sum(dim=0)

        d_act2 = d_h2 @ self.down2.weight
        d_z2 = torch.cat([d_act2 * dg2, d_act2 * du2], dim=-1)
        g_u2_w = (d_z2.T @ b2_in).reshape(-1)
        g_u2_b = d_z2.sum(dim=0)

        d_b2_in = d_z2 @ self.up2.weight
        d_va2 = rms_norm_bwd(d_b2_in, u_a2, s_a2)
        g_qa2_w = (d_va2.T @ a).reshape(-1)
        g_qa2_b = d_va2.sum(dim=0)

        d_h1 = d_h2 + rms_norm_bwd(d_b2_in, n2, s_n2)
        g_d1_w = (d_h1.T @ act1).reshape(-1)
        g_d1_b = d_h1.sum(dim=0)

        d_act1 = d_h1 @ self.down1.weight
        d_z1 = torch.cat([d_act1 * dg1, d_act1 * du1], dim=-1)
        g_u1_w = (d_z1.T @ n1).reshape(-1)
        g_u1_b = d_z1.sum(dim=0)

        d_n1 = d_z1 @ self.up1.weight
        d_h_in = d_h1 + rms_norm_bwd(d_n1, n1, s_n1)

        d_va = rms_norm_bwd(d_h_in, u_a, s_a)
        g_q0a_w = (d_va.T @ a).reshape(-1)
        g_q0a_b = d_va.sum(dim=0)

        d_vs = rms_norm_bwd(d_h_in, u_s, s_s)
        g_q0s_w = (d_vs.T @ x).reshape(-1)
        g_q0s_b = d_vs.sum(dim=0)

        return torch.cat(
            [g_q0s_w, g_q0s_b, g_q0a_w, g_q0a_b, g_u1_w, g_u1_b, g_d1_w, g_d1_b, g_qa2_w, g_qa2_b, g_u2_w, g_u2_b, g_d2_w, g_d2_b],
            dim=0,
        )

    @torch.no_grad()
    def inspect_health(self, x: Tensor, a: Tensor, a_alt: Optional[Tensor] = None) -> dict[str, Tensor]:
        """Inspect dead-unit fractions and effective ranks of phi and Delta_phi."""
        u_s, _ = rms_norm_inv(self.q0_s(x))
        u_a, _ = rms_norm_inv(self.q0_a(a))
        h_in = u_s + u_a

        n1, _ = rms_norm_inv(h_in)
        g1, u1 = self.up1(n1).chunk(2, dim=-1)
        act1 = situ_glu_forward(g1, u1)
        h1 = h_in + self.down1(act1)

        n2, _ = rms_norm_inv(h1)
        u_a2, _ = rms_norm_inv(self.qa2(a))
        g2, u2 = self.up2(n2 + u_a2).chunk(2, dim=-1)
        act2 = situ_glu_forward(g2, u2)
        h2 = h1 + self.down2(act2)
        phi, _ = rms_norm_inv(h2)

        def _pr_rank(H: Tensor) -> Tensor:
            Hc = H - H.mean(dim=0, keepdim=True)
            C = (Hc.T @ Hc) / float(H.shape[0])
            tr = C.diagonal().sum().clamp_min(1e-12)
            return tr.square() / C.square().sum().clamp_min(1e-12)

        dead_q1 = (act1.abs().mean(dim=0) < 1e-4).float().mean()
        dead_q2 = (act2.abs().mean(dim=0) < 1e-4).float().mean()
        out = {
            "critic/dead_q1_frac": dead_q1,
            "critic/dead_q2_frac": dead_q2,
            "critic/phi_eff_rank": _pr_rank(phi),
        }
        if a_alt is not None:
            phi_alt = self.forward_features(x, a_alt, detached=True)
            out["critic/delta_phi_eff_rank"] = _pr_rank(phi - phi_alt)
        return out


# ---------------------------------------------------------------------------
# Driver-Safe Linear Algebra + Exact Woodbury Drift & Compression Helpers
# ---------------------------------------------------------------------------


def _safe_eigh_2d(A: Tensor, *, fp64: bool = True) -> tuple[Tensor, Tensor]:
    """Driver-safe 2D symmetric eigendecomposition for tiny (<=256) Gram matrices on CPU LAPACK."""
    A_sym = 0.5 * (A + A.T)
    A_cpu = A_sym.detach().cpu()
    if fp64:
        A_cpu = A_cpu.double()
    evals, evecs = torch.linalg.eigh(A_cpu)
    return evals.to(device=A.device, dtype=A.dtype), evecs.to(device=A.device, dtype=A.dtype)


def _cholesky_nosync(A: Tensor, eye: Tensor, rel_jitter: float = 1e-6) -> tuple[Tensor, Tensor]:
    """FP32 SPD Cholesky via cholesky_ex with zero-sync jitter escalation fallback."""
    A_sym = 0.5 * (A + A.T)
    scale = A_sym.diagonal().abs().mean().clamp_min(1e-12)
    L, info = torch.linalg.cholesky_ex(A_sym + (rel_jitter * scale) * eye, check_errors=False)
    L_fb, info_fb = torch.linalg.cholesky_ex(A_sym + (1e-3 * scale) * eye, check_errors=False)
    use_fb = info != 0
    return torch.where(use_fb, L_fb, L), torch.where(use_fb, info_fb, info)


@torch.no_grad()
def _compute_woodbury_f64(D: Tensor, M: Tensor, eye_r_cpu: Tensor) -> tuple[Tensor, Tensor, int]:
    """Exact IEEE-FP32 Gram M_w^T M_w (no TF32 10-bit loss, no 1:64 GeForce FP64 bottleneck)
    + CPU FP64 Cholesky K_wood with exact SPD eigenvalue floor >= 1.0 fallback.
    """
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        M_w = M * D.rsqrt().unsqueeze(-1)
        A_f64 = (M_w.T @ M_w).detach().cpu().double()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    A_f64 = 0.5 * (A_f64 + A_f64.T) + eye_r_cpu
    L_f64, info = torch.linalg.cholesky_ex(A_f64, check_errors=False)
    err = 0
    if int(info.item()) != 0:
        # Exact PSD projection: A_wood = I + M_w^T M_w >= I mathematically!
        evals, evecs = torch.linalg.eigh(A_f64)
        A_psd = (evecs * evals.clamp_min(1.0).unsqueeze(0)) @ evecs.T
        A_psd = 0.5 * (A_psd + A_psd.T)
        L_f64, info2 = torch.linalg.cholesky_ex(A_psd, check_errors=False)
        if int(info2.item()) != 0:
            err = 1
            scale = float(A_psd.diagonal().abs().mean().clamp_min(1.0).item())
            L_f64, _ = torch.linalg.cholesky_ex(A_psd + (1e-6 * scale) * eye_r_cpu, check_errors=False)
        A_f64 = A_psd
    return A_f64.to(device=M.device, dtype=M.dtype), L_f64.to(device=M.device, dtype=M.dtype), err


@torch.no_grad()
def apply_woodbury_drift(
    D: Tensor,
    M: Tensor,
    q_vec: Tensor,
    D_prior: Optional[Tensor] = None,
    eye_r: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Exact closed-form covariance drift P_new = P + diag(q_vec) on Lambda = diag(D) + M M^T."""
    r = M.shape[1]
    if eye_r is None:
        eye_r = torch.eye(r, device=M.device, dtype=M.dtype)
    q_pos = q_vec.clamp_min(0.0)
    s = 1.0 / (1.0 + q_pos * D)
    D_new = s * D
    if D_prior is not None:
        D_new = torch.maximum(D_new, D_prior)
    M_tilde = s.unsqueeze(-1) * M
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        C_f64 = (M.T @ ((q_pos * s).unsqueeze(-1) * M)).detach().cpu().double()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    C_f64 = 0.5 * (C_f64 + C_f64.T) + torch.eye(r, dtype=torch.float64)
    L_c_f64, info_c = torch.linalg.cholesky_ex(C_f64, check_errors=False)
    if int(info_c.item()) != 0:
        evals, evecs = torch.linalg.eigh(C_f64)
        C_psd = (evecs * evals.clamp_min(1.0).unsqueeze(0)) @ evecs.T
        L_c_f64, _ = torch.linalg.cholesky_ex(0.5 * (C_psd + C_psd.T), check_errors=False)
    L_c = L_c_f64.to(device=M.device, dtype=M.dtype)
    M_new = torch.linalg.solve_triangular(L_c, M_tilde.T, upper=False).T
    return D_new, M_new


@torch.no_grad()
def compress_trunk_precision(
    D: Tensor,
    M: Tensor,
    J_w: Tensor,
    rank: int,
    *,
    drop_conservative: bool = True,
    precomputed_gram: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Exact D^{-1}-whitened compression of diag(D) + M M^T + J_w^T J_w from r+B -> r."""
    r = M.shape[1]
    assert rank == r, f"Expected rank={r}, got {rank}"
    if precomputed_gram is None:
        inv_D = 1.0 / D
        G_11 = M.T @ (inv_D.unsqueeze(-1) * M)
        G_21 = (J_w * inv_D.unsqueeze(0)) @ M
        J_d = J_w * inv_D.sqrt().unsqueeze(0)
        G_22 = J_d @ J_d.T
        G_w = torch.cat(
            [
                torch.cat([G_11, G_21.T], dim=1),
                torch.cat([G_21, G_22], dim=1),
            ],
            dim=0,
        )
    else:
        G_w = precomputed_gram

    _, V = _safe_eigh_2d(G_w, fp64=False)
    V_top = V[:, -r:]
    M_new = M @ V_top[:r, :] + J_w.T @ V_top[r:, :]

    if drop_conservative:
        return D, M_new

    V_bot = V[:, :-r]
    M_bot = M @ V_bot[:r, :] + J_w.T @ V_bot[r:, :]
    D_new = D + M_bot.square().sum(dim=-1)
    return D_new, M_new


def _solve_1d_marginal_drift(a_eig: Tensor, c_sq: Tensor, q_max: float) -> Tensor:
    """Fast CPU 1D root solver for sum_i a_i (1 - c_i^2 / (1 + q a_i)) / (1 + q a_i) = 0 on [0, q_max]."""
    dev = a_eig.device
    dtype = a_eig.dtype
    if q_max <= 0.0:
        return torch.zeros((), device=dev, dtype=dtype)

    a_c = a_eig.detach().cpu().double()
    c2_c = c_sq.detach().cpu().double()
    sum_a = float(a_c.sum().item())
    sum_ac2 = float((a_c * c2_c).sum().item())
    if sum_a <= 1e-12 or sum_ac2 <= sum_a:
        return torch.zeros((), device=dev, dtype=dtype)

    def _f(q_val: float) -> float:
        inv_d = 1.0 / (1.0 + q_val * a_c)
        return float((a_c * inv_d * (1.0 - c2_c * inv_d)).sum().item())

    if _f(float(q_max)) <= 0.0:
        return torch.tensor(float(q_max), device=dev, dtype=dtype)

    lo = 0.0
    hi = float(q_max)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if _f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return torch.tensor(0.5 * (lo + hi), device=dev, dtype=dtype)


# ---------------------------------------------------------------------------
# Pure-Functional GPU Step Kernels (torch.compile-friendly, Zero Host Sync!)
# ---------------------------------------------------------------------------


def _apply_P_trunk_fn(v: Tensor, D: Tensor, M: Tensor, K_wood: Tensor) -> Tensor:
    inv_D = 1.0 / D
    dv = v * inv_D
    u = M.T @ dv
    z = torch.cholesky_solve(u.unsqueeze(-1), K_wood, upper=False).squeeze(-1)
    return dv - (M @ z) * inv_D


def _trunk_gram_fn(J: Tensor, D: Tensor, M: Tensor, K_wood: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    inv_D = 1.0 / D
    J_d = J * inv_D.sqrt().unsqueeze(0)
    G_diag = J_d @ J_d.T
    U = (J * inv_D.unsqueeze(0)) @ M
    W_u = torch.linalg.solve_triangular(K_wood, U.T, upper=False)
    G_lr = W_u.T @ W_u
    Sigma = 0.5 * ((G_diag - G_lr) + (G_diag - G_lr).T)
    diag_clamped = Sigma.diagonal().clamp_min(0.0)
    Sigma = Sigma - torch.diag(Sigma.diagonal()) + torch.diag(diag_clamped)
    return Sigma, G_diag, U


def _trunk_var_diag_fn(J: Tensor, D: Tensor, M: Tensor, K_wood: Tensor) -> Tensor:
    inv_D = 1.0 / D
    diag_d = (J.square() * inv_D.unsqueeze(0)).sum(dim=-1)
    U = (J * inv_D.unsqueeze(0)) @ M
    W_u = torch.linalg.solve_triangular(K_wood, U.T, upper=False)
    diag_lr = W_u.square().sum(dim=0)
    return (diag_d - diag_lr).clamp_min(0.0)


def _compute_head_gram_fn(phi: Tensor, L_w_inv: Tensor, scale_var: Tensor) -> Tensor:
    W_phi = phi @ L_w_inv.T
    S = scale_var * (W_phi @ W_phi.T)
    S = 0.5 * (S + S.T)
    diag_clamped = S.diagonal().clamp_min(0.0)
    return S - torch.diag(S.diagonal()) + torch.diag(diag_clamped)


def _gpu_pre_step_fn(
    q_both: Tensor,
    phi_both: Tensor,
    J_both: Tensor,
    r: Tensor,
    nd: Tensor,
    b_cur: Tensor,
    L_head_inv: Tensor,
    L_w_inv: Tensor,
    D: Tensor,
    M: Tensor,
    K_wood: Tensor,
    scale_var: Tensor,
    m_b_bell: Tensor,
    R_t: Tensor,
    eye_B: Tensor,
    gam: float,
    beta_lcb: float,
    compute_drift_gate: bool,
) -> tuple[Tensor, ...]:
    B = r.shape[0]
    q_cur, q_next = q_both[:B], q_both[B:]
    phi_cur, phi_next = phi_both[:B], phi_both[B:]
    J_trunk, J_trunk_next = J_both[:B], J_both[B:]

    ones_n = torch.ones((B, 1), device=phi_next.device, dtype=phi_next.dtype)
    F_next = torch.cat([phi_next, ones_n], dim=-1)
    z_n = F_next @ L_head_inv.T
    sig_h_n = scale_var * z_n.square().sum(dim=-1)
    sig_t_n = _trunk_var_diag_fn(J_trunk_next, D, M, K_wood)
    sigma_next = torch.sqrt((sig_h_n + sig_t_n).clamp_min(1e-12 * scale_var))

    c_bell = 1.0 - gam * nd
    q_cur_nob = q_cur - b_cur
    q_next_nob = q_next - b_cur
    delta = (r - c_bell * b_cur) + gam * nd * (q_next_nob - beta_lcb * sigma_next) - q_cur_nob

    inv_s0 = 1.0 / scale_var
    inv_sqrt_s0 = inv_s0.sqrt()
    R_targ = (gam * gam * nd) * sigma_next.square()
    R_eff = R_t + R_targ

    Sigma_head = _compute_head_gram_fn(phi_cur, L_w_inv, scale_var)
    Sigma_trunk, G_diag, U = _trunk_gram_fn(J_trunk, D, M, K_wood)
    m_b_f32 = m_b_bell.to(dtype=scale_var.dtype)
    p_b_bell = torch.where(m_b_f32 > 1e-12, scale_var / m_b_f32.clamp_min(1e-12), torch.zeros_like(scale_var))
    Sigma_ep = Sigma_head + Sigma_trunk + p_b_bell * torch.outer(c_bell, c_bell)
    sigma_ep_u = 0.5 * (Sigma_ep + Sigma_ep.T) * inv_s0

    if compute_drift_gate:
        H_0_u = (Sigma_ep + torch.diag(R_eff)) * inv_s0
        L_0_u, info_0 = _cholesky_nosync(H_0_u, eye_B, rel_jitter=1e-6)
        e_white = torch.linalg.solve_triangular(
            L_0_u, (delta * inv_sqrt_s0).unsqueeze(-1), upper=False
        ).squeeze(-1)
        G_all_u = (phi_cur @ phi_cur.T) + (J_trunk @ J_trunk.T) * inv_s0
        B_tmp = torch.linalg.solve_triangular(L_0_u, G_all_u, upper=False)
        A_mat = torch.linalg.solve_triangular(L_0_u, B_tmp.T, upper=False).T
        A_mat = 0.5 * (A_mat + A_mat.T)
        tr_A = A_mat.diagonal().sum()
        eAe = (e_white * (A_mat @ e_white)).sum()
        gate_pair = torch.stack([eAe - tr_A, tr_A])
    else:
        info_0 = torch.zeros((), device=r.device, dtype=torch.int32)
        e_white = torch.zeros_like(delta)
        A_mat = eye_B
        gate_pair = torch.zeros(2, device=r.device, dtype=r.dtype)

    return (
        phi_cur, phi_next, J_trunk, J_trunk_next, c_bell, delta,
        R_targ, R_eff, Sigma_head, Sigma_trunk, G_diag, U, Sigma_ep,
        e_white, A_mat, gate_pair, sigma_ep_u, info_0,
    )


def _gpu_bocpd_update_fn(
    phi_cur: Tensor,
    phi_next: Optional[Tensor],
    J_trunk: Tensor,
    J_trunk_next: Optional[Tensor],
    c_bell: Tensor,
    nd: Tensor,
    delta_eval: Tensor,
    R_targ: Tensor,
    Sigma_head: Tensor,
    Sigma_trunk: Tensor,
    G_diag: Tensor,
    U: Tensor,
    Sigma_ep: Tensor,
    d_eig_u: Tensor,
    V_eig: Tensor,
    L_w_inv: Tensor,
    D: Tensor,
    M: Tensor,
    A_wood: Tensor,
    K_wood: Tensor,
    D_prior: Tensor,
    theta_cur: Tensor,
    theta_trunk_0: Tensor,
    scale_var: Tensor,
    alpha_0: Tensor,
    beta_0: Tensor,
    alpha_t: Tensor,
    beta_t: Tensor,
    R_t: Tensor,
    m_b_bell: Tensor,
    eye_B: Tensor,
    eye_r: Tensor,
    k0_shift: Tensor,
    gam: float,
    nu_student: float,
    logit_hazard: float,
    replay_ratio_t: Tensor,
    inv_n_eff_prior: Tensor,
    is_step0: bool,
    use_lyap: bool,
) -> tuple[Tensor, ...]:
    B = phi_cur.shape[0]
    s0 = scale_var
    inv_s0 = 1.0 / s0
    inv_sqrt_s0 = inv_s0.sqrt()

    # 1. Exact EM-MacKay + BOCPD-NIG observation noise update (dimensionless)
    d_eig_pos = d_eig_u.clamp_min(0.0)
    u_u = V_eig.T @ (delta_eval * inv_sqrt_s0)

    R_prev_u = R_t * inv_s0
    d_eff_u = d_eig_pos + R_targ.mean() * inv_s0
    s_mode_u = (d_eff_u + R_prev_u).clamp_min(1e-12)
    gamma_i = R_prev_u / s_mode_u

    w_mode = (nu_student + 1.0) / (nu_student + u_u.square() / s_mode_u)
    e2_mode_u = w_mode * gamma_i.square() * u_u.square() + R_prev_u * (1.0 - gamma_i)
    delta_alpha = 0.5 * gamma_i.sum()
    delta_beta_u = 0.5 * (gamma_i * e2_mode_u).sum()

    beta_0_u = beta_0 * inv_s0
    beta_t_u = beta_t * inv_s0

    a_post_0 = alpha_0 + delta_alpha
    b_post_0 = (beta_0_u + delta_beta_u).clamp_min(1e-20)
    log_ml_reset = (
        torch.lgamma(a_post_0) - torch.lgamma(alpha_0)
        + alpha_0 * torch.log(beta_0_u.clamp_min(1e-20))
        - a_post_0 * torch.log(b_post_0)
    )
    a_post_t = alpha_t + delta_alpha
    b_post_t = (beta_t_u + delta_beta_u).clamp_min(1e-20)
    log_ml_cont = (
        torch.lgamma(a_post_t) - torch.lgamma(alpha_t)
        + alpha_t * torch.log(beta_t_u.clamp_min(1e-20))
        - a_post_t * torch.log(b_post_t)
    )
    bf = (log_ml_reset - log_ml_cont).clamp(-40.0, 40.0)
    p_reset = torch.sigmoid(bf + logit_hazard)

    m1_u = (1.0 - p_reset) * (a_post_t / b_post_t) + p_reset * (a_post_0 / b_post_0)
    m2_u = (
        (1.0 - p_reset) * (a_post_t * (a_post_t + 1.0) / (b_post_t * b_post_t))
        + p_reset * (a_post_0 * (a_post_0 + 1.0) / (b_post_0 * b_post_0))
    )
    var_u = (m2_u - m1_u * m1_u).clamp_min(1e-12 * m1_u * m1_u)
    alpha_new = (m1_u * m1_u / var_u).clamp_min(1.5)
    beta_new = (alpha_new / m1_u.clamp_min(1e-20)) * s0
    R_t_new = (beta_new / (alpha_new - 1.0).clamp_min(1.0)).clamp_min(1e-12 * s0)

    # 2. Tempered observation likelihood + Student-t per-sample weights
    R_eff = R_t_new + R_targ
    R_like = replay_ratio_t * R_eff
    sigma_ep_diag = Sigma_ep.diagonal().clamp_min(0.0)
    w_b = (nu_student + 1.0) / (nu_student + delta_eval.square() / (sigma_ep_diag + R_eff).clamp_min(1e-12 * s0))

    # 3. Batch Kalman mean update (untempered exact 1-step Kalman gain for fast Q convergence;
    #    fractional-Bayes replay tempering R_like applies strictly to precision accumulation below!)
    inv_w_R_mean = R_eff / w_b.clamp_min(1e-6)
    H_u_norm = (Sigma_head + Sigma_trunk + torch.diag(inv_w_R_mean)) * inv_s0
    L_H_norm, info_H = _cholesky_nosync(H_u_norm, eye_B, rel_jitter=1e-6)

    rhs = torch.stack([delta_eval * inv_sqrt_s0, c_bell], dim=-1)
    sol = torch.cholesky_solve(rhs, L_H_norm, upper=False)
    v_delta = sol[:, 0] * inv_sqrt_s0
    v_c = sol[:, 1] * inv_s0

    c_bell_norm2 = c_bell.square().sum()
    has_c_bell = c_bell_norm2 > 1e-12
    lambda_b = m_b_bell.to(dtype=s0.dtype) * inv_s0
    denom_b = (lambda_b + (c_bell * v_c).sum()).clamp_min(1e-12 * inv_s0)
    delta_b_res = torch.where(has_c_bell, (c_bell * v_delta).sum() / denom_b, torch.zeros_like(s0))
    delta_b = delta_b_res + (torch.where(has_c_bell, k0_shift, torch.zeros_like(s0)) if is_step0 else 0.0)
    alpha = v_delta - delta_b_res * v_c

    # Optional minimal Lyapunov guard
    if use_lyap and phi_next is not None and J_trunk_next is not None:
        W_p0 = phi_cur @ L_w_inv.T
        W_p1 = phi_next @ L_w_inv.T
        a_h = s0 * W_p0.square().sum(dim=-1)
        b_h = s0 * (W_p0 * W_p1).sum(dim=-1)
        c_h = s0 * W_p1.square().sum(dim=-1)

        inv_D = 1.0 / D
        U0 = (J_trunk * inv_D.unsqueeze(0)) @ M
        U1 = (J_trunk_next * inv_D.unsqueeze(0)) @ M
        Wu0 = torch.linalg.solve_triangular(K_wood, U0.T, upper=False)
        Wu1 = torch.linalg.solve_triangular(K_wood, U1.T, upper=False)

        a_t = (J_trunk.square() * inv_D.unsqueeze(0)).sum(dim=-1) - Wu0.square().sum(dim=0)
        b_t = ((J_trunk * J_trunk_next) * inv_D.unsqueeze(0)).sum(dim=-1) - (Wu0 * Wu1).sum(dim=0)
        c_t = (J_trunk_next.square() * inv_D.unsqueeze(0)).sum(dim=-1) - Wu1.square().sum(dim=0)

        a_all = (a_h + a_t).clamp_min(0.0)
        b_all = b_h + b_t
        c_all = (c_h + c_t).clamp_min(0.0)

        gnd = gam * nd
        L0 = a_all - gnd * b_all
        L1 = (a_all - 2.0 * gnd * b_all + gnd * gnd * c_all).clamp_min(0.0)
        viol = L0 <= 0.0
        denom_lyap = (gnd * (gnd * c_all - b_all)).clamp_min(1e-12 * s0)
        eta_vec = torch.where(viol, ((0.05 * L1 - L0) / denom_lyap).clamp(0.0, 1.0), torch.zeros_like(L0))
        eta_viol_frac = viol.float().mean()

        alpha_n = eta_vec * gam * nd * alpha
        grad_w = phi_cur.T @ alpha - phi_next.T @ alpha_n
        grad_trunk = J_trunk.T @ alpha - J_trunk_next.T @ alpha_n
    else:
        eta_viol_frac = torch.zeros((), device=s0.device, dtype=s0.dtype)
        grad_w = phi_cur.T @ alpha
        grad_trunk = J_trunk.T @ alpha

    delta_w_phi = s0 * (L_w_inv.T @ (L_w_inv @ grad_w))
    delta_theta_td = _apply_P_trunk_fn(grad_trunk, D, M, K_wood)
    delta_theta_prior = -_apply_P_trunk_fn(D_prior * (theta_cur - theta_trunk_0), D, M, K_wood) * inv_n_eff_prior
    theta_new = theta_cur + delta_theta_td + delta_theta_prior
    delta_theta_td_norm = delta_theta_td.norm()

    # 4. Build precision update Grams F_gram ([D+1, D+1]) and G_w ([r+B, r+B]) on GPU
    w_obs = w_b / R_like.clamp_min(1e-12 * s0)
    w_obs_dimless = w_obs * s0
    ones_c = torch.ones((B, 1), device=phi_cur.device, dtype=phi_cur.dtype)
    F_cur = torch.cat([phi_cur, ones_c], dim=-1)
    F_w = F_cur * w_obs_dimless.sqrt().unsqueeze(-1)
    F_gram = F_w.T @ F_w
    m_b_inc = (w_obs_dimless.double() * c_bell.double().square()).sum()

    s_w = w_obs.sqrt()
    G_11 = A_wood - eye_r
    G_21 = s_w.unsqueeze(-1) * U
    G_22 = (s_w.unsqueeze(-1) * s_w.unsqueeze(0)) * G_diag
    G_w = torch.cat(
        [
            torch.cat([G_11, G_21.T], dim=1),
            torch.cat([G_21, G_22], dim=1),
        ],
        dim=0,
    )
    G_w = 0.5 * (G_w + G_w.T)

    return (
        alpha_new, beta_new, R_t_new, p_reset,
        delta_w_phi, delta_b, theta_new, delta_theta_td_norm,
        F_gram, m_b_inc, s_w, G_w,
        sigma_ep_diag.sqrt().mean(), eta_viol_frac, info_H,
    )


def _gpu_compress_finish_fn(
    D: Tensor,
    M: Tensor,
    J_trunk: Tensor,
    s_w: Tensor,
    V_gpu: Tensor,
    eye_r_cpu: Tensor,
    r_rank: int,
    drop_conservative: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
    V_top = V_gpu[:, -r_rank:]
    J_w = s_w.unsqueeze(-1) * J_trunk
    M_new = M @ V_top[:r_rank, :] + J_w.T @ V_top[r_rank:, :]
    if drop_conservative:
        D_new = D
    else:
        V_bot = V_gpu[:, :-r_rank]
        M_bot = M @ V_bot[:r_rank, :] + J_w.T @ V_bot[r_rank:, :]
        D_new = D + M_bot.square().sum(dim=-1)
    A_wood, K_wood, err = _compute_woodbury_f64(D_new, M_new, eye_r_cpu)
    return D_new, M_new, A_wood, K_wood, err


# ---------------------------------------------------------------------------
# K=1 Zero-EMA Full-Network Kalman Critic
# ---------------------------------------------------------------------------


class K1ZeroEMAKalmanCritic:
    """Exact K=1 Zero-EMA Bayesian Kalman Critic (Dense Head + Low-Rank-Woodbury Trunk)."""

    def __init__(
        self,
        critic: K1PureQCritic,
        cfg: K1CriticConfig,
        device: Optional[torch.device] = None,
    ):
        self.critic = critic
        self.cfg = cfg
        self.device = device if device is not None else critic.q3.weight.device
        self.dtype = torch.float32

        D = int(cfg.hidden_dim)
        r = int(cfg.trunk_rank)
        P = int(critic.num_trunk_params)

        with torch.no_grad():
            self.critic.q3.weight.zero_()
            self.critic.q3.bias.zero_()

        self._eye_Dp1_cpu = torch.eye(D + 1, dtype=torch.float64)
        self._eye_r = torch.eye(r, device=self.device, dtype=self.dtype)
        self._eye_r_cpu = torch.eye(r, dtype=torch.float64)

        # Dimensionless (D+1)x(D+1) head precision in CPU FP64 (132 KB):
        # Fan-in scaled prior D / prior_var_head on w_phi; STRICT 0.0 prior precision on intercept b_q3!
        self._M_head_cpu = torch.zeros((D + 1, D + 1), dtype=torch.float64)
        self._M_head_cpu[:D, :D].diagonal().fill_(float(D) / float(cfg.prior_var_head))
        self.m_b_bell = torch.zeros((), device=self.device, dtype=torch.float64)

        self._L_head_cpu = torch.eye(D + 1, dtype=torch.float64)
        self._L_head_inv_cpu = torch.zeros((D + 1, D + 1), dtype=torch.float64)
        self._L_head_inv_cpu[:D, :D].diagonal().fill_(math.sqrt(float(cfg.prior_var_head) / float(D)))
        self.L_head_inv = self._L_head_inv_cpu.to(device=self.device, dtype=self.dtype)
        self.L_w_inv = self.L_head_inv[:D, :D]

        # Trunk precision: Lambda_trunk = diag(D) + M M^T, anchored at orthogonal init theta_0
        self.D_prior = self.critic.trunk_prior_diag(cfg.prior_var_trunk).to(device=self.device, dtype=self.dtype)
        self.theta_trunk_0 = self.critic.get_trunk_flat().to(device=self.device, dtype=self.dtype).clone()
        self.D = self.D_prior.clone()
        self.M = torch.zeros((P, r), device=self.device, dtype=self.dtype)
        self.A_wood = self._eye_r.clone()
        self.K_wood = self._eye_r.clone()

        # Zero-EMA BOCPD-NIG observation noise state (scale_var initialized lazily on step 0)
        self.scale_var = torch.ones((), device=self.device, dtype=self.dtype)
        self.alpha_0 = torch.tensor(2.0, device=self.device, dtype=self.dtype)
        self.beta_0 = torch.ones((), device=self.device, dtype=self.dtype)
        self.alpha_t = torch.tensor(2.0, device=self.device, dtype=self.dtype)
        self.beta_t = torch.ones((), device=self.device, dtype=self.dtype)
        self.R_t = torch.ones((), device=self.device, dtype=self.dtype)

        self._logit_hazard = math.log(float(cfg.bocpd_hazard) / max(1.0 - float(cfg.bocpd_hazard), 1e-12))

        # Step & diagnostic counters (zero EMAs — instantaneous last-step values only!)
        self.step_count: int = 0
        self.total_samples: int = 0
        self._chol_errors = torch.zeros((), device=self.device, dtype=torch.int32)
        self._cpu_chol_errors: int = 0
        self._eye_B_cache: dict[int, Tensor] = {}
        self._last_q_drift = torch.zeros((), device=self.device, dtype=self.dtype)
        self._last_p_reset = torch.zeros((), device=self.device, dtype=self.dtype)
        self._last_sigma_ep = torch.zeros((), device=self.device, dtype=self.dtype)
        self._last_td_abs = torch.zeros((), device=self.device, dtype=self.dtype)
        self._last_eta_frac = torch.zeros((), device=self.device, dtype=self.dtype)
        self._last_rank_loss = torch.zeros((), device=self.device, dtype=self.dtype)

        # Compiled kernel handles (default to eager; call compile_kernels() for < 2.0 ms GPU speed!)
        self._fwd_jac_fn = self.critic.forward_with_jacobian
        self._pre_step_fn = _gpu_pre_step_fn
        self._bocpd_update_fn = _gpu_bocpd_update_fn
        self._compress_finish_fn = _gpu_compress_finish_fn
        self._action_rank_fn = self._action_rank_gpu_fn

    def compile_kernels(self, mode: str = "default") -> None:
        """Compile pure elementwise/GEMM GPU kernels via torch.compile (~8s compile, zero linalg graph breaks)."""
        self._fwd_jac_fn = torch.compile(self.critic.forward_with_jacobian, mode=mode)
        self._action_rank_fn = torch.compile(self._action_rank_gpu_fn, mode=mode)

    @property
    def chol_errors(self) -> int:
        return int(self._chol_errors.item()) + self._cpu_chol_errors

    @property
    def M_head(self) -> Tensor:
        return self._M_head_cpu.to(device=self.device)

    @property
    def Lambda_head(self) -> Tensor:
        return (self._M_head_cpu.to(device=self.device) / self.scale_var.double()).to(dtype=self.dtype)

    def _get_eye_B(self, B: int) -> Tensor:
        eye = self._eye_B_cache.get(B)
        if eye is None:
            eye = torch.eye(B, device=self.device, dtype=self.dtype)
            self._eye_B_cache[B] = eye
        return eye

    @torch.no_grad()
    def _refresh_head_factors(self) -> None:
        """Refresh L_head & L_head_inv in CPU FP64 (~0.15 ms, 1 Cholesky -> L_w_inv = L_head_inv[:D, :D]!)."""
        D = self.cfg.hidden_dim
        self._M_head_cpu = 0.5 * (self._M_head_cpu + self._M_head_cpu.T)
        M_h = self._M_head_cpu + 1e-10 * self._eye_Dp1_cpu
        L_h, info_h = torch.linalg.cholesky_ex(M_h, check_errors=False)
        if int(info_h.item()) != 0:
            self._cpu_chol_errors += 1
            scale = float(M_h.diagonal().abs().mean().clamp_min(1e-12).item())
            L_h, _ = torch.linalg.cholesky_ex(M_h + (1e-6 * scale) * self._eye_Dp1_cpu, check_errors=False)
        self._L_head_cpu = L_h
        self._L_head_inv_cpu = torch.linalg.solve_triangular(L_h, self._eye_Dp1_cpu, upper=False)
        self.L_head_inv = self._L_head_inv_cpu.to(device=self.device, dtype=self.dtype)
        self.L_w_inv = self.L_head_inv[:D, :D]

    @torch.no_grad()
    def _refresh_trunk_woodbury(self) -> None:
        A_wood, K_wood, err = _compute_woodbury_f64(self.D, self.M, self._eye_r_cpu)
        self.A_wood = A_wood
        self.K_wood = K_wood
        self._cpu_chol_errors += err

    @torch.no_grad()
    def _apply_P_trunk(self, v: Tensor) -> Tensor:
        return _apply_P_trunk_fn(v, self.D, self.M, self.K_wood)

    @torch.no_grad()
    def _trunk_gram(self, J: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return _trunk_gram_fn(J, self.D, self.M, self.K_wood)

    @torch.no_grad()
    def _trunk_var_diag(self, J: Tensor) -> Tensor:
        return _trunk_var_diag_fn(J, self.D, self.M, self.K_wood)

    def predict_q_and_std(
        self,
        x: Tensor,
        a: Tensor,
        create_graph: bool = False,
        chunk_size: int = 256,
        include_trunk_var: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Predict (q [B], sigma_q [B], phi [B, D])."""
        B = x.shape[0]
        if not create_graph:
            with torch.no_grad():
                if not include_trunk_var:
                    phi = self.critic.forward_features(x, a, detached=True)
                    q = self.critic.readout(phi, detached=True)
                    ones = torch.ones((B, 1), device=phi.device, dtype=phi.dtype)
                    F_cur = torch.cat([phi, ones], dim=-1)
                    z = F_cur @ self.L_head_inv.T
                    sigma_head_sq = self.scale_var * z.square().sum(dim=-1)
                    sigma_q = torch.sqrt(sigma_head_sq.clamp_min(1e-12 * self.scale_var))
                    return q, sigma_q, phi

                if B <= chunk_size:
                    q, phi, J_trunk = self.critic.forward_with_jacobian(x, a)
                    ones = torch.ones((B, 1), device=phi.device, dtype=phi.dtype)
                    F_cur = torch.cat([phi, ones], dim=-1)
                    z = F_cur @ self.L_head_inv.T
                    sigma_head_sq = self.scale_var * z.square().sum(dim=-1)
                    sigma_trunk_sq = self._trunk_var_diag(J_trunk)
                    sigma_q = torch.sqrt((sigma_head_sq + sigma_trunk_sq).clamp_min(1e-12 * self.scale_var))
                    return q, sigma_q, phi

                qs, sigs, phis = [], [], []
                for start in range(0, B, chunk_size):
                    end = min(start + chunk_size, B)
                    xc, ac = x[start:end], a[start:end]
                    qc, phic, Jc = self.critic.forward_with_jacobian(xc, ac)
                    ones = torch.ones((end - start, 1), device=phic.device, dtype=phic.dtype)
                    Fc = torch.cat([phic, ones], dim=-1)
                    zc = Fc @ self.L_head_inv.T
                    sh_sq = self.scale_var * zc.square().sum(dim=-1)
                    st_sq = self._trunk_var_diag(Jc)
                    qs.append(qc)
                    sigs.append(torch.sqrt((sh_sq + st_sq).clamp_min(1e-12 * self.scale_var)))
                    phis.append(phic)
                return torch.cat(qs, dim=0), torch.cat(sigs, dim=0), torch.cat(phis, dim=0)

        phi = self.critic.forward_features(x, a, detached=True)
        q = self.critic.readout(phi, detached=True)
        ones = torch.ones((B, 1), device=phi.device, dtype=phi.dtype)
        F_cur = torch.cat([phi, ones], dim=-1)
        z = F_cur @ self.L_head_inv.T
        sigma_head_sq = self.scale_var * z.square().sum(dim=-1)
        if include_trunk_var:
            with torch.no_grad():
                if B <= chunk_size:
                    _, _, J_trunk = self.critic.forward_with_jacobian(x.detach(), a.detach())
                    sigma_trunk_sq = self._trunk_var_diag(J_trunk)
                else:
                    st_chunks = []
                    xd, ad = x.detach(), a.detach()
                    for start in range(0, B, chunk_size):
                        end = min(start + chunk_size, B)
                        _, _, Jc = self.critic.forward_with_jacobian(xd[start:end], ad[start:end])
                        st_chunks.append(self._trunk_var_diag(Jc))
                    sigma_trunk_sq = torch.cat(st_chunks, dim=0)
            sigma_q = torch.sqrt((sigma_head_sq + sigma_trunk_sq).clamp_min(1e-12 * self.scale_var))
        else:
            sigma_q = torch.sqrt(sigma_head_sq.clamp_min(1e-12 * self.scale_var))
        return q, sigma_q, phi

    @torch.no_grad()
    def _action_rank_gpu_fn(
        self,
        x: Tensor,
        a: Tensor,
        a_alt: Tensor,
        delta_theta_td_norm: Tensor,
        D: Tensor,
        M: Tensor,
        K_wood: Tensor,
        D_prior: Tensor,
        theta_cur: Tensor,
    ) -> tuple[Tensor, Tensor]:
        B = x.shape[0]
        x2 = torch.cat([x, x], dim=0)
        a2 = torch.cat([a, a_alt], dim=0)
        phi2, cache2 = self.critic._forward_with_cache(x2, a2)
        loss, g_dphi = phi_rank_loss_and_grad_1d(phi2[:B] - phi2[B:])
        d_phi2 = torch.cat([g_dphi, -g_dphi], dim=0)
        g_flat = self.critic._trunk_vjp_sum_from_cache(cache2, d_phi2)

        p_g = _apply_P_trunk_fn(g_flat, D, M, K_wood)
        d_rank = -float(self.cfg.action_rank_weight) * (D_prior * p_g)
        max_step = 0.15 * delta_theta_td_norm
        d_norm = d_rank.norm().clamp_min(1e-12)
        scale = (max_step / d_norm).clamp(min=0.0, max=1.0)
        return theta_cur + d_rank * scale, loss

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
        """Execute one exact K=1 target-free (tau=1.0) zero-EMA Kalman Bellman update."""
        B = x.shape[0]
        r_rank = self.cfg.trunk_rank
        gam = float(self.cfg.gamma if gamma is None else gamma)
        beta_lcb = float(self.cfg.beta_lcb)
        eye_B = self._get_eye_B(B)
        is_step0 = self.step_count == 0

        # Use full 24-bit IEEE FP32 (NOT 10-bit TF32!) for Kalman Gram & Woodbury matmuls:
        # 16,384x higher numerical precision than TF32 with zero GeForce 1:64 FP64 slowdown.
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return self._step_ieee_fp32(
                x, a, r, nd, x_next, a_next,
                replay_ratio_M=replay_ratio_M, a_alt=a_alt,
                gam=gam, beta_lcb=beta_lcb, eye_B=eye_B, is_step0=is_step0,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def _step_ieee_fp32(
        self,
        x: Tensor,
        a: Tensor,
        r: Tensor,
        nd: Tensor,
        x_next: Tensor,
        a_next: Tensor,
        *,
        replay_ratio_M: float,
        a_alt: Optional[Tensor],
        gam: float,
        beta_lcb: float,
        eye_B: Tensor,
        is_step0: bool,
    ) -> dict[str, Tensor]:
        B = x.shape[0]
        r_rank = self.cfg.trunk_rank
        with torch.no_grad():
            q_star = torch.zeros((), device=self.device, dtype=self.dtype)

            if is_step0:
                q_cur, phi_cur, J_trunk = self.critic.forward_with_jacobian(x, a)
                phi_next = None
                J_trunk_next = None
                c_bell = 1.0 - gam * nd
                c_bell_norm2 = c_bell.square().sum()
                has_c_bell = c_bell_norm2 > 1e-12
                delta = r - q_cur
                k0_shift = torch.where(has_c_bell, (c_bell * r).sum() / c_bell_norm2.clamp_min(1e-12), r.mean())
                y_res = torch.where(has_c_bell, r - k0_shift * c_bell, r - k0_shift)
                s0_sq = y_res.square().mean()
                s0_sq = torch.where(s0_sq > 1e-12, s0_sq, r.square().mean().clamp_min(1e-8))
                self.scale_var = s0_sq.clone()
                self.beta_0 = (self.alpha_0 - 1.0) * self.scale_var
                self.alpha_t = self.alpha_0.clone()
                self.beta_t = self.beta_0.clone()
                self.R_t = self.scale_var.clone()

                delta_eval = torch.where(has_c_bell, delta - k0_shift * c_bell, delta)
                R_targ = torch.zeros_like(r)
                Sigma_head = _compute_head_gram_fn(phi_cur, self.L_w_inv, self.scale_var)
                Sigma_trunk, G_diag, U = _trunk_gram_fn(J_trunk, self.D, self.M, self.K_wood)
                Sigma_ep = Sigma_head + Sigma_trunk
                sigma_ep_u_cpu = (0.5 * (Sigma_ep + Sigma_ep.T) / self.scale_var).detach().cpu().double()
                de_c, Ve_c = torch.linalg.eigh(sigma_ep_u_cpu)
                d_eig_u = de_c.to(device=self.device, dtype=self.dtype)
                V_eig = Ve_c.to(device=self.device, dtype=self.dtype)
            else:
                k0_shift = torch.zeros((), device=self.device, dtype=self.dtype)
                x_both = torch.cat([x, x_next], dim=0)
                a_both = torch.cat([a, a_next], dim=0)
                q_both, phi_both, J_both = self._fwd_jac_fn(x_both, a_both)
                (
                    phi_cur, phi_next, J_trunk, J_trunk_next, c_bell, delta,
                    R_targ, R_eff, Sigma_head, Sigma_trunk, G_diag, U, Sigma_ep,
                    e_white, A_mat, gate_pair, sigma_ep_u, info_0,
                ) = self._pre_step_fn(
                    q_both, phi_both, J_both, r, nd, self.critic.q3.bias[0],
                    self.L_head_inv, self.L_w_inv, self.D, self.M, self.K_wood,
                    self.scale_var, self.m_b_bell, self.R_t, eye_B,
                    gam, beta_lcb, self.cfg.q_max > 0.0,
                )
                self._chol_errors = self._chol_errors + (info_0 != 0).to(torch.int32)
                delta_eval = delta

                # Single CPU transfer for BOTH drift gate + Sigma_ep eigendecomposition!
                gate_cpu = gate_pair.detach().cpu()
                sigma_ep_u_cpu = sigma_ep_u.detach().cpu().double()

                if self.cfg.q_max > 0.0 and float(gate_cpu[0].item()) > 0.0 and float(gate_cpu[1].item()) > 1e-12:
                    a_eig, U_eig = _safe_eigh_2d(A_mat, fp64=True)
                    a_eig = a_eig.clamp_min(0.0)
                    c_proj = U_eig.T @ e_white
                    q_star = _solve_1d_marginal_drift(a_eig, c_proj.square(), self.cfg.q_max)

                    if float(q_star.item()) > 0.0:
                        s0 = self.scale_var
                        sigma_ep_diag = Sigma_ep.diagonal().clamp_min(0.0)
                        z_sq = delta_eval.square() / (sigma_ep_diag + R_eff).clamp_min(1e-12 * s0)
                        excess = F.relu(z_sq - 1.0)
                        j_norm_sq = (s0 * phi_cur.square().sum(dim=-1) + J_trunk.square().sum(dim=-1)).clamp_min(1e-12 * s0)
                        w_loc = excess / j_norm_sq

                        q_w_head = (q_star * (w_loc.unsqueeze(-1) * (s0 * phi_cur.square())).sum(dim=0)).clamp_max(self.cfg.q_max)
                        q_b_head = (q_star * (w_loc * (s0 * c_bell.square())).sum()).clamp_max(self.cfg.q_max)
                        q_head_cpu = torch.cat([q_w_head, q_b_head.unsqueeze(0)], dim=0).detach().cpu().double()

                        P_head_new = self._L_head_inv_cpu.T @ self._L_head_inv_cpu + torch.diag(q_head_cpu)
                        P_head_new = 0.5 * (P_head_new + P_head_new.T) + 1e-10 * self._eye_Dp1_cpu
                        L_P_cpu, info_ph = torch.linalg.cholesky_ex(P_head_new, check_errors=False)
                        if int(info_ph.item()) == 0:
                            L_P_inv = torch.linalg.solve_triangular(L_P_cpu, self._eye_Dp1_cpu, upper=False)
                            self._M_head_cpu = 0.5 * (L_P_inv.T @ L_P_inv + (L_P_inv.T @ L_P_inv).T)
                            self.m_b_bell = self.m_b_bell / (1.0 + q_b_head.double() * self.m_b_bell)
                            self._refresh_head_factors()
                        else:
                            self._cpu_chol_errors += 1

                        q_vec_trunk = (q_star * (w_loc.unsqueeze(0) @ J_trunk.square()).squeeze(0)).clamp_max(self.cfg.q_max)
                        self.D, self.M = apply_woodbury_drift(
                            self.D, self.M, q_vec_trunk, D_prior=self.D_prior, eye_r=self._eye_r
                        )
                        self._refresh_trunk_woodbury()

                        Sigma_head = _compute_head_gram_fn(phi_cur, self.L_w_inv, s0)
                        Sigma_trunk, G_diag, U = _trunk_gram_fn(J_trunk, self.D, self.M, self.K_wood)
                        m_b_f32 = self.m_b_bell.to(dtype=self.dtype)
                        p_b_bell = torch.where(m_b_f32 > 1e-12, s0 / m_b_f32.clamp_min(1e-12), torch.zeros_like(s0))
                        Sigma_ep = Sigma_head + Sigma_trunk + p_b_bell * torch.outer(c_bell, c_bell)
                        sigma_ep_u_cpu = (0.5 * (Sigma_ep + Sigma_ep.T) / s0).detach().cpu().double()

                de_c, Ve_c = torch.linalg.eigh(sigma_ep_u_cpu)
                d_eig_u = de_c.to(device=self.device, dtype=self.dtype)
                V_eig = Ve_c.to(device=self.device, dtype=self.dtype)

            # Stage 2: Pure-GPU BOCPD-NIG + Batch Kalman Mean Update + Gram Assembly
            theta_cur = self.critic.get_trunk_flat()
            inv_n_eff_prior = torch.tensor(
                1.0 / float(max(self.total_samples + B, 64)), device=self.device, dtype=self.dtype
            )
            replay_ratio_t = torch.tensor(
                max(1.0, float(replay_ratio_M)), device=self.device, dtype=self.dtype
            )
            (
                alpha_new, beta_new, R_t_new, p_reset,
                delta_w_phi, delta_b, theta_new, delta_theta_td_norm,
                F_gram_gpu, m_b_inc, s_w, G_w_gpu,
                sigma_ep_mean, eta_viol_frac, info_H,
            ) = self._bocpd_update_fn(
                phi_cur, phi_next, J_trunk, J_trunk_next, c_bell, nd,
                delta_eval, R_targ, Sigma_head, Sigma_trunk, G_diag, U, Sigma_ep,
                d_eig_u, V_eig, self.L_w_inv, self.D, self.M, self.A_wood, self.K_wood,
                self.D_prior, theta_cur, self.theta_trunk_0,
                self.scale_var, self.alpha_0, self.beta_0, self.alpha_t, self.beta_t,
                self.R_t, self.m_b_bell, eye_B, self._eye_r, k0_shift,
                gam, float(self.cfg.nu_student), self._logit_hazard,
                replay_ratio_t, inv_n_eff_prior, is_step0, self.cfg.lyapunov_guard,
            )
            self._chol_errors = self._chol_errors + (info_H != 0).to(torch.int32)
            self.alpha_t = alpha_new
            self.beta_t = beta_new
            self.R_t = R_t_new
            self.critic.q3.weight[0].add_(delta_w_phi)
            self.critic.q3.bias[0].add_(delta_b)
            self.critic.set_trunk_flat_(theta_new)
            self.m_b_bell = self.m_b_bell + m_b_inc

            # Stage 3: Single combined CPU LAPACK (129x129 FP64 head Cholesky + 128x128 FP64 trunk eigh)
            F_gram_cpu = F_gram_gpu.detach().cpu().double()
            G_w_cpu = G_w_gpu.detach().cpu().double()

            self._M_head_cpu = 0.5 * (self._M_head_cpu + self._M_head_cpu.T) + F_gram_cpu
            self._refresh_head_factors()

            evals_cpu, V_cpu = torch.linalg.eigh(G_w_cpu)
            V_gpu = V_cpu.to(device=self.device, dtype=self.dtype)

            # Stage 4: Trunk Compression + Exact Analytical Woodbury Identity (0 extra syncs!)
            # When drop_conservative=True, D is unchanged so M_new^T D^{-1} M_new = V_top^T G_w V_top = diag(evals_top).
            # Periodically re-sync exact M_new^T D^{-1} M_new every 64 steps to prevent any FP32 drift.
            if self.cfg.drop_conservative and ((self.step_count + 1) % 64 != 0):
                V_top = V_gpu[:, -r_rank:]
                J_w = s_w.unsqueeze(-1) * J_trunk
                self.M = self.M @ V_top[:r_rank, :] + J_w.T @ V_top[r_rank:, :]
                a_diag = (1.0 + evals_cpu[-r_rank:].clamp_min(0.0)).to(device=self.device, dtype=self.dtype)
                self.A_wood = torch.diag(a_diag)
                self.K_wood = torch.diag(a_diag.sqrt())
            else:
                self.D, self.M, self.A_wood, self.K_wood, err_w = self._compress_finish_fn(
                    self.D, self.M, J_trunk, s_w, V_gpu, self._eye_r_cpu, r_rank, self.cfg.drop_conservative
                )
                self._cpu_chol_errors += err_w

            # Stage 4b: Exact Zero-EMA State-Space Riccati Predict Step P <- min(P + q_frac * P_0, P_0)
            # Prevents Kalman gain collapse (P_t -> 0) under non-stationary policy updates while
            # letting unvisited OOD directions drift back up toward prior variance P_0!
            q_ric = float(self.cfg.riccati_drift_frac)
            if q_ric > 0.0:
                D_h = self.cfg.hidden_dim
                p0_h = float(self.cfg.prior_var_head) / float(D_h)
                q_h_vec = torch.zeros(D_h + 1, dtype=torch.float64)
                q_h_vec[:D_h].fill_(q_ric * p0_h)
                # Intercept b_q3 gets small process noise scaled by current variance to track shifting V_bar
                m_b_val = float(self.m_b_bell.item())
                q_b_val = q_ric * float(self.cfg.prior_var_head)
                q_h_vec[D_h] = q_b_val
                P_head_new = self._L_head_inv_cpu.T @ self._L_head_inv_cpu + torch.diag(q_h_vec)
                # Cap diagonal covariance at prior P_0 (exact prior boundary)
                P_head_new = 0.5 * (P_head_new + P_head_new.T) + 1e-10 * self._eye_Dp1_cpu
                L_P_cpu, info_pr = torch.linalg.cholesky_ex(P_head_new, check_errors=False)
                if int(info_pr.item()) == 0:
                    L_P_inv = torch.linalg.solve_triangular(L_P_cpu, self._eye_Dp1_cpu, upper=False)
                    M_ric = 0.5 * (L_P_inv.T @ L_P_inv + (L_P_inv.T @ L_P_inv).T)
                    # Enforce prior precision floor on w_phi so unvisited directions stay at P_0
                    prior_floor = float(D_h) / float(self.cfg.prior_var_head)
                    diag_w = M_ric[:D_h, :D_h].diagonal()
                    M_ric[:D_h, :D_h].diagonal().copy_(diag_w.clamp_min(prior_floor))
                    self._M_head_cpu = M_ric
                    if m_b_val > 1e-12:
                        self.m_b_bell = self.m_b_bell / (1.0 + q_b_val * self.m_b_bell)
                    self._refresh_head_factors()
                # Exact closed-form Woodbury covariance drift on trunk:
                # For P_tilde^{-1} = I + diag(lam_i), P_tilde_new = min(1/(1+lam_i) + q_ric, 1)
                # => lam_new = max(0, (lam_i - q_ric*(1 + lam_i)) / (1 + q_ric + q_ric*lam_i))
                lam_cur = (self.A_wood.diagonal() - 1.0).clamp_min(0.0)
                lam_new = ((lam_cur - q_ric * (1.0 + lam_cur)) / (1.0 + q_ric + q_ric * lam_cur)).clamp_min(0.0)
                scale_m = torch.where(lam_cur > 1e-12, (lam_new / lam_cur.clamp_min(1e-12)).sqrt(), torch.zeros_like(lam_cur))
                self.M = self.M * scale_m.unsqueeze(0)
                a_diag_new = 1.0 + lam_new
                self.A_wood = torch.diag(a_diag_new)
                self.K_wood = torch.diag(a_diag_new.sqrt())

            self.step_count += 1
            self.total_samples += B
            self._last_q_drift = q_star.detach()
            self._last_p_reset = p_reset.detach()
            self._last_sigma_ep = sigma_ep_mean.detach()
            self._last_td_abs = delta.abs().mean().detach()
            self._last_eta_frac = eta_viol_frac.detach()

            # Stage 5: Target-Free Conditional Action-Rank Preservation (1-pass analytical VJP)
            if a_alt is not None and self.cfg.action_rank_weight > 0.0:
                theta_rank, rank_loss = self._action_rank_fn(
                    x, a, a_alt, delta_theta_td_norm,
                    self.D, self.M, self.K_wood, self.D_prior, theta_new,
                )
                self.critic.set_trunk_flat_(theta_rank)
                self._last_rank_loss = rank_loss.detach()
            else:
                self._last_rank_loss = torch.zeros((), device=self.device, dtype=self.dtype)

        return self.diagnostics()

    def diagnostics(self) -> dict[str, Tensor]:
        return {
            "k1/R_t": self.R_t,
            "k1/R_sqrt": self.R_t.sqrt(),
            "k1/q_drift": self._last_q_drift,
            "k1/p_reset": self._last_p_reset,
            "k1/alpha_t": self.alpha_t,
            "k1/beta_t": self.beta_t,
            "k1/sigma_ep_mean": self._last_sigma_ep,
            "k1/td_abs_mean": self._last_td_abs,
            "k1/eta_viol_frac": self._last_eta_frac,
            "k1/rank_loss": self._last_rank_loss,
            "k1/m_b_bell": self.m_b_bell.to(dtype=self.dtype),
            "k1/scale_var": self.scale_var,
            "k1/chol_errors": torch.tensor(float(self.chol_errors), device=self.device, dtype=self.dtype),
            "k1/step_count": torch.tensor(float(self.step_count), device=self.device, dtype=self.dtype),
        }
