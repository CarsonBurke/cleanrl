"""First acting one-life HalfCheetah-v4 agent (afd45ef7 + a22e40c1):
Compares 4 arms batched in ONE CUDA process (same seed, same birth, same 8 initial states/env RNGs):
  - past_acts  (MAIN):       K=1 direct-l belief (G=18) + (131) past-acts state worth h(o) (d_phi=128),
                             act = argmax_a [r_hat(o,a) + h(o_hat'(o,a))].
  - present_way (MAIN, 380): (131) present-way action worth q(o,a) = w' psi(o,a) on LIVED LANDINGS ONLY
                             (zero network-imagined landings!), putting today's act a*_t(o'_i) at each
                             lived landing o'_i via exact rank-m re-reading of stored rows;
                             act = argmax_a q(o,a).
  - myopic     (MAIN):       K=1 direct-l belief (G=18), h = 0, act = argmax_a r_hat(o,a).
  - o_kappa    (HAND-PICKED):K=1 direct-l belief (G=19) + (131) past-acts worth h(o, kappa_t),
                             where kappa_t = log(1 + tr(J_0 C_t J_0')/18) at a=0.

Design details (afd45ef7 + a22e40c1):
  - Resets: 1,000-step cut is truncation, NOT an episode-to-episode link. Uses real pre-reset
    final_observation in both the fact net and (131), then starts the next chain cleanly.
  - Features: fixed stationary features (arcsinh(o) + random tanh) are explicitly a PLACEHOLDER to
    keep (131) running sums exact; worth-equation RMS residual is printed on ALL lived rows and on
    the newest 1,000 rows (plus exact ZERO-STALENESS fresh residual & staleness drift for present_way).
  - Solver: deterministic multi-start projected Barzilai-Borwein / backtracking ascent on [-1,1]^6,
    verified once against a heavy 256x50 reference in --mode solver_check.

Modes:
  --mode solver_check : (1) K=1 mixed-precision parity vs FP64 on saved HC rows;
                        (2) candidate act-solvers vs heavy 256x50 for BOTH past_acts and present_way;
                        (3) present_way staleness / memory-regime audit (m=0 running sum vs bounded
                            buffer vs all-rows round-robin vs exact fresh);
                        (4) 32-env (4 arms x 8 lives) CUDA wall-clock profile.
  --mode run          : run the full 4-arm x N_lives batched HalfCheetah experiment with TensorBoard
                        logs in runs/ (one curve per arm) and full per-1,000-row diagnostics.
"""
from dataclasses import dataclass
import math
import time
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

DEV = torch.device("cuda")
F32 = torch.float32
F64 = torch.float64

Q_NODES = 5
Q_PROBS = torch.tensor([(k + 0.5) / Q_NODES for k in range(Q_NODES)], device=DEV, dtype=F64)
U_MID = (torch.arange(32, device=DEV, dtype=F64) + 0.5) / 32.0
U_Q_STD = torch.special.ndtri(0.5 * (1.0 + Q_PROBS))
NDTRI_Q = torch.special.ndtri(Q_PROBS)


@dataclass
class Args:
    mode: str = "run"                  # "solver_check" or "run"
    exp_name: str = "hc_act_v1"
    env_id: str = "HalfCheetah-v4"
    seed: int = 1
    num_lives: int = 8                 # lives per arm -> 4 * num_lives envs in one CUDA batch
    total_rows: int = 50_000           # rows per life (50 episodes of 1,000 rows)
    env_threads: int = 2
    r_slots: int = 18                  # K=1 shared-slot budget
    hidden: int = 64                   # fact net hidden width
    d_phi: int = 128                   # placeholder (131) feature dim for past_acts / o_kappa
    d_psi: int = 128                   # placeholder (131) feature dim for present_way Q(o,a)
    l0_birth: float = 1.0              # K=1 initial change rate birth
    lambda0: float = 1.0               # (131) ridge on features (intercept unpenalized -> shift invariant)
    n_starts: int = 14                 # deterministic starts for past_acts/myopic/o_kappa
    n_steps: int = 10                  # projected ascent steps per start
    q_starts: int = 14                 # deterministic starts for present_way Q(o,a)
    q_steps: int = 10                  # projected ascent steps for present_way Q(o,a)
    q_refresh: int = 64                # stored rows re-read per step for present_way (0 = pure running sum)
    q_buf_cap: int = 0                 # 0 = keep all lived rows; >0 = fixed FIFO/reservoir capacity
    solve_every: int = 1               # solve (131) every row (1) or every k rows
    log_every: int = 1000              # diagnostics + TensorBoard cadence (rows per life)
    compile_kernels: bool = False      # torch.compile hot GPU kernels
    fact_input: str = "arcsinh"        # "arcsinh" or "raw" observation input to fact net
    include_kappa: bool = True         # include 4th arm (o_kappa, hand-picked)


@torch.no_grad()
def jeffreys_posterior_t(mu: torch.Tensor, H: torch.Tensor, x_max: float | None = None):
    """Exact posterior mean and Q=5 quantiles of p(x) propto x^{-1/2} exp(-0.5 H (x-mu)^2) on [0, x_max]."""
    H_s = H.clamp(min=1e-30)
    sig = 1.0 / H_s.sqrt()
    z = mu / sig
    b_abs = (-mu * H_s).clamp(min=1e-30)

    mu_hi = (mu - 1.0 / (2.0 * H_s * mu.clamp(min=1e-12))).clamp(min=0.0)
    q_hi = (mu_hi[..., None] + sig[..., None] * NDTRI_Q.view(*([1] * mu.ndim), -1)).clamp(min=0.0)
    if x_max is not None:
        q_hi = q_hi.clamp(max=x_max)
    m_hi = q_hi.mean(dim=-1)

    q_lo = (U_Q_STD.view(*([1] * mu.ndim), -1) ** 2) / (2.0 * b_abs[..., None])
    if x_max is not None:
        q_lo = q_lo.clamp(max=x_max)
    m_lo = 1.0 / (2.0 * b_abs)
    if x_max is not None:
        m_lo = m_lo.clamp(max=x_max)

    u_scale = (mu.clamp(min=0.0) + sig).sqrt()
    u_top = 5.0 * u_scale
    if x_max is not None:
        u_top = u_top.clamp(max=math.sqrt(x_max))
    u = u_top[..., None] * U_MID.view(*([1] * mu.ndim), -1)
    x_g = u * u
    lw = -0.5 * H_s[..., None] * ((x_g - mu[..., None]) ** 2)
    lw = lw - lw.max(dim=-1, keepdim=True).values
    w = torch.exp(lw)
    w = w / w.sum(dim=-1, keepdim=True)
    m_mid = (w * x_g).sum(dim=-1)
    cdf = torch.cumsum(w, dim=-1)
    qp_exp = Q_PROBS.view(*([1] * mu.ndim), -1).expand(*mu.shape, Q_NODES).contiguous()
    idx = torch.searchsorted(cdf.contiguous(), qp_exp).clamp(max=31)
    q_mid = torch.gather(x_g, -1, idx)

    mean_out = torch.where(z > 5.0, m_hi, torch.where(z < -5.0, m_lo, m_mid))
    q_out = torch.where((z > 5.0)[..., None], q_hi, torch.where((z < -5.0)[..., None], q_lo, q_mid))
    return mean_out, q_out


def make_fact_input(o: torch.Tensor, a: torch.Tensor, mode: str) -> torch.Tensor:
    """Build D=24 network input [coord(o), a, 1] / sqrt(24)."""
    o_c = torch.asinh(o) if mode == "arcsinh" else o
    ones = torch.ones((*o.shape[:-1], 1), device=o.device, dtype=o.dtype)
    return torch.cat([o_c, a, ones], dim=-1) * (1.0 / math.sqrt(24.0))


class K1Belief:
    """Mixed-precision CUDA batched K=1 direct-l shared-slot belief (exact hc_diag_v1 k1 math)."""

    def __init__(
        self,
        E: int,
        D: int,
        G: int,
        H: int,
        r: int,
        l0: float,
        w1_init: torch.Tensor,
        has_kappa_skip: bool = False,
        compile_kernels: bool = False,
    ):
        self.E = E
        self.D = D
        self.G = G
        self.H = H
        self.r = r
        self.has_kappa_skip = has_kappa_skip
        self.P_base = G * D + H * D + G * H
        self.P = self.P_base + (1 if has_kappa_skip else 0)
        self.K_drop = self.P - r
        self.K_rem = self.P - r - G
        self.inv_sqrt_H = 1.0 / math.sqrt(H)

        self.eyeG_64 = torch.eye(G, device=DEV, dtype=F64)
        self.eyeG_32 = torch.eye(G, device=DEV, dtype=F32)
        self.eyeRG_64 = torch.eye(r + G, device=DEV, dtype=F64)

        self.m = torch.zeros(E, self.P, device=DEV, dtype=F32)
        self.m[:, G * D:G * D + H * D] = w1_init.to(device=DEV, dtype=F32)[None, :]
        self.u_l = torch.zeros(E, self.P, device=DEV, dtype=F32)

        self.U = torch.zeros(E, r, self.P, device=DEV, dtype=F32)
        if r > 0:
            idx_r = torch.arange(r, device=DEV)
            self.U[:, idx_r, idx_r] = 1.0

        self.v_sl = torch.ones(E, r, device=DEV, dtype=F64)
        self.v_bg = torch.ones(E, device=DEV, dtype=F64)
        self.dv_sl = torch.zeros(E, r, device=DEV, dtype=F64)
        self.dv_bg = torch.zeros(E, device=DEV, dtype=F64)

        self.l_cur = torch.full((E,), float(l0), device=DEV, dtype=F64)
        self.l_nodes = self.l_cur[:, None].expand(E, Q_NODES).clone()
        self.h_l = torch.zeros(E, device=DEV, dtype=F64)
        self.b_l = torch.zeros(E, device=DEV, dtype=F64)

        self.v_obs = torch.ones(E, G, device=DEV, dtype=F64)
        self.h_v = torch.zeros(E, G, device=DEV, dtype=F64)
        self.b_v = torch.zeros(E, G, device=DEV, dtype=F64)

        self._fj_fn = self._fj_impl
        if compile_kernels:
            self._fj_fn = torch.compile(self._fj_impl, mode="reduce-overhead")

    def _fj_impl(self, m: torch.Tensor, x: torch.Tensor, k_in: torch.Tensor | None):
        E, D, G, H = self.E, self.D, self.G, self.H
        W0 = m[:, :G * D].view(E, G, D)
        W1 = m[:, G * D:G * D + H * D].view(E, H, D)
        W2 = m[:, G * D + H * D:self.P_base].view(E, G, H)
        y = torch.bmm(W0, x[..., None])[..., 0]
        h = torch.tanh(torch.bmm(W1, x[..., None])[..., 0])
        y = y + torch.bmm(W2, h[..., None])[..., 0] * self.inv_sqrt_H
        if self.has_kappa_skip and k_in is not None:
            w_sk = m[:, self.P_base]
            y = y.clone()
            y[:, G - 1] = y[:, G - 1] + w_sk * k_in
        J0 = (self.eyeG_32[None, :, :, None] * x[:, None, None, :]).reshape(E, G, G * D)
        dh = (1.0 - h * h) * self.inv_sqrt_H
        J1 = ((W2 * dh[:, None, :])[:, :, :, None] * x[:, None, None, :]).reshape(E, G, H * D)
        J2 = (self.eyeG_32[None, :, :, None] * (h * self.inv_sqrt_H)[:, None, None, :]).reshape(E, G, G * H)
        if self.has_kappa_skip:
            Jsk = torch.zeros(E, G, 1, device=m.device, dtype=m.dtype)
            if k_in is not None:
                Jsk[:, G - 1, 0] = k_in
            return y, torch.cat([J0, J1, J2, Jsk], dim=2)
        return y, torch.cat([J0, J1, J2], dim=2)

    @torch.no_grad()
    def epistemic_doubt_phys(self, x: torch.Tensor) -> torch.Tensor:
        """Compute tr(J_phys C_t J_phys') / 18 in dimensionless K=1 units (no P x P matrix!)."""
        _, J = self._fj_fn(self.m, x, None)
        Jp = J[:, :18, :]
        norm2 = (Jp * Jp).sum(dim=(1, 2)).to(F64)
        if self.r > 0:
            JU = torch.bmm(Jp, self.U.transpose(1, 2))
            proj2 = (JU * JU).sum(dim=1).to(F64)
            tr_val = self.v_bg * norm2 + ((self.v_sl - self.v_bg[:, None]) * proj2).sum(dim=1)
        else:
            tr_val = self.v_bg * norm2
        return tr_val.clamp(min=0.0) / 18.0

    @torch.no_grad()
    def kappa(self, o: torch.Tensor, fact_input: str) -> torch.Tensor:
        a0 = torch.zeros(self.E, 6, device=DEV, dtype=F32)
        x0 = make_fact_input(o, a0, fact_input)
        return torch.log1p(self.epistemic_doubt_phys(x0)).to(F32)

    @torch.no_grad()
    def update(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        k_in: torch.Tensor | None = None,
        o_real_for_kappa: torch.Tensor | None = None,
        fact_input: str = "arcsinh",
    ):
        """Exact K=1 direct-l forecast & write; returns (y_pred_raw, e_raw, e_dimless)."""
        E, G, r = self.E, self.G, self.r
        s_vec64 = torch.sqrt(self.v_obs)
        s_vec32 = s_vec64.to(F32)

        y_dim, J = self._fj_fn(self.m, x, k_in)
        y_raw = y_dim * s_vec32

        if r > 0:
            J_par = torch.bmm(J, self.U.transpose(1, 2))
            J_perp = J - torch.bmm(J_par, self.U)
        else:
            J_par = torch.zeros(E, G, 0, device=DEV, dtype=F32)
            J_perp = J
        Gp = torch.bmm(J_perp, J_perp.transpose(1, 2)).to(F64)
        Gp = 0.5 * (Gp + Gp.transpose(1, 2))
        ew_p, ev_p = torch.linalg.eigh(Gp)
        ew_p = ew_p.clamp(min=0.0)
        inv_sq_p = torch.where(ew_p > 1e-18, 1.0 / ew_p.clamp(min=1e-18).sqrt(), torch.zeros_like(ew_p))
        Q_perp = torch.bmm(ev_p.transpose(1, 2).to(F32), J_perp) * inv_sq_p.to(F32)[:, :, None]
        J_perp_til = ev_p * ew_p.sqrt()[:, None, :]
        U_til = torch.cat([self.U, Q_perp], dim=1)
        J_til = torch.cat([J_par.to(F64), J_perp_til], dim=2)

        D_pre = torch.cat([self.v_sl, self.v_bg[:, None].expand(E, G)], dim=1)
        dD_pre = torch.cat([self.dv_sl, self.dv_bg[:, None].expand(E, G)], dim=1)
        JD = J_til * D_pre[:, None, :]
        Bk = torch.bmm(JD, J_til.transpose(1, 2))
        Bk = 0.5 * (Bk + Bk.transpose(1, 2))
        St = self.eyeG_64[None] + Bk
        Ls = torch.linalg.cholesky(St + 1e-12 * self.eyeG_64[None])
        K_til = torch.cholesky_solve(JD, Ls).transpose(1, 2)
        C_til = torch.diag_embed(D_pre) - torch.bmm(K_til, JD)
        C_til = 0.5 * (C_til + C_til.transpose(1, 2))

        if self.has_kappa_skip and o_real_for_kappa is not None and k_in is not None:
            a0 = torch.zeros(E, 6, device=DEV, dtype=F32)
            x0 = make_fact_input(o_real_for_kappa, a0, fact_input)
            _, J0 = self._fj_fn(self.m, x0, None)
            J0p = J0[:, :18, :]
            norm2 = (J0p * J0p).sum(dim=(1, 2)).to(F64)
            J0_til = torch.bmm(J0p, U_til.transpose(1, 2)).to(F64)
            proj_norm2 = (J0_til * J0_til).sum(dim=(1, 2))
            quad_til = (J0_til * torch.bmm(J0_til, C_til)).sum(dim=(1, 2))
            tr_post = self.v_bg * (norm2 - proj_norm2).clamp(min=0.0) + quad_til
            k_post = torch.log1p(tr_post.clamp(min=0.0) / 18.0).to(F32)
            target = torch.cat([target, (k_post - k_in)[:, None]], dim=1)

        e_raw = target - y_raw
        et = (e_raw.to(F64)) / s_vec64

        dSt = torch.bmm(J_til * dD_pre[:, None, :], J_til.transpose(1, 2))
        ju = torch.bmm(J, self.u_l[:, :, None])[..., 0].to(F64)
        dJD = J_til * dD_pre[:, None, :]
        rhs_dK = (dJD.transpose(1, 2) - torch.bmm(K_til, dSt)).transpose(1, 2)  # (E, G, r+G)

        # Single batched cholesky_solve for [et, ju, eyeG, dSt, rhs_dK] (replaces 5 separate hipSOLVER calls!)
        rhs_all = torch.cat([et[..., None], ju[..., None], self.eyeG_64.expand(E, G, G), dSt, rhs_dK], dim=2)
        sol_all = torch.cholesky_solve(rhs_all, Ls)
        invS_e = sol_all[:, :, 0]
        invS_ju = sol_all[:, :, 1]
        invS_eye = sol_all[:, :, 2:2 + G]
        invS_dS = sol_all[:, :, 2 + G:2 + 2 * G]
        dK_til = sol_all[:, :, 2 + 2 * G:].transpose(1, 2)
        invS_diag = torch.diagonal(invS_eye, dim1=1, dim2=2)

        g_v = 0.5 * (invS_diag - invS_e * invS_e) / self.v_obs
        C_v = 0.25 * invS_diag * (invS_diag + invS_e * invS_e) / (self.v_obs * self.v_obs)

        tr_l = torch.diagonal(invS_dS, dim1=1, dim2=2).sum(1)
        ve_dS_ve = (invS_e * torch.bmm(dSt, invS_e[..., None])[..., 0]).sum(1)
        g_l = -(invS_e * ju).sum(1) + 0.5 * (tr_l - ve_dS_ve)
        z2 = (et * invS_e).sum(1) / G
        F_l = (ju * invS_ju).sum(1) + 0.5 * (invS_dS * invS_dS.transpose(1, 2)).sum((1, 2))
        C_l = 0.5 * (1.0 + z2) * F_l

        dm_til = torch.bmm(K_til, et[..., None])[..., 0].to(F32)
        self.m = self.m + torch.bmm(dm_til[:, None, :], U_til)[:, 0, :]

        du_til = (torch.bmm(dK_til, et[..., None])[..., 0] - torch.bmm(K_til, ju[..., None])[..., 0]).to(F32)
        self.u_l = self.u_l + torch.bmm(du_til[:, None, :], U_til)[:, 0, :]
        M_c = self.eyeRG_64[None] - torch.bmm(K_til, J_til)
        dC_til = torch.bmm(M_c * dD_pre[:, None, :], M_c.transpose(1, 2))
        dC_til = 0.5 * (dC_til + dC_til.transpose(1, 2))

        hl_new = self.h_l + C_l
        bl_new = self.b_l + C_l * self.l_cur - g_l
        has_l = hl_new > 1e-12
        mp, qp = jeffreys_posterior_t(bl_new / hl_new.clamp(min=1e-30), hl_new, x_max=1000.0)
        self.h_l = hl_new
        self.b_l = bl_new
        self.l_cur = torch.where(has_l, mp, self.l_cur)
        self.l_nodes = torch.where(has_l[:, None], qp, self.l_nodes)

        self.h_v = self.h_v + C_v
        self.b_v = self.b_v + C_v * self.v_obs - g_v
        has_v = self.h_v > 1e-12
        v_p, _ = jeffreys_posterior_t(self.b_v / self.h_v.clamp(min=1e-30), self.h_v)
        v_next = torch.where(has_v, v_p.clamp(min=1e-12), self.v_obs)

        _, Q_eig = torch.linalg.eigh(C_til)
        Q_top = Q_eig[:, :, :r]
        self.U = torch.bmm(Q_top.transpose(1, 2).to(F32), U_til)

        v_sl_post = torch.einsum("eir,eij,ejr->er", Q_top, C_til, Q_top)
        tr_C = torch.diagonal(C_til, dim1=1, dim2=2).sum(dim=1)
        v_bg_post = (self.K_rem * self.v_bg + tr_C - v_sl_post.sum(dim=1)) / self.K_drop
        v_sl_post = torch.minimum(v_sl_post.clamp(min=1e-12), v_bg_post[:, None].clamp(min=1e-12))
        v_bg_post = v_bg_post.clamp(min=1e-12)

        a_q = 1.0 / (v_bg_post[:, None] + self.l_nodes)
        self.v_bg = 1.0 / a_q.mean(dim=-1)
        lam_q = 1.0 / (v_sl_post[:, :, None] + self.l_nodes[:, None, :])
        self.v_sl = 1.0 / lam_q.mean(dim=-1)

        dv_sl_post = torch.einsum("eir,eij,ejr->er", Q_top, dC_til, Q_top)
        tr_dC = torch.diagonal(dC_til, dim1=1, dim2=2).sum(dim=1)
        dv_bg_post = (self.K_rem * self.dv_bg + tr_dC - dv_sl_post.sum(dim=1)) / self.K_drop
        self.dv_bg = (self.v_bg * self.v_bg) * (a_q * a_q).mean(dim=-1) * (dv_bg_post + 1.0)
        self.dv_sl = (self.v_sl * self.v_sl) * (lam_q * lam_q).mean(dim=-1) * (dv_sl_post + 1.0)
        self.dv_sl = torch.where(self.v_sl >= self.v_bg[:, None] - 1e-12, self.dv_bg[:, None].expand_as(self.dv_sl), self.dv_sl)

        ratio = torch.sqrt(self.v_obs / v_next).to(F32)
        D, H = self.D, self.H
        self.m[:, :G * D] = (self.m[:, :G * D].view(E, G, D) * ratio[:, :, None]).reshape(E, G * D)
        self.m[:, G * D + H * D:self.P_base] = (self.m[:, G * D + H * D:self.P_base].view(E, G, H) * ratio[:, :, None]).reshape(E, G * H)
        self.u_l[:, :G * D] = (self.u_l[:, :G * D].view(E, G, D) * ratio[:, :, None]).reshape(E, G * D)
        self.u_l[:, G * D + H * D:self.P_base] = (self.u_l[:, G * D + H * D:self.P_base].view(E, G, H) * ratio[:, :, None]).reshape(E, G * H)
        if self.has_kappa_skip:
            self.m[:, self.P_base] = self.m[:, self.P_base] * ratio[:, G - 1]
            self.u_l[:, self.P_base] = self.u_l[:, self.P_base] * ratio[:, G - 1]
        self.v_obs = v_next
        return y_raw, e_raw, et


class K1BeliefView:
    """Zero-copy slice view of a batched K1Belief for per-arm act selection."""

    def __init__(self, bel: K1Belief, start: int, stop: int):
        self.m = bel.m[start:stop]
        self.v_obs = bel.v_obs[start:stop]
        self.G = bel.G
        self.H = bel.H
        self.P_base = bel.P_base
        self.has_kappa_skip = bel.has_kappa_skip


class PlaceholderFeatures:
    """Fixed stationary placeholder features phi(s) in R^{d_phi} for past_acts / o_kappa."""

    def __init__(self, d_phi: int, use_kappa: bool, seed: int = 1):
        self.d_phi = d_phi
        self.use_kappa = use_kappa
        self.n_rf = d_phi - (18 if use_kappa else 17)
        gen = torch.Generator(device=DEV).manual_seed(seed + 1000)
        W_full = torch.randn(d_phi - 17, 17, generator=gen, device=DEV, dtype=F32) / math.sqrt(17.0)
        b_full = torch.empty(d_phi - 17, device=DEV, dtype=F32).uniform_(-1.0, 1.0, generator=gen)
        self.W_o = W_full[:self.n_rf].contiguous()
        self.b = b_full[:self.n_rf].contiguous()
        if use_kappa:
            self.w_k = torch.randn(self.n_rf, generator=gen, device=DEV, dtype=F32) / math.sqrt(18.0)
        else:
            self.w_k = None

    @torch.no_grad()
    def phi(self, o: torch.Tensor, kappa: torch.Tensor | None = None) -> torch.Tensor:
        u = torch.asinh(o)
        z = torch.matmul(u, self.W_o.T) + self.b
        if self.use_kappa:
            assert kappa is not None and self.w_k is not None
            z = z + kappa[..., None] * self.w_k
            return torch.cat([u, kappa[..., None], torch.tanh(z)], dim=-1)
        return torch.cat([u, torch.tanh(z)], dim=-1)

    @torch.no_grad()
    def val_and_grad(self, o: torch.Tensor, w: torch.Tensor, kappa: torch.Tensor | None = None):
        u = torch.asinh(o)
        z = torch.matmul(u, self.W_o.T) + self.b
        if self.use_kappa:
            assert kappa is not None and self.w_k is not None
            z = z + kappa[..., None] * self.w_k
        th = torch.tanh(z)
        w_u = w[:, None, :17]
        if self.use_kappa:
            w_k = w[:, None, 17]
            w_rf = w[:, None, 18:]
            h_val = (u * w_u).sum(dim=-1) + kappa * w_k + (th * w_rf).sum(dim=-1)
        else:
            w_rf = w[:, None, 17:]
            h_val = (u * w_u).sum(dim=-1) + (th * w_rf).sum(dim=-1)
        dth = (1.0 - th * th) * w_rf
        dh_du = w_u + torch.matmul(dth, self.W_o)
        dh_do = dh_du * torch.rsqrt(1.0 + o * o)
        if self.use_kappa:
            assert self.w_k is not None
            dh_dk = w_k + torch.matmul(dth, self.w_k)
            return h_val, dh_do, dh_dk
        return h_val, dh_do, None


class PlaceholderQFeatures:
    """Fixed stationary placeholder features psi(o, a) in R^{d_psi} for present_way Q(o, a)."""

    def __init__(self, d_psi: int, seed: int = 1):
        self.d_psi = d_psi
        self.n_rf = d_psi - 23
        gen = torch.Generator(device=DEV).manual_seed(seed + 2000)
        self.W_o = torch.randn(self.n_rf, 17, generator=gen, device=DEV, dtype=F32) / math.sqrt(23.0)
        self.W_a = torch.randn(self.n_rf, 6, generator=gen, device=DEV, dtype=F32) / math.sqrt(23.0)
        self.b = torch.empty(self.n_rf, device=DEV, dtype=F32).uniform_(-1.0, 1.0, generator=gen)

    @torch.no_grad()
    def psi(self, o: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        u = torch.asinh(o)
        z = torch.matmul(u, self.W_o.T) + torch.matmul(a, self.W_a.T) + self.b
        return torch.cat([u, a, torch.tanh(z)], dim=-1)

    @torch.no_grad()
    def val_and_grad_a(self, u: torch.Tensor, zu: torch.Tensor, a: torch.Tensor, w: torch.Tensor):
        """Evaluate q(o, a) = w' psi(o, a) and exact dq/da.
        u:  (E, M, 17) precomputed arcsinh(o)
        zu: (E, M, n_rf) precomputed u @ W_o.T + b
        a:  (E, M, S, 6) candidate actions
        w:  (E, d_psi) worth weights
        Returns (q (E, M, S), dq_da (E, M, S, 6)).
        """
        w_u = w[:, None, :17]                                          # (E, 1, 17)
        w_a = w[:, None, None, 17:23]                                  # (E, 1, 1, 6)
        w_rf = w[:, None, None, 23:]                                   # (E, 1, 1, n_rf)
        base_u = (u * w_u).sum(dim=-1, keepdim=True)                   # (E, M, 1)
        z = zu[:, :, None, :] + torch.matmul(a, self.W_a.T)            # (E, M, S, n_rf)
        th = torch.tanh(z)
        q = base_u + (a * w_a).sum(dim=-1) + (th * w_rf).sum(dim=-1)
        dth = (1.0 - th * th) * w_rf                                   # (E, M, S, n_rf)
        dq_da = w_a + torch.matmul(dth, self.W_a)                      # (E, M, S, 6)
        return q, dq_da


class Worth131:
    """Exact (131) past-acts average-pay LSTD on lived rows (NO discount, NO reset links)."""

    def __init__(self, E: int, d_phi: int, lambda0: float = 1.0, active: bool = True, ring_len: int = 1000):
        self.E = E
        self.d_phi = d_phi
        self.D_m = d_phi + 1
        self.active = active
        self.ring_len = ring_len

        self.M = torch.zeros(E, self.D_m, self.D_m, device=DEV, dtype=F64)
        idx = torch.arange(1, self.D_m, device=DEV)
        self.M[:, idx, idx] = float(lambda0)
        self.b = torch.zeros(E, self.D_m, device=DEV, dtype=F64)
        self.n_rows = 0

        self.S_rr = torch.zeros(E, device=DEV, dtype=F64)
        self.S_dr = torch.zeros(E, self.D_m, device=DEV, dtype=F64)
        self.S_dd = torch.zeros(E, self.D_m, self.D_m, device=DEV, dtype=F64)

        self.ring_r = torch.zeros(ring_len, E, device=DEV, dtype=F32)
        self.ring_d = torch.zeros(ring_len, E, self.D_m, device=DEV, dtype=F32)
        self.ring_ptr = 0
        self.ring_count = 0

        self.rho = torch.zeros(E, device=DEV, dtype=F32)
        self.w = torch.zeros(E, d_phi, device=DEV, dtype=F32)
        self.theta64 = torch.zeros(E, self.D_m, device=DEV, dtype=F64)
        self.n_fallback = 0

    @torch.no_grad()
    def add_row(self, phi_s: torch.Tensor, r: torch.Tensor, phi_next: torch.Tensor):
        if not self.active:
            return
        ones = torch.ones(self.E, 1, device=DEV, dtype=F64)
        p = torch.cat([ones, phi_s.to(F64)], dim=1)
        d = torch.cat([ones, (phi_s - phi_next).to(F64)], dim=1)
        r64 = r.to(F64)
        self.M += p[:, :, None] * d[:, None, :]
        self.b += r64[:, None] * p
        self.S_rr += r64 * r64
        self.S_dr += r64[:, None] * d
        self.S_dd += d[:, :, None] * d[:, None, :]
        self.n_rows += 1

        self.ring_r[self.ring_ptr] = r.to(F32)
        self.ring_d[self.ring_ptr] = d.to(F32)
        self.ring_ptr = (self.ring_ptr + 1) % self.ring_len
        self.ring_count = min(self.ring_count + 1, self.ring_len)

    @torch.no_grad()
    def solve(self):
        if not self.active or self.n_rows == 0:
            return
        theta, info = torch.linalg.solve_ex(self.M, self.b[..., None])
        theta = theta[..., 0]
        bad = (info != 0) | (~torch.isfinite(theta).all(dim=1))
        if bad.any():
            self.n_fallback += int(bad.sum().item())
            sol = torch.linalg.lstsq(self.M[bad], self.b[bad, :, None]).solution[..., 0]
            theta = theta.clone()
            theta[bad] = torch.where(torch.isfinite(sol), sol, self.theta64[bad])
        self.theta64 = theta
        self.rho = theta[:, 0].to(F32)
        self.w = theta[:, 1:].to(F32)

    @torch.no_grad()
    def residuals(self):
        if not self.active or self.n_rows == 0:
            z = torch.zeros(self.E, device=DEV, dtype=F64)
            return z, z, z, z
        th = self.theta64
        quad = (th * torch.bmm(self.S_dd, th[..., None])[..., 0]).sum(dim=1)
        mse_all = (self.S_rr - 2.0 * (th * self.S_dr).sum(dim=1) + quad) / self.n_rows
        res_all = mse_all.clamp(min=0.0).sqrt()

        n1 = self.ring_count
        rr = self.ring_r[:n1].to(F64)
        dd = self.ring_d[:n1].to(F64)
        pred = (dd * th[None, :, :]).sum(dim=2)
        res_1k = ((rr - pred) ** 2).mean(dim=0).sqrt()
        std_r = rr.std(dim=0).clamp(min=1e-12)
        norm_w = th[:, 1:].norm(dim=1)
        return res_all, res_1k, std_r, norm_w


def build_deterministic_starts_flat(n_starts: int, device=DEV) -> torch.Tensor:
    """Base deterministic starting actions (excluding a_prev slot 1): shape (n_starts, 6)."""
    starts = torch.zeros(n_starts, 6, device=device, dtype=F32)
    idx = 2
    for j in range(6):
        if idx < n_starts:
            starts[idx, j] = 1.0
            idx += 1
        if idx < n_starts:
            starts[idx, j] = -1.0
            idx += 1
    if idx < n_starts:
        rem = n_starts - idx
        gen = torch.Generator(device=device).manual_seed(4242)
        extra = torch.empty(rem, 6, device=device, dtype=F32).uniform_(-1.0, 1.0, generator=gen)
        n_c = min(rem, 32)
        extra[:n_c] = torch.sign(extra[:n_c])
        starts[idx:] = extra
    return starts


@torch.no_grad()
def solve_best_action_Q(
    o: torch.Tensor,            # (E, M, 17) F32
    a_hint: torch.Tensor,       # (E, M, 6) F32 (previous action / stored action hint for start slot 1)
    w: torch.Tensor,            # (E, d_psi) F32
    feats_q: PlaceholderQFeatures,
    n_starts: int,
    n_steps: int,
    base_starts: torch.Tensor,  # (n_starts, 6) F32
):
    """Batched deterministic multi-start projected BB/backtracking ascent on q(o, a) = w' psi(o, a)."""
    E, M, _ = o.shape
    u = torch.asinh(o)                                                 # (E, M, 17)
    zu = torch.matmul(u, feats_q.W_o.T) + feats_q.b                    # (E, M, n_rf)

    a = base_starts[None, None, :, :].expand(E, M, n_starts, 6).clone()
    if n_starts >= 2:
        a[:, :, 1, :] = a_hint

    q, g = feats_q.val_and_grad_a(u, zu, a, w)                         # (E, M, S), (E, M, S, 6)
    gn = g.abs().amax(dim=-1).clamp(min=1e-6)
    alpha = 0.5 / gn

    for _ in range(n_steps):
        a_cand = (a + alpha[..., None] * g).clamp(-1.0, 1.0)
        q_c, g_c = feats_q.val_and_grad_a(u, zu, a_cand, w)
        imp = q_c > q
        da = a_cand - a
        dg = g_c - g
        da2 = (da * da).sum(dim=-1)
        dadg = -(da * dg).sum(dim=-1)
        bb = torch.where(dadg > 1e-12, da2 / dadg.clamp(min=1e-12), alpha * 1.5)
        bb = bb.clamp(min=1e-5, max=1e3)
        alpha = torch.where(imp, bb, alpha * 0.25)
        a = torch.where(imp[..., None], a_cand, a)
        q = torch.where(imp, q_c, q)
        g = torch.where(imp[..., None], g_c, g)

    best_idx = q.argmax(dim=2)                                         # (E, M)
    a_best = a.gather(2, best_idx[:, :, None, None].expand(E, M, 1, 6))[:, :, 0, :]
    q_best = q.gather(2, best_idx[:, :, None])[:, :, 0]
    return a_best, q_best


class WorthQ131:
    """Exact (131) present-way LSTD-Q on LIVED LANDINGS ONLY (380 / a22e40c1).

    Maintains M_t = lambda0 diag(0, I) + A_t - B_t where:
      - A_t = sum p_i p_i' and b_t = sum r_i p_i are fixed exact running sums (NEVER stale).
      - B_t = sum p_i q_tilde_{i, tau(i)}' is maintained by exact rank-m swaps as m_refresh
        stored rows per step are re-read under today's way a*_t(o'_i) = argmax_a q_t(o'_i, a).
    Supports:
      - q_refresh=0           : pure O(d^2) running sum (zero re-reading; tau(i)=i).
      - q_buf_cap>0           : bounded FIFO ring buffer of q_buf_cap rows (exact add/evict/refresh).
      - q_buf_cap=0           : keeps all lived rows up to max_rows with round-robin refresh of q_refresh/step.
    """

    def __init__(
        self,
        E: int,
        feats_q: PlaceholderQFeatures,
        lambda0: float = 1.0,
        max_rows: int = 50_000,
        q_refresh: int = 64,
        q_buf_cap: int = 0,
        q_starts: int = 14,
        q_steps: int = 10,
    ):
        self.E = E
        self.feats = feats_q
        self.d_psi = feats_q.d_psi
        self.D_m = self.d_psi + 1
        self.lambda0 = float(lambda0)
        self.q_refresh = int(q_refresh)
        self.q_buf_cap = int(q_buf_cap)
        self.cap = self.q_buf_cap if self.q_buf_cap > 0 else max_rows
        self.q_starts = int(q_starts)
        self.q_steps = int(q_steps)
        self.base_starts = build_deterministic_starts_flat(self.q_starts)

        self.A = torch.zeros(E, self.D_m, self.D_m, device=DEV, dtype=F64)
        idx = torch.arange(1, self.D_m, device=DEV)
        self.A[:, idx, idx] = self.lambda0
        self.B = torch.zeros(E, self.D_m, self.D_m, device=DEV, dtype=F64)
        self.b = torch.zeros(E, self.D_m, device=DEV, dtype=F64)

        # Compact stored lived rows (47 floats/row): needed ONLY if q_refresh > 0 or q_buf_cap > 0 or fresh-audit
        self.store_o = torch.zeros(E, self.cap, 17, device=DEV, dtype=F32)
        self.store_a = torch.zeros(E, self.cap, 6, device=DEV, dtype=F32)
        self.store_r = torch.zeros(E, self.cap, device=DEV, dtype=F32)
        self.store_on = torch.zeros(E, self.cap, 17, device=DEV, dtype=F32)
        self.store_an = torch.zeros(E, self.cap, 6, device=DEV, dtype=F32)  # stored a*_{tau(i)}(o'_i)
        self.store_tau = torch.zeros(self.cap, device=DEV, dtype=torch.int32)
        self.n_stored = 0
        self.write_ptr = 0
        self.rr_ptr = 0
        self.n_total_added = 0

        self.rho = torch.zeros(E, device=DEV, dtype=F32)
        self.w = torch.zeros(E, self.d_psi, device=DEV, dtype=F32)
        self.theta64 = torch.zeros(E, self.D_m, device=DEV, dtype=F64)
        self.n_fallback = 0

    @torch.no_grad()
    def act(self, o: torch.Tensor, a_prev: torch.Tensor):
        """Return (a_best (E,6), F_forecast (E,), q_best (E,))."""
        a_b, q_b = solve_best_action_Q(
            o[:, None, :], a_prev[:, None, :], self.w, self.feats,
            self.q_starts, self.q_steps, self.base_starts,
        )
        return a_b[:, 0, :], self.rho + q_b[:, 0], q_b[:, 0]

    @torch.no_grad()
    def leverage_ratio(self, o: torch.Tensor, a_live: torch.Tensor, box_acts: torch.Tensor) -> torch.Tensor:
        """u_box / u_lived using exact feature leverage psi'(lambda0 I + sum psi psi')^{-1} psi."""
        A_feat = self.A[:, 1:, 1:]                                     # (E, d_psi, d_psi) F64
        L_a = torch.linalg.cholesky(0.5 * (A_feat + A_feat.transpose(1, 2)) + 1e-9 * torch.eye(self.d_psi, device=DEV, dtype=F64))
        psi_l = self.feats.psi(o, a_live).to(F64)                      # (E, d_psi)
        z_l = torch.linalg.solve_triangular(L_a, psi_l[..., None], upper=False)[..., 0]
        u_l = (z_l * z_l).sum(dim=1)                                   # (E,)
        # Evaluate 12 box actions at same posture o
        o_b = o[:, None, :].expand(self.E, 12, 17)
        a_b = box_acts[None, :, :].expand(self.E, 12, 6)
        psi_b = self.feats.psi(o_b, a_b).to(F64).transpose(1, 2)       # (E, d_psi, 12)
        z_b = torch.linalg.solve_triangular(L_a, psi_b, upper=False)
        u_b = (z_b * z_b).sum(dim=1).mean(dim=1)
        return u_b / u_l.clamp(min=1e-12)

    @torch.no_grad()
    def add_and_refresh(self, o: torch.Tensor, a: torch.Tensor, r: torch.Tensor, o_real: torch.Tensor, step_t: int):
        """Insert lived row (o, a, r, o_real) with today's a*(o_real), evict if bounded, and refresh q_refresh rows."""
        E = self.E
        ones = torch.ones(E, 1, device=DEV, dtype=F64)
        zeros = torch.zeros(E, 1, device=DEV, dtype=F64)

        # Today's greedy act at the REAL lived landing o_real
        a_next_now, q_next_now = solve_best_action_Q(
            o_real[:, None, :], a[:, None, :], self.w, self.feats,
            self.q_starts, self.q_steps, self.base_starts,
        )
        a_n = a_next_now[:, 0, :]
        q_n_val = q_next_now[:, 0]

        p_new = torch.cat([ones, self.feats.psi(o, a).to(F64)], dim=1)
        qn_new = torch.cat([zeros, self.feats.psi(o_real, a_n).to(F64)], dim=1)
        r64 = r.to(F64)

        # If bounded FIFO buffer is full, subtract evicted row from A, B, b before overwriting!
        if self.q_buf_cap > 0 and self.n_stored == self.cap:
            idx_ev = self.write_ptr
            p_ev = torch.cat([ones, self.feats.psi(self.store_o[:, idx_ev], self.store_a[:, idx_ev]).to(F64)], dim=1)
            qn_ev = torch.cat([zeros, self.feats.psi(self.store_on[:, idx_ev], self.store_an[:, idx_ev]).to(F64)], dim=1)
            r_ev = self.store_r[:, idx_ev].to(F64)
            self.A -= p_ev[:, :, None] * p_ev[:, None, :]
            self.B -= p_ev[:, :, None] * qn_ev[:, None, :]
            self.b -= r_ev[:, None] * p_ev

        # Add new row
        self.A += p_new[:, :, None] * p_new[:, None, :]
        self.B += p_new[:, :, None] * qn_new[:, None, :]
        self.b += r64[:, None] * p_new

        # Store compact row
        wp = self.write_ptr
        self.store_o[:, wp] = o
        self.store_a[:, wp] = a
        self.store_r[:, wp] = r
        self.store_on[:, wp] = o_real
        self.store_an[:, wp] = a_n
        self.store_tau[wp] = step_t
        self.write_ptr = (wp + 1) % self.cap
        self.n_stored = min(self.n_stored + 1, self.cap)
        self.n_total_added += 1

        # Round-robin refresh of q_refresh stored rows in B_t (exact rank-m swap!)
        if self.q_refresh > 0 and self.n_stored > 1:
            m = min(self.q_refresh, self.n_stored)
            idxs = (torch.arange(m, device=DEV) + self.rr_ptr) % self.n_stored
            self.rr_ptr = int((self.rr_ptr + m) % self.n_stored)

            o_r = self.store_o[:, idxs]                                # (E, m, 17)
            a_r = self.store_a[:, idxs]                                # (E, m, 6)
            on_r = self.store_on[:, idxs]                              # (E, m, 17)
            an_old = self.store_an[:, idxs]                            # (E, m, 6)

            an_new, _ = solve_best_action_Q(
                on_r, an_old, self.w, self.feats,
                self.q_starts, self.q_steps, self.base_starts,
            )
            p_r = torch.cat([torch.ones(E, m, 1, device=DEV, dtype=F64), self.feats.psi(o_r, a_r).to(F64)], dim=2)
            q_old = torch.cat([torch.zeros(E, m, 1, device=DEV, dtype=F64), self.feats.psi(on_r, an_old).to(F64)], dim=2)
            q_new = torch.cat([torch.zeros(E, m, 1, device=DEV, dtype=F64), self.feats.psi(on_r, an_new).to(F64)], dim=2)
            dq = q_new - q_old                                         # (E, m, D_m)
            # Exact rank-m update: B += sum_k p_k (q_new_k - q_old_k)'
            self.B += torch.bmm(p_r.transpose(1, 2), dq)
            self.store_an[:, idxs] = an_new
            self.store_tau[idxs] = step_t

        return q_n_val

    @torch.no_grad()
    def solve(self):
        if self.n_stored == 0:
            return
        M = self.A - self.B
        theta, info = torch.linalg.solve_ex(M, self.b[..., None])
        theta = theta[..., 0]
        bad = (info != 0) | (~torch.isfinite(theta).all(dim=1))
        if bad.any():
            self.n_fallback += int(bad.sum().item())
            sol = torch.linalg.lstsq(M[bad], self.b[bad, :, None]).solution[..., 0]
            theta = theta.clone()
            theta[bad] = torch.where(torch.isfinite(sol), sol, self.theta64[bad])
        self.theta64 = theta
        self.rho = theta[:, 0].to(F32)
        self.w = theta[:, 1:].to(F32)

    @torch.no_grad()
    def residuals_and_staleness(self, step_t: int, eval_fresh_all: bool = True):
        """Compute exact BOTH stale and zero-staleness (fresh) Bellman residuals on stored rows & newest 1k!
        Returns dict of per-life tensors (E,): res_stale_all, res_fresh_all, res_stale_1k, res_fresh_1k,
        std_r_1k, norm_w, mean_age, max_age, mean_da.
        """
        E = self.E
        n = self.n_stored
        if n == 0:
            z = torch.zeros(E, device=DEV, dtype=F64)
            return {k: z for k in ("res_stale_all", "res_fresh_all", "res_stale_1k", "res_fresh_1k", "std_r_1k", "norm_w", "mean_age", "max_age", "mean_da")}
        th = self.theta64
        rho = th[:, 0]                                                 # (E,)
        w64 = th[:, 1:]                                                # (E, d_psi)

        # Indices of newest 1,000 rows in ring/store
        n1 = min(1000, n)
        idx_1k = (torch.arange(n1, device=DEV) + (self.write_ptr - n1)) % n

        # Chunked exact evaluation over all n stored rows (fast on GPU: ~5ms for 50k rows!)
        chunk = 1024
        sq_stale_all = torch.zeros(E, device=DEV, dtype=F64)
        sq_fresh_all = torch.zeros(E, device=DEV, dtype=F64)
        da_sum = torch.zeros(E, device=DEV, dtype=F64)
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            o_c = self.store_o[:, s0:s1]
            a_c = self.store_a[:, s0:s1]
            r_c = self.store_r[:, s0:s1].to(F64)
            on_c = self.store_on[:, s0:s1]
            an_c = self.store_an[:, s0:s1]

            q_cur = (self.feats.psi(o_c, a_c).to(F64) * w64[:, None, :]).sum(dim=2)
            q_st = (self.feats.psi(on_c, an_c).to(F64) * w64[:, None, :]).sum(dim=2)
            res_st = r_c + q_st - rho[:, None] - q_cur
            sq_stale_all += (res_st * res_st).sum(dim=1)

            if eval_fresh_all:
                an_fr, q_fr = solve_best_action_Q(
                    on_c, an_c, self.w, self.feats,
                    self.q_starts, self.q_steps, self.base_starts,
                )
                res_fr = r_c + q_fr.to(F64) - rho[:, None] - q_cur
                sq_fresh_all += (res_fr * res_fr).sum(dim=1)
                da_sum += (an_fr - an_c).norm(dim=2).to(F64).sum(dim=1)

        # Newest 1,000 rows (always exact both stale & fresh!)
        o_1 = self.store_o[:, idx_1k]
        a_1 = self.store_a[:, idx_1k]
        r_1 = self.store_r[:, idx_1k].to(F64)
        on_1 = self.store_on[:, idx_1k]
        an_1 = self.store_an[:, idx_1k]
        q_cur1 = (self.feats.psi(o_1, a_1).to(F64) * w64[:, None, :]).sum(dim=2)
        q_st1 = (self.feats.psi(on_1, an_1).to(F64) * w64[:, None, :]).sum(dim=2)
        res_stale_1k = ((r_1 + q_st1 - rho[:, None] - q_cur1) ** 2).mean(dim=1).sqrt()
        _, q_fr1 = solve_best_action_Q(
            on_1, an_1, self.w, self.feats,
            self.q_starts, self.q_steps, self.base_starts,
        )
        res_fresh_1k = ((r_1 + q_fr1.to(F64) - rho[:, None] - q_cur1) ** 2).mean(dim=1).sqrt()

        ages = (step_t - self.store_tau[:n]).to(F64)
        return {
            "res_stale_all": (sq_stale_all / n).sqrt(),
            "res_fresh_all": (sq_fresh_all / n).sqrt() if eval_fresh_all else torch.zeros(E, device=DEV, dtype=F64),
            "res_stale_1k": res_stale_1k,
            "res_fresh_1k": res_fresh_1k,
            "std_r_1k": r_1.std(dim=1).clamp(min=1e-12),
            "norm_w": w64.norm(dim=1),
            "mean_age": ages.mean().expand(E),
            "max_age": ages.max().expand(E),
            "mean_da": da_sum / n,
        }


@torch.no_grad()
def eval_F_and_grad_impl(
    a: torch.Tensor,
    o: torch.Tensor,
    m: torch.Tensor,
    s_vec: torch.Tensor,
    w_worth: torch.Tensor | None,
    feats: PlaceholderFeatures | None,
    kappa: torch.Tensor | None,
    G: int,
    H: int,
    P_base: int,
    has_kappa_skip: bool,
    fact_input: str,
):
    """Exact analytic F_t(a) = r_hat(o,a) + h_t(s_hat'(o,a)) and dF/da on [-1,1]^6."""
    E, S, _ = a.shape
    D = 24
    inv_sqrt_H = 1.0 / math.sqrt(H)
    inv_sqrt_D = 1.0 / math.sqrt(D)

    o_exp = o[:, None, :].expand(E, S, 17)
    x = make_fact_input(o_exp, a, fact_input)

    W0 = m[:, :G * D].view(E, G, D)
    W1 = m[:, G * D:G * D + H * D].view(E, H, D)
    W2 = m[:, G * D + H * D:P_base].view(E, G, H)

    h_net = torch.tanh(torch.bmm(x, W1.transpose(1, 2)))
    y_dim = torch.bmm(x, W0.transpose(1, 2)) + torch.bmm(h_net, W2.transpose(1, 2)) * inv_sqrt_H
    if has_kappa_skip and kappa is not None:
        w_sk = m[:, P_base]
        y_dim = y_dim.clone()
        y_dim[:, :, G - 1] = y_dim[:, :, G - 1] + w_sk[:, None] * kappa[:, None]

    y_raw = y_dim * s_vec[:, None, :]
    do_hat = y_raw[:, :, :17]
    r_hat = y_raw[:, :, 17]

    if w_worth is None or feats is None:
        F = r_hat
        g_y = torch.zeros(E, S, G, device=DEV, dtype=F32)
        g_y[:, :, 17] = s_vec[:, 17:18]
        h_hat = torch.zeros_like(r_hat)
    else:
        o_next_hat = o_exp + do_hat
        if has_kappa_skip and kappa is not None:
            k_next_hat = kappa[:, None] + y_raw[:, :, 18]
            h_hat, dh_do, dh_dk = feats.val_and_grad(o_next_hat, w_worth, k_next_hat)
            g_y = torch.cat([dh_do, torch.ones(E, S, 1, device=DEV, dtype=F32), dh_dk[:, :, None]], dim=2) * s_vec[:, None, :]
        else:
            h_hat, dh_do, _ = feats.val_and_grad(o_next_hat, w_worth, None)
            g_y = torch.cat([dh_do, torch.ones(E, S, 1, device=DEV, dtype=F32)], dim=2) * s_vec[:, None, :]
        F = r_hat + h_hat

    g_a = torch.bmm(g_y, W0[:, :, 17:23])
    g_h = torch.bmm(g_y, W2) * inv_sqrt_H * (1.0 - h_net * h_net)
    g_a = g_a + torch.bmm(g_h, W1[:, :, 17:23])
    g_a = g_a * inv_sqrt_D
    return F, g_a, r_hat, h_hat


@torch.no_grad()
def solve_best_action(
    o: torch.Tensor,
    a_prev: torch.Tensor,
    belief: K1Belief | K1BeliefView,
    w_worth: torch.Tensor | None,
    feats: PlaceholderFeatures | None,
    kappa: torch.Tensor | None,
    n_starts: int,
    n_steps: int,
    fact_input: str,
    base_starts: torch.Tensor,
):
    """Deterministic multi-start projected ascent with scale-free BB/backtracking on [-1,1]^6."""
    E = o.shape[0]
    s_vec = torch.sqrt(belief.v_obs).to(F32)
    a = base_starts[None, :, :].expand(E, n_starts, 6).clone()
    if n_starts >= 2:
        a[:, 1, :] = a_prev
    F, g, r_hat, h_hat = eval_F_and_grad_impl(
        a, o, belief.m, s_vec, w_worth, feats, kappa,
        belief.G, belief.H, belief.P_base, belief.has_kappa_skip, fact_input,
    )
    gn = g.abs().amax(dim=-1).clamp(min=1e-6)
    alpha = 0.5 / gn

    for _ in range(n_steps):
        a_cand = (a + alpha[:, :, None] * g).clamp(-1.0, 1.0)
        F_c, g_c, r_c, h_c = eval_F_and_grad_impl(
            a_cand, o, belief.m, s_vec, w_worth, feats, kappa,
            belief.G, belief.H, belief.P_base, belief.has_kappa_skip, fact_input,
        )
        imp = F_c > F
        da = a_cand - a
        dg = g_c - g
        da2 = (da * da).sum(dim=-1)
        dadg = -(da * dg).sum(dim=-1)
        bb = torch.where(dadg > 1e-12, da2 / dadg.clamp(min=1e-12), alpha * 1.5)
        bb = bb.clamp(min=1e-5, max=1e3)
        alpha = torch.where(imp, bb, alpha * 0.25)
        a = torch.where(imp[:, :, None], a_cand, a)
        F = torch.where(imp, F_c, F)
        g = torch.where(imp[:, :, None], g_c, g)
        r_hat = torch.where(imp, r_c, r_hat)
        h_hat = torch.where(imp, h_c, h_hat)

    best_idx = F.argmax(dim=1)
    e_idx = torch.arange(E, device=DEV)
    return a[e_idx, best_idx], F[e_idx, best_idx], r_hat[e_idx, best_idx], h_hat[e_idx, best_idx]


@torch.no_grad()
def run_solver_check(args: Args):
    """Comprehensive pre-run verification:
    1. Mixed-precision K=1 parity vs FP64 hc_diag_v1 k1 on saved HalfCheetah rows.
    2. Candidate act-solvers vs heavy 256x50 reference on 200 lived HC-v4 states (BOTH past_acts AND present_way!).
    3. present_way staleness & memory-regime audit on 2,000 lived rows (m=0 running sum vs bounded buf vs round-robin vs exact).
    4. Full 32-env (4 arms x 8 lives) CUDA wall-clock profile.
    """
    print("=== 1. K=1 MIXED-PRECISION PARITY CHECK ON SAVED HC ROWS (r=18, l0=1, E=8, T=6000) ===", flush=True)
    f = np.load("benchmarks/sepclip_stream_ac_v1/mechanism_diagnostic_records.npz")
    X = f["x"][:, :8].astype(np.float32)
    Ac = f["native"][:, :8].astype(np.float32)
    Rw = f["reward"][:, :8].astype(np.float32)
    end = (f["term"][:, :8] + f["trunc"][:, :8]) > 0
    T_p, E_p = 6000, 8
    inp_np = np.zeros((T_p, E_p, 24), dtype=np.float32)
    an_np = np.zeros((T_p, E_p, 18), dtype=np.float32)
    for e in range(E_p):
        idx = np.flatnonzero(~end[:-1, e])[:T_p]
        inp_np[:, e] = np.concatenate([X[idx, e], Ac[idx, e], np.ones((T_p, 1), np.float32)], axis=1) / math.sqrt(24.0)
        an_np[:, e] = np.concatenate([X[idx + 1, e] - X[idx, e], Rw[idx, e, None]], axis=1)
    inp_t = torch.as_tensor(inp_np, device=DEV, dtype=F32)
    an_t = torch.as_tensor(an_np, device=DEV, dtype=F32)
    mu_t = an_t.mean(dim=0)
    fin_t = an_t.std(dim=0)

    torch.manual_seed(1)
    w1_init = torch.randn(args.hidden * 24, device=DEV, dtype=F32)
    bel = K1Belief(E_p, 24, 18, args.hidden, args.r_slots, args.l0_birth, w1_init)
    L_err = torch.zeros(2, E_p, 18, device=DEV, dtype=F64)
    L0_err = torch.zeros(2, E_p, 18, device=DEV, dtype=F64)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t in range(T_p):
        _, e_raw, _ = bel.update(inp_t[t], an_t[t])
        hf = int(t >= T_p // 2)
        L_err[hf] += (e_raw / fin_t).to(F64) ** 2
        L0_err[hf] += ((an_t[t] - mu_t) / fin_t).to(F64) ** 2
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    q = (L_err / L0_err).mean(dim=2).cpu().numpy()
    se = lambda a: a.std(ddof=1) / math.sqrt(len(a))
    print(
        f"  Mixed-prec K=1 r={args.r_slots} (E=8): 1st={q[0].mean():.4f}±{se(q[0]):.4f} | "
        f"2nd={q[1].mean():.4f}±{se(q[1]):.4f} | l_end={bel.l_cur.median().item():.2g} | "
        f"{1e3*dt/T_p:.2f} ms/step ({dt:.1f}s) [ref FP64 r=18 was 0.1164/0.0792]",
        flush=True,
    )

    print("\n=== 2. ACT-SOLVER CHECK VS HEAVY 256x50 ON 200 LIVED STATES (RAW HC-v4) ===", flush=True)
    envs = make_mujoco_vector_env(args.env_id, 8, num_threads=2)
    # Record 2,200 real lived transitions once so every check uses the EXACT same rows!
    obs, _ = envs.reset(seed=[1, 2, 3, 4, 5, 6, 7, 8])
    rng = np.random.default_rng(1)
    T_rec = 2200
    rec_o = torch.empty(T_rec, 8, 17, device=DEV, dtype=F32)
    rec_a = torch.empty(T_rec, 8, 6, device=DEV, dtype=F32)
    rec_r = torch.empty(T_rec, 8, device=DEV, dtype=F32)
    rec_on = torch.empty(T_rec, 8, 17, device=DEV, dtype=F32)
    a_prev_np = np.zeros((8, 6), dtype=np.float32)
    for t in range(T_rec):
        a_np = np.clip(0.8 * a_prev_np + 0.6 * rng.standard_normal((8, 6)).astype(np.float32), -1.0, 1.0)
        obs_next, rew, term, trunc, info = envs.step(a_np)
        o_real_np = obs_next.copy()
        if trunc.any():
            for i in np.flatnonzero(trunc):
                o_real_np[i] = info["final_observation"][i]
        rec_o[t] = torch.as_tensor(obs, device=DEV, dtype=F32)
        rec_a[t] = torch.as_tensor(a_np, device=DEV, dtype=F32)
        rec_r[t] = torch.as_tensor(rew, device=DEV, dtype=F32)
        rec_on[t] = torch.as_tensor(o_real_np, device=DEV, dtype=F32)
        obs = obs_next
        a_prev_np = np.where(trunc[:, None], 0.0, a_np)
    envs.close()

    # 2a. past_acts (o_only) solver check + arcsinh vs raw fact_input check
    for fi_mode in ("arcsinh", "raw"):
        torch.manual_seed(1)
        w1_i = torch.randn(args.hidden * 24, device=DEV, dtype=F32)
        bel_s = K1Belief(8, 24, 18, args.hidden, args.r_slots, args.l0_birth, w1_i)
        feats_s = PlaceholderFeatures(args.d_phi, use_kappa=False, seed=args.seed)
        worth_s = Worth131(8, args.d_phi, lambda0=args.lambda0)
        err_1k, targ_1k = [], []
        for t in range(2000):
            targ = torch.cat([rec_on[t] - rec_o[t], rec_r[t, :, None]], dim=1)
            _, e_raw, _ = bel_s.update(make_fact_input(rec_o[t], rec_a[t], fi_mode), targ)
            worth_s.add_row(feats_s.phi(rec_o[t]), rec_r[t], feats_s.phi(rec_on[t]))
            if t >= 1000:
                err_1k.append((e_raw ** 2).mean(dim=0).cpu().numpy())
                targ_1k.append(targ.cpu().numpy())
        worth_s.solve()
        E_arr = np.mean(err_1k, axis=0)
        B_var = np.var(np.concatenate(targ_1k, axis=0), axis=0)
        ra, r1, sr, nw = worth_s.residuals()
        print(
            f"  [past_acts] fact_input={fi_mode:7s}: 2nd-1k L_err/L0_err={(E_arr/B_var).mean():.4f} "
            f"(pay={E_arr[17]/B_var[17]:.4f}) | res_all={ra.mean():.3f} res_1k={r1.mean():.3f} ({(r1/sr).mean():.2f}sr) ||w||={nw.mean():.1f}",
            flush=True,
        )
        if fi_mode == args.fact_input:
            test_o = rec_o[2000:2025]   # 25 x 8 = 200 states
            test_ap = rec_a[1999:2024]
            bs_h = build_deterministic_starts_flat(256)
            F_heavy_all, F_zero_all = [], []
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for k in range(25):
                _, Fh, _, _ = solve_best_action(test_o[k], test_ap[k], bel_s, worth_s.w, feats_s, None, 256, 50, fi_mode, bs_h)
                F0, _, _, _ = eval_F_and_grad_impl(
                    torch.zeros(8, 1, 6, device=DEV, dtype=F32), test_o[k], bel_s.m, torch.sqrt(bel_s.v_obs).to(F32),
                    worth_s.w, feats_s, None, bel_s.G, bel_s.H, bel_s.P_base, False, fi_mode,
                )
                F_heavy_all.append(Fh); F_zero_all.append(F0[:, 0])
            torch.cuda.synchronize()
            dt_h = 1e3 * (time.perf_counter() - t0) / 25.0
            F_heavy = torch.cat(F_heavy_all); F_zero = torch.cat(F_zero_all)
            gain_h = (F_heavy - F_zero).mean().item()
            print(f"  [past_acts] Heavy 256x50: mean(F*-F(0))={gain_h:.4f} ({dt_h:.2f} ms/step for 8 envs)", flush=True)
            for ns, nst in ((32, 15), (14, 10), (14, 5), (8, 10), (8, 5), (4, 10), (4, 5)):
                bs_c = build_deterministic_starts_flat(ns)
                Fc_all = []
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for k in range(25):
                    _, Fc, _, _ = solve_best_action(test_o[k], test_ap[k], bel_s, worth_s.w, feats_s, None, ns, nst, fi_mode, bs_c)
                    Fc_all.append(Fc)
                torch.cuda.synchronize()
                dt_c = 1e3 * (time.perf_counter() - t0) / 25.0
                miss = (F_heavy - torch.cat(Fc_all)).clamp(min=0.0)
                print(
                    f"    past {ns:2d}x{nst:<2d}: miss={miss.mean().item():.5f} ({100*miss.mean().item()/max(gain_h,1e-8):5.2f}% of gain), "
                    f"p95={torch.quantile(miss, 0.95).item():.5f}, max={miss.max().item():.5f} | {dt_c:.2f} ms/step",
                    flush=True,
                )

    # 2b. present_way Q(o, a) solver check + staleness / memory-regime audit on the SAME 2,000 lived rows!
    print("\n=== 3. PRESENT_WAY Q(o,a) SOLVER + STALENESS / MEMORY-REGIME AUDIT (2,000 LIVED ROWS) ===", flush=True)
    for d_psi in (128, 256):
        feats_q = PlaceholderQFeatures(d_psi, seed=args.seed)
        for label, q_ref, q_cap in (
            ("all_m0(running)", 0, 0),
            ("buf500_m32", 32, 500),
            ("all_m32", 32, 0),
            ("all_m64", 64, 0),
        ):
            wq = WorthQ131(8, feats_q, lambda0=args.lambda0, max_rows=2500, q_refresh=q_ref, q_buf_cap=q_cap, q_starts=8, q_steps=8)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for t in range(2000):
                wq.add_and_refresh(rec_o[t], rec_a[t], rec_r[t], rec_on[t], t)
                if (t < 200) or ((t + 1) % 10 == 0):
                    wq.solve()
            wq.solve()
            torch.cuda.synchronize()
            dt_q = 1e3 * (time.perf_counter() - t0) / 2000.0
            st = wq.residuals_and_staleness(2000, eval_fresh_all=True)
            print(
                f"  d_psi={d_psi:3d} {label:16s} | {dt_q:5.2f} ms/step | "
                f"res_all stale/fresh={st['res_stale_all'].mean():.3f}/{st['res_fresh_all'].mean():.3f} | "
                f"res_1k stale/fresh={st['res_stale_1k'].mean():.3f}/{st['res_fresh_1k'].mean():.3f} ({(st['res_fresh_1k']/st['std_r_1k']).mean():.2f}sr) | "
                f"age={st['mean_age'].mean():5.1f}(max {st['max_age'].mean():5.0f}) da={st['mean_da'].mean():.3f} ||w||={st['norm_w'].mean():.1f}",
                flush=True,
            )
            if d_psi == args.d_psi and label == "all_m64":
                # Check present_way solver accuracy vs heavy 256x50 on the 200 test states!
                test_o = rec_o[2000:2025].transpose(0, 1)  # (8, 25, 17)
                test_ap = rec_a[1999:2024].transpose(0, 1) # (8, 25, 6)
                bs_h = build_deterministic_starts_flat(256)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _, qh = solve_best_action_Q(test_o, test_ap, wq.w, feats_q, 256, 50, bs_h)
                torch.cuda.synchronize()
                dt_qh = 1e3 * (time.perf_counter() - t0)
                q0 = (feats_q.psi(test_o, torch.zeros_like(test_ap)) * wq.w[:, None, :]).sum(dim=2)
                gain_qh = (qh - q0).mean().item()
                print(f"  [present_way] Heavy 256x50 on 200 states: mean(Q*-Q(0))={gain_qh:.4f} ({dt_qh:.2f} ms total)", flush=True)
                for ns, nst in ((14, 10), (14, 5), (8, 10), (8, 5), (4, 10), (4, 5)):
                    bs_c = build_deterministic_starts_flat(ns)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _, qc = solve_best_action_Q(test_o, test_ap, wq.w, feats_q, ns, nst, bs_c)
                    torch.cuda.synchronize()
                    dt_qc = 1e3 * (time.perf_counter() - t0)
                    miss = (qh - qc).clamp(min=0.0)
                    print(
                        f"    Q {ns:2d}x{nst:<2d}: miss={miss.mean().item():.5f} ({100*miss.mean().item()/max(gain_qh,1e-8):5.2f}% of gain), "
                        f"p95={torch.quantile(miss, 0.95).item():.5f}, max={miss.max().item():.5f} | {dt_qc:.2f} ms/200",
                        flush=True,
                    )

    print("\n=== 4. FULL 32-ENV (4 ARMS x 8 LIVES) CUDA WALL-CLOCK PROFILE (200 STEPS) ===", flush=True)
    for se_ev in (1, 10):
        for q_ref in (32, 64):
            prof_args = Args(
                mode="run", num_lives=args.num_lives, total_rows=200,
                r_slots=args.r_slots, n_starts=args.n_starts, n_steps=args.n_steps,
                q_starts=args.q_starts, q_steps=args.q_steps, q_refresh=q_ref,
                solve_every=se_ev, log_every=10_000, compile_kernels=False,
                fact_input=args.fact_input, include_kappa=args.include_kappa,
            )
            dt_ms = run_acting(prof_args, write_tb=False, silent=True)
            E_tot = (4 if args.include_kappa else 3) * args.num_lives
            print(
                f"  E={E_tot} solve_every={se_ev:2d} q_refresh={q_ref:2d}: "
                f"{dt_ms:.2f} ms/step ({dt_ms/E_tot:.3f} ms/row) -> 50k={dt_ms*50/60:.1f}m, 100k={dt_ms*100/60:.1f}m",
                flush=True,
            )


@torch.no_grad()
def batch_solve_worths(worth_o: Worth131, worth_q: WorthQ131, worth_k: Worth131 | None):
    """Single batched FP64 CPU solve_ex across all active (131) arms (3.1ms vs 14ms GPU hipSOLVER)."""
    L = worth_o.E
    if worth_o.D_m == worth_q.D_m:
        Ms = [worth_o.M, worth_q.A - worth_q.B]
        bs = [worth_o.b, worth_q.b]
        objs = [worth_o, worth_q]
        if worth_k is not None:
            Ms.append(worth_k.M); bs.append(worth_k.b); objs.append(worth_k)
        M_cat = torch.cat(Ms, dim=0).cpu()
        b_cat = torch.cat(bs, dim=0).cpu()
        th_cat, info = torch.linalg.solve_ex(M_cat, b_cat[..., None])
        th_cat = th_cat[..., 0]
        bad = (info != 0) | (~torch.isfinite(th_cat).all(dim=1))
        if bad.any():
            sol = torch.linalg.lstsq(M_cat[bad], b_cat[bad, :, None]).solution[..., 0]
            th_cat = th_cat.clone()
            th_cat[bad] = sol
        th_gpu = th_cat.to(DEV)
        bad_gpu = bad.to(DEV)
        for idx_o, obj in enumerate(objs):
            sl = slice(idx_o * L, (idx_o + 1) * L)
            th = th_gpu[sl]
            b_o = bad_gpu[sl]
            if b_o.any():
                obj.n_fallback += int(b_o.sum().item())
                th = torch.where(torch.isfinite(th), th, obj.theta64)
            obj.theta64 = th
            obj.rho = th[:, 0].to(F32)
            obj.w = th[:, 1:].to(F32)
    else:
        worth_o.solve()
        worth_q.solve()
        if worth_k is not None:
            worth_k.solve()


@torch.no_grad()
def run_acting(args: Args, write_tb: bool = True, silent: bool = False):
    L = args.num_lives
    arm_names = ("past_acts", "present_way", "myopic", "o_kappa") if args.include_kappa else ("past_acts", "present_way", "myopic")
    n_arms = len(arm_names)
    E_tot = n_arms * L
    # Layout in E_tot:
    #   [0 : L]       -> past_acts   (MAIN: K=1 + (131) h(o))
    #   [L : 2*L]     -> present_way (MAIN: (131) Q(o,a) on lived landings only)
    #   [2*L : 3*L]   -> myopic      (MAIN: K=1, h=0)
    #   [3*L : 4*L]   -> o_kappa     (HAND-PICKED: K=1 G=19 + (131) h(o, kappa_t))

    envs = make_mujoco_vector_env(args.env_id, E_tot, num_threads=args.env_threads)
    seeds = [args.seed + k for k in range(L)] * n_arms
    obs_np, _ = envs.reset(seed=seeds)

    torch.manual_seed(args.seed)
    w1_init = torch.randn(args.hidden * 24, device=DEV, dtype=F32)

    # Exact G=18 batched K=1 belief for (past_acts [0:L] + myopic [L:2L]) — zero padding, identical birth!
    bel_18 = K1Belief(2 * L, 24, 18, args.hidden, args.r_slots, args.l0_birth, w1_init, has_kappa_skip=False, compile_kernels=args.compile_kernels)
    bel_19 = K1Belief(L, 24, 19, args.hidden, args.r_slots, args.l0_birth, w1_init, has_kappa_skip=True, compile_kernels=args.compile_kernels) if args.include_kappa else None

    feats_o = PlaceholderFeatures(args.d_phi, use_kappa=False, seed=args.seed)
    feats_q = PlaceholderQFeatures(args.d_psi, seed=args.seed)
    feats_k = PlaceholderFeatures(args.d_phi, use_kappa=True, seed=args.seed) if args.include_kappa else None

    worth_o = Worth131(L, args.d_phi, lambda0=args.lambda0, active=True)
    worth_q = WorthQ131(
        L, feats_q, lambda0=args.lambda0, max_rows=max(args.total_rows, 2000),
        q_refresh=args.q_refresh, q_buf_cap=args.q_buf_cap, q_starts=args.q_starts, q_steps=args.q_steps,
    )
    worth_k = Worth131(L, args.d_phi, lambda0=args.lambda0, active=True) if args.include_kappa else None

    base_starts_f = build_deterministic_starts_flat(args.n_starts)

    writers = []
    if write_tb:
        ts = int(time.time())
        for nm in arm_names:
            run_dir = f"runs/{args.env_id}__{args.exp_name}_{nm}__{args.seed}__{ts}"
            writers.append(SummaryWriter(run_dir))
            if not silent:
                print(f"TB log: {run_dir}", flush=True)

    a_prev = torch.zeros(E_tot, 6, device=DEV, dtype=F32)
    o_cur = torch.as_tensor(obs_np, device=DEV, dtype=F32)
    k_cur = bel_19.kappa(o_cur[3 * L:], args.fact_input) if bel_19 is not None else None

    # Ring buffer of last 1,000 lived [arcsinh(o), a] per env for "chosen vs near earlier ones"
    hist_len = 1000
    hist_oa = torch.zeros(E_tot, hist_len, 23, device=DEV, dtype=F32)
    hist_ptr = 0
    hist_cnt = 0

    log_n = args.log_every
    blk_ret = torch.zeros(E_tot, device=DEV, dtype=F64)
    blk_over = torch.zeros(E_tot, device=DEV, dtype=F64)
    blk_rover = torch.zeros(E_tot, device=DEV, dtype=F64)
    blk_hover = torch.zeros(E_tot, device=DEV, dtype=F64)
    blk_bound = torch.zeros(E_tot, device=DEV, dtype=F64)
    blk_acts = torch.zeros(log_n, E_tot, 6, device=DEV, dtype=F32)
    blk_hval = torch.zeros(log_n, E_tot, device=DEV, dtype=F32)
    blk_err_raw = torch.zeros(log_n, E_tot, 18, device=DEV, dtype=F32)
    blk_targ_raw = torch.zeros(log_n, E_tot, 18, device=DEV, dtype=F32)
    blk_q_td2 = torch.zeros(log_n, L, device=DEV, dtype=F32)            # squared 1-step Bellman error for present_way
    blk_dist_prev = torch.zeros(log_n, E_tot, device=DEV, dtype=F32)
    blk_u_lived = torch.zeros(E_tot, device=DEV, dtype=F64)
    blk_u_box = torch.zeros(E_tot, device=DEV, dtype=F64)
    blk_u_qrat = torch.zeros(L, device=DEV, dtype=F64)
    blk_u_cnt = 0
    blk_wmax = torch.zeros(n_arms, device=DEV, dtype=F64)

    box_acts = torch.zeros(12, 6, device=DEV, dtype=F32)
    for j in range(6):
        box_acts[2 * j, j] = 1.0
        box_acts[2 * j + 1, j] = -1.0

    warmup_steps = 10 if (not write_tb and silent) else 0
    t_wall0 = None
    t_act_s = t_env_s = t_mem_s = t_lstd_s = t_q_s = 0.0

    if not silent:
        print(
            f"START hc_act_v1: {n_arms} arms {arm_names} x {L} lives = {E_tot} envs | rows={args.total_rows} | "
            f"r={args.r_slots} H={args.hidden} d_phi={args.d_phi} d_psi={args.d_psi}(placeholder) "
            f"solver={args.n_starts}x{args.n_steps} q_solver={args.q_starts}x{args.q_steps} "
            f"q_refresh={args.q_refresh} q_buf_cap={args.q_buf_cap} solve_every={args.solve_every} fact_input={args.fact_input}",
            flush=True,
        )

    for t in range(args.total_rows):
        if t == warmup_steps:
            torch.cuda.synchronize()
            t_wall0 = time.perf_counter()

        # --- 1. ACT (ZERO noise, ZERO bonus, ZERO cap!) ---
        ta0 = time.perf_counter()
        # Batch past_acts [0:L] and myopic [2L:3L] in ONE 2L-env solve_best_action call (w=0 for myopic!)
        o_18_act = torch.cat([o_cur[:L], o_cur[2 * L:3 * L]], dim=0)
        ap_18_act = torch.cat([a_prev[:L], a_prev[2 * L:3 * L]], dim=0)
        w_18_act = torch.cat([worth_o.w, torch.zeros_like(worth_o.w)], dim=0)
        a_18_b, F_18_b, rhat_18_b, hhat_18_b = solve_best_action(
            o_18_act, ap_18_act, bel_18, w_18_act, feats_o, None,
            args.n_starts, args.n_steps, args.fact_input, base_starts_f,
        )
        a0, F0, rhat0, hhat0 = a_18_b[:L], F_18_b[:L], rhat_18_b[:L], hhat_18_b[:L]
        a2, F2, rhat2, hhat2 = a_18_b[L:], F_18_b[L:], rhat_18_b[L:], hhat_18_b[L:]
        a1, F1, qhat1 = worth_q.act(o_cur[L:2 * L], a_prev[L:2 * L])
        a_list = [a0, a1, a2]
        F_list = [F0, F1, F2]
        rhat_list = [rhat0, torch.zeros_like(F1), rhat2]
        hhat_list = [hhat0, qhat1, hhat2]
        if args.include_kappa and bel_19 is not None and worth_k is not None:
            a3, F3, rhat3, hhat3 = solve_best_action(
                o_cur[3 * L:], a_prev[3 * L:], bel_19,
                worth_k.w, feats_k, k_cur, args.n_starts, args.n_steps, args.fact_input, base_starts_f,
            )
            a_list.append(a3); F_list.append(F3); rhat_list.append(rhat3); hhat_list.append(hhat3)

        a_all = torch.cat(a_list, dim=0)
        F_all = torch.cat(F_list, dim=0)
        rhat_all = torch.cat(rhat_list, dim=0)
        hhat_all = torch.cat(hhat_list, dim=0)
        a_np = a_all.cpu().numpy()
        ta1 = time.perf_counter()
        if t >= warmup_steps:
            t_act_s += ta1 - ta0

        # Distance from chosen (arcsinh(o), a) to nearest earlier lived row in last 1,000 rows
        oa_now = torch.cat([torch.asinh(o_cur), a_all], dim=1)
        b_i = t % log_n
        if hist_cnt > 0:
            H_buf = hist_oa[:, :hist_cnt, :]
            d2 = ((H_buf - oa_now[:, None, :]) ** 2).sum(dim=2)
            blk_dist_prev[b_i] = d2.min(dim=1).values.sqrt()
        else:
            blk_dist_prev[b_i] = 0.0
        hist_oa[:, hist_ptr, :] = oa_now
        hist_ptr = (hist_ptr + 1) % hist_len
        hist_cnt = min(hist_cnt + 1, hist_len)

        # Sample u_box / u_lived lock indicator every 20 steps (purely on agent's own network/matrix!)
        if t % 20 == 0:
            o_18 = torch.cat([o_cur[:L], o_cur[2 * L:3 * L]], dim=0)
            a_18 = torch.cat([a0, a2], dim=0)
            u_l18 = bel_18.epistemic_doubt_phys(make_fact_input(o_18, a_18, args.fact_input))
            blk_u_lived[:L] += u_l18[:L]
            blk_u_lived[2 * L:3 * L] += u_l18[L:]
            u_b18 = torch.zeros(2 * L, device=DEV, dtype=F64)
            for j in range(12):
                aj18 = box_acts[j:j + 1].expand(2 * L, 6)
                u_b18 += bel_18.epistemic_doubt_phys(make_fact_input(o_18, aj18, args.fact_input))
            blk_u_box[:L] += u_b18[:L] / 12.0
            blk_u_box[2 * L:3 * L] += u_b18[L:] / 12.0
            blk_u_qrat += worth_q.leverage_ratio(o_cur[L:2 * L], a1, box_acts)
            if args.include_kappa and bel_19 is not None:
                blk_u_lived[3 * L:] += bel_19.epistemic_doubt_phys(make_fact_input(o_cur[3 * L:], a_list[3], args.fact_input))
                u_b19 = torch.zeros(L, device=DEV, dtype=F64)
                for j in range(12):
                    aj19 = box_acts[j:j + 1].expand(L, 6)
                    u_b19 += bel_19.epistemic_doubt_phys(make_fact_input(o_cur[3 * L:], aj19, args.fact_input))
                blk_u_box[3 * L:] += u_b19 / 12.0
            blk_u_cnt += 1

        # --- 2. STEP ENV (real pre-reset final_observation on 1,000-step truncation!) ---
        te0 = time.perf_counter()
        obs_next_np, rew_np, term_np, trunc_np, info = envs.step(a_np)
        o_real_np = obs_next_np.copy()
        if trunc_np.any():
            for i in np.flatnonzero(trunc_np):
                o_real_np[i] = info["final_observation"][i]
        o_real = torch.as_tensor(o_real_np, device=DEV, dtype=F32)
        o_after = torch.as_tensor(obs_next_np, device=DEV, dtype=F32)
        r_t = torch.as_tensor(rew_np, device=DEV, dtype=F32)
        te1 = time.perf_counter()
        if t >= warmup_steps:
            t_env_s += te1 - te0

        # --- 3. UPDATE K=1 BELIEF (past_acts, myopic, o_kappa) ---
        tm0 = time.perf_counter()
        o_18_c = torch.cat([o_cur[:L], o_cur[2 * L:3 * L]], dim=0)
        o_18_r = torch.cat([o_real[:L], o_real[2 * L:3 * L]], dim=0)
        r_18 = torch.cat([r_t[:L], r_t[2 * L:3 * L]], dim=0)
        a_18_c = torch.cat([a0, a2], dim=0)
        targ_18 = torch.cat([o_18_r - o_18_c, r_18[:, None]], dim=1)
        _, e_raw_18, _ = bel_18.update(make_fact_input(o_18_c, a_18_c, args.fact_input), targ_18)

        k_real_exact = k_after = None
        e_raw_19 = targ_19_phys = None
        if args.include_kappa and bel_19 is not None and k_cur is not None:
            x_19 = make_fact_input(o_cur[3 * L:], a_list[3], args.fact_input)
            targ_19_phys = torch.cat([o_real[3 * L:] - o_cur[3 * L:], r_t[3 * L:, None]], dim=1)
            _, e_raw_19, _ = bel_19.update(
                x_19, targ_19_phys, k_in=k_cur, o_real_for_kappa=o_real[3 * L:], fact_input=args.fact_input,
            )
            k_real_exact = bel_19.kappa(o_real[3 * L:], args.fact_input)
            k_after = bel_19.kappa(o_after[3 * L:], args.fact_input) if trunc_np.any() else k_real_exact
        tm1 = time.perf_counter()
        if t >= warmup_steps:
            t_mem_s += tm1 - tm0

        # --- 4. UPDATE PRESENT_WAY Q(o,a) ON LIVED LANDING + RE-READ q_refresh ROWS ---
        tq0 = time.perf_counter()
        q_next_lived = worth_q.add_and_refresh(o_cur[L:2 * L], a1, r_t[L:2 * L], o_real[L:2 * L], t)
        tq1 = time.perf_counter()
        if t >= warmup_steps:
            t_q_s += tq1 - tq0

        # --- 5. OVERCLAIM & LIVED DIAGNOSTICS (at PRE-UPDATE worth weights!) ---
        phi_o_cur = feats_o.phi(o_cur[:L])
        phi_o_real = feats_o.phi(o_real[:L])
        h_lived_0 = (phi_o_real * worth_o.w).sum(dim=1)
        h_lived_1 = q_next_lived
        h_lived_2 = torch.zeros(L, device=DEV, dtype=F32)
        h_lived_list = [h_lived_0, h_lived_1, h_lived_2]
        if args.include_kappa and feats_k is not None and worth_k is not None and k_cur is not None and k_real_exact is not None:
            phi_k_cur = feats_k.phi(o_cur[3 * L:], k_cur)
            phi_k_real = feats_k.phi(o_real[3 * L:], k_real_exact)
            h_lived_list.append((phi_k_real * worth_k.w).sum(dim=1))
        h_lived_all = torch.cat(h_lived_list, dim=0)

        blk_ret += r_t.to(F64)
        over_step = F_all - (r_t + h_lived_all)
        blk_over += over_step.to(F64)
        blk_rover += (rhat_all - r_t).to(F64)
        blk_hover += (hhat_all - h_lived_all).to(F64)
        blk_bound += (a_all.abs() > 0.99).to(F64).mean(dim=1)
        blk_acts[b_i] = a_all
        blk_hval[b_i] = h_lived_all

        blk_err_raw[b_i, :L] = e_raw_18[:L]
        blk_targ_raw[b_i, :L] = targ_18[:L]
        blk_err_raw[b_i, 2 * L:3 * L] = e_raw_18[L:]
        blk_targ_raw[b_i, 2 * L:3 * L] = targ_18[L:]
        blk_q_td2[b_i] = over_step[L:2 * L] ** 2
        if args.include_kappa and e_raw_19 is not None and targ_19_phys is not None:
            blk_err_raw[b_i, 3 * L:] = e_raw_19[:, :18]
            blk_targ_raw[b_i, 3 * L:] = targ_19_phys

        # --- 6. UPDATE & SINGLE BATCHED SOLVE FOR ALL (131) WORTHS (NO reset link across truncation!) ---
        tl0 = time.perf_counter()
        worth_o.add_row(phi_o_cur, r_t[:L], phi_o_real)
        if args.include_kappa and worth_k is not None:
            worth_k.add_row(phi_k_cur, r_t[3 * L:], phi_k_real)
        if (t < 50) or ((t + 1) % args.solve_every == 0) or ((t + 1) % log_n == 0):
            batch_solve_worths(worth_o, worth_q, worth_k)
        blk_wmax[0] = torch.maximum(blk_wmax[0], worth_o.theta64[:, 1:].norm(dim=1).max())
        blk_wmax[1] = torch.maximum(blk_wmax[1], worth_q.theta64[:, 1:].norm(dim=1).max())
        if args.include_kappa and worth_k is not None:
            blk_wmax[3] = torch.maximum(blk_wmax[3], worth_k.theta64[:, 1:].norm(dim=1).max())
        tl1 = time.perf_counter()
        if t >= warmup_steps:
            t_lstd_s += tl1 - tl0

        o_cur = o_after
        k_cur = k_after
        if trunc_np.any():
            tr_mask = torch.as_tensor(trunc_np, device=DEV, dtype=torch.bool)
            a_prev = torch.where(tr_mask[:, None], torch.zeros_like(a_all), a_all)
        else:
            a_prev = a_all

        # --- 7. PER-1,000-ROW REPORTING & TENSORBOARD ---
        if (t + 1) % log_n == 0:
            step_now = t + 1
            res_all_o, res_1k_o, stdr_o, nw_o = worth_o.residuals()
            # Full exact zero-staleness audit on all rows at 1k, 5k, 10k, 20k, 30k, 40k, 50k (and 1k every ep!)
            do_full_fresh = (step_now <= 5000) or (step_now % 5000 == 0) or (step_now == args.total_rows)
            q_st = worth_q.residuals_and_staleness(step_now, eval_fresh_all=do_full_fresh)
            if worth_k is not None:
                res_all_k, res_1k_k, stdr_k, nw_k = worth_k.residuals()

            var_targ = blk_targ_raw.var(dim=0).clamp(min=1e-12)
            norm_sq = ((blk_err_raw ** 2) / var_targ[None, :, :]).mean(dim=2)
            order = torch.argsort(blk_dist_prev, dim=0)
            q_cnt = max(1, log_n // 4)
            near_err = norm_sq.gather(0, order[:q_cnt]).mean(dim=0)
            far_err = norm_sq.gather(0, order[-q_cnt:]).mean(dim=0)
            all_err = norm_sq.mean(dim=0)
            pay_err = ((blk_err_raw[:, :, 17] ** 2) / var_targ[None, :, 17]).mean(dim=0)

            # For present_way: 1-step Bellman squared error near vs far normalized by r_1k variance
            q_rvar = (q_st["std_r_1k"] ** 2).to(F32).clamp(min=1e-12)
            q_nsq = blk_q_td2 / q_rvar[None, :]
            ord_q = order[:, L:2 * L]
            q_err_near = q_nsq.gather(0, ord_q[:q_cnt]).mean(dim=0)
            q_err_far = q_nsq.gather(0, ord_q[-q_cnt:]).mean(dim=0)
            q_err_all = q_nsq.mean(dim=0)

            act_spread = blk_acts.std(dim=0).mean(dim=1)
            h_std = blk_hval.std(dim=0)
            u_rat = blk_u_box / blk_u_lived.clamp(min=1e-12)

            if not silent:
                elap = time.perf_counter() - t_wall0
                ms_step = 1e3 * elap / max(1, step_now - warmup_steps)
                print(f"--- ROW {step_now:6d} ({elap:5.1f}s, {ms_step:.2f} ms/step) ---", flush=True)

            for ai, nm in enumerate(arm_names):
                sl = slice(ai * L, (ai + 1) * L)
                ret_a = blk_ret[sl].cpu().numpy()
                ret_mean = float(ret_a.mean())
                ret_se = float(ret_a.std(ddof=1) / math.sqrt(L)) if L > 1 else 0.0
                ret_med = float(np.median(ret_a))
                ret_min = float(ret_a.min())
                ret_max = float(ret_a.max())

                over_m = float((blk_over[sl] / log_n).mean().item())
                rover_m = float((blk_rover[sl] / log_n).mean().item())
                hover_m = float((blk_hover[sl] / log_n).mean().item())
                bnd_m = float((blk_bound[sl] / log_n).mean().item())
                spr_m = float(act_spread[sl].mean().item())
                spr_min = float(act_spread[sl].min().item())
                hstd_m = float(h_std[sl].mean().item())

                if nm == "present_way":
                    err_all_m = float(q_err_all.mean().item())
                    err_pay_m = err_all_m
                    err_near_m = float(q_err_near.mean().item())
                    err_far_m = float(q_err_far.mean().item())
                    urat_m = float((blk_u_qrat / max(1, blk_u_cnt)).median().item())
                    r_all_m = float(q_st["res_stale_all"].mean().item())
                    r_1k_m = float(q_st["res_fresh_1k"].mean().item())
                    r_rel_m = float((q_st["res_fresh_1k"] / q_st["std_r_1k"]).mean().item())
                    nw_m = float(q_st["norm_w"].mean().item())
                    rho_m = float(worth_q.rho.mean().item())
                    extra_str = (
                        f"resSt={r_all_m:.3f}/{q_st['res_stale_1k'].mean().item():.3f} "
                        f"resFr={q_st['res_fresh_all'].mean().item():.3f}/{r_1k_m:.3f}({r_rel_m:.2f}sr) "
                        f"age={q_st['mean_age'].mean().item():.0f}(da={q_st['mean_da'].mean().item():.2f}) ||w||={nw_m:.1f}(pk {blk_wmax[ai].item():.0f}) rho={rho_m:+.3f}"
                    )
                else:
                    err_all_m = float(all_err[sl].mean().item())
                    err_pay_m = float(pay_err[sl].mean().item())
                    err_near_m = float(near_err[sl].mean().item())
                    err_far_m = float(far_err[sl].mean().item())
                    urat_m = float(u_rat[sl].median().item())
                    if nm == "past_acts":
                        r_all_m, r_1k_m = float(res_all_o.mean().item()), float(res_1k_o.mean().item())
                        r_rel_m = float((res_1k_o / stdr_o).mean().item())
                        nw_m = float(nw_o.mean().item())
                        rho_m = float(worth_o.rho.mean().item())
                        l_m = float(bel_18.l_cur[:L].median().item())
                    elif nm == "myopic":
                        r_all_m = r_1k_m = r_rel_m = nw_m = rho_m = 0.0
                        l_m = float(bel_18.l_cur[L:].median().item())
                    else:
                        r_all_m, r_1k_m = float(res_all_k.mean().item()), float(res_1k_k.mean().item())
                        r_rel_m = float((res_1k_k / stdr_k).mean().item())
                        nw_m = float(nw_k.mean().item())
                        rho_m = float(worth_k.rho.mean().item())
                        l_m = float(bel_19.l_cur.median().item())
                    extra_str = f"res={r_all_m:.3f}/{r_1k_m:.3f}({r_rel_m:.2f}sr) ||w||={nw_m:.1f}(pk {blk_wmax[ai].item():.0f}) rho={rho_m:+.3f} l={l_m:.1e}"

                if not silent:
                    print(
                        f"  {nm:11s} | ret={ret_mean:+7.1f}±{ret_se:5.1f} (med {ret_med:+7.1f} min {ret_min:+7.1f} max {ret_max:+7.1f}) "
                        f"| over={over_m:+.3f} (r{rover_m:+.2f} h{hover_m:+.2f} sh={hstd_m:.2f}) "
                        f"| bnd={100*bnd_m:4.1f}% spr={spr_m:.3f}(min {spr_min:.3f}) "
                        f"| err={err_all_m:.3f}(near {err_near_m:.3f} far {err_far_m:.3f}) uR={urat_m:.2f} | {extra_str}",
                        flush=True,
                    )

                if write_tb:
                    wtr = writers[ai]
                    wtr.add_scalar("charts/episodic_return", ret_mean, step_now)
                    wtr.add_scalar("charts/episodic_return_median", ret_med, step_now)
                    wtr.add_scalar("charts/episodic_return_min", ret_min, step_now)
                    wtr.add_scalar("diag/overclaim", over_m, step_now)
                    wtr.add_scalar("diag/bound_share", bnd_m, step_now)
                    wtr.add_scalar("diag/act_spread", spr_m, step_now)
                    wtr.add_scalar("diag/err_all", err_all_m, step_now)
                    wtr.add_scalar("diag/err_near", err_near_m, step_now)
                    wtr.add_scalar("diag/err_far", err_far_m, step_now)
                    wtr.add_scalar("diag/u_box_ratio", urat_m, step_now)
                    wtr.add_scalar("diag/worth_res_all", r_all_m, step_now)
                    wtr.add_scalar("diag/worth_res_1k", r_1k_m, step_now)
                    wtr.add_scalar("diag/worth_w_norm", nw_m, step_now)
                    wtr.add_scalar("diag/rho", rho_m, step_now)

            blk_ret.zero_(); blk_over.zero_(); blk_rover.zero_(); blk_hover.zero_()
            blk_bound.zero_(); blk_u_lived.zero_(); blk_u_box.zero_(); blk_u_qrat.zero_(); blk_u_cnt = 0
            blk_wmax.zero_()

    torch.cuda.synchronize()
    total_s = time.perf_counter() - t_wall0
    n_timed = max(1, args.total_rows - warmup_steps)
    ms_step = 1e3 * total_s / n_timed
    if not silent:
        print(
            f"DONE {args.total_rows} rows x {E_tot} envs in {total_s:.1f}s | "
            f"{ms_step:.2f} ms/step ({ms_step/E_tot:.3f} ms/row) | "
            f"act={1e3*t_act_s/n_timed:.2f}ms env={1e3*t_env_s/n_timed:.2f}ms "
            f"mem={1e3*t_mem_s/n_timed:.2f}ms q_now={1e3*t_q_s/n_timed:.2f}ms lstd={1e3*t_lstd_s/n_timed:.2f}ms | "
            f"lstsq_fb: past={worth_o.n_fallback} present={worth_q.n_fallback}"
            + (f" kappa={worth_k.n_fallback}" if worth_k is not None else ""),
            flush=True,
        )
    for wtr in writers:
        wtr.close()
    envs.close()
    return ms_step


@torch.no_grad()
def run_speed_check(args: Args):
    """10-second synchronized micro-benchmark on this GPU to pinpoint exact bottlenecks."""
    L = args.num_lives
    print("=== MICRO-BENCH: GPU FP64 vs GPU FP32 vs CPU FP64 for small linalg ===", flush=True)
    for name, shp in (("eigh(16,18,18)", (2 * L, 18, 18)), ("eigh(16,36,36)", (2 * L, 36, 36)), ("chol(16,18,18)", (2 * L, 18, 18)), ("solve(24,129,129)", (3 * L, 129, 129))):
        A = torch.randn(*shp, device=DEV, dtype=F64)
        if "eigh" in name or "chol" in name:
            A = torch.bmm(A, A.transpose(1, 2)) + 5.0 * torch.eye(shp[-1], device=DEV, dtype=F64)
        else:
            A = A + 50.0 * torch.eye(shp[-1], device=DEV, dtype=F64)
        b = torch.randn(shp[0], shp[1], 1, device=DEV, dtype=F64)
        res_s = []
        for dev_lbl, dt in (("gpu64", F64), ("gpu32", F32), ("cpu64", F64)):
            Ag = A.to(dt)
            bg = b.to(dt)
            # warmup
            for _ in range(5):
                if dev_lbl == "cpu64":
                    Ac = Ag.cpu()
                    if "eigh" in name: _ = torch.linalg.eigh(Ac)[0].to(DEV)
                    elif "chol" in name: _ = torch.linalg.cholesky(Ac).to(DEV)
                    else: _ = torch.linalg.solve_ex(Ac, bg.cpu())[0].to(DEV)
                else:
                    if "eigh" in name: _ = torch.linalg.eigh(Ag)
                    elif "chol" in name: _ = torch.linalg.cholesky(Ag)
                    else: _ = torch.linalg.solve_ex(Ag, bg)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            N_it = 40
            for _ in range(N_it):
                if dev_lbl == "cpu64":
                    Ac = Ag.cpu()
                    if "eigh" in name: _ = torch.linalg.eigh(Ac)[0].to(DEV)
                    elif "chol" in name: _ = torch.linalg.cholesky(Ac).to(DEV)
                    else: _ = torch.linalg.solve_ex(Ac, bg.cpu())[0].to(DEV)
                else:
                    if "eigh" in name: _ = torch.linalg.eigh(Ag)
                    elif "chol" in name: _ = torch.linalg.cholesky(Ag)
                    else: _ = torch.linalg.solve_ex(Ag, bg)
            torch.cuda.synchronize()
            res_s.append(f"{dev_lbl}={1e3*(time.perf_counter()-t0)/N_it:.3f}ms")
        print(f"  {name:18s}: " + " | ".join(res_s), flush=True)

    # Full 200-step breakdown with silent=False on 200 rows, log_every=200
    print("=== 200-STEP PHASE BREAKDOWN (E=32, 4 arms x 8 lives) ===", flush=True)
    p_args = Args(
        mode="run", num_lives=L, total_rows=200, r_slots=args.r_slots,
        n_starts=14, n_steps=10, q_starts=8, q_steps=5, q_refresh=64,
        solve_every=1, log_every=200, compile_kernels=False,
        fact_input=args.fact_input, include_kappa=args.include_kappa,
    )
    run_acting(p_args, write_tb=False, silent=False)


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False, cpu_threads=1)
    args = tyro.cli(Args)
    if args.mode == "solver_check":
        run_solver_check(args)
    elif args.mode == "speed_check":
        run_speed_check(args)
    elif args.mode == "run":
        run_acting(args, write_tb=True, silent=False)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")
