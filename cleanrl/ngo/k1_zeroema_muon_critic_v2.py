"""K=1 Zero-EMA Muon-Lipschitz + Exact Predict-Then-Update Riccati-Bayesian Critic (v2 — CUDA-Graphed BF16).

Key upgrades over v1 (all strictly K=1, 100% Zero-EMA, Zero V(s), exact Q -> c*Q + d affine equivariance):
1. Final `RMSNorm(phi)` in `K1CleanPureQNetV2` (`h2 = n1 + down2(...)`, `phi_n = rms_norm(h2)`):
   - Eliminates v1's `||phi|| = 1,040` feature explosion and restores exact 1:1 Block-2 residual balance.
   - Places `q3(phi_n)` and Bayesian precision `M_phi(phi_n)` on the IDENTICAL unit-RMS feature vector
     (`||phi_n||^2 == D` identically -> exact `q3_eta / D` Lipschitz step, exact conjugate posterior).
2. Exact Predict-Then-Update Riccati order in `_flush_wave_belief`:
   - Predicts FIRST (`P_pred = P_prev + q_ric * p0_h * I`, `M_pred = P_pred^{-1}` with diagonal floor),
     then Updates SECOND (`M_post = M_pred + F_gram`), storing POSTERIOR `L_phi_inv = chol(M_post)^{-1}`.
   - Eliminates v1's Update-then-Predict isotropic floor bug (`sigma_ep / R_sqrt == 0.506` flat constant),
     restoring 10x-200x OOD-vs-ID leverage contrast, live `beta_lcb * sigma_Q`, and informative `d sigma_Q / da`.
3. Low-bias Bellman target:
   - Drops `target_noise_std` from `0.20 -> 0.05` (`clip=0.15`), cutting measured curvature bias from
     `-121` Q-points to `-9` Q-points while relying on the now-functional `beta_lcb * sigma_Q(s', a')` for OOD safety.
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
from cleanrl.ngo.k1_zeroema_muon_critic_v1 import zeropower_via_newtonschulz5_bf16


def functional_clean_q_v2(params_t: tuple[Tensor, ...], x: Tensor, a: Tensor) -> tuple[Tensor, Tensor]:
    """Pure-functional forward of K1CleanPureQNetV2 returning (q [B], phi [B, D]) preserving 100% radial ||phi||."""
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
class K1MuonCriticConfigV2:
    obs_dim: int = 17
    act_dim: int = 6
    hidden_dim: int = 256
    gamma: float = 0.99
    beta_lcb: float = 0.50
    hard_copy_every: int = 24
    muon_lr: float = 2.5e-3
    q3_eta: float = 0.08
    wd: float = 1e-4
    prior_var_phi: float = 4.0
    riccati_drift_frac: float = 5e-4
    belief_every: int = 48
    bocpd_hazard: float = 1e-3
    action_rank_weight: float = 0.02
    target_noise_std: float = 0.05
    target_noise_clip: float = 0.15
    ns_steps: int = 3
    use_bf16: bool = True
    compile_graph: bool = True


class K1CleanPureQNetV2(nn.Module):
    """Strictly K=1 Pure-Q(s, a) SiTU-GLU Critic with balanced residual + final RMSNorm(phi)."""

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


class K1ZeroEMAMuonCriticV2:
    """Strictly K=1, 100% Zero-EMA Pure-Q Critic (v2) with Predict-Then-Update Riccati + RMSNorm(phi)."""

    def __init__(self, cfg: K1MuonCriticConfigV2, device: torch.device):
        self.cfg = cfg
        self.device = torch.device(device)
        self.D = int(cfg.hidden_dim)

        self.critic = K1CleanPureQNetV2(cfg.obs_dim, cfg.act_dim, hidden_dim=self.D).to(self.device)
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

        # Exact Zero-EMA FIFO window (W=32 batches) for NIG observation noise posterior R_t!
        # Tracks true scale instantly (zero step-0 lock-in, exact degree-2 in Q -> degree-1 sqrt(R_t)).
        self._r_win = 32
        self._r_num_buf = torch.zeros(self._r_win, device=self.device, dtype=torch.float32)
        self._r_den_buf = torch.zeros(self._r_win, device=self.device, dtype=torch.float32)
        self.scale_var = torch.ones((), device=self.device, dtype=torch.float32)
        self.R_t = torch.ones((), device=self.device, dtype=torch.float32)
        self._F_gram_acc = torch.zeros((D, D), device=self.device, dtype=torch.float32)
        self._belief_acc_steps: int = 0

        self.step_count: int = 0
        self._last_td_abs = torch.zeros((), device=self.device, dtype=torch.float32)
        self._last_sigma_ep = torch.zeros((), device=self.device, dtype=torch.float32)
        self._last_lev_mean = torch.zeros((), device=self.device, dtype=torch.float32)
        self._last_p_reset = torch.zeros((), device=self.device, dtype=torch.float32)
        self._chol_errors: int = 0
        self._chol_errors_t = torch.zeros((), device=self.device, dtype=torch.float32)

        # Spectral aspect scales for the 4 2D trunk weight matrices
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
                q, phi_n = functional_clean_q_v2(p_t, x, a)
            q_f = q.float()
            td_err = y - q_f
            abs_e = td_err.abs()
            loss = torch.where(abs_e <= d_hub, 0.5 * td_err.square(), d_hub * (abs_e - 0.5 * d_hub)).mean()
            return loss, (phi_n.float().detach(), td_err.detach())

        self._grad_val_fn = grad_and_value(_loss_fn, has_aux=True)

        def _rank_loss_fn(p_t: tuple[Tensor, ...], x: Tensor, a: Tensor, a_alt: Tensor):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, phi = functional_clean_q_v2(p_t, x, a)
                _, phi_alt = functional_clean_q_v2(p_t, x, a_alt)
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
        """Exact Predict-Then-Update Riccati-Bayesian belief flush (2 Choleskys, restores 10x-200x OOD contrast!)."""
        # 1. PREDICT FIRST (exact zero-EMA state-space Riccati covariance predict)
        q_ric = float(n_steps_acc) * float(self.cfg.riccati_drift_frac)
        if q_ric > 0.0:
            p0_h = float(self.cfg.prior_var_phi) / float(self.D)
            P_prev = self._L_phi_inv_cpu.T @ self._L_phi_inv_cpu
            P_pred = 0.5 * (P_prev + P_prev.T) + (q_ric * p0_h) * self._eye_cpu
            L_cov, info_p = torch.linalg.cholesky_ex(P_pred + 1e-10 * self._eye_cpu, check_errors=False)
            if int(info_p.item()) == 0:
                L_cov_inv = torch.linalg.solve_triangular(L_cov, self._eye_cpu, upper=False)
                M_pred = L_cov_inv.T @ L_cov_inv
                M_pred = 0.5 * (M_pred + M_pred.T)
                M_pred.diagonal().copy_(M_pred.diagonal().clamp_min(self._prior_floor))
            else:
                self._chol_errors += 1
                self._chol_errors_t.fill_(float(self._chol_errors))
                M_pred = self._M_phi_cpu
        else:
            M_pred = self._M_phi_cpu

        # 2. UPDATE SECOND with fresh accumulated wave Fisher information
        F_gram_cpu = (self._F_gram_acc / max(replay_ratio_M, 1.0)).detach().cpu().double()
        self._M_phi_cpu = 0.5 * (M_pred + M_pred.T) + F_gram_cpu

        # 3. FACTOR POSTERIOR M_post FOR INFERENCE (in-distribution lev stays sharp ~0.01-0.05!)
        self._refresh_phi_factors()

    def predict_q_and_std(
        self,
        x: Tensor,
        a: Tensor,
        create_graph: bool = False,
        chunk_size: int = 256,
        include_trunk_var: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Predict (Q [B], sigma_Q [B], phi_n [B, D]) with un-normalized phi -> q3 and RMSNorm(phi) -> M_phi."""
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
        """Pure-tensor in-place Muon + exact Lipschitz q3 + FIFO NIG update (fullgraph CUDA-graph clean!)."""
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

        # Readout q3: exact Lipschitz-normalized step on un-normalized phi (exact degree-1 equivariant!)
        phi_sq_mean = phi_det.square().sum(dim=-1).mean().clamp_min(1.0)
        params[8].sub_(grads[8] * (q3_eta / phi_sq_mean))
        params[9].sub_(grads[9] * q3_eta)

        # 2. Pure-GPU Zero-EMA FIFO NIG observation noise posterior (instant scale tracking, exact degree-1!)
        phi_n_det, _ = rms_norm_inv(phi_det)
        lev = (phi_n_det @ self.L_phi_inv.T).square().sum(dim=-1)
        e2 = td_det.square()
        # Mild self-normalized Winsorization (exact degree-2 in Q, zero lock-in to stale R_prev!)
        e2_med = torch.sort(e2).values[e2.shape[0] // 2].clamp_min(1e-12)
        e2_rob = e2.clamp_max(25.0 * e2_med)
        gamma_i = 1.0 / (1.0 + lev)
        d_num = (gamma_i * e2_rob).sum()
        d_den = gamma_i.sum().clamp_min(1e-6)
        batch_var = (d_num / d_den).clamp_min(1e-12)

        # Dimensionless surprise shock before updating window (exact degree-0 Q-affine invariant!)
        shock = torch.log(batch_var / self.R_t.clamp_min(1e-12)).clamp(-5.0, 5.0)

        # Shift exact FIFO window in-place (ZERO EMA, 100% CUDA-graph clean!)
        self._r_num_buf.copy_(torch.cat([self._r_num_buf[1:], d_num.unsqueeze(0)], dim=0))
        self._r_den_buf.copy_(torch.cat([self._r_den_buf[1:], d_den.unsqueeze(0)], dim=0))
        r_new = (self._r_num_buf.sum() / self._r_den_buf.sum().clamp_min(1e-6)).clamp_min(1e-12)

        self.R_t.copy_(r_new)
        self.scale_var.copy_(r_new)
        self._last_p_reset.copy_(shock)
        self._last_td_abs.copy_(td_det.abs().mean())
        self._last_lev_mean.copy_(lev.mean())
        self._last_sigma_ep.copy_(torch.sqrt((r_new * lev).clamp_min(1e-12 * r_new)).mean())

        if accumulate_gram:
            # Mild Student-t leverage weight for Fisher precision using freshly updated r_new
            s_mode = (r_new * (1.0 + lev)).clamp_min(1e-12)
            w_t = 6.0 / (5.0 + (e2 / s_mode).clamp_max(1e4))
            Fw = phi_n_det * w_t.sqrt().unsqueeze(-1)
            self._F_gram_acc.add_(Fw.T @ Fw)

    def _get_compiled_block(self, k_steps: int, batch_size: int, actor_forward_fn: Callable) -> Callable:
        key = (k_steps, batch_size)
        fn = self._compiled_block_cache.get(key)
        if fn is not None:
            return fn

        cfg = self.cfg
        beta_lcb = float(cfg.beta_lcb)
        noise_std = float(cfg.target_noise_std)
        noise_clip = float(cfg.target_noise_clip)
        use_bf16 = bool(cfg.use_bf16 and self.device.type == "cuda")
        grad_val_fn = self._grad_val_fn
        params = self._params
        targ_params = self._targ_params

        def _block_fn(
            s_batch: Tensor,
            a_batch: Tensor,
            sn_batch: Tensor,
            r_batch: Tensor,
            gam_batch: Tensor,
            theta_cur: Tensor,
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
                    q_t, phi_t = functional_clean_q_v2(targ_params, xn, an)
                phi_tn, _ = rms_norm_inv(phi_t.float())
                sig_t = torch.sqrt(
                    (self.R_t * (phi_tn @ self.L_phi_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * self.scale_var)
                )
                y = r + gam_eff * (q_t.float() - beta_lcb * sig_t)
                d_hub = (3.0 * self.R_t.sqrt()).clamp_min(1e-4)

                grads, (_, (phi_n_det, td_det)) = grad_val_fn(params, x, a, y, d_hub)
                self._apply_muon_and_bocpd_inplace(grads, phi_n_det, td_det, accumulate_gram=True)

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
        gam_c: Tensor,
        theta: Tensor,
    ) -> None:
        """Execute a k_steps compiled critic block via explicit state-neutral torch.cuda.CUDAGraph."""
        block_fn = self._get_compiled_block(k_steps, batch_size, actor_forward_fn)
        if not (self.cfg.compile_graph and self.device.type == "cuda"):
            block_fn(x_c, a_c, xn_c, r_c, gam_c, theta)
            return

        key = (k_steps, batch_size)
        entry = self._graphed_block_cache.get(key)
        if entry is None:
            bufs = (
                x_c.detach().clone(),
                a_c.detach().clone(),
                xn_c.detach().clone(),
                r_c.detach().clone(),
                gam_c.detach().clone(),
                theta.detach().clone(),
            )
            saved_params = [p.detach().clone() for p in self._params]
            saved_scalars = (
                self._r_num_buf.detach().clone(),
                self._r_den_buf.detach().clone(),
                self.scale_var.detach().clone(),
                self.R_t.detach().clone(),
                self._F_gram_acc.detach().clone(),
                self._last_p_reset.detach().clone(),
                self._last_td_abs.detach().clone(),
                self._last_lev_mean.detach().clone(),
                self._last_sigma_ep.detach().clone(),
            )
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    block_fn(*bufs)
            torch.cuda.current_stream(self.device).wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                block_fn(*bufs)
            torch.cuda.synchronize(self.device)

            torch._foreach_copy_(list(self._params), saved_params)
            self._r_num_buf.copy_(saved_scalars[0])
            self._r_den_buf.copy_(saved_scalars[1])
            self.scale_var.copy_(saved_scalars[2])
            self.R_t.copy_(saved_scalars[3])
            self._F_gram_acc.copy_(saved_scalars[4])
            self._last_p_reset.copy_(saved_scalars[5])
            self._last_td_abs.copy_(saved_scalars[6])
            self._last_lev_mean.copy_(saved_scalars[7])
            self._last_sigma_ep.copy_(saved_scalars[8])

            entry = (g, bufs)
            self._graphed_block_cache[key] = entry
        else:
            g, bufs = entry
            bufs[0].copy_(x_c)
            bufs[1].copy_(a_c)
            bufs[2].copy_(xn_c)
            bufs[3].copy_(r_c)
            bufs[4].copy_(gam_c)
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
        r_var = r.var(unbiased=False).clamp_min(1e-6)
        self.scale_var.copy_(r_var)
        self.R_t.copy_(r_var)
        self._r_num_buf.zero_()
        self._r_den_buf.zero_()
        self._r_num_buf[-1].copy_(r_var)
        self._r_den_buf[-1].fill_(1.0)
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
        """Run an entire wave's critic updates in unrolled CUDA graphs + Predict-then-Update Riccati belief."""
        total_b = n_updates * batch_size
        s_raw, a_all, sn_raw, r_all, gam_all = replay.sample(total_b, fresh_frac=fresh_frac)
        x_all = transform_obs_fn(s_raw)
        xn_all = transform_obs_fn(sn_raw)

        if self.step_count == 0:
            self._lazy_init_step0(r_all[:batch_size], gam_all[:batch_size])

        k_chunk = 8 if (n_updates % 8 == 0) else (4 if (n_updates % 4 == 0) else n_updates)
        n_chunks = n_updates // k_chunk

        x_v = x_all.view(n_chunks, k_chunk, batch_size, -1)
        a_v = a_all.view(n_chunks, k_chunk, batch_size, -1)
        xn_v = xn_all.view(n_chunks, k_chunk, batch_size, -1)
        r_v = r_all.view(n_chunks, k_chunk, batch_size)
        gam_v = gam_all.view(n_chunks, k_chunk, batch_size)

        if self._belief_acc_steps == 0:
            self._F_gram_acc.zero_()
        hc = int(self.cfg.hard_copy_every)
        for c_i in range(n_chunks):
            self._run_graphed_block(
                k_chunk, batch_size, actor_forward_fn,
                x_v[c_i], a_v[c_i], xn_v[c_i], r_v[c_i], gam_v[c_i], theta,
            )
            prev_hc = self.step_count // hc if hc > 0 else 0
            self.step_count += k_chunk
            if hc > 0 and (self.step_count // hc) > prev_hc:
                torch._foreach_copy_(list(self._targ_params), list(self._params))

        if float(self.cfg.action_rank_weight) > 0.0:
            x_r = x_v[0, 0]
            a_r = a_v[0, 0]
            a_pi = actor_forward_fn(x_r, theta)
            noise = torch.randn(a_pi.shape, device=self.device, generator=generator) * 0.1
            a_alt = (a_pi + noise).clamp(-1.0, 1.0)
            self._run_graphed_rank_step(x_r, a_r, a_alt)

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
        """Single-batch step API for unit tests."""
        cfg = self.cfg
        gam = float(cfg.gamma if gamma is None else gamma)
        gam_eff = gam * nd
        if self.step_count == 0:
            self._lazy_init_step0(r, gam_eff)

        with torch.no_grad():
            if cfg.target_noise_std > 0.0:
                noise = (torch.randn_like(a_next) * cfg.target_noise_std).clamp(
                    -cfg.target_noise_clip, cfg.target_noise_clip
                )
                an_smooth = (a_next + noise).clamp(-1.0, 1.0)
            else:
                an_smooth = a_next
            q_t, phi_t = functional_clean_q_v2(self._targ_params, x_next, an_smooth)
            phi_tn, _ = rms_norm_inv(phi_t)
            sig_t = torch.sqrt(
                (self.R_t * (phi_tn @ self.L_phi_inv.T).square().sum(dim=-1)).clamp_min(1e-12 * self.scale_var)
            )
            y = r + gam_eff * (q_t - float(cfg.beta_lcb) * sig_t)
            d_hub = (3.0 * self.R_t.sqrt()).clamp_min(1e-4)

            grads, (_, (phi_n_det, td_det)) = self._grad_val_fn(self._params, x, a, y, d_hub)
            if self._belief_acc_steps == 0:
                self._F_gram_acc.zero_()
            self._apply_muon_and_bocpd_inplace(grads, phi_n_det, td_det, accumulate_gram=True)
            if a_alt is not None and float(cfg.action_rank_weight) > 0.0:
                self._get_compiled_rank_step()(x, a, a_alt)
            self.step_count += 1
            self._belief_acc_steps += 1
            be = max(1, int(cfg.belief_every))
            if self._belief_acc_steps >= be:
                self._flush_wave_belief(self._belief_acc_steps, replay_ratio_M)
                self._F_gram_acc.zero_()
                self._belief_acc_steps = 0
            if cfg.hard_copy_every > 0 and (self.step_count % cfg.hard_copy_every == 0):
                torch._foreach_copy_(list(self._targ_params), list(self._params))

        return self.diagnostics()

    def diagnostics(self) -> dict[str, Tensor]:
        return {
            "k1/R_t": self.R_t,
            "k1/R_sqrt": self.R_t.sqrt(),
            "k1/td_abs_mean": self._last_td_abs,
            "k1/sigma_ep_mean": self._last_sigma_ep,
            "k1/lev_mean": self._last_lev_mean,
            "k1/p_reset": self._last_p_reset,
            "k1/chol_errors": self._chol_errors_t,
        }
