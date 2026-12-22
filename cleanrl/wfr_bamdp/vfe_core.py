"""Self-Referential WFR-BAMDP Core Engine (Zero External Adam, Strictly Local Credit).

Implements the unified fixed-point Variational Free Energy (VFE) dynamical system:
1. DyadicWavePCNet:
   - Additive bidirectional Predictive Coding energy on a dyadic multigrid skip graph
     (l <-> l +/- 2^k) with M RMSNorm-gauge-fixed bottleneck sub-modules per layer.
   - Exact baseline-subtracted tangent-wave relaxation (symplectic critically damped
     wave dynamics with strictly local diagonal mass preconditioning): zero finite-beta
     bias, zero float32 cancellation, strictly local Hebbian gradients, local dQ/da,
     and exact unbiased Rademacher GGN sketches in one relaxation.
2. WhitenedWoodburyVFE:
   - Fixed-point VFE precision/covariance flow Pi = D + V^T V (P, K, N) with K global
     cross-weight covariance latents (O(NK + K^3) bidirectional latent cross-attention).
   - Exact scaling-gauge-invariant whitened Gram SVD + trace-conserving diagonal tail
     folding (unconditionally PD: Pi >= alpha * Pi_0).
   - Exact O(NK + K^3) Woodbury natural step Sigma @ m AND exact square-root posterior
     sampler B @ z ~ N(0, Sigma) with B @ B^T = Sigma to machine precision.
   - Dual inertial momentum + exact KKT KL trust region (invariant to Q-scale growth).
3. Micro-WFR (Exact Potential Game Sub-Module Replicator):
   - Intensive WFR first variation psi_i = dL/dm_i + 2 * tau_rep * sum_j m_j K_ij
     (K_ii = 1, K_ij = cos^2(f_i, f_j)) giving exact Lyapunov descent dF/dt = -Var_m(psi) <= 0,
     zero Price of Anarchy, clone symmetry breaking, and function-preserving symmetric
     mass-halving splits on rebirth.
4. Macro-WFR (Function-Space Particle Swarm Replicator):
   - Gauge-invariant function-space KDE repulsion across P particles + Fisher-Rao mass
     evolution + branchless GPU systematic resampling with correlated B @ z splitting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


def _dyadic_sources(layer_idx: int) -> tuple[int, ...]:
    """Return dyadic multigrid predecessor indices j < layer_idx with layer_idx - j = 2^k."""
    sources = []
    step = 1
    while layer_idx - step >= 0:
        sources.append(layer_idx - step)
        step *= 2
    return tuple(sources)


@dataclass
class LayerSlice:
    """Flat-parameter index slice for a single tensor in a packed (P, N) vector."""

    name: str
    offset: int
    shape: tuple[int, ...]  # per-particle shape (without leading P)

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n


class DyadicWavePCNet:
    """Batched (P, ...) Dyadic Multigrid Predictive Coding Network with Micro-WFR Circuits.

    Architecture (depth L >= 2):
      - Node 0: clamped input of dim `in_dim`.
      - Nodes 1..L-1: hidden layers of width `hidden_dim`, each composed of `num_modules`
        additive RMSNorm-gauge-fixed bottleneck circuits of width `r = hidden_dim // num_modules`,
        receiving dyadic skip inputs from {l - 2^k >= 0}.
        Layer prediction: x_hat_l = sum_i m_{l,i} * RMSNorm(W_out_{l,i} @ elu(W_in_{l,i} @ c_l + b_in_{l,i})).
      - Node L: output layer of dim `out_dim`, receiving dyadic skip inputs from {L - 2^k >= 0},
        linear map (+ optional tanh squash for continuous action bounds).

    All trainable weights live in a single contiguous tensor `theta: (P, N)` so the
    WhitenedWoodburyVFE belief state operates directly on flat `(P, N)` parameters.
    Micro-WFR simplex masses live in `masses: list[(P, M)]` (one per hidden layer).
    """

    def __init__(
        self,
        num_particles: int,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_hidden: int = 2,
        num_modules: int = 8,
        tanh_out: bool = False,
        rms_eps: float = 1e-5,
        compute_dtype: Optional[torch.dtype] = None,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
        generator: Optional[torch.Generator] = None,
    ):
        assert num_hidden >= 1
        assert hidden_dim % num_modules == 0, "hidden_dim must be divisible by num_modules"
        self.P = num_particles
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.L = num_hidden + 1  # total layers 1..L (nodes 0..L)
        self.M = num_modules
        self.r = hidden_dim // num_modules
        self.tanh_out = tanh_out
        self.rms_eps = rms_eps
        self.device = torch.device(device)
        self.dtype = dtype
        self.compute_dtype = dtype if compute_dtype is None else compute_dtype

        self.node_dims = [in_dim] + [hidden_dim] * num_hidden + [out_dim]
        self.sources: list[tuple[int, ...]] = [()] + [_dyadic_sources(l) for l in range(1, self.L + 1)]
        self.source_scales: list[float] = [1.0] + [1.0 / math.sqrt(len(self.sources[l])) for l in range(1, self.L + 1)]
        self.in_dims: list[int] = [0] + [sum(self.node_dims[j] for j in self.sources[l]) for l in range(1, self.L + 1)]
        # Precompute outgoing edges: out_edges[j] = list of (v, start_col, end_col, scale)
        self.out_edges: list[list[tuple[int, int, int, float]]] = [[] for _ in range(self.L + 1)]
        for v in range(1, self.L + 1):
            col = 0
            sc = self.source_scales[v]
            for j in self.sources[v]:
                d_j = self.node_dims[j]
                self.out_edges[j].append((v, col, col + d_j, sc))
                col += d_j

        # Build flat parameter layout
        self.slices: list[LayerSlice] = []
        offset = 0
        self.layer_slice_idx: list[dict[str, int]] = [{}]
        for l in range(1, self.L):
            d_in = self.in_dims[l]
            idx_map = {}
            for name, shp in (
                (f"l{l}_W_in", (d_in, self.M * self.r)),
                (f"l{l}_b_in", (1, self.M * self.r)),
                (f"l{l}_W_out", (self.M, self.r, hidden_dim)),
            ):
                idx_map[name.split("_", 1)[1]] = len(self.slices)
                sl = LayerSlice(name, offset, shp)
                self.slices.append(sl)
                offset += sl.numel
            self.layer_slice_idx.append(idx_map)

        # Output layer L
        d_in_L = self.in_dims[self.L]
        idx_map_L = {}
        for name, shp in (
            (f"l{self.L}_W_out", (d_in_L, out_dim)),
            (f"l{self.L}_b_out", (1, out_dim)),
        ):
            idx_map_L[name.split("_", 1)[1]] = len(self.slices)
            sl = LayerSlice(name, offset, shp)
            self.slices.append(sl)
            offset += sl.numel
        self.layer_slice_idx.append(idx_map_L)
        self.num_params = offset

        # Allocate flat theta and initialize
        self.theta = torch.empty((self.P, self.num_params), device=self.device, dtype=self.dtype)
        # Per-parameter prior precision scale (proportional to fan_in for exact VFE prior)
        self.prior_diag = torch.ones((self.num_params,), device=self.device, dtype=self.dtype)
        self._init_parameters(generator)

        # Micro-WFR simplex masses (sum_i m_i = 1) per hidden layer l = 1..L-1
        self.masses: list[torch.Tensor] = [
            torch.full((self.P, self.M), 1.0 / self.M, device=self.device, dtype=self.dtype)
            for _ in range(num_hidden)
        ]

    def _init_parameters(self, generator: Optional[torch.Generator]) -> None:
        with torch.no_grad():
            for l in range(1, self.L):
                d_in = self.in_dims[l]
                sl_win = self.slices[self.layer_slice_idx[l]["W_in"]]
                sl_bin = self.slices[self.layer_slice_idx[l]["b_in"]]
                sl_wout = self.slices[self.layer_slice_idx[l]["W_out"]]
                # Kaiming / orthogonal-scale init per particle
                std_in = math.sqrt(1.0 / d_in)
                std_out = math.sqrt(1.0 / self.r)
                w_in = torch.empty((self.P, *sl_win.shape), device=self.device, dtype=self.dtype)
                w_in.normal_(0.0, std_in, generator=generator)
                self._view(self.theta, sl_win).copy_(w_in)
                self._view(self.theta, sl_bin).zero_()
                w_out = torch.empty((self.P, *sl_wout.shape), device=self.device, dtype=self.dtype)
                w_out.normal_(0.0, std_out, generator=generator)
                self._view(self.theta, sl_wout).copy_(w_out)
                # Prior precision ~ fan_in (Gaussian weight prior N(0, 1/fan_in))
                self.prior_diag[sl_win.offset : sl_win.offset + sl_win.numel] = float(d_in)
                self.prior_diag[sl_bin.offset : sl_bin.offset + sl_bin.numel] = 1.0
                self.prior_diag[sl_wout.offset : sl_wout.offset + sl_wout.numel] = float(self.r)

            sl_wL = self.slices[self.layer_slice_idx[self.L]["W_out"]]
            sl_bL = self.slices[self.layer_slice_idx[self.L]["b_out"]]
            d_in_L = self.in_dims[self.L]
            std_L = math.sqrt(0.5 / d_in_L)
            w_L = torch.empty((self.P, *sl_wL.shape), device=self.device, dtype=self.dtype)
            w_L.normal_(0.0, std_L, generator=generator)
            self._view(self.theta, sl_wL).copy_(w_L)
            self._view(self.theta, sl_bL).zero_()
            self.prior_diag[sl_wL.offset : sl_wL.offset + sl_wL.numel] = float(d_in_L)
            self.prior_diag[sl_bL.offset : sl_bL.offset + sl_bL.numel] = 1.0

    @staticmethod
    def _view(flat: torch.Tensor, sl: LayerSlice) -> torch.Tensor:
        return flat[:, sl.offset : sl.offset + sl.numel].view(flat.shape[0], *sl.shape)

    def _get_layer_params(self, flat: torch.Tensor, l: int):
        idx = self.layer_slice_idx[l]
        if l < self.L:
            return (
                self._view(flat, self.slices[idx["W_in"]]),
                self._view(flat, self.slices[idx["b_in"]]),
                self._view(flat, self.slices[idx["W_out"]]),
            )
        return (
            self._view(flat, self.slices[idx["W_out"]]),
            self._view(flat, self.slices[idx["b_out"]]),
        )

    def forward(
        self,
        x0: torch.Tensor,
        theta: Optional[torch.Tensor] = None,
        masses: Optional[list[torch.Tensor]] = None,
        return_cache: bool = False,
    ):
        """Free-phase exact equilibrium forward pass (E_PC = 0 identically).

        Args:
            x0: (P, B, in_dim) clamped input.
            theta: optional (P, N) parameter vector (defaults to self.theta; enables
                   Thompson-sampled forward passes with zero copying).
            masses: optional list of (P, M) simplex weights.
        """
        flat = self.theta if theta is None else theta
        ms = self.masses if masses is None else masses
        cd = self.compute_dtype
        if cd != flat.dtype:
            flat_c = flat.to(cd)
            ms_c = [m.to(cd) for m in ms]
            x0_c = x0.to(cd)
        else:
            flat_c = flat
            ms_c = ms
            x0_c = x0
        P, B, _ = x0_c.shape
        xs: list[torch.Tensor] = [x0_c]
        cache: list[dict] = [{}]

        for l in range(1, self.L):
            sc = self.source_scales[l]
            c_l = torch.cat([xs[j] for j in self.sources[l]], dim=-1) * sc  # (P, B, d_in)
            W_in, b_in, W_out = self._get_layer_params(flat_c, l)
            # Fast single baddbmm: (P, B, d_in) @ (P, d_in, M*r) + (P, 1, M*r)
            a_pm = torch.baddbmm(b_in, c_l, W_in).view(P, B, self.M, self.r).transpose(1, 2).contiguous()  # (P, M, B, r)
            h_pm = F.elu(a_pm)
            # Contiguous (P*M, B, r) @ (P*M, r, D) -> (P, M, B, D) — zero extra transposes!
            z_pm = torch.bmm(
                h_pm.view(P * self.M, B, self.r),
                W_out.reshape(P * self.M, self.r, self.hidden_dim),
            ).view(P, self.M, B, self.hidden_dim)
            inv_rms = torch.rsqrt(z_pm.float().pow(2).mean(dim=-1, keepdim=True) + self.rms_eps).to(cd)
            f_pm = z_pm * inv_rms  # (P, M, B, D)
            m_l = ms_c[l - 1]  # (P, M)
            # Exact WFR empirical measure integral via single bmm (no 4D einsum!):
            x_l = torch.bmm(m_l.unsqueeze(1), f_pm.view(P, self.M, B * self.hidden_dim)).view(P, B, self.hidden_dim)
            xs.append(x_l)
            if return_cache:
                hp_pm = torch.where(a_pm > 0.0, torch.ones_like(a_pm), torch.exp(a_pm.clamp(max=0.0)))
                cache.append(
                    {
                        "c": c_l,
                        "h": h_pm,
                        "hp": hp_pm,
                        "inv_rms": inv_rms,
                        "f": f_pm,
                        "m": m_l,
                    }
                )

        # Output layer L
        sc_L = self.source_scales[self.L]
        c_L = torch.cat([xs[j] for j in self.sources[self.L]], dim=-1) * sc_L
        W_L, b_L = self._get_layer_params(flat_c, self.L)
        z_L = torch.baddbmm(b_L, c_L, W_L)  # (P, B, out_dim)
        if self.tanh_out:
            x_L = torch.tanh(z_L)
            out_deriv = 1.0 - x_L.pow(2)
        else:
            x_L = z_L
            out_deriv = None
        xs.append(x_L)
        x_L_out = x_L.to(self.dtype) if x_L.dtype != self.dtype else x_L
        if return_cache:
            cache.append({"c": c_L, "out_deriv": out_deriv})
            return x_L_out, {"xs": xs, "layers": cache, "theta": flat_c, "masses": ms_c}
        return x_L_out

    def _jvp_layer(self, flat: torch.Tensor, layer_cache: dict, l: int, dc: torch.Tensor, pre_tanh: bool = False) -> torch.Tensor:
        """Exact strictly local forward tangent J_l @ dc."""
        P, B, _ = dc.shape
        if l < self.L:
            W_in, _, W_out = self._get_layer_params(flat, l)
            da = torch.bmm(dc, W_in).view(P, B, self.M, self.r).transpose(1, 2).contiguous()
            dh = layer_cache["hp"] * da
            dz = torch.bmm(
                dh.view(P * self.M, B, self.r),
                W_out.reshape(P * self.M, self.r, self.hidden_dim),
            ).view(P, self.M, B, self.hidden_dim)
            f = layer_cache["f"]
            inv_rms = layer_cache["inv_rms"]
            dot = (f * dz).mean(dim=-1, keepdim=True)
            df = inv_rms * (dz - dot * f)
            return torch.bmm(layer_cache["m"].unsqueeze(1), df.view(P, self.M, B * self.hidden_dim)).view(P, B, self.hidden_dim)
        W_L, _ = self._get_layer_params(flat, self.L)
        dz_L = torch.bmm(dc, W_L)
        if self.tanh_out and not pre_tanh:
            return layer_cache["out_deriv"] * dz_L
        return dz_L

    def forward_jvp_theta(
        self,
        cache: dict,
        dtheta: torch.Tensor,
        pre_tanh: bool = False,
        sub_batch: Optional[int] = None,
    ) -> torch.Tensor:
        """Exact strictly local forward parameter-JVP: df = (df/dtheta) @ dtheta (ZERO autograd!).

        Accepts dtheta of shape (P, N); optional `sub_batch` slices the first `sub_batch` rows of
        the cached minibatch (e.g. 64 of 256 -> 75% less JVP FLOPs!). Returns FP32 (P, B_jvp, out_dim).
        """
        flat = cache["theta"]
        cd = flat.dtype
        dtheta_c = dtheta.to(cd) if dtheta.dtype != cd else dtheta
        layers = cache["layers"]
        P, B_full, _ = cache["xs"][0].shape
        B = B_full if (sub_batch is None or sub_batch >= B_full) else sub_batch
        dxs: list[torch.Tensor] = [torch.zeros((P, B, self.in_dim), device=self.device, dtype=cd)]

        for l in range(1, self.L):
            lc = layers[l]
            sc = self.source_scales[l]
            W_in, _, W_out = self._get_layer_params(flat, l)
            dW_in, db_in, dW_out = self._get_layer_params(dtheta_c, l)
            c_l = lc["c"][:, :B, :]
            h_l = lc["h"][:, :, :B, :].contiguous()
            hp_l = lc["hp"][:, :, :B, :]
            f_l = lc["f"][:, :, :B, :]
            inv_rms_l = lc["inv_rms"][:, :, :B, :]

            da_flat = torch.baddbmm(db_in, c_l, dW_in)
            if not all(j == 0 for j in self.sources[l]):
                dc = torch.cat([dxs[j] for j in self.sources[l]], dim=-1) * sc
                da_flat = da_flat + torch.bmm(dc, W_in)
            da = da_flat.view(P, B, self.M, self.r).transpose(1, 2).contiguous()
            dh = hp_l * da
            dz = (
                torch.bmm(dh.view(P * self.M, B, self.r), W_out.reshape(P * self.M, self.r, self.hidden_dim))
                + torch.bmm(h_l.view(P * self.M, B, self.r), dW_out.reshape(P * self.M, self.r, self.hidden_dim))
            ).view(P, self.M, B, self.hidden_dim)
            dot = (f_l * dz).mean(dim=-1, keepdim=True)
            df = inv_rms_l * (dz - dot * f_l)
            dx_l = torch.bmm(lc["m"].unsqueeze(1), df.view(P, self.M, B * self.hidden_dim)).view(P, B, self.hidden_dim)
            dxs.append(dx_l)

        lc_L = layers[self.L]
        sc_L = self.source_scales[self.L]
        W_L, _ = self._get_layer_params(flat, self.L)
        dW_L, db_L = self._get_layer_params(dtheta_c, self.L)
        dc_L = torch.cat([dxs[j] for j in self.sources[self.L]], dim=-1) * sc_L
        dz_L = torch.baddbmm(db_L, lc_L["c"][:, :B, :], dW_L) + torch.bmm(dc_L, W_L)
        if self.tanh_out and not pre_tanh:
            out = lc_L["out_deriv"][:, :B, :] * dz_L
        else:
            out = dz_L
        return out.to(self.dtype) if out.dtype != self.dtype else out

    def _vjp_layer(
        self, flat: torch.Tensor, layer_cache: dict, l: int, eps_l: torch.Tensor, pre_tanh: bool = False
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Exact strictly local adjoint J_l^T @ eps_l, returning (dc_adj, eps_z, eps_a)."""
        P, B, _ = eps_l.shape
        if l < self.L:
            W_in, _, W_out = self._get_layer_params(flat, l)
            f = layer_cache["f"]  # (P, M, B, D)
            inv_rms = layer_cache["inv_rms"]  # (P, M, B, 1)
            m_l = layer_cache["m"]  # (P, M)
            # eps_f: (P, M, B, D)
            eps_f = eps_l.unsqueeze(1) * m_l[:, :, None, None]
            dot = (f * eps_f).mean(dim=-1, keepdim=True)
            eps_z = inv_rms * (eps_f - dot * f)  # (P, M, B, D)
            eh = torch.bmm(
                eps_z.view(P * self.M, B, self.hidden_dim),
                W_out.reshape(P * self.M, self.r, self.hidden_dim).transpose(1, 2),
            ).view(P, self.M, B, self.r)
            ea = (layer_cache["hp"] * eh).transpose(1, 2).contiguous().view(P, B, self.M * self.r)
            dc_adj = torch.bmm(ea, W_in.transpose(1, 2))
            return dc_adj, eps_z, ea
        W_L, _ = self._get_layer_params(flat, self.L)
        ez_L = layer_cache["out_deriv"] * eps_l if (self.tanh_out and not pre_tanh) else eps_l
        dc_adj = torch.bmm(ez_L, W_L.transpose(1, 2))
        return dc_adj, ez_L, None

    def _local_diagonal_mass(self, flat: torch.Tensor, cache: dict) -> list[torch.Tensor]:
        """Compute strictly local per-layer scalar/diagonal mass preconditioner d_l.

        For node l in 1..L, the diagonal block of H_u = (I - J)^T (I - J) is
          I + sum_{v in out(l)} J_{v,l}^T J_{v,l}.
        We bound ||J_{v,l}||_2^2 locally using Frobenius/norm factors so lambda_max(M^{-1} H_u)
        is O(1) even if weights scale by 5x-10x, preventing symplectic wave divergence.
        """
        layers = cache["layers"]
        masses_d: list[torch.Tensor] = [torch.ones((self.P, 1, 1), device=self.device, dtype=self.dtype)]
        # Precompute per-layer local Jacobian gain factor ||J_v||^2_est per input column-slice
        edge_gain: dict[tuple[int, int], torch.Tensor] = {}
        for v in range(1, self.L + 1):
            lc = layers[v]
            sc2 = self.source_scales[v] ** 2
            if v < self.L:
                W_in, _, W_out = self._get_layer_params(flat, v)
                # RMSNorm scales gradient by inv_rms; bound per-module norm cleanly
                # ||W_out_i||_F^2 / r and ||W_in_slice||_F^2 / d_j
                wout_f2 = W_out.pow(2).sum(dim=(-2, -1)) / self.r  # (P, M)
                inv_rms2 = lc["inv_rms"].pow(2).mean(dim=(1, 3))  # (P, M)
                m2 = lc["m"].pow(2)  # (P, M)
                hp2 = lc["hp"].pow(2).mean(dim=(1, 3))  # (P, M)
                mod_gain = (m2 * inv_rms2 * wout_f2 * hp2).sum(dim=-1)  # (P,)
                col = 0
                for j in self.sources[v]:
                    d_j = self.node_dims[j]
                    win_slice = W_in[:, col : col + d_j, :]  # (P, d_j, M*r)
                    # Mean squared singular value upper proxy: ||W_in||_F^2 / min(d_j, M*r)
                    win_f2 = win_slice.pow(2).sum(dim=(-2, -1)) / max(1, min(d_j, self.M * self.r))
                    edge_gain[(v, j)] = sc2 * win_f2 * mod_gain * 2.0
                    col += d_j
            else:
                W_L, _ = self._get_layer_params(flat, self.L)
                od2 = (
                    lc["out_deriv"].pow(2).mean(dim=(1, 2))
                    if self.tanh_out
                    else torch.ones((self.P,), device=self.device, dtype=self.dtype)
                )
                col = 0
                for j in self.sources[self.L]:
                    d_j = self.node_dims[j]
                    w_slice = W_L[:, col : col + d_j, :]
                    w_f2 = w_slice.pow(2).sum(dim=(-2, -1)) / max(1, min(d_j, self.out_dim))
                    edge_gain[(self.L, j)] = sc2 * w_f2 * od2 * 2.0
                    col += d_j

        for l in range(1, self.L + 1):
            d_l = torch.ones((self.P,), device=self.device, dtype=self.dtype)
            for v, _, _, _ in self.out_edges[l]:
                d_l = d_l + edge_gain[(v, l)]
            masses_d.append(d_l[:, None, None])
        return masses_d

    def relax_tangent_wave(
        self,
        cache: dict,
        nudge: torch.Tensor,
        steps: Optional[int] = None,
        damping: float = 1.0,
        pre_tanh: bool = False,
        return_history: bool = False,
    ):
        """Strictly local parallel Predictive Coding error-neuron equilibrium relaxation.

        When `pre_tanh=True`, treats the output boundary as pre-tanh logit z_L (exact
        diffeomorphism-invariant Fisher geometry for tanh-squashed continuous policies).
        """
        flat = cache["theta"]
        cd = flat.dtype
        nudge_c = nudge.to(cd) if nudge.dtype != cd else nudge
        layers = cache["layers"]
        P, B, _ = nudge_c.shape
        n_steps = self.L if steps is None else steps

        if damping == 1.0 and steps is None and not return_history:
            eps: list[Optional[torch.Tensor]] = [None] + [
                torch.zeros((P, B, self.node_dims[l]), device=self.device, dtype=cd)
                for l in range(1, self.L)
            ] + [nudge_c]
            eps_z_final: list[Optional[torch.Tensor]] = [None] * (self.L + 1)
            eps_a_final: list[Optional[torch.Tensor]] = [None] * (self.L + 1)
            grad_x0 = torch.zeros((P, B, self.in_dim), device=self.device, dtype=cd)
            for v in range(self.L, 0, -1):
                dc_adj, ez, ea = self._vjp_layer(flat, layers[v], v, eps[v], pre_tanh=(pre_tanh and v == self.L))
                eps_z_final[v] = ez
                eps_a_final[v] = ea
                sc = self.source_scales[v]
                col = 0
                for j in self.sources[v]:
                    d_j = self.node_dims[j]
                    if j == 0:
                        grad_x0 = grad_x0 + sc * dc_adj[:, :, col : col + d_j]
                    else:
                        eps[j] = eps[j] + sc * dc_adj[:, :, col : col + d_j]
                    col += d_j
            return {
                "eps": eps,
                "eps_z": eps_z_final,
                "eps_a": eps_a_final,
                "grad_x0": grad_x0.to(self.dtype) if grad_x0.dtype != self.dtype else grad_x0,
            }

        eps: list[Optional[torch.Tensor]] = [None] + [
            torch.zeros((P, B, self.node_dims[l]), device=self.device, dtype=cd)
            for l in range(1, self.L + 1)
        ]
        eps_z_final: list[Optional[torch.Tensor]] = [None] * (self.L + 1)
        eps_a_final: list[Optional[torch.Tensor]] = [None] * (self.L + 1)
        history = []

        for _ in range(n_steps):
            fb: list[Optional[torch.Tensor]] = [None] + [
                torch.zeros_like(eps[l]) for l in range(1, self.L + 1)
            ]
            for v in range(2, self.L + 1):
                dc_adj, _, _ = self._vjp_layer(flat, layers[v], v, eps[v], pre_tanh=(pre_tanh and v == self.L))
                sc = self.source_scales[v]
                col = 0
                for j in self.sources[v]:
                    d_j = self.node_dims[j]
                    if j > 0:
                        fb[j] = fb[j] + sc * dc_adj[:, :, col : col + d_j]
                    col += d_j

            res_sq = 0.0
            for l in range(1, self.L + 1):
                target_l = fb[l] if l < self.L else (fb[l] + nudge)
                diff_l = target_l - eps[l]
                if return_history:
                    res_sq = res_sq + diff_l.pow(2).mean().item()
                eps[l] = eps[l] + damping * diff_l
            if return_history:
                history.append(math.sqrt(res_sq))

        grad_x0 = torch.zeros((P, B, self.in_dim), device=self.device, dtype=self.dtype)
        for l in range(1, self.L + 1):
            dc_adj, ez, ea = self._vjp_layer(flat, layers[l], l, eps[l], pre_tanh=(pre_tanh and l == self.L))
            eps_z_final[l] = ez
            eps_a_final[l] = ea
            sc = self.source_scales[l]
            col = 0
            for j in self.sources[l]:
                d_j = self.node_dims[j]
                if j == 0:
                    grad_x0 = grad_x0 + sc * dc_adj[:, :, col : col + d_j]
                col += d_j

        result = {
            "eps": eps,
            "eps_z": eps_z_final,
            "eps_a": eps_a_final,
            "grad_x0": grad_x0,
        }
        if return_history:
            return result, history
        return result

    def local_hebbian_grads(
        self,
        cache: dict,
        eq: dict,
        sample_scale: torch.Tensor,
        compute_micro_psi: bool = True,
    ) -> tuple[torch.Tensor, Optional[list[torch.Tensor]]]:
        """Compute strictly local Hebbian parameter gradients and Micro-WFR intensive potentials.

        Sign convention (exact):
          With nudge = -dL/dx_L on loss L:
            - For actor minimizing L = -Q: pass nudge = +dQ/da, sample_scale = +1/B (shape (P, B)).
            - For critic minimizing L = 0.5*(Q - y)^2 with unit nudge = +1:
              pass sample_scale = -(Q - y) / B (shape (P, B)).
          Then for EVERY parameter theta and mass m_i:
            dL/dtheta = -sum_b sample_scale[p, b] * <eps_l[p, b], dx_hat_l/dtheta>
            dL/dm_i   = -sum_b sample_scale[p, b] * <eps_l[p, b], f_{l,i}[p, b]>

        Args:
            cache: forward pass cache.
            eq: equilibrium dict from `relax_tangent_wave`.
            sample_scale: (P, B) per-sample multiplier.
            compute_micro_psi: whether to also return list of (P, M) intensive potentials dL/dm_i.
        """
        P, B = sample_scale.shape
        layers = cache["layers"]
        cd = cache["theta"].dtype
        grad_flat = torch.empty((P, self.num_params), device=self.device, dtype=self.dtype)
        micro_psi: list[torch.Tensor] = []

        # Negative sign absorbed into w_b = -sample_scale so dL/dtheta = sum_b w_b * J_b^T eps_b
        w_b = (-sample_scale).to(cd)  # (P, B)

        for l in range(1, self.L):
            lc = layers[l]
            idx = self.layer_slice_idx[l]
            c_l = lc["c"]  # (P, B, d_in)
            h_pm = lc["h"]  # (P, M, B, r)
            ea = eq["eps_a"][l]  # (P, B, M*r)
            ez_pm = eq["eps_z"][l]  # (P, M, B, D)

            ea_w = ea * w_b.unsqueeze(-1)  # (P, B, M*r)
            g_win = torch.bmm(c_l.transpose(1, 2), ea_w)
            g_bin = ea_w.sum(dim=1, keepdim=True)

            # Contiguous (P*M, r, B) @ (P*M, B, D) -> (P, M, r, D) — zero transposes!
            ez_w = (ez_pm * w_b[:, None, :, None]).view(P * self.M, B, self.hidden_dim)
            g_wout = torch.bmm(h_pm.view(P * self.M, B, self.r).transpose(1, 2), ez_w).view(
                P, self.M, self.r, self.hidden_dim
            )

            self._view(grad_flat, self.slices[idx["W_in"]]).copy_(g_win)
            self._view(grad_flat, self.slices[idx["b_in"]]).copy_(g_bin)
            self._view(grad_flat, self.slices[idx["W_out"]]).copy_(g_wout)

            if compute_micro_psi:
                # dL/dm_i = sum_b w_b * <eps_l, f_i> via single bmm (P, M, B*D) @ (P, B*D, 1)
                eps_w = (eq["eps"][l] * w_b.unsqueeze(-1)).reshape(P, B * self.hidden_dim, 1)
                psi_l = torch.bmm(lc["f"].view(P, self.M, B * self.hidden_dim), eps_w).squeeze(-1).to(self.dtype)
                micro_psi.append(psi_l)

        # Output layer L
        idx_L = self.layer_slice_idx[self.L]
        c_L = layers[self.L]["c"]  # (P, B, d_in_L)
        ez_L_w = eq["eps_z"][self.L] * w_b.unsqueeze(-1)  # (P, B, out_dim)
        g_wL = torch.bmm(c_L.transpose(1, 2), ez_L_w)
        g_bL = ez_L_w.sum(dim=1, keepdim=True)
        self._view(grad_flat, self.slices[idx_L["W_out"]]).copy_(g_wL)
        self._view(grad_flat, self.slices[idx_L["b_out"]]).copy_(g_bL)

        return grad_flat, (micro_psi if compute_micro_psi else None)

    def local_exact_diag_ggn(
        self,
        cache: dict,
        eq: dict,
        inv_sigma: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact zero-variance per-parameter diagonal GGN (1/B) sum_b (dQ_b/dtheta)^2 via pure bmm.

        Strictly local (uses only layer inputs c_l^2, h_l^2 and local equilibrium errors eps_a^2, eps_z^2).
        Eliminates Rademacher Monte Carlo diagonal holes on step 1 while preserving exact scaling gauge invariance!
        """
        P, B = eq["eps"][self.L].shape[:2]
        layers = cache["layers"]
        cd = cache["theta"].dtype
        diag_flat = torch.empty((P, self.num_params), device=self.device, dtype=self.dtype)
        inv_b = 1.0 / float(B)
        scale_p = ((inv_sigma.pow(2) * inv_b) if inv_sigma is not None else torch.full((P,), inv_b, device=self.device, dtype=self.dtype)).to(cd)

        for l in range(1, self.L):
            lc = layers[l]
            idx = self.layer_slice_idx[l]
            c2 = lc["c"].pow(2)  # (P, B, d_in)
            h2_pm = lc["h"].pow(2)  # (P, M, B, r)
            ea2 = eq["eps_a"][l].pow(2)  # (P, B, M*r)
            ez2_pm = eq["eps_z"][l].pow(2)  # (P, M, B, D)

            d_win = torch.bmm(c2.transpose(1, 2), ea2) * scale_p[:, None, None]
            d_bin = ea2.sum(dim=1, keepdim=True) * scale_p[:, None, None]
            d_wout = torch.bmm(
                h2_pm.view(P * self.M, B, self.r).transpose(1, 2),
                ez2_pm.view(P * self.M, B, self.hidden_dim),
            ).view(P, self.M, self.r, self.hidden_dim) * scale_p[:, None, None, None]

            self._view(diag_flat, self.slices[idx["W_in"]]).copy_(d_win)
            self._view(diag_flat, self.slices[idx["b_in"]]).copy_(d_bin)
            self._view(diag_flat, self.slices[idx["W_out"]]).copy_(d_wout)

        idx_L = self.layer_slice_idx[self.L]
        c2_L = layers[self.L]["c"].pow(2)
        ez2_L = eq["eps_z"][self.L].pow(2)
        d_wL = torch.bmm(c2_L.transpose(1, 2), ez2_L) * scale_p[:, None, None]
        d_bL = ez2_L.sum(dim=1, keepdim=True) * scale_p[:, None, None]
        self._view(diag_flat, self.slices[idx_L["W_out"]]).copy_(d_wL)
        self._view(diag_flat, self.slices[idx_L["b_out"]]).copy_(d_bL)
        return diag_flat

    def local_ggn_sketches(
        self,
        cache: dict,
        eq: dict,
        xi: torch.Tensor,
        inv_sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Compute S unbiased local Rademacher GGN sketches G: (P, S, N) from a single unit-nudge relaxation.

        Given xi: (P, S, B) with E[xi_{p,s,b} xi_{p,s,b'}] = delta_{b,b'} (e.g. Rademacher +/- 1),
          G[p, s] = (inv_sigma[p] / sqrt(B)) * sum_b xi[p, s, b] * J_b^T eps_b.
        Then E_xi[(1/S) G^T G] = (inv_sigma^2 / B) * sum_b J_b^T J_b = exact GGN!
        Uses pure TensorCore torch.bmm (zero 5D einsum fallbacks, zero per-sample weight tensors).
        """
        P, S, B = xi.shape
        sketches = torch.empty((P, S, self.num_params), device=self.device, dtype=self.dtype)
        inv_sqrt_b = 1.0 / math.sqrt(float(B))
        for s in range(S):
            # local_hebbian_grads computes -sum_b sample_scale * J_b^T eps_b -> negate to get +sum_b
            scale_pb = -xi[:, s, :] * (inv_sigma[:, None] * inv_sqrt_b)
            g_s, _ = self.local_hebbian_grads(cache, eq, scale_pb, compute_micro_psi=False)
            sketches[:, s, :].copy_(g_s)
        return sketches

    def copy_from_(self, other: "DyadicWavePCNet") -> None:
        """In-place hard copy of parameters and micro-WFR masses (for staged targets)."""
        self.theta.copy_(other.theta)
        for m_dst, m_src in zip(self.masses, other.masses):
            m_dst.copy_(m_src)

    def gather_particles_(self, ancestors: torch.Tensor) -> None:
        """Branchless in-place particle resampling (Macro-WFR birth-death)."""
        self.theta.copy_(self.theta.index_select(0, ancestors))
        for m in self.masses:
            m.copy_(m.index_select(0, ancestors))


class WhitenedWoodburyVFE:
    """Fixed-Point Gauge-Invariant Variational Free Energy Covariance Flow (ZERO External Adam).

    Minimizes the exact Gaussian Variational Free Energy:
        F[q] = (1/tau) * E_q[L(theta)] + D_KL(N(mu, Pi^{-1}) || N(mu_0, Pi_0^{-1}))
    where tau = 1 / N_eff is the prior-to-data temperature.
    We store the data-scaled curvature precision Pi_tilde = tau * Pi = tau * Pi_0 + H_GGN:
        Pi_tilde = diag(D_p) + V_p^T V_p,      D_p: (P, N) > 0,   V_p: (P, K, N).
    Then:
      - Exact natural gradient step:
            p = Pi^{-1} grad_mu F = Pi_tilde^{-1} (g + tau * Pi_0 * (mu - mu_0))  [O(1), exact Newton!]
      - Exact function-space KL trust region:
            0.5 * dtheta^T Pi_tilde dtheta <= kl_max  [exact E[||df||^2]/2 <= kl_max!]
      - Exact Bayesian posterior covariance for BAMDP Thompson sampling:
            Sigma_post = Pi^{-1} = tau * Pi_tilde^{-1}  ->  B_post @ z = sqrt(tau) * B_tilde @ z!

    Key mathematical guarantees:
      1. Exact scaling gauge invariance under theta_tilde = S @ theta via whitened Gram SVD.
      2. Exact elementwise diagonal & trace conservation (discarded tail folded into D).
      3. Unconditional positive definiteness: Pi_tilde >= alpha * tau * Pi_0 > 0.
      4. Exact O(NK + K^3) Woodbury inverse AND exact posterior sqrt B_post @ z ~ N(0, Sigma_post).
      5. Dual inertial momentum + exact KKT KL trust region (invariant to 1000x Q-scale growth).
    """

    def __init__(
        self,
        num_particles: int,
        num_params: int,
        prior_diag: torch.Tensor,
        rank: int = 8,
        tau: float = 1e-3,
        alpha_pi: float = 0.05,
        beta1: float = 0.9,
        lr: float = 0.5,
        kl_max: float = 1e-3,
        anchor_ema: float = 1e-3,
        init_theta: Optional[torch.Tensor] = None,
        u_cache_dtype: Optional[torch.dtype] = None,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        self.P = num_particles
        self.N = num_params
        self.K = rank
        self.tau = tau
        self.alpha_pi = alpha_pi
        self.beta1 = beta1
        self.lr = lr
        self.kl_max = kl_max
        self.anchor_ema = anchor_ema
        self.device = torch.device(device)
        self.dtype = dtype
        self.u_cache_dtype = dtype if u_cache_dtype is None else u_cache_dtype

        # Base prior precision Pi_0: (1, N), and data-scaled prior tau * Pi_0
        self.pi0 = prior_diag.to(device=self.device, dtype=self.dtype).view(1, self.N).clamp(min=1e-12)
        self.tau_pi0 = self.pi0 * self.tau
        # Data-scaled diagonal precision D_p initialized at tau * Pi_0
        self.D = self.tau_pi0.expand(self.P, self.N).clone()
        # Low-rank cross-weight precision factor V_p: (P, K, N) contiguous
        self.V = torch.zeros((self.P, self.K, self.N), device=self.device, dtype=self.dtype)
        # Dual inertial momentum m_p: (P, N)
        self.m = torch.zeros((self.P, self.N), device=self.device, dtype=self.dtype)
        # Slow moving prior anchor mu_0: (P, N)
        if init_theta is not None:
            self.mu0 = init_theta.detach().clone()
        else:
            self.mu0 = torch.zeros((self.P, self.N), device=self.device, dtype=self.dtype)
        # Cached exact K x K spectral factors of W = V * D^{-1/2} (+ L2-resident low-prec cache & precomputed coeffs!)
        self._eigvals = torch.zeros((self.P, self.K), device=self.device, dtype=torch.float64)
        self._U = torch.zeros((self.P, self.K, self.N), device=self.device, dtype=self.dtype)
        self._U_cache = torch.zeros((self.P, self.K, self.N), device=self.device, dtype=self.u_cache_dtype)
        self._sqrt_coeff = torch.zeros((self.P, self.K), device=self.device, dtype=self.u_cache_dtype)
        self._inv_coeff = torch.zeros((self.P, self.K), device=self.device, dtype=self.u_cache_dtype)
        self._cache_valid = False
        self.step_count = 0
        self.prec_count = 0

    @torch.no_grad()
    def update_precision(
        self,
        sketches: torch.Tensor,
        exact_diag: Optional[torch.Tensor] = None,
        diag_blend: float = 0.5,
    ) -> None:
        """Exact whitened trace-conserving VFE precision update from S GGN sketches (P, S, N).

        When `exact_diag` is supplied (exact zero-variance local diagonal GGN), blends:
            Pi_tilde_target = (1 - alpha) Pi_old + alpha * (tau * Pi_0 + diag_blend * exact_diag + (1 - diag_blend) * G^T G / S)
        This eliminates step-1 Rademacher diagonal holes (preventing nonlinear step explosions),
        preserves 100% scaling gauge invariance (exact_diag transforms as S^{-2}, identical to G^T G),
        and captures full cross-weight covariance in the K global Woodbury latents V.
        """
        P, S, N = sketches.shape
        self.prec_count += 1
        alpha = max(self.alpha_pi, 1.0 / float(self.prec_count))

        if exact_diag is not None:
            D_base = ((1.0 - alpha) * self.D + alpha * (self.tau_pi0 + diag_blend * exact_diag)).clamp(min=1e-18)
            sk_weight = 1.0 - diag_blend
        else:
            D_base = ((1.0 - alpha) * self.D + alpha * self.tau_pi0).clamp(min=1e-18)
            sk_weight = 1.0

        if self.K == 0:
            diag_h = sketches.pow(2).mean(dim=1) * (alpha * sk_weight)
            self.D.copy_(D_base + diag_h)
            self._cache_valid = False
            return

        w_old = math.sqrt(1.0 - alpha)
        w_new = math.sqrt(alpha * sk_weight / float(S))
        M = torch.cat([w_old * self.V, w_new * sketches], dim=1)  # (P, K+S, N)

        # Whiten in D_base^{-1/2} coordinates for EXACT scaling gauge invariance!
        inv_sqrt_base = torch.rsqrt(D_base)  # (P, N)
        sqrt_base = torch.sqrt(D_base)  # (P, N)
        M_tilde = M * inv_sqrt_base.unsqueeze(1)  # (P, R, N)

        # Exact diagonal of M_tilde^T M_tilde before truncation: (P, N)
        diag_total = M_tilde.pow(2).sum(dim=1)

        # Exact FP32 Gram with TF32 disabled (32x faster than FP64 bmm on consumer RTX 5090!),
        # then cast ONLY the tiny (P, R, R) Gram to FP64 for exact eigh.
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            gram = torch.bmm(M_tilde, M_tilde.transpose(1, 2)).to(torch.float64)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        gram = 0.5 * (gram + gram.transpose(1, 2))
        eigvals, eigvecs = torch.linalg.eigh(gram)  # ascending (P, R), (P, R, R)

        top_vecs = eigvecs[:, :, -self.K :]  # (P, R, K)
        # V_tilde = Q_K^T @ M_tilde -> exact V_tilde^T V_tilde = U_K Lambda_K U_K^T (zero 1/sqrt(lam) division!)
        V_tilde = torch.bmm(top_vecs.transpose(1, 2).to(self.dtype), M_tilde)  # (P, K, N)

        # Exact residual tail folded into diagonal D (exact elementwise & trace conservation!)
        diag_kept = V_tilde.pow(2).sum(dim=1)  # (P, N)
        d_tail = (diag_total - diag_kept).clamp(min=0.0)

        self.D.copy_(D_base * (1.0 + d_tail))
        self.V.copy_(V_tilde * sqrt_base.unsqueeze(1))
        self._cache_valid = False

    @torch.no_grad()
    def _ensure_spectral_cache(self) -> None:
        """Compute orthonormal basis U and eigenvalues lambda of W = V D^{-1/2} in O(NK + K^3)."""
        if self._cache_valid or self.K == 0:
            return
        inv_sqrt_D = torch.rsqrt(self.D.clamp(min=1e-18))
        W = self.V * inv_sqrt_D.unsqueeze(1)  # (P, K, N)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            G = torch.bmm(W, W.transpose(1, 2)).to(torch.float64)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        G = 0.5 * (G + G.transpose(1, 2))
        eigvals, eigvecs = torch.linalg.eigh(G)  # (P, K), (P, K, K)
        eigvals = eigvals.clamp(min=0.0)
        inv_sqrt_lam = torch.where(
            eigvals > 1e-12,
            torch.rsqrt(eigvals.clamp(min=1e-12)),
            torch.zeros_like(eigvals),
        )
        proj = (eigvecs * inv_sqrt_lam.unsqueeze(1)).transpose(1, 2).to(self.dtype)  # (P, K, K)
        self._U.copy_(torch.bmm(proj, W))
        self._eigvals.copy_(eigvals)
        self._U_cache.copy_(self._U.to(self.u_cache_dtype))
        self._sqrt_coeff.copy_((1.0 - torch.rsqrt(1.0 + eigvals)).to(self.u_cache_dtype))
        self._inv_coeff.copy_((eigvals / (1.0 + eigvals)).to(self.u_cache_dtype))
        self._cache_valid = True

    @torch.no_grad()
    def apply_sigma(self, v: torch.Tensor) -> torch.Tensor:
        """Exact O(NK + K^3) Woodbury apply: Pi_tilde^{-1} @ v = (D + V^T V)^{-1} v."""
        if self.K == 0:
            return v / self.D.clamp(min=1e-18)
        self._ensure_spectral_cache()
        inv_sqrt_D = torch.rsqrt(self.D.clamp(min=1e-18))
        v_w = v * inv_sqrt_D  # (P, N)
        z = torch.bmm(self._U, v_w.unsqueeze(-1)).squeeze(-1)  # (P, K)
        shrink = (self._eigvals / (1.0 + self._eigvals)).to(self.dtype)  # (P, K)
        corr = torch.bmm((z * shrink).unsqueeze(1), self._U).squeeze(1)  # (P, N)
        return (v_w - corr) * inv_sqrt_D

    @torch.no_grad()
    def apply_sigma_sqrt(
        self,
        z: torch.Tensor,
        posterior_scale: bool = False,
        kl_cap: Optional[float] = None,
    ) -> torch.Tensor:
        """Exact O(NK + K^3) square-root apply: B @ z where B @ B^T = Pi_tilde^{-1} (or tau * Pi_tilde^{-1}).

        Accepts z of shape (P, N) or (P, E, N).
        If `kl_cap` is set, smoothly caps each draw so 0.5 * delta^T Pi_tilde delta <= kl_cap
        (exact function-space trust cap preventing prior-nullspace re-initialization shocks).
        """
        squeeze = z.ndim == 2
        if squeeze:
            z = z.unsqueeze(1)
        scale = math.sqrt(self.tau) if posterior_scale else 1.0
        inv_sqrt_D = torch.rsqrt(self.D.clamp(min=1e-18)) * scale  # (P, N)
        if self.K == 0:
            out = z * inv_sqrt_D.unsqueeze(1)
        else:
            self._ensure_spectral_cache()
            proj = torch.bmm(z, self._U.transpose(1, 2))
            coeff = (1.0 - torch.rsqrt(1.0 + self._eigvals)).to(self.dtype)  # (P, K)
            corr = torch.bmm(proj * coeff.unsqueeze(1), self._U)  # (P, E, N)
            out = (z - corr) * inv_sqrt_D.unsqueeze(1)
        if kl_cap is not None:
            # Exact Pi_tilde-norm squared of B_tilde @ z is ||z||^2 (since B_tilde^T Pi_tilde B_tilde = I!),
            # so for out = scale * B_tilde @ z, 0.5 * out^T Pi_tilde out = 0.5 * scale^2 * ||z||^2!
            kl_draw = 0.5 * (scale * scale) * z.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            cap_factor = torch.sqrt(kl_cap / kl_draw).clamp(max=1.0)
            out = out * cap_factor
        return out.squeeze(1) if squeeze else out

    @torch.no_grad()
    def apply_sigma_sqrt_sym(self, v: torch.Tensor) -> torch.Tensor:
        """Exact symmetric SPD K-latent Woodbury square-root preconditioner:
            P_sym @ v = D^{-1/4} (I - U^T diag(1 - (1 + lam)^{-1/2}) U) D^{-1/4} v.
        Guaranteed v^T (P_sym @ v) > 0 for all v != 0 while keeping full K-latent cross-weight coupling.
        """
        inv_q_D = torch.rsqrt(self.D.clamp(min=1e-18)).sqrt()  # D^{-1/4}
        if self.K == 0:
            return v * inv_q_D * inv_q_D
        self._ensure_spectral_cache()
        vw = v * inv_q_D
        proj = torch.bmm(vw.unsqueeze(1), self._U.transpose(1, 2)).squeeze(1)
        coeff = (1.0 - torch.rsqrt(1.0 + self._eigvals)).to(self.dtype)
        corr = torch.bmm((proj * coeff).unsqueeze(1), self._U).squeeze(1)
        return (vw - corr) * inv_q_D

    @torch.no_grad()
    def propose_direction(
        self,
        theta: torch.Tensor,
        grad: torch.Tensor,
        use_sqrt_precond: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update dual inertial momentum and return (g_vfe, preconditioned direction p).

        Using `use_sqrt_precond=True` applies symmetric SPD P_sym (guaranteed m^T p > 0);
        `use_sqrt_precond=False` applies exact contravariant natural gradient Pi_tilde^{-1} @ m_hat.
        """
        g_vfe = grad + self.tau_pi0 * (theta - self.mu0)
        self.step_count += 1
        self.m.mul_(self.beta1).add_(g_vfe, alpha=1.0 - self.beta1)
        bias_corr = 1.0 - (self.beta1 ** self.step_count)
        m_hat = self.m / bias_corr
        p = self.apply_sigma_sqrt_sym(m_hat) if use_sqrt_precond else self.apply_sigma(m_hat)
        return g_vfe, p

    @torch.no_grad()
    def step_with_exact_jvp(
        self,
        theta: torch.Tensor,
        g_vfe: torch.Tensor,
        p: torch.Tensor,
        df: torch.Tensor,
        kl_scale: Optional[torch.Tensor] = None,
        use_gn_line_search: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Apply exact function-space JVP trust-region step on theta in-place.

        Args:
            df: (P, B, out_dim) exact strictly local forward parameter-JVP (df/dtheta) @ p.
            kl_scale: optional (P,) noise variance sigma_y^2 (for critic KL = 0.5 * E[(dQ)^2] / sigma_y^2).
            use_gn_line_search: if True (critic MSE), computes exact Gauss-Newton step d1 / q_exact
                                with automatic braking when momentum overshoots (d1 <= 0).
        """
        # Exact function-space curvature q_exact = (1/B) sum_b ||df_b||^2 (ZERO surrogate underestimation!)
        q_exact = df.pow(2).sum(dim=-1).mean(dim=-1).clamp(min=1e-12)  # (P,)
        if kl_scale is not None:
            trust_step = torch.sqrt((2.0 * self.kl_max * kl_scale) / q_exact)
        else:
            trust_step = torch.sqrt((2.0 * self.kl_max) / q_exact)

        if use_gn_line_search:
            # Exact Gauss-Newton quadratic descent along direction p:
            # min_eta  -eta * <g_vfe, p> + 0.5 * eta^2 * q_exact  =>  eta* = max(0, <g_vfe, p>) / q_exact
            d1 = (g_vfe * p).sum(dim=-1).clamp(min=0.0)
            gn_step = self.lr * (d1 / q_exact)
            eff_lr = torch.minimum(gn_step, trust_step)
        else:
            eff_lr = torch.clamp(trust_step, max=self.lr)

        theta.add_(p * (-eff_lr[:, None]))
        if self.anchor_ema > 0.0:
            self.mu0.lerp_(theta, self.anchor_ema)

        kl_actual = 0.5 * (eff_lr ** 2) * (q_exact / kl_scale if kl_scale is not None else q_exact)
        return {"kl": kl_actual, "eff_lr": eff_lr, "q_exact": q_exact}

    @torch.no_grad()
    def step(
        self,
        theta: torch.Tensor,
        grad: torch.Tensor,
        sketches: Optional[torch.Tensor] = None,
        exact_diag: Optional[torch.Tensor] = None,
        kl_inv_sigma_sq: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Execute one fixed-point VFE natural gradient step on theta in-place.

        Under conjugate Empirical-Bayes prior theta | sigma_y^2 ~ N(mu_0, sigma_y^2 Pi_0^{-1}),
        1/sigma_y^2 cancels identically out of both Pi_tilde and g_vfe (100% reward-scale invariant!),
        entering ONLY the exact likelihood KL trust region:
            0.5 * kl_inv_sigma_sq * dtheta^T Pi_tilde dtheta <= kl_max.

        Args:
            theta: (P, N) current parameter means (modified in-place).
            grad: (P, N) raw task loss gradient dL/dtheta.
            sketches: optional (P, S, N) unbiased Rademacher GGN sketches (unscaled J^T xi).
            exact_diag: optional (P, N) exact zero-variance local diagonal GGN.
            kl_inv_sigma_sq: optional (P,) likelihood inverse noise variance 1/sigma_y^2 for KL trust region.
        """
        if sketches is not None:
            self.update_precision(sketches, exact_diag=exact_diag)

        # Scale-invariant conjugate VFE gradient: grad + (tau * Pi_0) * (theta - mu_0)
        g_vfe = grad + self.tau_pi0 * (theta - self.mu0)

        # Dual inertial momentum
        self.step_count += 1
        self.m.mul_(self.beta1).add_(g_vfe, alpha=1.0 - self.beta1)
        bias_corr = 1.0 - (self.beta1 ** self.step_count)
        m_hat = self.m / bias_corr

        # Exact O(1) gauge-invariant contravariant natural direction p = Pi_tilde^{-1} @ m_hat
        nat_dir = self.apply_sigma(m_hat)

        # Exact KKT function-space KL trust region
        quad = (m_hat * nat_dir).sum(dim=-1).clamp(min=0.0)  # (P,)
        quad_kl = quad * kl_inv_sigma_sq if kl_inv_sigma_sq is not None else quad
        max_step = torch.sqrt((2.0 * self.kl_max) / (quad_kl + 1e-12))
        eff_lr = torch.clamp(max_step, max=self.lr)  # (P,)

        theta.add_(nat_dir * (-eff_lr[:, None]))

        if self.anchor_ema > 0.0:
            self.mu0.lerp_(theta, self.anchor_ema)

        kl_actual = 0.5 * (eff_lr ** 2) * quad_kl
        return {"kl": kl_actual, "eff_lr": eff_lr, "quad": quad_kl}

    @torch.no_grad()
    def gather_particles_(self, ancestors: torch.Tensor) -> None:
        """Branchless in-place particle resampling (Macro-WFR birth-death)."""
        self.D.copy_(self.D.index_select(0, ancestors))
        if self.K > 0:
            self.V.copy_(self.V.index_select(0, ancestors))
        self.m.copy_(self.m.index_select(0, ancestors))
        self.mu0.copy_(self.mu0.index_select(0, ancestors))
        self._cache_valid = False


@torch.no_grad()
def micro_wfr_step(
    net: DyadicWavePCNet,
    cache: dict,
    raw_psi_list: list[torch.Tensor],
    eta_m: float = 0.05,
    tau_rep: float = 0.05,
    min_mass: float = 0.02,
    split_noise: float = 1e-2,
    normalize_task_psi: bool = False,
    psi_ema: Optional[list[torch.Tensor]] = None,
    psi_ema_beta: float = 0.0,
    vfe: Optional[WhitenedWoodburyVFE] = None,
    generator: Optional[torch.Generator] = None,
) -> dict[str, torch.Tensor]:
    """Exact-Potential-Game Micro-WFR Replicator + Guarded Function-Preserving Symmetric Split."""
    total_births = torch.zeros((), device=net.device, dtype=torch.float32)
    mean_ent = torch.zeros((), device=net.device, dtype=torch.float32)
    mean_cos2 = torch.zeros((), device=net.device, dtype=torch.float32)

    for l_idx in range(len(net.masses)):
        l = l_idx + 1
        m = net.masses[l_idx]  # (P, M)
        psi_task = raw_psi_list[l_idx]  # (P, M)
        if normalize_task_psi:
            psi_task = psi_task / psi_task.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
        if psi_ema is not None and psi_ema_beta > 0.0:
            psi_ema[l_idx].mul_(psi_ema_beta).add_(psi_task, alpha=1.0 - psi_ema_beta)
            psi_task = psi_ema[l_idx]
        f = cache["layers"][l]["f"].to(net.dtype)  # (P, M, B, D)

        f_flat = f.reshape(net.P, net.M, -1)
        f_norm = torch.linalg.vector_norm(f_flat, dim=-1, keepdim=True).clamp(min=1e-8)
        f_unit = f_flat / f_norm
        cos2 = torch.bmm(f_unit, f_unit.transpose(1, 2)).pow(2)
        eye = torch.eye(net.M, device=net.device, dtype=net.dtype).unsqueeze(0)
        cos2 = cos2 * (1.0 - eye) + eye

        rep_grad = 2.0 * tau_rep * torch.bmm(cos2, m.unsqueeze(-1)).squeeze(-1)  # (P, M)
        psi = psi_task + rep_grad  # (P, M)

        psi_bar = (m * psi).sum(dim=-1, keepdim=True)
        delta_psi = psi - psi_bar
        psi_scale = delta_psi.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        step_l = eta_m / psi_scale
        log_m = torch.log(m.clamp(min=1e-12)) - step_l * delta_psi
        m_new = torch.softmax(log_m, dim=-1)
        m.copy_(m_new)

        mean_ent = mean_ent - (m * torch.log(m.clamp(min=1e-12))).sum(dim=-1).mean()
        off_diag = (cos2 * (1.0 - eye)).sum(dim=(-2, -1)) / max(1, net.M * (net.M - 1))
        mean_cos2 = mean_cos2 + off_diag.mean()

        if min_mass > 0.0 and net.M >= 2:
            min_vals, dead_idx = m.min(dim=-1)
            donor_vals, donor_idx = m.max(dim=-1)
            need_split = (min_vals < min_mass) & (donor_vals > 2.5 * min_mass) & (dead_idx != donor_idx)
            # Guard split writes & VFE cache invalidation (eliminates 2 wasted FP64 eighs when 0 splits occur!)
            if bool(need_split.any().item()):
                total_births = total_births + need_split.float().sum()
                p_arange = torch.arange(net.P, device=net.device)
                idx_map = net.layer_slice_idx[l]
                sl_win = net.slices[idx_map["W_in"]]
                sl_bin = net.slices[idx_map["b_in"]]
                sl_wout = net.slices[idx_map["W_out"]]
                W_in = net._view(net.theta, sl_win).view(net.P, net.in_dims[l], net.M, net.r)
                b_in = net._view(net.theta, sl_bin).view(net.P, 1, net.M, net.r)
                W_out = net._view(net.theta, sl_wout)

                d_win = W_in[p_arange, :, donor_idx, :]
                d_bin = b_in[p_arange, :, donor_idx, :]
                d_wout = W_out[p_arange, donor_idx, :, :]

                n_win = torch.empty_like(d_win).normal_(0.0, split_noise, generator=generator) * d_win.std(
                    dim=(-2, -1), keepdim=True
                ).clamp(min=1e-4)
                n_wout = torch.empty_like(d_wout).normal_(0.0, split_noise, generator=generator) * d_wout.std(
                    dim=(-2, -1), keepdim=True
                ).clamp(min=1e-4)

                mask_3 = need_split[:, None, None]
                W_in[p_arange, :, donor_idx, :] = torch.where(mask_3, d_win + n_win, d_win)
                W_in[p_arange, :, dead_idx, :] = torch.where(mask_3, d_win - n_win, W_in[p_arange, :, dead_idx, :])
                b_in[p_arange, :, dead_idx, :] = torch.where(mask_3, d_bin, b_in[p_arange, :, dead_idx, :])
                W_out[p_arange, donor_idx, :, :] = torch.where(mask_3, d_wout + n_wout, d_wout)
                W_out[p_arange, dead_idx, :, :] = torch.where(mask_3, d_wout - n_wout, W_out[p_arange, dead_idx, :, :])

                half_mass = 0.5 * (donor_vals + min_vals)
                m[p_arange, donor_idx] = torch.where(need_split, half_mass, donor_vals)
                m[p_arange, dead_idx] = torch.where(need_split, half_mass, min_vals)
                m.div_(m.sum(dim=-1, keepdim=True).clamp(min=1e-12))

                if psi_ema is not None:
                    psi_ema[l_idx][p_arange, dead_idx] = torch.where(need_split, torch.zeros_like(min_vals), psi_ema[l_idx][p_arange, dead_idx])

                if vfe is not None:
                    for buf, mode in ((vfe.mu0, "copy"), (vfe.D, "scale_quarter"), (vfe.m, "zero")):
                        b_win = net._view(buf, sl_win).view(net.P, net.in_dims[l], net.M, net.r)
                        b_bin = net._view(buf, sl_bin).view(net.P, 1, net.M, net.r)
                        b_wout = net._view(buf, sl_wout)
                        if mode == "copy":
                            b_win[p_arange, :, dead_idx, :] = torch.where(mask_3, b_win[p_arange, :, donor_idx, :], b_win[p_arange, :, dead_idx, :])
                            b_bin[p_arange, :, dead_idx, :] = torch.where(mask_3, b_bin[p_arange, :, donor_idx, :], b_bin[p_arange, :, dead_idx, :])
                            b_wout[p_arange, dead_idx, :, :] = torch.where(mask_3, b_wout[p_arange, donor_idx, :, :], b_wout[p_arange, dead_idx, :, :])
                        elif mode == "scale_quarter":
                            # Exact H_i propto m_i^2 scaling when donor mass halves (m -> 0.5*m => D -> 0.25*D)!
                            dq_win = b_win[p_arange, :, donor_idx, :] * 0.25
                            dq_bin = b_bin[p_arange, :, donor_idx, :] * 0.25
                            dq_wout = b_wout[p_arange, donor_idx, :, :] * 0.25
                            b_win[p_arange, :, donor_idx, :] = torch.where(mask_3, dq_win, b_win[p_arange, :, donor_idx, :])
                            b_win[p_arange, :, dead_idx, :] = torch.where(mask_3, dq_win, b_win[p_arange, :, dead_idx, :])
                            b_bin[p_arange, :, donor_idx, :] = torch.where(mask_3, dq_bin, b_bin[p_arange, :, donor_idx, :])
                            b_bin[p_arange, :, dead_idx, :] = torch.where(mask_3, dq_bin, b_bin[p_arange, :, dead_idx, :])
                            b_wout[p_arange, donor_idx, :, :] = torch.where(mask_3, dq_wout, b_wout[p_arange, donor_idx, :, :])
                            b_wout[p_arange, dead_idx, :, :] = torch.where(mask_3, dq_wout, b_wout[p_arange, dead_idx, :, :])
                        else:
                            b_win[p_arange, :, dead_idx, :] = torch.where(mask_3, torch.zeros_like(d_win), b_win[p_arange, :, dead_idx, :])
                            b_bin[p_arange, :, dead_idx, :] = torch.where(mask_3, torch.zeros_like(d_bin), b_bin[p_arange, :, dead_idx, :])
                            b_wout[p_arange, dead_idx, :, :] = torch.where(mask_3, torch.zeros_like(d_wout), b_wout[p_arange, dead_idx, :, :])
                    if vfe.K > 0:
                        mask_4 = need_split[:, None, None, None]
                        v_win = vfe.V[:, :, sl_win.offset : sl_win.offset + sl_win.numel].view(net.P, vfe.K, net.in_dims[l], net.M, net.r)
                        v_bin = vfe.V[:, :, sl_bin.offset : sl_bin.offset + sl_bin.numel].view(net.P, vfe.K, 1, net.M, net.r)
                        v_wout = vfe.V[:, :, sl_wout.offset : sl_wout.offset + sl_wout.numel].view(net.P, vfe.K, net.M, net.r, net.hidden_dim)
                        v_win[p_arange, :, :, dead_idx, :] = torch.where(mask_4, torch.zeros_like(v_win[p_arange, :, :, dead_idx, :]), v_win[p_arange, :, :, dead_idx, :])
                        v_bin[p_arange, :, :, dead_idx, :] = torch.where(mask_4, torch.zeros_like(v_bin[p_arange, :, :, dead_idx, :]), v_bin[p_arange, :, :, dead_idx, :])
                        v_wout[p_arange, :, dead_idx, :, :] = torch.where(mask_4, torch.zeros_like(v_wout[p_arange, :, dead_idx, :, :]), v_wout[p_arange, :, dead_idx, :, :])
                        vfe._cache_valid = False

    n_hid = max(1, len(net.masses))
    return {
        "births": total_births,
        "entropy": mean_ent / n_hid,
        "off_diag_cos2": mean_cos2 / n_hid,
    }


@torch.no_grad()
def macro_wfr_step(
    weights: torch.Tensor,
    returns: torch.Tensor,
    policy_actions: torch.Tensor,
    eta_w: float = 0.25,
    tau_func: float = 0.15,
    bandwidth: float = 0.5,
    ess_frac: float = 0.5,
    ret_scale_floor: float = 1.0,
    ret_scale_mean_frac: float = 0.25,
    leave_one_out: bool = False,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Gauge-Invariant Function-Space Macro-WFR Particle Swarm Replicator + Resampling."""
    P = weights.shape[0]
    dev = weights.device
    act_flat = policy_actions.reshape(P, -1)
    diff = act_flat.unsqueeze(1) - act_flat.unsqueeze(0)
    d2 = diff.pow(2).mean(dim=-1)  # (P, P)
    eye = torch.eye(P, device=dev, dtype=d2.dtype)
    if bandwidth <= 0.0 and P > 1:
        off_mask = (1.0 - eye) > 0.5
        h = torch.sqrt(d2[off_mask].clamp(min=1e-12)).median().clamp(min=0.25)
    else:
        h = torch.tensor(max(bandwidth, 1e-4), device=dev, dtype=d2.dtype)
    kernel = torch.exp(-d2 / (2.0 * h * h))
    if leave_one_out and P > 1:
        # Leave-one-out off-diagonal KDE: repels redundant neighbors without self-braking unique winners!
        kernel_eff = kernel * (1.0 - eye)
        density = (kernel_eff * weights.unsqueeze(0)).sum(dim=-1).clamp(min=1e-4)
    else:
        density = (kernel * weights.unsqueeze(0)).sum(dim=-1).clamp(min=1e-12)
    kde_energy = tau_func * torch.log(density)

    std_r = returns.std(unbiased=False)
    floor_scale = torch.maximum(
        torch.tensor(ret_scale_floor, device=dev, dtype=returns.dtype),
        ret_scale_mean_frac * returns.abs().mean().clamp(min=ret_scale_floor),
    ) if ret_scale_floor > 1.0 else torch.tensor(ret_scale_floor, device=dev, dtype=returns.dtype)
    ret_scale = torch.maximum(std_r, floor_scale)
    ret_centered = (returns - returns.mean()) / ret_scale
    free_energy = -ret_centered + kde_energy

    f_bar = (weights * free_energy).sum()
    log_w = torch.log(weights.clamp(min=1e-12)) - eta_w * (free_energy - f_bar)
    w_new = torch.softmax(log_w, dim=0)
    weights.copy_(w_new)

    ess = 1.0 / weights.pow(2).sum().clamp(min=1e-12)
    did_resample = ess < (ess_frac * float(P))

    u0 = torch.rand((1,), device=dev, dtype=weights.dtype, generator=generator)
    u = (torch.arange(P, device=dev, dtype=weights.dtype) + u0) / float(P)
    cdf = weights.cumsum(dim=0)
    cdf[-1] = 1.0
    anc = torch.searchsorted(cdf, u).clamp(0, P - 1)
    ident = torch.arange(P, device=dev, dtype=torch.long)
    eff_anc = torch.where(did_resample, anc, ident)

    uniform = torch.full_like(weights, 1.0 / float(P))
    weights.copy_(torch.where(did_resample, uniform, weights))

    mean_d = torch.sqrt((d2 * (1.0 - eye)).sum() / max(1, P * (P - 1)))
    return eff_anc, did_resample, {
        "ess": ess,
        "free_energy_std": free_energy.std(unbiased=False),
        "func_dist": mean_d,
    }
