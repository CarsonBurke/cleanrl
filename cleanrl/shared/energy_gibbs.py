"""Symmetric pairwise action energy with Gibbs sampling and pseudolikelihood scoring.

The CRAM energy (Hoover, Blayney, Whittington 2026, Eq. 1 with one-hot cells)
over the action dimensions, each on a ``bins``-value native grid:

    -E(c|s) = sum_i [b_i(c_i) + s_i . psi_i(c_i)] + sum_{a<b} psi_a(c_a)^T T_ab(s) psi_b(c_b),

with ``b_i`` the discretized Beta energy (the control's ``1 + softplus`` head)
and ``psi`` the bounded base-standardized features of ``energy_sweep``. Unlike
the ordered sweep there, the joint is the symmetric Boltzmann distribution: its
partition function is intractable, but every single-cell conditional
``q_i(c_i | c_-i)`` is an exact softmax (CRAM's local field), so

* acting draws an independent start from the unary energies, then runs
  ``sweeps`` systematic Gibbs scans (``energy_gibbs.c``), and
* learning scores a draw by its per-cell conditionals, the pseudolikelihood
  ``sum_i log q_i(c_i | c_-i)`` (CRAM's training objective, Eq. 5).

Per-cell log-conditionals are returned unsummed so the trainer can form
per-cell ratios. With couplings off, ``q_i`` is the exact marginal and the
pseudolikelihood is the exact log-likelihood.
"""

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cleanrl.shared.energy_sweep import bin_variance, energy_grid, head_size, pair_index
from cleanrl.shared.host_graph import _BUILD_FLAGS, _build_tag

MAX_BINS = 256
MAX_DIMS = 16
_LIBRARY = None


class EnergyGibbs(torch.nn.Module):
    """Device-side definition: full conditionals of stored draws."""

    grid: torch.Tensor
    lower_index: torch.Tensor
    upper_index: torch.Tensor

    def __init__(self, act_dim, bins, unary=True, coupling=True, mode_start=False):
        super().__init__()
        if not 2 <= bins <= MAX_BINS or not 1 <= act_dim <= MAX_DIMS:
            raise ValueError(f"need 2 <= bins <= {MAX_BINS} and 1 <= act_dim <= {MAX_DIMS}")
        self.act_dim, self.bins = act_dim, bins
        self.mode_start = bool(mode_start)
        self.unary, self.coupling = bool(unary), bool(coupling)
        self.bin_variance = bin_variance(bins)
        self.log_bins = float(np.log(bins))
        index = pair_index(act_dim)
        self.register_buffer("grid", torch.as_tensor(energy_grid(bins)), persistent=False)
        # (i, j) for j < i reads pair {j, i} oriented T[l=j][k=i]; (i, j) for
        # j > i reads pair {i, j} = T[l=i][k=j], transposed below.
        self.register_buffer("lower_index", index, persistent=False)
        self.register_buffer("upper_index", index.T.contiguous(), persistent=False)

    def features(self, head):
        """Base logits (B,d,C), base-centered bounded features (B,d,2,C)."""
        d = self.act_dim
        centre, log_u, log_1mu = self.grid
        alpha = F.softplus(head[:, :d]).unsqueeze(-1)
        beta = F.softplus(head[:, d:2 * d]).unsqueeze(-1)
        base = alpha * log_u + beta * log_1mu
        prob = base.softmax(-1)
        mean = (prob * centre).sum(-1, keepdim=True)
        variance = (prob * (centre - mean).square()).sum(-1, keepdim=True) + self.bin_variance
        psi1 = 2.0 * torch.tanh((centre - mean) * (0.5 * variance.rsqrt()))
        psi = torch.stack((psi1, 0.5 * psi1.square()), dim=2)
        psi = psi - (prob.unsqueeze(2) * psi).sum(-1, keepdim=True)
        return base, psi

    def fields(self, head, psi, bins):
        """Unary (B,d,2) and pair (B,d,2) fields on each cell given all the others."""
        batch, d = head.shape[0], self.act_dim
        zero = head.new_zeros(batch, d, 2)
        unary = head[:, 2 * d:4 * d].view(batch, d, 2) if self.unary else zero
        if not self.coupling or d == 1:
            return unary, zero
        chosen = psi.gather(-1, bins.view(batch, d, 1, 1).expand(batch, d, 2, 1)).squeeze(-1)
        pairs = torch.cat((head.new_zeros(batch, 1, 2, 2), head[:, 4 * d:].view(batch, -1, 2, 2)), dim=1)
        # tables[b, i, j, l, k]: weight from cell j's feature l onto cell i's feature k.
        tables = pairs[:, self.lower_index] + pairs[:, self.upper_index].transpose(-1, -2)
        return unary, torch.einsum("bijlk,bjl->bik", tables, chosen)

    def conditional_logits(self, head, bins):
        base, psi = self.features(head)
        unary, pairwise = self.fields(head, psi, bins)
        return base + ((unary + pairwise).unsqueeze(-1) * psi).sum(2)

    def cell_log_prob_entropy(self, head, bins):
        """Per-cell native log densities log q_i(c_i|c_-i) + log C (B,d), and their entropies (B,d)."""
        log_q = self.conditional_logits(head, bins).log_softmax(-1)
        log_prob = log_q.gather(-1, bins.unsqueeze(-1)).squeeze(-1)
        entropy = -(log_q.exp() * log_q).sum(-1)
        return log_prob + self.log_bins, entropy - self.log_bins

    def trajectory_log_prob_entropy(self, head, trajectory):
        """Exact native log density of a whole Gibbs trajectory (B,), and per-draw entropies.

        ``trajectory`` is (B, K+1, d): the start draws cells independently from
        their unary energies; sweep k redraws cell i given the cells before it
        at sweep k and the cells after it at sweep k-1. Every draw is an exact
        softmax, so the trajectory, treated as the action, has an exact
        likelihood. Returns the sum over all (K+1)d draws (each with its
        native bin shift) and the summed final-sweep conditional entropies.
        """
        batch, steps, d = trajectory.shape
        base, psi = self.features(head)
        unary = head[:, 2 * d:4 * d].view(batch, d, 2) if self.unary else head.new_zeros(batch, d, 2)
        start = (base + (unary.unsqueeze(-1) * psi).sum(2)).log_softmax(-1)
        # A mode start is deterministic given the state: it carries no score.
        total = start.gather(-1, trajectory[:, 0].unsqueeze(-1)).squeeze(-1).sum(-1)
        if self.mode_start:
            total = torch.zeros_like(total)
        entropy = -(start.exp() * start).sum((-1, -2))
        if steps > 1:
            pairs = torch.cat((head.new_zeros(batch, 1, 2, 2), head[:, 4 * d:].view(batch, -1, 2, 2)), dim=1)
            lower = pairs[:, self.lower_index]
            upper = pairs[:, self.upper_index].transpose(-1, -2)
            if not self.coupling:
                lower, upper = torch.zeros_like(lower), torch.zeros_like(upper)
            psi_all = psi.unsqueeze(1).expand(batch, steps, d, 2, self.bins)
            chosen = psi_all.gather(-1, trajectory.view(batch, steps, d, 1, 1).expand(batch, steps, d, 2, 1)).squeeze(-1)
            # Sweep k: earlier cells (lower tables) at sweep k, later cells at k-1.
            field = (torch.einsum("bijlk,bsjl->bsik", lower, chosen[:, 1:])
                     + torch.einsum("bijlk,bsjl->bsik", upper, chosen[:, :-1]))
            logits = base.unsqueeze(1) + ((unary.unsqueeze(1) + field).unsqueeze(-1) * psi.unsqueeze(1)).sum(3)
            log_q = logits.log_softmax(-1)
            total = total + log_q.gather(-1, trajectory[:, 1:].unsqueeze(-1)).squeeze(-1).sum((-1, -2))
            entropy = -(log_q[:, -1].exp() * log_q[:, -1]).sum((-1, -2))
        scored = steps - 1 if self.mode_start else steps
        return total + scored * d * self.log_bins, entropy - d * self.log_bins

    def energy(self, head, bins):
        """Negative energy -E(c|s) of each draw (B,), up to a state-dependent constant."""
        base, psi = self.features(head)
        index = bins.unsqueeze(-1)
        unary_logits = base.gather(-1, index).squeeze(-1)
        chosen = psi.gather(-1, bins.view(*bins.shape, 1, 1).expand(*bins.shape, 2, 1)).squeeze(-1)
        unary, pairwise = self.fields(head, psi, bins)
        # Each pair appears in both cells' fields; halve to count it once.
        return (unary_logits + (unary * chosen).sum(-1) + 0.5 * (pairwise * chosen).sum(-1)).sum(-1)

    @torch.no_grad()
    def diagnostics(self, head, bins):
        """Pair-field and shape effects on each conditional, and noise width vs the base."""
        base, psi = self.features(head)
        unary, pairwise = self.fields(head, psi, bins)

        def logits(eta):
            return (base + (eta.unsqueeze(-1) * psi).sum(2)).log_softmax(-1)

        full, uncoupled, plain = logits(unary + pairwise), logits(unary), base.log_softmax(-1)
        centre = self.grid[0]

        def moments(log_q):
            q = log_q.exp()
            mean = (q * centre).sum(-1)
            return mean, (q * (centre - mean.unsqueeze(-1)).square()).sum(-1) + self.bin_variance

        base_mean, base_var = moments(plain)
        full_mean, full_var = moments(full)
        return {
            "energy/coupling_kl": (full.exp() * (full - uncoupled)).sum(-1).sum(-1).mean(),
            "energy/shape_kl": (uncoupled.exp() * (uncoupled - plain)).sum(-1).sum(-1).mean(),
            "energy/marginal_width_ratio": ((full_var + (full_mean - base_mean).square()) / base_var).mean(),
            "energy/conditional_width_ratio": (full_var / base_var).mean(),
            "energy/pair_field_rms": pairwise.square().mean().sqrt(),
            "energy/unary_field_rms": unary.square().mean().sqrt(),
            "energy/base_std_bins": (base_var.sqrt() * self.bins).mean(),
            "energy/base_std_bins_min": (base_var.sqrt() * self.bins).min(),
        }


def _library():
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    source = Path(__file__).with_name("energy_gibbs.c")
    fingerprint = hashlib.sha256(
        source.read_bytes() + "\x00".join(_BUILD_FLAGS).encode() + _build_tag().encode()
    ).hexdigest()[:20]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    directory = cache / "cleanrl" / "energy-gibbs" / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "energy_gibbs.so"
    if not output.exists():
        fd, temporary = tempfile.mkstemp(suffix=".so", dir=directory)
        os.close(fd)
        try:
            subprocess.run(["cc", *_BUILD_FLAGS, str(source), "-o", temporary, "-lm"],
                           check=True, capture_output=True, text=True)
            os.replace(temporary, output)
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(f"Unable to build the energy Gibbs kernel: "
                               f"{getattr(error, 'stderr', error)}") from error
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    lib = ctypes.CDLL(str(output))
    lib.cleanrl_energy_gibbs_sample.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 9 + [ctypes.c_float]
    lib.cleanrl_energy_gibbs_sample.restype = None
    _LIBRARY = lib
    return lib


class EnergyGibbsSampler:
    """``(head, rng) -> (trajectory, action)`` on the host; both are permanent buffers.

    ``trajectory`` is ``(num_envs, sweeps + 1, act_dim)`` float32 cell values after
    the start and after each sweep; the action is taken from the last.

    ``changed`` accumulates the number of cells the final sweep changed; read
    and reset it at logging time.
    """

    def __init__(self, num_envs, act_dim, low, high, bins, sweeps, unary=True, coupling=True, jitter=True,
                 mode_start=False):
        if not 2 <= bins <= MAX_BINS or not 1 <= act_dim <= MAX_DIMS or sweeps < 0:
            raise ValueError(f"need 2 <= bins <= {MAX_BINS}, 1 <= act_dim <= {MAX_DIMS}, sweeps >= 0")
        self.lib = _library()
        self.num_envs, self.act_dim, self.bins, self.sweeps = num_envs, act_dim, bins, sweeps
        self.flags = (int(bool(unary)), int(bool(coupling)), int(bool(jitter)), int(bool(mode_start)))
        self.stride = head_size(act_dim)
        self.grid = np.ascontiguousarray(energy_grid(bins))
        self.low = np.ascontiguousarray(np.asarray(low, dtype=np.float32).reshape(-1))
        self.span = np.ascontiguousarray(np.asarray(high, dtype=np.float32).reshape(-1) - self.low)
        self.uniforms = np.empty((num_envs, (sweeps + 2) * act_dim), dtype=np.float32)
        self.trajectory = np.empty((num_envs, sweeps + 1, act_dim), dtype=np.float32)
        self.actions = np.empty((num_envs, act_dim), dtype=np.float32)
        self.changed = np.zeros(1, dtype=np.float32)
        self.variance = bin_variance(bins)

    def __call__(self, head, rng):
        if head.shape != (self.num_envs, self.stride) or head.dtype != np.float32 or not head.flags.c_contiguous:
            raise ValueError(f"head must be C-contiguous float32 {(self.num_envs, self.stride)}")
        rng.random(dtype=np.float32, out=self.uniforms)
        self.lib.cleanrl_energy_gibbs_sample(
            head.ctypes.data, self.uniforms.ctypes.data, self.grid.ctypes.data,
            self.low.ctypes.data, self.span.ctypes.data, self.trajectory.ctypes.data,
            self.actions.ctypes.data, self.changed.ctypes.data, self.num_envs, self.act_dim,
            self.stride, self.bins, self.sweeps, *self.flags, self.variance,
        )
        return self.trajectory, self.actions
