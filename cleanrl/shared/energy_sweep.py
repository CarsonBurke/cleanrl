"""Ordered pairwise-energy action distribution ("energy sweep").

A CRAM-style energy over the action dimensions ("cells"), each taking one of
``bins`` candidate values on the native ``[0, 1]`` grid. Dimension ``i`` is drawn
from its exact Boltzmann conditional given the dimensions already drawn,

    log q_i(c | c_<i, s) = b_i(c) + eta_i . psi_i(c) - log Z_i,
    eta_i = s_i + sum_{j<i} M_ij^T psi_j(c_j),

which is one ordered masked-Gibbs sweep: cells not yet drawn contribute no
field. Because every conditional is normalized, the joint log-probability is
exact, which PPO's ratio needs; the cost is O(d * bins) per draw, not the
O(bins^d) partition function of the symmetric energy.

* ``b_i`` is a discretized Beta energy, ``(alpha-1) log u + (beta-1) log(1-u)``
  with ``alpha-1, beta-1 = softplus(head)`` -- the control's Beta head.
* ``psi_i`` are bounded, base-centered features of the base-standardized
  coordinate ``z = (u - mean_i) / std_i``: ``psi1 = 2 tanh(z/2)``,
  ``psi2 = psi1^2 / 2``, each minus its mean under ``softmax(b_i)``. Couplings
  measured in these units mean the same thing however narrow the policy is,
  so ``M`` stays O(1) where a raw-coordinate coupling would have to grow as
  1/(sigma_i sigma_j).
* ``s_i`` (unary shape) and ``M_ij`` (2x2 pair cost tables) can each be
  switched off; with both off this is the discretized control Beta.

Within a bin the action is uniform, so the continuous density is
``prod_i q_i(c_i) * bins`` in native units. The host kernel
``energy_sweep.c`` draws from the same conditionals; the torch functions here
define the model and score stored draws in one teacher-forced pass.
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

from cleanrl.shared.host_graph import _BUILD_FLAGS, _build_tag

MAX_BINS = 256
MAX_DIMS = 64
_LIBRARY = None


def pair_count(act_dim):
    return act_dim * (act_dim - 1) // 2


def head_size(act_dim):
    """Beta logits (2d), unary shape (2d), pair tables (4 per ordered pair)."""
    return 4 * act_dim + 4 * pair_count(act_dim)


def energy_grid(bins):
    """(3, bins) float32: bin centres, log u, log(1-u); shared by host and device."""
    centre = (np.arange(bins, dtype=np.float64) + 0.5) / bins
    return np.stack((centre, np.log(centre), np.log1p(-centre))).astype(np.float32)


def bin_variance(bins):
    """Variance of the uniform in-bin jitter, in native units."""
    return float(np.float32(1.0 / (12.0 * bins * bins)))


def pair_index(act_dim):
    """(d, d) gather map into ``cat(zero, pairs)``: entry (i, j) is pair i(i-1)/2+j+1 for j<i."""
    index = torch.zeros(act_dim, act_dim, dtype=torch.long)
    for i in range(1, act_dim):
        for j in range(i):
            index[i, j] = i * (i - 1) // 2 + j + 1
    return index


class EnergySweep(torch.nn.Module):
    """Device-side definition: conditional logits of stored (teacher-forced) draws."""

    grid: torch.Tensor
    pair_index: torch.Tensor

    def __init__(self, act_dim, bins, unary=True, coupling=True):
        super().__init__()
        if not 2 <= bins <= MAX_BINS or not 1 <= act_dim <= MAX_DIMS:
            raise ValueError(f"need 2 <= bins <= {MAX_BINS} and 1 <= act_dim <= {MAX_DIMS}")
        self.act_dim, self.bins = act_dim, bins
        self.unary, self.coupling = bool(unary), bool(coupling)
        self.bin_variance = bin_variance(bins)
        self.log_bins = float(np.log(bins))
        self.register_buffer("grid", torch.as_tensor(energy_grid(bins)), persistent=False)
        self.register_buffer("pair_index", pair_index(act_dim), persistent=False)

    def features(self, head):
        """Base logits (B,d,C), centered features (B,d,2,C)."""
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
        """Unary (B,d,2) and pairwise (B,d,2) natural-parameter shifts."""
        batch, d = head.shape[0], self.act_dim
        zero = head.new_zeros(batch, d, 2)
        unary = head[:, 2 * d:4 * d].view(batch, d, 2) if self.unary else zero
        if not self.coupling or d == 1:
            return unary, zero
        chosen = psi.gather(-1, bins.view(batch, d, 1, 1).expand(batch, d, 2, 1)).squeeze(-1)
        pairs = head[:, 4 * d:].view(batch, -1, 2, 2)
        tables = torch.cat((pairs.new_zeros(batch, 1, 2, 2), pairs), dim=1)[:, self.pair_index]
        return unary, torch.einsum("bijlk,bjl->bik", tables, chosen)

    def conditional_logits(self, head, bins):
        base, psi = self.features(head)
        unary, pairwise = self.fields(head, psi, bins)
        return base + ((unary + pairwise).unsqueeze(-1) * psi).sum(2)

    def log_prob_entropy(self, head, bins):
        """Native-unit log density of the draws, and the sum of conditional entropies.

        The summed conditional entropy at a draw from the policy is an unbiased
        estimate of the joint entropy (chain rule).
        """
        log_q = self.conditional_logits(head, bins).log_softmax(-1)
        log_prob = log_q.gather(-1, bins.unsqueeze(-1)).squeeze(-1).sum(-1)
        entropy = -(log_q.exp() * log_q).sum((-1, -2))
        shift = self.act_dim * self.log_bins
        return log_prob + shift, entropy - shift

    @torch.no_grad()
    def diagnostics(self, head, bins):
        """How far the pair field and the unary shape move each conditional (nats)."""
        base, psi = self.features(head)
        unary, pairwise = self.fields(head, psi, bins)

        def logits(eta):
            return (base + (eta.unsqueeze(-1) * psi).sum(2)).log_softmax(-1)

        full, uncoupled, plain = logits(unary + pairwise), logits(unary), base.log_softmax(-1)
        coupling_kl = (full.exp() * (full - uncoupled)).sum(-1)
        shape_kl = (uncoupled.exp() * (uncoupled - plain)).sum(-1)
        # Law of total variance over draws: E[var_q] + E[(mean_q - mean_base)^2],
        # relative to the base variance. >1 means the energy widens the noise
        # rather than only redirecting it; separates coordination from width.
        centre = self.grid[0]

        def moments(log_q):
            q = log_q.exp()
            mean = (q * centre).sum(-1)
            return mean, (q * (centre - mean.unsqueeze(-1)).square()).sum(-1) + self.bin_variance

        base_mean, base_var = moments(plain)
        full_mean, full_var = moments(full)
        width_ratio = (full_var + (full_mean - base_mean).square()) / base_var
        return {
            "energy/marginal_width_ratio": width_ratio.mean(),
            "energy/conditional_width_ratio": (full_var / base_var).mean(),
            "energy/coupling_kl": coupling_kl.sum(-1).mean(),
            "energy/coupling_kl_max_dim": coupling_kl.mean(0).max(),
            "energy/shape_kl": shape_kl.sum(-1).mean(),
            "energy/pair_field_rms": pairwise.square().mean().sqrt(),
            "energy/unary_field_rms": unary.square().mean().sqrt(),
            "energy/modes_per_dim": _mode_count(full).mean(),
        }


def _mode_count(log_q, mass=0.02):
    """Local maxima of each conditional carrying at least ``mass`` of probability."""
    q = log_q.exp()
    left = F.pad(q[..., :-1], (1, 0), value=-1.0)
    right = F.pad(q[..., 1:], (0, 1), value=-1.0)
    return ((q > left) & (q >= right) & (q > mass)).float().sum(-1)


def _library():
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    source = Path(__file__).with_name("energy_sweep.c")
    flags = (*_BUILD_FLAGS, "-lm")
    fingerprint = hashlib.sha256(
        source.read_bytes() + "\x00".join(flags).encode() + _build_tag().encode()
    ).hexdigest()[:20]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    directory = cache / "cleanrl" / "energy-sweep" / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "energy_sweep.so"
    if not output.exists():
        fd, temporary = tempfile.mkstemp(suffix=".so", dir=directory)
        os.close(fd)
        try:
            subprocess.run(["cc", *_BUILD_FLAGS, str(source), "-o", temporary, "-lm"],
                           check=True, capture_output=True, text=True)
            os.replace(temporary, output)
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(f"Unable to build the energy sweep kernel: "
                               f"{getattr(error, 'stderr', error)}") from error
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    lib = ctypes.CDLL(str(output))
    lib.cleanrl_energy_sweep_sample.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6 + [ctypes.c_float]
    lib.cleanrl_energy_sweep_sample.restype = None
    _LIBRARY = lib
    return lib


class EnergySweepSampler:
    """``(head, rng) -> (bins, action)`` on the host; both outputs are permanent buffers.

    ``head`` is a C-contiguous float32 ``(num_envs, head_size)`` array (the host
    actor mirror's output). The next call overwrites both returned arrays.
    """

    def __init__(self, num_envs, act_dim, low, high, bins, unary=True, coupling=True):
        if not 2 <= bins <= MAX_BINS or not 1 <= act_dim <= MAX_DIMS:
            raise ValueError(f"need 2 <= bins <= {MAX_BINS} and 1 <= act_dim <= {MAX_DIMS}")
        self.lib = _library()
        self.num_envs, self.act_dim, self.bins = num_envs, act_dim, bins
        self.flags = (int(bool(unary)), int(bool(coupling)))
        self.stride = head_size(act_dim)
        self.grid = np.ascontiguousarray(energy_grid(bins))
        self.low = np.ascontiguousarray(np.asarray(low, dtype=np.float32).reshape(-1))
        self.span = np.ascontiguousarray(np.asarray(high, dtype=np.float32).reshape(-1) - self.low)
        self.uniforms = np.empty((num_envs, act_dim, 2), dtype=np.float32)
        self.bins_out = np.empty((num_envs, act_dim), dtype=np.float32)
        self.actions = np.empty((num_envs, act_dim), dtype=np.float32)
        self.variance = bin_variance(bins)

    def __call__(self, head, rng):
        if head.shape != (self.num_envs, self.stride) or head.dtype != np.float32 or not head.flags.c_contiguous:
            raise ValueError(f"head must be C-contiguous float32 {(self.num_envs, self.stride)}")
        rng.random(dtype=np.float32, out=self.uniforms)
        self.lib.cleanrl_energy_sweep_sample(
            head.ctypes.data, self.uniforms.ctypes.data, self.grid.ctypes.data,
            self.low.ctypes.data, self.span.ctypes.data, self.bins_out.ctypes.data,
            self.actions.ctypes.data, self.num_envs, self.act_dim, self.stride, self.bins,
            *self.flags, self.variance,
        )
        return self.bins_out, self.actions
