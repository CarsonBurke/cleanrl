"""Coupled Beta chain: the continuous one-sweep limit of the CRAM action energy.

The best energy-Gibbs v2 arm (mode start, one sweep, exact trajectory
likelihood) draws every action cell exactly once from its conditional given
the cells already redrawn, with the rest still at a deterministic start: an
exact autoregressive policy. This module is that policy without the grid. Each
cell is a Beta whose mode and concentration are the control's base Beta,
shifted by bounded standardized deviations of the earlier cells:

    psi_j      = 2 tanh((u_j - mean_j) / (2 sd_j))          (base Beta of cell j)
    logit m_i' = logit m_i + g_i sd_logit_i,       g_i = sum_{j<i} G_ij(s) psi_j
    nu_i'      = nu_i exp(2 tanh(k_i / 2)),        k_i = sum_{j<i} K_ij(s) psi_j
    alpha_i'   = 1 + m_i' nu_i',  beta_i' = 1 + (1 - m_i') nu_i'

``m`` and ``nu`` are the base mode and excess concentration (``alpha, beta =
1 + softplus(h)``, ``m = (alpha - 1) / nu``, ``nu = alpha + beta - 2``).
``sd_logit = sqrt(trigamma(alpha) + trigamma(beta))`` is the exact standard
deviation of ``logit u`` under the base Beta, so ``g`` is in base sds of cell
i: it matches the delta method ``sd / (m (1 - m))`` for narrow Betas and stays
bounded (<= ~1.8) for cells pinned at a bound, where the delta method blows up.
``k`` is a log-precision change, bounded so a conditional's precision stays
within e^{+-2} of the base (a Gaussian's conditional/marginal precision ratio is
1 / (1 - rho^2)); both are scale-free as the policy narrows.
Since ``psi`` is centered, a coupling moves the conditional, not the marginal,
at first order. With ``G = K = 0`` every conditional is the base Beta exactly.

The log-likelihood is the exact sum of the d conditional Beta log-densities,
so PPO keeps one joint ratio. ``BetaChainSampler`` draws on the host from the
same formulas (``beta_chain.c``).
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
from torch.distributions import Beta, kl_divergence

from cleanrl.shared.host_graph import _BUILD_FLAGS, _build_tag

MAX_DIMS = 64
_LIBRARY = None


def pair_count(act_dim):
    return act_dim * (act_dim - 1) // 2


def head_size(act_dim):
    return 2 * act_dim + 2 * pair_count(act_dim)


class BetaChain(torch.nn.Module):
    """Device definition: conditional concentrations, log-likelihood and diagnostics."""

    rows: torch.Tensor
    cols: torch.Tensor

    def __init__(self, act_dim, mode_coupling=True, precision_coupling=True):
        super().__init__()
        if not 1 <= act_dim <= MAX_DIMS:
            raise ValueError(f"need 1 <= act_dim <= {MAX_DIMS}")
        self.act_dim = act_dim
        self.mode_coupling, self.precision_coupling = mode_coupling, precision_coupling
        rows, cols = torch.tril_indices(act_dim, act_dim, -1)  # row-major: index i(i-1)/2 + j
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)

    def base(self, head):
        d = self.act_dim
        return F.softplus(head[:, :d]), F.softplus(head[:, d:2 * d])

    def features(self, head, native):
        """Bounded standardized deviation of each cell under its base Beta."""
        sa, sb = self.base(head)
        alpha, beta = 1 + sa, 1 + sb
        total = alpha + beta
        sd = (alpha * beta / (total * total * (total + 1))).sqrt()
        return 2 * torch.tanh((native - alpha / total) / (2 * sd)), sa, sb, sd

    def _lower(self, coefficients):
        matrix = coefficients.new_zeros(coefficients.shape[0], self.act_dim, self.act_dim)
        matrix[:, self.rows, self.cols] = coefficients
        return matrix

    def shifts(self, head, native):
        """``(g, k, psi)``: mode shift (base sds) and log-precision shift of each conditional."""
        d, p = self.act_dim, pair_count(self.act_dim)
        psi, sa, sb, sd = self.features(head, native)
        zero = torch.zeros_like(psi)
        g = (self._lower(head[:, 2 * d:2 * d + p]) @ psi.unsqueeze(-1)).squeeze(-1) if self.mode_coupling else zero
        k = (self._lower(head[:, 2 * d + p:2 * d + 2 * p]) @ psi.unsqueeze(-1)).squeeze(-1) \
            if self.precision_coupling else zero
        return g, k, psi, sa, sb, sd

    def conditionals(self, head, native):
        """``(alpha', beta')`` of every cell given the earlier cells of ``native``."""
        g, k, _, sa, sb, sd = self.shifts(head, native)
        nu = sa + sb
        sd_logit = (torch.polygamma(1, 1 + sa) + torch.polygamma(1, 1 + sb)).sqrt()
        logit = sa.log() - sb.log() + g * sd_logit
        nu_c = nu * (2 * torch.tanh(k / 2)).exp()
        return 1 + torch.sigmoid(logit) * nu_c, 1 + torch.sigmoid(-logit) * nu_c

    def log_prob_entropy(self, head, native):
        """Exact joint log-density of ``native`` (B,) and the chain-rule entropy estimate (B,)."""
        distribution = Beta(*self.conditionals(head, native), validate_args=False)
        return distribution.log_prob(native).sum(-1), distribution.entropy().sum(-1)

    @torch.no_grad()
    def diagnostics(self, head, native):
        g, k, _, sa, sb, _ = self.shifts(head, native)
        conditional = Beta(*self.conditionals(head, native), validate_args=False)
        base = Beta(1 + sa, 1 + sb, validate_args=False)
        return {
            "chain/coupling_kl": kl_divergence(conditional, base).sum(-1).mean(),
            "chain/mode_shift_rms": g.square().mean().sqrt(),
            "chain/log_precision_shift_rms": (2 * torch.tanh(k / 2)).square().mean().sqrt(),
            "chain/width_ratio": (conditional.variance / base.variance).sqrt().mean(),
            "chain/base_concentration": (2 + sa + sb).mean(),
        }


def _library():
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    source = Path(__file__).with_name("beta_chain.c")
    flags = (*_BUILD_FLAGS, "-lm")
    fingerprint = hashlib.sha256(
        source.read_bytes() + "\x00".join(flags).encode() + _build_tag().encode()
    ).hexdigest()[:20]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    directory = cache / "cleanrl" / "beta-chain" / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "beta_chain.so"
    if not output.exists():
        fd, temporary = tempfile.mkstemp(suffix=".so", dir=directory)
        os.close(fd)
        try:
            subprocess.run(["cc", *_BUILD_FLAGS, str(source), "-o", temporary, "-lm"],
                           check=True, capture_output=True, text=True)
            os.replace(temporary, output)
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(f"Unable to build the Beta chain kernel: "
                               f"{getattr(error, 'stderr', error)}") from error
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    lib = ctypes.CDLL(str(output))
    lib.cleanrl_beta_chain_seed.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.cleanrl_beta_chain_seed.restype = None
    lib.cleanrl_beta_chain_sample.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_float]
    lib.cleanrl_beta_chain_sample.restype = None
    _LIBRARY = lib
    return lib


class BetaChainSampler:
    """``head -> (native, action)`` on the host; both are permanent buffers.

    Owns its random stream (xoshiro256++ seeded from ``seed``), because the
    sequential conditionals need gamma draws with data-dependent rejection.
    ``concentrations`` holds the ``(alpha', beta')`` of the last call.
    """

    def __init__(self, num_envs, act_dim, low, high, seed, mode_coupling=True, precision_coupling=True,
                 epsilon=1e-6):
        if not 1 <= act_dim <= MAX_DIMS:
            raise ValueError(f"need 1 <= act_dim <= {MAX_DIMS}")
        self.lib = _library()
        self.num_envs, self.act_dim, self.stride = num_envs, act_dim, head_size(act_dim)
        self.flags = (int(bool(mode_coupling)), int(bool(precision_coupling)))
        self.epsilon = float(epsilon)
        self.low = np.ascontiguousarray(np.asarray(low, dtype=np.float32).reshape(-1))
        self.span = np.ascontiguousarray(np.asarray(high, dtype=np.float32).reshape(-1) - self.low)
        self.state = np.zeros(4, dtype=np.uint64)
        self.lib.cleanrl_beta_chain_seed(self.state.ctypes.data, int(seed) & (2 ** 64 - 1))
        self.native = np.empty((num_envs, act_dim), dtype=np.float32)
        self.actions = np.empty((num_envs, act_dim), dtype=np.float32)
        self.concentrations = np.empty((num_envs, act_dim, 2), dtype=np.float32)

    def __call__(self, head):
        if head.shape != (self.num_envs, self.stride) or head.dtype != np.float32 or not head.flags.c_contiguous:
            raise ValueError(f"head must be C-contiguous float32 {(self.num_envs, self.stride)}")
        self.lib.cleanrl_beta_chain_sample(
            head.ctypes.data, self.state.ctypes.data, self.low.ctypes.data, self.span.ctypes.data,
            self.native.ctypes.data, self.actions.ctypes.data, self.concentrations.ctypes.data,
            self.num_envs, self.act_dim, self.stride, *self.flags, self.epsilon,
        )
        return self.native, self.actions
