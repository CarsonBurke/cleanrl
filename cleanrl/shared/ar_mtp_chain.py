"""Autoregressive MTP-style Beta chain: joints as tokens over a recurrent latent stream.

The factorized Beta policy draws every joint's noise independently. Here joint
i is drawn after joints 0..i-1, from a Beta whose mode and concentration are the
control's base Beta, shifted by a readout of a latent stream that has consumed
the earlier joints' innovations (DeepSeek-V3 MTP: each step joins the previous
step's hidden state with the embedding of the token actually emitted):

    x_0 = 8 h                                   (h: actor trunk's unit latent)
    t_i = (psi_i, psi_i^2),  psi_i = 2 tanh((u_i - mean_i') / (2 sd_i'))
    c_{i+1} = c_i + Wd^T (silu(Wg^T x_i + P_i + T_i t_i) * (U_i t_i))
    x_{i+1} = 8 (h + c_{i+1}) / |h + c_{i+1}|
    g_i, k_i = gain_i * R_i (x_i - x_0)
    logit m_i' = logit m_i + g_i sd_logit_i,    nu_i' = nu_i exp(2 tanh(k_i / 2))

``psi_i`` is the innovation of joint i under its own conditional, so the stream
reads noise, not actions, and is scale-free as the policy narrows. The update
is a GLU whose value path is linear in the token (no noise, no change) and
whose gate reads the latent and the token, so the response to a joint's noise
is nonlinear in both state and the noise history. ``g`` (in base sds of
``logit u``) and ``k`` (log-precision, bounded to e^{+-2}) follow
``beta_chain``. The readout reads ``x_i - x_0``, so ``gain = 0`` is exactly the
factorized control.

``ValueChain`` is the critic-side counterpart: the same stream over the
critic's latent, fed the native actions, reading ``delta_k(s, a_<k)``, a
regression of the GAE advantage on the first k joints. ``A - delta_i`` is an
unbiased per-joint advantage for joint i (the baseline depends only on
``s, a_<i``, which joint i's conditional is drawn after), and removes the
earlier joints' share of the advantage, the dominant zero-mean noise in the
second-order (A psi_i psi_j) signal that trains the coupling.
"""

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, kl_divergence

from cleanrl.shared.host_graph import _BUILD_FLAGS, _build_tag

MAX_WIDTH = 256
_LIBRARY = None


class LatentChain(nn.Module):
    """The recurrent token stream; parameters are stored in the host kernel's layout."""

    def __init__(self, act_dim, width, chain_width, down_std=0.01):
        super().__init__()
        if act_dim < 2 or max(width, chain_width) > MAX_WIDTH:
            raise ValueError(f"need act_dim >= 2 and widths <= {MAX_WIDTH}")
        L, W, H = act_dim - 1, width, chain_width
        self.act_dim, self.width, self.chain_width = act_dim, W, H
        gate = torch.empty(H, W)
        nn.init.orthogonal_(gate)
        # x has norm 8, so orthonormal rows give O(1) gate preactivations at W = H = 64.
        self.gate_t = nn.Parameter(gate.T.contiguous())
        self.gate_pos = nn.Parameter(torch.zeros(L, H))
        self.gate_tok = nn.Parameter(torch.randn(L, 2, H))
        self.up_tok = nn.Parameter(torch.randn(L, 2, H))
        self.down_t = nn.Parameter(down_std * torch.randn(H, W))

    def advance(self, h, x, c, i, token):
        """One step: join the stream with joint i's token; returns the next ``(x, c)``."""
        gate = x @ self.gate_t + self.gate_pos[i] + token @ self.gate_tok[i]
        c = c + (F.silu(gate) * (token @ self.up_tok[i])) @ self.down_t
        return 8.0 * F.normalize(h + c, dim=-1), c

    def packed(self):
        return [self.gate_t, self.gate_pos, self.gate_tok, self.up_tok, self.down_t]


class ARMTPChain(LatentChain):
    """Actor chain: conditional Betas, exact log-likelihood and diagnostics."""

    def __init__(self, act_dim, width=64, chain_width=64):
        super().__init__(act_dim, width, chain_width)
        L = act_dim - 1
        # |x_i - x_0| ~ 2.4 at init, so R (x_i - x_0) is O(1); gain = 0 keeps the control exact.
        self.readout = nn.Parameter(0.4 * torch.randn(L, 2, width))
        self.gain = nn.Parameter(torch.zeros(L, 2))

    def packed(self):
        return super().packed() + [self.readout, self.gain]

    @staticmethod
    def conditional(sa, sb, g, k):
        sd_logit = (torch.polygamma(1, 1 + sa) + torch.polygamma(1, 1 + sb)).sqrt()
        logit = sa.log() - sb.log() + g * sd_logit
        nu = (sa + sb) * (2 * torch.tanh(k / 2)).exp()
        return 1 + torch.sigmoid(logit) * nu, 1 + torch.sigmoid(-logit) * nu

    def forward(self, hidden, logits, native):
        """Teacher-forced conditionals ``(alpha', beta', g, k)``, each (B, d)."""
        d = self.act_dim
        sa, sb = F.softplus(logits[:, :d]), F.softplus(logits[:, d:])
        x0 = 8.0 * hidden
        x, c = x0, torch.zeros_like(hidden)
        zero = sa.new_zeros(sa.shape[0])
        alphas, betas, gs, ks = [], [], [], []
        for i in range(d):
            if i:
                gk = ((x - x0) @ self.readout[i - 1].T) * self.gain[i - 1]
                g, k = gk.unbind(-1)
            else:
                g = k = zero
            alpha, beta = self.conditional(sa[:, i], sb[:, i], g, k)
            alphas.append(alpha), betas.append(beta), gs.append(g), ks.append(k)
            if i < d - 1:
                total = alpha + beta
                sd = (alpha * beta / (total * total * (total + 1))).sqrt()
                psi = 2 * torch.tanh((native[:, i] - alpha / total) / (2 * sd))
                x, c = self.advance(hidden, x, c, i, torch.stack((psi, psi * psi), -1))
        return torch.stack(alphas, -1), torch.stack(betas, -1), torch.stack(gs, -1), torch.stack(ks, -1)

    def log_probs(self, hidden, logits, native):
        """Per-joint conditional log-densities (B, d) and the chain-rule entropy estimate (B,)."""
        alpha, beta, _, _ = self(hidden, logits, native)
        distribution = Beta(alpha, beta, validate_args=False)
        return distribution.log_prob(native), distribution.entropy().sum(-1)

    @torch.no_grad()
    def diagnostics(self, hidden, logits, native):
        d = self.act_dim
        alpha, beta, g, k = self(hidden, logits, native)
        conditional = Beta(alpha, beta, validate_args=False)
        base = Beta(1 + F.softplus(logits[:, :d]), 1 + F.softplus(logits[:, d:]), validate_args=False)
        return {
            "chain/coupling_kl": kl_divergence(conditional, base).sum(-1).mean(),
            "chain/mode_shift_rms": g[:, 1:].square().mean().sqrt(),
            "chain/log_precision_shift_rms": (2 * torch.tanh(k[:, 1:] / 2)).square().mean().sqrt(),
            "chain/width_ratio": (conditional.variance / base.variance).sqrt().mean(),
            "chain/base_concentration": base.concentration1.add(base.concentration0).mean(),
            "chain/gain_abs_mean": self.gain.abs().mean(),
        }


class ValueChain(LatentChain):
    """Critic chain: ``delta_k(s, a_<k)`` for k = 1..d-1, the advantage explained by the first k joints."""

    def __init__(self, act_dim, width=64, chain_width=64):
        super().__init__(act_dim, width, chain_width)
        self.readout = nn.Parameter(torch.zeros(act_dim - 1, width))

    def forward(self, hidden, native):
        token_all = 2.0 * native - 1.0
        x0 = 8.0 * hidden
        x, c = x0, torch.zeros_like(hidden)
        deltas = []
        for i in range(self.act_dim - 1):
            token = token_all[:, i]
            x, c = self.advance(hidden, x, c, i, torch.stack((token, token * token), -1))
            deltas.append((x - x0) @ self.readout[i])
        return torch.stack(deltas, -1)


def _library():
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    source = Path(__file__).with_name("ar_mtp_chain.c")
    flags = (*_BUILD_FLAGS, "-lm")
    fingerprint = hashlib.sha256(
        source.read_bytes() + "\x00".join(flags).encode() + _build_tag().encode()
    ).hexdigest()[:20]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    directory = cache / "cleanrl" / "ar-mtp-chain" / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "ar_mtp_chain.so"
    if not output.exists():
        fd, temporary = tempfile.mkstemp(suffix=".so", dir=directory)
        os.close(fd)
        try:
            subprocess.run(["cc", *_BUILD_FLAGS, str(source), "-o", temporary, "-lm"],
                           check=True, capture_output=True, text=True)
            os.replace(temporary, output)
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(f"Unable to build the AR-MTP chain kernel: "
                               f"{getattr(error, 'stderr', error)}") from error
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    lib = ctypes.CDLL(str(output))
    lib.cleanrl_ar_mtp_seed.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.cleanrl_ar_mtp_seed.restype = None
    lib.cleanrl_ar_mtp_sample.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 4 + [ctypes.c_float]
    lib.cleanrl_ar_mtp_sample.restype = None
    _LIBRARY = lib
    return lib


class ARMTPSampler:
    """``(hidden, logits) -> (native, action)`` on the host; outputs are permanent buffers.

    ``refresh()`` copies the chain's parameters into the kernel's packed block;
    call it whenever the device chain changes. Owns a xoshiro256++ stream.
    """

    def __init__(self, chain, num_envs, low, high, seed, epsilon=1e-6):
        self.lib = _library()
        self.chain = chain
        self.num_envs, self.act_dim = num_envs, chain.act_dim
        self.width, self.chain_width = chain.width, chain.chain_width
        self.epsilon = float(epsilon)
        self.low = np.ascontiguousarray(np.asarray(low, dtype=np.float32).reshape(-1))
        self.span = np.ascontiguousarray(np.asarray(high, dtype=np.float32).reshape(-1) - self.low)
        self.state = np.zeros(4, dtype=np.uint64)
        self.lib.cleanrl_ar_mtp_seed(self.state.ctypes.data, int(seed) & (2 ** 64 - 1))
        self.params = np.empty(sum(p.numel() for p in chain.packed()), dtype=np.float32)
        self.native = np.empty((num_envs, self.act_dim), dtype=np.float32)
        self.actions = np.empty_like(self.native)
        self.concentrations = np.empty((num_envs, self.act_dim, 2), dtype=np.float32)
        self.refresh()

    @torch.no_grad()
    def refresh(self):
        flat = torch.cat([p.detach().reshape(-1) for p in self.chain.packed()]).float().cpu().numpy()
        np.copyto(self.params, flat)

    def __call__(self, hidden, logits):
        shapes = ((hidden, (self.num_envs, self.width)), (logits, (self.num_envs, 2 * self.act_dim)))
        for array, shape in shapes:
            if array.shape != shape or array.dtype != np.float32 or not array.flags.c_contiguous:
                raise ValueError(f"inputs must be C-contiguous float32 {shape}")
        self.lib.cleanrl_ar_mtp_sample(
            hidden.ctypes.data, logits.ctypes.data, self.params.ctypes.data, self.state.ctypes.data,
            self.low.ctypes.data, self.span.ctypes.data, self.native.ctypes.data,
            self.actions.ctypes.data, self.concentrations.ctypes.data,
            self.num_envs, self.act_dim, self.width, self.chain_width, self.epsilon,
        )
        return self.native, self.actions
