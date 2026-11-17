"""Host-side population actor: the sepclip SiTU-GLU actor with one weight set per env.

Why
---
Weight-noise methods (``meta_writer``) roll out a different actor in every env,
so the shared-weight mirrors of ``host_graph`` do not apply. The NumPy mirror
(``NumpyPopulationActor``, the meta_writer_v3 ``HostPopulationActor`` verbatim)
issues ~25 batched-matmul/ufunc calls over (N, 1, k) operands per step.
``FusedPopulationActor`` evaluates the same network in one ctypes call into
``host_kernel.c`` (``cleanrl_population_forward``), streaming each env's packed
weight block once per step.

Network (per env e, x the normalized observation)::

    h  = n(situ(x Wg1_e^T, x Wu1_e^T) D1_e)          n(v) = v / max(|v|, 1e-12)
    b  = n(situ(8h Wg2_e^T, 8h Wu2_e^T) D2_e)
    y  = exp(log_gain_e) * (8 n(h + b) H_e^T + bias_e)

Contracts
---------
- ``load(weights)`` takes the dict meta_writer's ``Layout.unpack`` returns
  (torch tensors, any device): ``first_gate``/``first_up`` (N, hidden, obs),
  ``first_down``/``second_down`` (N, hidden, width), ``second_gate``/
  ``second_up`` (N, hidden, width), ``head`` (N, logits, width), ``log_gain``/
  ``bias`` (N, logits). Row e of every tensor is env e's actor. The fused
  actor packs on the weights' device and copies once into pinned host memory.
- ``__call__(observations)`` takes C-contiguous float32 (N, obs) and returns
  float32 (N, logits). ``forward_rows(observations, first)`` evaluates envs
  ``first .. first + len(observations) - 1`` against their own weights, for a
  rollout split into env groups. The fused actor returns a view of a permanent
  buffer, overwritten by the next call covering the same rows (consume it, or
  copy it, before then); the NumPy mirror returns fresh arrays.
- FP32 throughout; not bit-identical to NumPy (BLAS reassociates, tanh/sigmoid
  are the kernel's <=3 ulp polynomials). Measured agreement is recorded in
  ``tests/test_host_population_actor.py``.
- ``make_population_actor`` returns the fused actor, or the NumPy mirror with a
  ``RuntimeWarning`` naming the reason; both carry ``fused`` and
  ``fallback_reason``.
"""

import ctypes
import warnings

import numpy as np
import torch

from cleanrl.shared.host_graph import _kernel_library

WEIGHT_KEYS = ("first_gate", "first_up", "first_down", "second_gate", "second_up", "second_down",
               "head", "log_gain", "bias")
_TRANSPOSED = ("first_gate", "first_up", "second_gate", "second_up", "head")


def _ceil16(n):
    return (n + 15) & ~15


def _population_kernels():
    lib = _kernel_library()
    forward = lib.cleanrl_population_forward
    forward.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 6
    forward.restype = ctypes.c_int
    stride = lib.cleanrl_population_stride
    stride.argtypes = [ctypes.c_int] * 4
    stride.restype = ctypes.c_long
    return forward, stride


def _dims(weights, num_envs):
    """(obs_dim, hidden, width, logits) after checking every tensor's shape."""
    n, hidden, obs_dim = weights["first_gate"].shape
    width = weights["first_down"].shape[-1]
    logits = weights["head"].shape[1]
    expected = {
        "first_gate": (num_envs, hidden, obs_dim), "first_up": (num_envs, hidden, obs_dim),
        "first_down": (num_envs, hidden, width), "second_gate": (num_envs, hidden, width),
        "second_up": (num_envs, hidden, width), "second_down": (num_envs, hidden, width),
        "head": (num_envs, logits, width), "log_gain": (num_envs, logits), "bias": (num_envs, logits),
    }
    for key, shape in expected.items():
        if tuple(weights[key].shape) != shape:
            raise ValueError(f"{key} has shape {tuple(weights[key].shape)}, expected {shape}")
    return obs_dim, hidden, width, logits


class NumpyPopulationActor:
    """The meta_writer_v3 ``HostPopulationActor``: batched NumPy matmul per layer."""

    fused = False

    def __init__(self, num_envs, reason=None):
        self.num_envs = num_envs
        self.weights = {}
        self.fallback_reason = reason

    def load(self, weights):
        _dims(weights, self.num_envs)
        for key in WEIGHT_KEYS:
            value = torch.as_tensor(weights[key]).detach()
            if key in _TRANSPOSED:
                value = value.transpose(1, 2)
            self.weights[key] = np.ascontiguousarray(value.float().cpu().numpy())
        self.weights["gain"] = np.exp(self.weights["log_gain"])

    @staticmethod
    def _situ(gate, up):
        return 4.0 * np.tanh(gate / 4.0) / (1.0 + np.exp(-gate)) * (25.0 * np.tanh(up / 25.0))

    @staticmethod
    def _normalize(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), np.float32(1e-12))

    def forward_rows(self, observations, first=0):
        rows = slice(first, first + len(observations))
        w = {key: value[rows] for key, value in self.weights.items()}
        x = observations[:, None, :]
        h = self._normalize(self._situ(x @ w["first_gate"], x @ w["first_up"]) @ w["first_down"])
        x2 = np.float32(8.0) * h
        b = self._normalize(self._situ(x2 @ w["second_gate"], x2 @ w["second_up"]) @ w["second_down"])
        x3 = np.float32(8.0) * self._normalize(h + b)
        logits = w["gain"] * ((x3 @ w["head"])[:, 0] + w["bias"])
        return np.ascontiguousarray(logits, dtype=np.float32)

    def __call__(self, observations):
        if len(observations) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} observation rows, got {len(observations)}")
        return self.forward_rows(observations)


class FusedPopulationActor:
    """One native call per step over packed per-env weight blocks (see ``host_kernel.c``)."""

    fused = True
    fallback_reason = None

    def __init__(self, num_envs, obs_dim, logits, hidden, width):
        if width % 16:
            raise ValueError(f"fused population actor needs width % 16 == 0, got {width}")
        if _ceil16(hidden) > 128 or width > 256 or _ceil16(logits) > 64:
            raise ValueError("fused population actor supports hidden <= 128, width <= 256, logits <= 64")
        self._forward, stride = _population_kernels()
        self.num_envs = num_envs
        self.dims = (obs_dim, hidden, width, logits)
        self.stride = int(stride(obs_dim, hidden, width, logits))
        hp, lp = _ceil16(hidden), _ceil16(logits)
        sizes = {"w1": obs_dim * 2 * hp, "d1": hidden * width, "w2": width * 2 * hp,
                 "d2": hidden * width, "hd": width * lp, "gain": lp, "bias": lp}
        if sum(sizes.values()) != self.stride:
            raise RuntimeError("population actor packing disagrees with cleanrl_population_stride")
        self._sections, start = {}, 0
        for name, size in sizes.items():
            self._sections[name] = (start, start + size)
            start += size
        # 64-byte aligned (every section is a multiple of 16 floats), pinned when CUDA can DMA into it.
        pin = torch.cuda.is_available()
        self._host = torch.zeros(num_envs * self.stride + 16, dtype=torch.float32, pin_memory=pin)
        offset = (-self._host.data_ptr() // 4) % 16
        self._packed = self._host[offset:offset + num_envs * self.stride].view(num_envs, self.stride)
        self._address = self._packed.data_ptr()
        self._logits = np.zeros((num_envs, logits), dtype=np.float32)
        self._loaded = False

    def _pack(self, weights, device):
        obs_dim, hidden, width, logits = self.dims
        hp, lp = _ceil16(hidden), _ceil16(logits)
        n = self.num_envs
        packed = torch.zeros(n, self.stride, dtype=torch.float32, device=device)

        def section(name, *shape):
            begin, end = self._sections[name]
            return packed[:, begin:end].view(n, *shape)

        def w(key):
            return torch.as_tensor(weights[key]).detach().to(device=device, dtype=torch.float32)

        for name, prefix, inputs in (("w1", "first", obs_dim), ("w2", "second", width)):
            block = section(name, inputs, 2 * hp)
            block[..., :hidden] = w(f"{prefix}_gate").transpose(1, 2)
            block[..., hp:hp + hidden] = w(f"{prefix}_up").transpose(1, 2)
        section("d1", hidden, width).copy_(w("first_down"))
        section("d2", hidden, width).copy_(w("second_down"))
        section("hd", width, lp)[..., :logits] = w("head").transpose(1, 2)
        section("gain", lp)[:, :logits] = w("log_gain").exp()
        section("bias", lp)[:, :logits] = w("bias")
        return packed

    def load(self, weights):
        dims = _dims(weights, self.num_envs)
        if dims != self.dims:
            raise ValueError(f"weights have (obs, hidden, width, logits) {dims}, actor was built for {self.dims}")
        device = torch.as_tensor(weights["first_gate"]).device
        # Synchronous: the next step's kernel reads the host buffer.
        self._packed.copy_(self._pack(weights, device))
        self._loaded = True

    def forward_rows(self, observations, first=0):
        count = len(observations)
        if not self._loaded:
            raise RuntimeError("load(weights) before the first forward")
        if (observations.dtype != np.float32 or not observations.flags.c_contiguous
                or observations.shape[1:] != (self.dims[0],)):
            raise ValueError(f"observations must be C-contiguous float32 (rows, {self.dims[0]})")
        if not 0 <= first <= first + count <= self.num_envs:
            raise ValueError(f"rows {first}..{first + count} outside 0..{self.num_envs}")
        out = self._logits[first:first + count]
        status = self._forward(self._address, observations.ctypes.data, out.ctypes.data,
                               *self.dims, first, count)
        if status:
            raise RuntimeError("cleanrl_population_forward rejected its dimensions")
        return out

    def __call__(self, observations):
        if len(observations) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} observation rows, got {len(observations)}")
        return self.forward_rows(observations)


def make_population_actor(num_envs, obs_dim, logits, hidden, width, *, fused=True):
    """The fused actor, or the NumPy mirror with a loud warning naming why.

    The fallback costs several times the fused forward per step; like
    ``make_beta_sampler``, it is silent and easy to ship by accident, so it
    warns once with the kernel's own reason.
    """
    reason = None
    if fused:
        try:
            return FusedPopulationActor(num_envs, obs_dim, logits, hidden, width)
        except (TypeError, ValueError, RuntimeError, OSError, AttributeError) as error:
            reason = str(error)
        warnings.warn(
            f"FusedPopulationActor is unavailable ({reason}); falling back to NumpyPopulationActor, "
            "which costs several times the fused forward per step",
            RuntimeWarning, stacklevel=2,
        )
    return NumpyPopulationActor(num_envs, reason)
