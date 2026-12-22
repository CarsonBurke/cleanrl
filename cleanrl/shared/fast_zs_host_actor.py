"""Single-call multi-threaded AVX-512 host mirror + exact Marsaglia-Tsang Beta sampler."""
import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

_SRC_PATH = Path(__file__).with_name("fast_zs_host_actor.c")
_BUILD_FLAGS = ("-O3", "-march=native", "-std=c11", "-fPIC", "-shared", "-pthread")
_LIB = None


def _load_library():
    global _LIB
    if _LIB is not None:
        return _LIB
    src = _SRC_PATH.read_bytes()
    key = hashlib.sha256(src + "|".join(_BUILD_FLAGS).encode() + platform.machine().encode()).hexdigest()[:16]
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cleanrl" / "host-zs-actor"
    cache_root.mkdir(parents=True, exist_ok=True)
    so_path = cache_root / f"fast_zs_host_actor_mt_{key}.so"
    if not so_path.exists():
        fd, tmp = tempfile.mkstemp(dir=cache_root, suffix=".so")
        os.close(fd)
        try:
            subprocess.run(
                ["gcc", *_BUILD_FLAGS, str(_SRC_PATH), "-lm", "-o", tmp],
                check=True,
                capture_output=True,
            )
            os.replace(tmp, so_path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    lib.cleanrl_actor_pool_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.cleanrl_actor_pool_create.restype = vp
    lib.cleanrl_actor_pool_destroy.argtypes = [vp]
    lib.cleanrl_actor_pool_destroy.restype = None
    lib.cleanrl_zs_host_actor_step_pool.argtypes = [
        vp,  # pool handle
        vp,  # obs
        vp, vp,  # stem
        vp, vp, vp, vp, vp, vp,  # zs1, zs2, zs3
        vp, vp, vp, vp,  # trunk, head
        vp, vp,  # low, span
        vp, vp, vp, vp,  # scratch
        vp, vp, vp, vp, vp,  # logits, alpha, beta, native, action
        vp,  # rng_states
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int,
    ]
    lib.cleanrl_zs_host_actor_step_pool.restype = None
    _LIB = lib
    return lib


class FastZsHostActor:
    """Multi-threaded C AVX-512 ZsHostActor + Beta head + exact Marsaglia-Tsang Beta sampler."""

    def __init__(self, actor, encoder, num_envs: int, low: np.ndarray, high: np.ndarray, *,
                 beta_head: str = "mode_softplus", seed: int = 1, num_threads: int = 4, spin: int = 5000):
        self._lib = _load_library()
        self.actor = actor
        self.encoder = encoder
        self.num_envs = int(num_envs)
        self.mode_softplus = 1 if beta_head == "mode_softplus" else 0
        self._pool = self._lib.cleanrl_actor_pool_create(int(num_threads), int(spin))

        self.state_dim = actor.stem[0].in_features
        self.width = actor.stem[0].out_features
        self.hdim = encoder.zs1.out_features
        self.zs_dim = encoder.zs3.out_features
        self.act_dim = actor.head.out_features // 2

        self._layers = (
            actor.stem[0],
            encoder.zs1,
            encoder.zs2,
            encoder.zs3,
            actor.trunk[0],
            actor.head,
        )
        self._pack_flags = [
            (i < 5 and (l.out_features % 16 == 0)) for i, l in enumerate(self._layers)
        ]
        self._wt = [
            np.empty((l.out_features // 16, l.in_features, 16), dtype=np.float32)
            if packed else np.empty((l.in_features, l.out_features), dtype=np.float32)
            for l, packed in zip(self._layers, self._pack_flags)
        ]
        self._b = [np.empty((l.out_features,), dtype=np.float32) for l in self._layers]
        self._low = np.ascontiguousarray(low, dtype=np.float32)
        self._span = np.ascontiguousarray(high - low, dtype=np.float32)

        self._buf_h1 = np.empty((num_envs, max(self.hdim, self.zs_dim)), dtype=np.float32)
        self._buf_h2 = np.empty((num_envs, self.hdim), dtype=np.float32)
        self._buf_joint = np.empty((num_envs, self.width + self.zs_dim), dtype=np.float32)
        self._buf_trunk = np.empty((num_envs, self.width), dtype=np.float32)
        self.logits = np.empty((num_envs, 2 * self.act_dim), dtype=np.float32)
        self.alpha = np.empty((num_envs, self.act_dim), dtype=np.float32)
        self.beta = np.empty((num_envs, self.act_dim), dtype=np.float32)
        self.native = np.empty((num_envs, self.act_dim), dtype=np.float32)
        self.actions = np.empty((num_envs, self.act_dim), dtype=np.float32)

        # Independent xoshiro256** state per env (100% deterministic & thread-safe!)
        children = np.random.SeedSequence(seed).spawn(num_envs)
        self._rng_states = np.ascontiguousarray(
            np.stack([c.generate_state(4, dtype=np.uint64) for c in children], axis=0)
        )

        self._w_ptrs = [a.ctypes.data for a in self._wt]
        self._b_ptrs = [a.ctypes.data for a in self._b]
        self._ptrs = (
            self._low.ctypes.data,
            self._span.ctypes.data,
            self._buf_h1.ctypes.data,
            self._buf_h2.ctypes.data,
            self._buf_joint.ctypes.data,
            self._buf_trunk.ctypes.data,
            self.logits.ctypes.data,
            self.alpha.ctypes.data,
            self.beta.ctypes.data,
            self.native.ctypes.data,
            self.actions.ctypes.data,
            self._rng_states.ctypes.data,
        )
        self.refresh()

    def close(self):
        if getattr(self, "_pool", None):
            self._lib.cleanrl_actor_pool_destroy(self._pool)
            self._pool = None

    def __del__(self):
        self.close()

    @torch.no_grad()
    def refresh(self):
        for layer, wt, b, packed in zip(self._layers, self._wt, self._b, self._pack_flags):
            w_t = layer.weight.detach().T.contiguous().cpu().numpy()
            if packed:
                np.copyto(wt, w_t.reshape(layer.in_features, layer.out_features // 16, 16).transpose(1, 0, 2))
            else:
                np.copyto(wt, w_t)
            np.copyto(b, layer.bias.detach().cpu().numpy())

    def act(self, observations: np.ndarray):
        obs = np.ascontiguousarray(observations, dtype=np.float32)
        wp, bp = self._w_ptrs, self._b_ptrs
        lowp, spanp, h1p, h2p, jp, tp, lp, ap, bep, natp, actp, rngp = self._ptrs
        self._lib.cleanrl_zs_host_actor_step_pool(
            self._pool,
            obs.ctypes.data,
            wp[0], bp[0],
            wp[1], bp[1],
            wp[2], bp[2],
            wp[3], bp[3],
            wp[4], bp[4],
            wp[5], bp[5],
            lowp, spanp,
            h1p, h2p, jp, tp,
            lp, ap, bep, natp, actp, rngp,
            self.num_envs, self.state_dim, self.width, self.hdim, self.zs_dim, self.act_dim,
            self.mode_softplus,
        )
        return self.native, self.actions, self.alpha, self.beta
