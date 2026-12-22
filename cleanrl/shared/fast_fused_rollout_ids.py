"""Python binding for the IDS fused C rollout engine: the indexed engine plus a per-env explore/exploit split.

Same contract as fast_fused_rollout_indexed.FusedCheetahRolloutIndexed, plus a live per-env
`explore` flag. Explore envs act exactly as the indexed engine (own z, stochastic Beta draw);
exploit envs act at z = 0 with the deterministic Beta mean and do not consume their act RNG.
Flags change only at an env's reset, towards the target `n_explore`.
`.step_z[t, e]` is the z used (0 on exploit steps); `.step_explore[t, e]` the flag used.
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch


def _load_fused_rollout_ids_lib():
    import mujoco

    pkg = Path(mujoco.__file__).resolve().parent
    libs = sorted(pkg.glob("libmujoco.so.*"))
    if len(libs) != 1:
        raise RuntimeError("fast_fused_rollout_ids requires a single installed libmujoco.so")
    libmj = libs[0]
    src = Path(__file__).with_name("fast_fused_rollout_ids.c")
    fp = hashlib.sha256(src.read_bytes() + str(libmj).encode() + mujoco.__version__.encode()).hexdigest()[:20]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cleanrl" / "fused-rollout-ids" / fp
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / "fast_fused_rollout_ids.so"
    if not out.exists():
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
        os.close(fd)
        try:
            subprocess.run(
                [
                    "gcc", "-O3", "-march=native", "-std=c11", "-fPIC", "-shared", "-pthread",
                    "-I", str(pkg / "include"), str(src), str(libmj), "-lm",
                    f"-Wl,-rpath,{pkg}", "-o", tmp,
                ],
                check=True, capture_output=True, text=True,
            )
            os.replace(tmp, out)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    lib = ctypes.CDLL(str(out))
    f32p = ctypes.POINTER(ctypes.c_float)
    f64p = ctypes.POINTER(ctypes.c_double)
    i32p = ctypes.POINTER(ctypes.c_int32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    vp = ctypes.c_void_p
    vpp = ctypes.POINTER(ctypes.c_void_p)

    lib.fused_rollout_ids_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        vpp, vpp, f64p, f64p, ctypes.c_int, ctypes.c_int,
        f64p, f64p, f64p, f32p, f32p,
        f64p, f64p, f64p, f64p,
        f32p, i32p, i32p, u8p,
        f32p, f32p, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, f32p, ctypes.c_uint64, u8p,
    ]
    lib.fused_rollout_ids_create.restype = vp
    lib.fused_rollout_ids_set_weights.argtypes = [vp] + [f32p] * 16
    lib.fused_rollout_ids_set_weights.restype = None
    lib.fused_rollout_ids_run.argtypes = [vp, ctypes.c_int] + [f32p] * 11 + [i32p, i32p, f32p, i32p, f32p, ctypes.c_int, u8p, u8p]
    lib.fused_rollout_ids_run.restype = ctypes.c_int
    lib.fused_rollout_ids_destroy.argtypes = [vp]
    lib.fused_rollout_ids_destroy.restype = None
    return lib


class FusedCheetahRolloutIDS:
    """FusedCheetahRolloutIndexed with per-env explore (indexed, sampled) / exploit (z = 0, mean) acting."""

    def __init__(
        self,
        envs,
        actor,
        actor_encoder,
        obs_norm,
        rew_norm,
        transfer,
        cur_norm_obs: np.ndarray,
        suppress: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        *,
        beta_head: str,
        seed: int,
        num_threads: int = 16,
        heads: int | None = None,
        index_width: int | None = None,
        z_seed: int | None = None,
        n_explore: int | None = None,
    ):
        self._lib = _load_fused_rollout_ids_lib()
        self.envs = envs
        self.actor = actor
        self.actor_encoder = actor_encoder
        self.obs_norm = obs_norm
        self.rew_norm = rew_norm
        self.transfer = transfer
        self.cur_norm_obs = np.ascontiguousarray(cur_norm_obs, dtype=np.float32)
        self.suppress = np.ascontiguousarray(suppress, dtype=np.uint8)
        self.num_envs = envs.num_envs

        index = actor.index
        actual_heads = int(index.z.weight.shape[1])
        actual_width = int(index.x.weight.shape[0])
        self.heads = actual_heads if heads is None else int(heads)
        self.index_width = actual_width if index_width is None else int(index_width)
        if (self.heads, self.index_width) != (actual_heads, actual_width):
            raise ValueError(
                f"heads/index_width ({self.heads}, {self.index_width}) do not match actor.index "
                f"({actual_heads}, {actual_width})"
            )

        base = envs._bases[0]
        self._init_qpos = np.ascontiguousarray(base.init_qpos, dtype=np.float64)
        self._init_qvel = np.ascontiguousarray(base.init_qvel, dtype=np.float64)
        self._elapsed = np.ascontiguousarray(
            [lim._elapsed_steps for lim in envs._limits], dtype=np.int32
        )
        self._low = np.ascontiguousarray(low, dtype=np.float32)
        self._high = np.ascontiguousarray(high, dtype=np.float32)

        env_ids = np.arange(self.num_envs, dtype=np.float32)[None, :, None]
        transfer._host_extra["env_ids"][...] = env_ids

        obs_dim = int(self.cur_norm_obs.shape[1])
        act_dim = int(self._low.shape[0])
        zs_dim = int(actor_encoder.zs1.weight.shape[0])
        actor_w = int(actor.stem[0].weight.shape[0])
        beta_mode = 0 if beta_head == "softplus" else 1
        if tuple(index.out.weight.shape) != (2 * act_dim * self.heads, self.index_width):
            raise ValueError(f"actor.index.out.weight has shape {tuple(index.out.weight.shape)}")

        self._ep_step = np.empty(256, dtype=np.int32)
        self._ep_env = np.empty(256, dtype=np.int32)
        self._ep_ret = np.empty(256, dtype=np.float32)
        self._ep_len = np.empty(256, dtype=np.int32)
        self.z = np.zeros((self.num_envs, self.heads), dtype=np.float32)  # live, written by C
        self.step_z = None  # [T, E, K], allocated by run(T)
        self.explore = np.ones(self.num_envs, dtype=np.uint8)  # live, written by C at resets
        self.step_explore = None  # [T, E] uint8, allocated by run(T)
        self._ep_explore = np.empty(256, dtype=np.uint8)
        self.n_explore = self.num_envs if n_explore is None else n_explore

        f32p = ctypes.POINTER(ctypes.c_float)
        f64p = ctypes.POINTER(ctypes.c_double)
        i32p = ctypes.POINTER(ctypes.c_int32)
        u8p = ctypes.POINTER(ctypes.c_uint8)

        self._handle = self._lib.fused_rollout_ids_create(
            self.num_envs, obs_dim, act_dim, zs_dim, actor_w, beta_mode,
            int(base.frame_skip), int(envs._horizons[0]),
            float(envs._dt), float(envs._forward_weight), float(envs._cost_weight),
            float(base._reset_noise_scale), float(rew_norm.gamma),
            float(obs_norm.epsilon), float(obs_norm.clip),
            float(rew_norm.epsilon), float(rew_norm.clip),
            envs._models, envs._data,
            self._init_qpos.ctypes.data_as(f64p), self._init_qvel.ctypes.data_as(f64p),
            int(base.model.nq), int(base.model.nv),
            obs_norm.means.ctypes.data_as(f64p), obs_norm.variances.ctypes.data_as(f64p),
            obs_norm.counts.ctypes.data_as(f64p), obs_norm.raw.ctypes.data_as(f32p),
            self.cur_norm_obs.ctypes.data_as(f32p),
            rew_norm.returns.ctypes.data_as(f64p), rew_norm.means.ctypes.data_as(f64p),
            rew_norm.variances.ctypes.data_as(f64p), rew_norm.counts.ctypes.data_as(f64p),
            envs._episode_returns.ctypes.data_as(f32p), envs._episode_lengths.ctypes.data_as(i32p),
            self._elapsed.ctypes.data_as(i32p), self.suppress.ctypes.data_as(u8p),
            self._low.ctypes.data_as(f32p), self._high.ctypes.data_as(f32p),
            int(seed), int(num_threads),
            self.heads, self.index_width, self.z.ctypes.data_as(f32p),
            int(seed if z_seed is None else z_seed) & 0xFFFFFFFFFFFFFFFF,
            self.explore.ctypes.data_as(u8p),
        )
        if not self._handle:
            raise RuntimeError("fused_rollout_ids_create failed (unsupported dimensions?)")
        self.refresh_weights()

    @property
    def n_explore(self) -> int:
        """Target explore count; applied to envs as they reset during subsequent run() calls."""
        return self._n_explore

    @n_explore.setter
    def n_explore(self, value: int):
        value = int(value)
        if not 1 <= value <= self.num_envs:
            raise ValueError(f"n_explore must be in [1, {self.num_envs}], got {value}")
        self._n_explore = value

    @torch.no_grad()
    def refresh_weights(self):
        e, a = self.actor_encoder, self.actor
        tensors = [
            e.zs1.weight, e.zs1.bias, e.zs2.weight, e.zs2.bias, e.zs3.weight, e.zs3.bias,
            a.stem[0].weight, a.stem[0].bias, a.trunk[0].weight, a.trunk[0].bias,
            a.head.weight, a.head.bias,
            a.index.x.weight, a.index.x.bias, a.index.z.weight, a.index.out.weight,
        ]
        arrs = [t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy() for t in tensors]
        f32p = ctypes.POINTER(ctypes.c_float)
        self._lib.fused_rollout_ids_set_weights(self._handle, *(x.ctypes.data_as(f32p) for x in arrs))

    def run(self, num_steps: int, n_explore: int | None = None):
        """Returns (n, ep_step, ep_env, ep_ret, ep_len, ep_explore); n_explore, if given, updates the target."""
        if n_explore is not None:
            self.n_explore = n_explore
        tr = self.transfer
        if tr._upload_pending and tr._upload_event is not None:
            tr._upload_event.synchronize()
            tr._upload_pending = False
        if self.step_z is None or self.step_z.shape[0] != num_steps:
            self.step_z = np.empty((num_steps, self.num_envs, self.heads), dtype=np.float32)
            self.step_explore = np.empty((num_steps, self.num_envs), dtype=np.uint8)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        n = self._lib.fused_rollout_ids_run(
            self._handle,
            int(num_steps),
            tr._host_fields[0].ctypes.data_as(f32p),
            tr._host_fields[1].ctypes.data_as(f32p),
            tr._host_fields[2].ctypes.data_as(f32p),
            tr._host_transitions.ctypes.data_as(f32p),
            tr._host_extra["observations"].ctypes.data_as(f32p),
            tr._host_extra["native_actions"].ctypes.data_as(f32p),
            tr._host_extra["behavior_alpha"].ctypes.data_as(f32p),
            tr._host_extra["behavior_beta"].ctypes.data_as(f32p),
            tr._host_extra["raw_observations"].ctypes.data_as(f32p),
            tr._host_extra["raw_next"].ctypes.data_as(f32p),
            tr._host_extra["raw_rewards"].ctypes.data_as(f32p),
            self._ep_step.ctypes.data_as(i32p),
            self._ep_env.ctypes.data_as(i32p),
            self._ep_ret.ctypes.data_as(f32p),
            self._ep_len.ctypes.data_as(i32p),
            self.step_z.ctypes.data_as(f32p),
            self._n_explore,
            self.step_explore.ctypes.data_as(u8p),
            self._ep_explore.ctypes.data_as(u8p),
        )
        return (n, self._ep_step[:n], self._ep_env[:n], self._ep_ret[:n], self._ep_len[:n],
                self._ep_explore[:n])

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.fused_rollout_ids_destroy(self._handle)
            self._handle = None
