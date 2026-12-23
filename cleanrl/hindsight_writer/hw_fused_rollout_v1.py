"""Python binding for the 16-core zero-Python fused C rollout engine (HalfCheetah-v4 Q-SALE)."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch


def _load_fused_rollout_lib():
    import mujoco

    pkg = Path(mujoco.__file__).resolve().parent
    libs = sorted(pkg.glob("libmujoco.so.*"))
    if len(libs) != 1:
        raise RuntimeError("fast_fused_rollout requires a single installed libmujoco.so")
    libmj = libs[0]
    src = Path(__file__).with_name("hw_fused_rollout_v1.c")
    fp = hashlib.sha256(src.read_bytes() + str(libmj).encode() + mujoco.__version__.encode()).hexdigest()[:20]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cleanrl" / "hw-fused-rollout" / fp
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / "hw_fused_rollout.so"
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

    lib.fused_rollout_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        vpp, vpp, f64p, f64p, ctypes.c_int, ctypes.c_int,
        f64p, f64p, f64p, f32p, f32p,
        f64p, f64p, f64p, f64p,
        f32p, i32p, i32p, u8p,
        f32p, f32p, ctypes.c_uint64, ctypes.c_int,
    ]
    lib.fused_rollout_create.restype = vp
    lib.fused_rollout_set_weights.argtypes = [vp] + [f32p] * 12
    lib.fused_rollout_set_weights.restype = None
    lib.fused_rollout_freeze_norm.argtypes = [vp, ctypes.c_int]
    lib.fused_rollout_freeze_norm.restype = None
    lib.fused_rollout_run.argtypes = [vp, ctypes.c_int] + [f32p] * 11 + [i32p, i32p, f32p, i32p]
    lib.fused_rollout_run.restype = ctypes.c_int
    lib.fused_rollout_destroy.argtypes = [vp]
    lib.fused_rollout_destroy.restype = None
    return lib


class FusedCheetahRollout:
    """Executes an entire num_steps Q-SALE HalfCheetah-v4 rollout inside one 16-core C call."""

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
        freeze_norm: bool = False,
    ):
        self._lib = _load_fused_rollout_lib()
        self.envs = envs
        self.actor = actor
        self.actor_encoder = actor_encoder
        self.obs_norm = obs_norm
        self.rew_norm = rew_norm
        self.transfer = transfer
        self.cur_norm_obs = np.ascontiguousarray(cur_norm_obs, dtype=np.float32)
        self.suppress = np.ascontiguousarray(suppress, dtype=np.uint8)
        self.num_envs = envs.num_envs

        base = envs._bases[0]
        self._init_qpos = np.ascontiguousarray(base.init_qpos, dtype=np.float64)
        self._init_qvel = np.ascontiguousarray(base.init_qvel, dtype=np.float64)
        self._elapsed = np.ascontiguousarray(
            [lim._elapsed_steps for lim in envs._limits], dtype=np.int32
        )
        self._low = np.ascontiguousarray(low, dtype=np.float32)
        self._high = np.ascontiguousarray(high, dtype=np.float32)

        # Pre-fill constant env_ids once in RolloutTransfer pinned memory!
        env_ids = np.arange(self.num_envs, dtype=np.float32)[None, :, None]
        transfer._host_extra["env_ids"][...] = env_ids

        obs_dim = int(self.cur_norm_obs.shape[1])
        act_dim = int(self._low.shape[0])
        zs_dim = int(actor_encoder.zs1.weight.shape[0])
        actor_w = int(actor.stem[0].weight.shape[0])
        beta_mode = 0 if beta_head == "softplus" else 1

        self._ep_step = np.empty(256, dtype=np.int32)
        self._ep_env = np.empty(256, dtype=np.int32)
        self._ep_ret = np.empty(256, dtype=np.float32)
        self._ep_len = np.empty(256, dtype=np.int32)

        f32p = ctypes.POINTER(ctypes.c_float)
        f64p = ctypes.POINTER(ctypes.c_double)
        i32p = ctypes.POINTER(ctypes.c_int32)
        u8p = ctypes.POINTER(ctypes.c_uint8)

        self._handle = self._lib.fused_rollout_create(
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
        )
        if not self._handle:
            raise RuntimeError("fused_rollout_create failed (actor width <= 256, at most 64 envs)")
        self._lib.fused_rollout_freeze_norm(self._handle, int(freeze_norm))
        self.refresh_weights()

    @torch.no_grad()
    def refresh_weights(self):
        e, a = self.actor_encoder, self.actor
        tensors = [
            e.zs1.weight, e.zs1.bias, e.zs2.weight, e.zs2.bias, e.zs3.weight, e.zs3.bias,
            a.stem[0].weight, a.stem[0].bias, a.trunk[0].weight, a.trunk[0].bias,
            a.head.weight, a.head.bias,
        ]
        arrs = [t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy() for t in tensors]
        f32p = ctypes.POINTER(ctypes.c_float)
        self._lib.fused_rollout_set_weights(self._handle, *(x.ctypes.data_as(f32p) for x in arrs))

    def run(self, num_steps: int):
        tr = self.transfer
        if tr._upload_pending and tr._upload_event is not None:
            tr._upload_event.synchronize()
            tr._upload_pending = False
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        n = self._lib.fused_rollout_run(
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
        )
        return n, self._ep_step[:n], self._ep_env[:n], self._ep_ret[:n], self._ep_len[:n]

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.fused_rollout_destroy(self._handle)
            self._handle = None
