"""Anti-cheat verification, physics integrity, and multi-environment audit suite for td7_selves.

Three pillars:
  1. Rotational invariance (`OrthogonalObsWrapper`, `make_orthogonal_matrix`):
     Deterministic Haar-random orthogonal transform `obs' = Q @ obs` via sign-canonicalized QR
     decomposition (Mezzadri 2007). Eliminates coordinate-axis alignment and `PITCH = 1` assumptions.
  2. Physics / energy integrity (`audit_physics`, `load_policy_bundle`):
     Closed-loop CPU MuJoCo evaluation across integrator subdivisions `dt/1, dt/2, dt/4, dt/8`,
     measuring pay, survival ratio `pay(dt/4) / pay(dt/1)`, net torso rotations, peak joint speed,
     deepest contact penetration, and `(E_peak - E_0) / W_act`. Supports callables, legacy
     `td7_selves_v1/v2/v3` checkpoints, and `selves_core` checkpoints (UVFA or decoupled ensembles,
     `obs_mode`, GPI policy, and `OrthogonalObsWrapper`), with per-self breakdown (`pay`, `gpi`,
     `best_niche`).
  3. Multi-environment anti-overfitting harness (`compare_runs`):
     Parses TensorBoard scalars (reusing `scripts/_runs.py`), `selves.jsonl`, and checkpoint presence
     across HalfCheetah-v4, HalfCheetah-v4 (rotated), Hopper-v4, and Walker2d-v4 for matched-step
     (`200k, 400k, 800k, 1M, 2M`) comparisons, crossover detection, and diversity/rotation metrics.

CLI usage:
    python benchmarks/td7_selves/audit_suite.py compare td7_selves
    python benchmarks/td7_selves/audit_suite.py physics MODEL.cleanrl_model --env-id HalfCheetah-v4
    python benchmarks/td7_selves/audit_suite.py verify-ortho --env-id HalfCheetah-v4 --seed 42
"""
from __future__ import annotations

import os

# Keep OpenBLAS single-threaded before NumPy import (matches scripts/_runs.py).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import importlib
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts._runs import (  # noqa: E402
    RETURN_TAG,
    RunScalars,
    find_runs,
    fmt_step,
    latest_per_variant,
    parse_run_name,
    parse_steps,
    run_timestamp,
)


# =========================================================================== #
# 1. Rotational invariance: OrthogonalObsWrapper
# =========================================================================== #
def make_orthogonal_matrix(dim: int, seed: int, *, proper: bool = False) -> np.ndarray:
    """Sample a deterministic Haar-uniform orthogonal matrix Q in O(dim) via sign-canonicalized QR.

    Uses Mezzadri (2007): draw G ~ N(0, 1)^{dim x dim}, factor G = Q R, and multiply each column j
    of Q by +1 if R[j, j] >= 0 else -1 so R has a non-negative diagonal. If ``proper=True``, flip
    the last column when det(Q) < 0 to sample uniformly from SO(dim).
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    rng = np.random.default_rng(int(seed))
    g = rng.standard_normal((dim, dim), dtype=np.float64)
    q, r = np.linalg.qr(g)
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    if proper and np.linalg.det(q) < 0.0:
        q[:, -1] *= -1.0
    q = np.ascontiguousarray(q, dtype=np.float64)
    err = float(np.max(np.abs(q.T @ q - np.eye(dim, dtype=np.float64))))
    if err > 1e-10:
        raise RuntimeError(f"QR orthogonality check failed: max |Q^T Q - I| = {err:.3e}")
    return q


def _validate_orthogonal_matrix(q: np.ndarray, dim: int, tol: float = 1e-4) -> np.ndarray:
    q = np.ascontiguousarray(np.asarray(q, dtype=np.float64))
    if q.shape != (dim, dim):
        raise ValueError(f"Expected orthogonal matrix of shape {(dim, dim)}, got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("Orthogonal matrix Q contains non-finite values")
    err = float(np.max(np.abs(q.T @ q - np.eye(dim, dtype=np.float64))))
    if err > tol:
        raise ValueError(f"Matrix Q is not orthogonal: max |Q^T Q - I| = {err:.3e} > {tol:.1e}")
    return q


def _rotated_box_bounds(q: np.ndarray, space: gym.spaces.Box) -> tuple[np.ndarray, np.ndarray]:
    """Compute tight axis-aligned Box bounds for {Q x : low <= x <= high} without 0*inf NaNs."""
    dim = q.shape[0]
    low = np.asarray(space.low, dtype=np.float64)
    high = np.asarray(space.high, dtype=np.float64)
    if np.isneginf(low).all() and np.isposinf(high).all():
        return np.full(dim, -np.inf, dtype=space.dtype), np.full(dim, np.inf, dtype=space.dtype)
    if np.isfinite(low).all() and np.isfinite(high).all():
        q_pos = np.maximum(q, 0.0)
        q_neg = np.minimum(q, 0.0)
        return (q_pos @ low + q_neg @ high).astype(space.dtype), (q_pos @ high + q_neg @ low).astype(space.dtype)
    rot_low = np.empty(dim, dtype=np.float64)
    rot_high = np.empty(dim, dtype=np.float64)
    for i in range(dim):
        row = q[i]
        nz = np.flatnonzero(row != 0.0)
        if nz.size == 0:
            rot_low[i], rot_high[i] = 0.0, 0.0
            continue
        r = row[nz]
        lo_vals = np.where(r > 0.0, low[nz], high[nz])
        hi_vals = np.where(r > 0.0, high[nz], low[nz])
        rot_low[i] = -np.inf if np.any(np.isinf(lo_vals)) else float(np.dot(r, lo_vals))
        rot_high[i] = np.inf if np.any(np.isinf(hi_vals)) else float(np.dot(r, hi_vals))
    return rot_low.astype(space.dtype), rot_high.astype(space.dtype)


class OrthogonalObsWrapper(gym.ObservationWrapper):
    """Apply a fixed deterministic orthogonal transform ``obs' = Q @ obs`` to 1D Box observations.

    Preserves L2 norms and Euclidean distances exactly while destroying raw coordinate-axis alignment
    (such as assuming entry 1 is torso pitch or entry 10 is pitch rate).
    """

    def __init__(
        self,
        env: gym.Env,
        seed: int = 0,
        *,
        Q: np.ndarray | None = None,
        proper: bool = False,
    ):
        super().__init__(env)
        if not isinstance(env.observation_space, gym.spaces.Box) or len(env.observation_space.shape) != 1:
            raise ValueError(
                f"OrthogonalObsWrapper requires a 1D Box observation space, got {env.observation_space!r}"
            )
        dim = int(env.observation_space.shape[0])
        if Q is None:
            self.seed: int | None = int(seed)
            q_mat = make_orthogonal_matrix(dim, self.seed, proper=proper)
        else:
            self.seed = None
            q_mat = _validate_orthogonal_matrix(Q, dim)
        q_mat.setflags(write=False)
        self._Q = q_mat
        self.proper = bool(proper)
        self._raw_dtype = env.observation_space.dtype
        rot_low, rot_high = _rotated_box_bounds(self._Q, env.observation_space)
        self.observation_space = gym.spaces.Box(
            low=rot_low,
            high=rot_high,
            shape=(dim,),
            dtype=env.observation_space.dtype,
        )

    @property
    def Q(self) -> np.ndarray:
        """Read-only orthogonal matrix Q (dim x dim, float64) such that obs' = Q @ obs."""
        return self._Q

    @property
    def Q_inv(self) -> np.ndarray:
        """Exact inverse Q^T such that obs = Q^T @ obs'."""
        return self._Q.T

    @property
    def ortho_error(self) -> float:
        dim = self._Q.shape[0]
        return float(np.max(np.abs(self._Q.T @ self._Q - np.eye(dim, dtype=np.float64))))

    @property
    def det(self) -> float:
        return float(np.linalg.det(self._Q))

    @property
    def max_axis_alignment(self) -> float:
        """Largest |Q_ij| entry (1.0 for axis-aligned/permutation; ~0.4-0.6 for random O(17))."""
        return float(np.max(np.abs(self._Q)))

    def transform(self, obs: np.ndarray) -> np.ndarray:
        """Apply obs' = Q @ obs to a single (dim,) or batched (..., dim) observation array."""
        arr = np.asarray(obs, dtype=np.float64)
        out = arr @ self._Q.T
        return out.astype(self.observation_space.dtype, copy=False)

    def inverse_transform(self, obs_rot: np.ndarray) -> np.ndarray:
        """Invert obs = Q^T @ obs' for a single (dim,) or batched (..., dim) observation array."""
        arr = np.asarray(obs_rot, dtype=np.float64)
        out = arr @ self._Q
        return out.astype(self._raw_dtype, copy=False)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return self.transform(observation)

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "dim": int(self._Q.shape[0]),
            "seed": self.seed,
            "proper": self.proper,
            "ortho_error": self.ortho_error,
            "det": self.det,
            "max_axis_alignment": self.max_axis_alignment,
        }


# =========================================================================== #
# 2. Physics / energy integrity audit (generalized from physics_check.py)
# =========================================================================== #
PITCH_INDEX = 1
_LOG_STD_MIN = -5.0
_LOG_STD_MAX = 0.0


def _avg_l1_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


_PRIVILEGED_PITCH_MODES = frozenset({"pitch_sincos", "sincos_pitch", "sincos", "sense", "legacy"})


def transform_obs(obs: np.ndarray, obs_mode: str = "raw") -> np.ndarray:
    """Apply stateless observation preprocessing matching legacy or selves_core obs modes."""
    arr = np.asarray(obs, dtype=np.float32)
    mode = obs_mode.lower()
    if mode in ("raw", "identity", "rotated", "ortho", "orthogonal"):
        return arr
    if mode in _PRIVILEGED_PITCH_MODES:
        pitch = arr[..., PITCH_INDEX : PITCH_INDEX + 1]
        return np.concatenate(
            [arr[..., :PITCH_INDEX], np.sin(pitch), np.cos(pitch), arr[..., PITCH_INDEX + 1 :]],
            axis=-1,
        ).astype(np.float32, copy=False)
    try:
        selves_core = importlib.import_module("cleanrl.td7.selves.selves_core")
        for fn_name in ("transform_obs", "sense_obs", "encode_obs"):
            fn = getattr(selves_core, fn_name, None)
            if callable(fn):
                return np.asarray(fn(arr, obs_mode), dtype=np.float32)
    except ImportError:
        pass
    raise ValueError(f"Unknown obs_mode={obs_mode!r}")


def _build_obs_encoder_if_present(
    saved: Mapping[str, Any],
    meta: Mapping[str, Any],
    raw_obs_dim: int,
    obs_mode_override: str | None = None,
) -> tuple[Any | None, Callable[[np.ndarray], np.ndarray] | None, str | None, str | None]:
    """Reconstruct `selves_core.ObsEncoder` + `HostObsEncoder` when checkpoint includes one.

    Loads `"obs_snap2"` first (3-snapshot shift register aligned with `fixed_encoder` + `actor`),
    falling back to `"fixed_obs_encoder"` and then `"obs_encoder"`. Supports all 7 `OBS_MODES`:
    `raw`, `sincos_pitch`, `perdim_fourier`, `rotinv_fourier`, `zca`, `zca_fourier`, and `drift_fourier`.
    """
    obs_enc_sd_raw: Any = None
    snap_key: str | None = None
    for key in ("obs_snap2", "fixed_obs_encoder", "obs_encoder"):
        if key in saved and saved[key] is not None:
            obs_enc_sd_raw = saved[key]
            snap_key = key
            break
    obs_enc_cfg = saved.get("obs_encoder_config") or meta.get("obs_encoder_config")
    explicit_mode = obs_mode_override or (meta.get("obs_mode") if isinstance(meta.get("obs_mode"), str) else None)
    if obs_enc_sd_raw is None and obs_enc_cfg is None:
        return None, None, explicit_mode, None

    obs_enc_sd = _strip_compile_prefix(obs_enc_sd_raw) if isinstance(obs_enc_sd_raw, Mapping) else {}
    if not obs_enc_sd and obs_enc_cfg is None and explicit_mode is None:
        return None, None, None, snap_key

    sc = importlib.import_module("cleanrl.td7.selves.selves_core")
    if isinstance(obs_enc_cfg, Mapping):
        cfg = dict(obs_enc_cfg)
        if obs_mode_override is not None:
            cfg["mode"] = "sincos_pitch" if obs_mode_override == "pitch_sincos" else obs_mode_override
        obs_enc = sc.ObsEncoder(**cfg)
    else:
        if "lin_proj.weight" in obs_enc_sd:
            lin_dim, obs_dim = obs_enc_sd["lin_proj.weight"].shape
            n_fourier = obs_enc_sd["fourier_proj.weight"].shape[0]
            obs_enc = sc.ObsEncoder(int(obs_dim), mode="rotinv_fourier", lin_dim=int(lin_dim), n_fourier=int(n_fourier))
        elif "zca_mu" in obs_enc_sd and "drift_P" in obs_enc_sd:
            obs_dim = obs_enc_sd["zca_mu"].shape[0]
            drift_max_modes = obs_enc_sd["drift_P"].shape[0]
            obs_enc = sc.ObsEncoder(int(obs_dim), mode="drift_fourier", drift_max_modes=int(drift_max_modes))
        elif "zca_mu" in obs_enc_sd and "fourier_proj.weight" in obs_enc_sd:
            obs_dim = obs_enc_sd["zca_mu"].shape[0]
            n_fourier = obs_enc_sd["fourier_proj.weight"].shape[0]
            obs_enc = sc.ObsEncoder(int(obs_dim), mode="zca_fourier", n_fourier=int(n_fourier))
        elif "zca_mu" in obs_enc_sd:
            obs_dim = obs_enc_sd["zca_mu"].shape[0]
            obs_enc = sc.ObsEncoder(int(obs_dim), mode="zca")
        elif "ln.weight" in obs_enc_sd:
            obs_dim = obs_enc_sd["ln.weight"].shape[0] // 3
            obs_enc = sc.ObsEncoder(int(obs_dim), mode="perdim_fourier")
        else:
            mode = explicit_mode or "raw"
            if mode == "pitch_sincos":
                mode = "sincos_pitch"
            obs_enc = sc.ObsEncoder(raw_obs_dim, mode=mode)
    if obs_enc_sd:
        obs_enc.load_state_dict(obs_enc_sd, strict=True)
    obs_enc.eval()
    host_obs = sc.HostObsEncoder(obs_enc)
    host_obs.refresh()
    return obs_enc, host_obs, obs_enc.mode, snap_key


class _AuditEncoder(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, zs_dim: int = 256, hdim: int = 256):
        super().__init__()
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

    def zs(self, state: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.zs1(state))
        z = F.elu(self.zs2(z))
        return _avg_l1_norm(self.zs3(z))

    def zsa(self, zs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.zsa1(torch.cat([zs, action], dim=-1)))
        z = F.elu(self.zsa2(z))
        return self.zsa3(z)


class _AuditActor(nn.Module):
    """Supports both want-conditioned TD7-Selves actors and unconditioned decoupled actors."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        want_dim: int,
        zs_dim: int = 256,
        hdim: int = 256,
        *,
        state_dependent: bool = False,
        use_zs: bool = True,
    ):
        super().__init__()
        self.state_dependent = state_dependent
        self.want_dim = want_dim
        self.use_zs = use_zs
        self.l0 = nn.Linear(state_dim + want_dim, hdim)
        l1_in = hdim + (zs_dim if use_zs else 0) + want_dim
        self.l1 = nn.Linear(l1_in, hdim)
        self.l2 = nn.Linear(hdim, hdim)
        self.l3 = nn.Linear(hdim, action_dim)
        if state_dependent:
            self.l3_logstd = nn.Linear(hdim, action_dim)

    def forward(
        self,
        state: torch.Tensor,
        zs: torch.Tensor | None = None,
        want: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x0 = torch.cat([state, want], dim=-1) if self.want_dim > 0 else state
        a = _avg_l1_norm(self.l0(x0))
        parts = [a]
        if self.use_zs:
            if zs is None:
                raise ValueError("Actor requires zs embedding")
            parts.append(zs)
        if self.want_dim > 0:
            parts.append(want)
        a = F.relu(self.l1(torch.cat(parts, dim=-1)))
        a = F.relu(self.l2(a))
        return torch.tanh(self.l3(a))


class _EnsembleLinear(nn.Module):
    def __init__(self, members: int, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(members, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(members, 1, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class _AuditCritic(nn.Module):
    """CPU mirror of TwinCritic / N-member successor-feature or scalar critic."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        want_dim: int,
        psi_dim: int,
        *,
        n_critics: int = 2,
        zs_dim: int = 256,
        hdim: int = 256,
        use_zs: bool = True,
    ):
        super().__init__()
        self.n_critics = n_critics
        self.hdim = hdim
        self.want_dim = want_dim
        self.use_zs = use_zs
        self.q0 = nn.Linear(state_dim + action_dim + want_dim, n_critics * hdim)
        q1_in = hdim + (2 * zs_dim if use_zs else 0) + want_dim
        self.q1 = _EnsembleLinear(n_critics, q1_in, hdim)
        self.q2 = _EnsembleLinear(n_critics, hdim, hdim)
        self.q3 = _EnsembleLinear(n_critics, hdim, psi_dim)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        zsa: torch.Tensor | None = None,
        zs: torch.Tensor | None = None,
        want: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = state.shape[0]
        q0_in = torch.cat([state, action, want], dim=-1) if self.want_dim > 0 else torch.cat([state, action], dim=-1)
        h = _avg_l1_norm(self.q0(q0_in).view(batch, self.n_critics, self.hdim)).transpose(0, 1)
        extra = []
        if self.use_zs:
            extra.extend([zsa, zs])
        if self.want_dim > 0:
            extra.append(want)
        if extra:
            emb = torch.cat(extra, dim=-1).expand(self.n_critics, batch, -1)
            h = torch.cat([h, emb], dim=2)
        h = F.elu(self.q1(h))
        h = F.elu(self.q2(h))
        return self.q3(h).transpose(0, 1)  # (batch, n_critics, psi_dim)


def _strip_compile_prefix(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}


def _build_encoder_from_sd(sd: Mapping[str, torch.Tensor]) -> tuple[_AuditEncoder, dict[str, int]]:
    clean = _strip_compile_prefix(sd)
    hdim, state_dim = clean["zs1.weight"].shape
    zs_dim = clean["zs3.weight"].shape[0]
    action_dim = clean["zsa1.weight"].shape[1] - zs_dim
    enc = _AuditEncoder(state_dim, action_dim, zs_dim=zs_dim, hdim=hdim)
    enc.load_state_dict(clean)
    enc.eval()
    return enc, {"state_dim": state_dim, "action_dim": action_dim, "zs_dim": zs_dim, "hdim": hdim}


def _build_actor_from_sd(
    sd: Mapping[str, torch.Tensor],
    state_dim: int,
    zs_dim: int,
) -> tuple[_AuditActor, dict[str, Any]]:
    clean = _strip_compile_prefix(sd)
    hdim, l0_in = clean["l0.weight"].shape
    want_dim = l0_in - state_dim
    if want_dim < 0:
        raise ValueError(f"Actor l0 input {l0_in} < state_dim {state_dim}")
    action_dim = clean["l3.weight"].shape[0]
    l1_in = clean["l1.weight"].shape[1]
    use_zs = (l1_in == hdim + zs_dim + want_dim) and zs_dim > 0
    if not use_zs and l1_in != hdim + want_dim:
        raise ValueError(
            f"Unexpected actor l1 input dim {l1_in} (hdim={hdim}, zs_dim={zs_dim}, want_dim={want_dim})"
        )
    state_dependent = "l3_logstd.weight" in clean
    actor = _AuditActor(
        state_dim,
        action_dim,
        want_dim,
        zs_dim=zs_dim,
        hdim=hdim,
        state_dependent=state_dependent,
        use_zs=use_zs,
    )
    actor.load_state_dict(clean)
    actor.eval()
    return actor, {
        "action_dim": action_dim,
        "want_dim": want_dim,
        "hdim": hdim,
        "use_zs": use_zs,
        "state_dependent": state_dependent,
    }


def _build_critic_from_sd(
    sd: Mapping[str, torch.Tensor],
    state_dim: int,
    action_dim: int,
    zs_dim: int,
) -> _AuditCritic:
    clean = _strip_compile_prefix(sd)
    n_critics, q1_in, hdim = clean["q1.weight"].shape
    q0_out, q0_in = clean["q0.weight"].shape
    if q0_out != n_critics * hdim:
        raise ValueError(f"Critic q0 output {q0_out} != n_critics*hdim ({n_critics}*{hdim})")
    want_dim = q0_in - state_dim - action_dim
    psi_dim = clean["q3.weight"].shape[2]
    use_zs = (q1_in == hdim + 2 * zs_dim + want_dim) and zs_dim > 0
    critic = _AuditCritic(
        state_dim,
        action_dim,
        want_dim,
        psi_dim,
        n_critics=n_critics,
        zs_dim=zs_dim,
        hdim=hdim,
        use_zs=use_zs,
    )
    critic.load_state_dict(clean)
    critic.eval()
    return critic


def _slice_ensemble_sd(sd: Mapping[str, torch.Tensor], index: int, n_members: int) -> dict[str, torch.Tensor]:
    """Slice member `index` from a batched 3D-weight EnsembleLinear state_dict into standard Linear shapes."""
    clean = _strip_compile_prefix(sd)
    out: dict[str, torch.Tensor] = {}
    for k, v in clean.items():
        if v.ndim == 3 and v.shape[0] == n_members:
            if k.endswith(".weight"):
                bias = clean.get(k[: -len(".weight")] + ".bias")
                w = v[index]
                # EnsembleLinear stores (members, in, out) so w.shape[-1] == out_features == bias.shape[-1];
                # nn.Linear expects (out, in). If already (out, in), keep orientation.
                if bias is not None and w.shape[0] == bias.shape[-1] and w.shape[1] != bias.shape[-1]:
                    out[k] = w.contiguous()
                else:
                    out[k] = w.T.contiguous()
            elif k.endswith(".bias"):
                out[k] = v[index].reshape(-1).contiguous()
            else:
                out[k] = v[index].contiguous()
        elif v.ndim == 2 and v.shape[0] == n_members and k.endswith(".bias"):
            out[k] = v[index].contiguous()
        else:
            out[k] = v
    return out


class _SingleUVFAPolicy:
    """Deterministic CPU policy for a fixed want vector on a UVFA (encoder + actor)."""

    def __init__(
        self,
        encoder: _AuditEncoder | None,
        actor: _AuditActor,
        want: np.ndarray | None,
        obs_mode: str,
        obs_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.encoder = encoder
        self.actor = actor
        self.want = None if want is None else torch.as_tensor(want, dtype=torch.float32).reshape(1, -1)
        self.obs_mode = obs_mode
        self.obs_transform = obs_transform

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        s_np = self.obs_transform(obs) if self.obs_transform is not None else transform_obs(obs, self.obs_mode)
        with torch.inference_mode():
            s = torch.from_numpy(np.asarray(s_np, dtype=np.float32)).reshape(1, -1)
            zs = self.encoder.zs(s) if (self.encoder is not None and self.actor.use_zs) else None
            act = self.actor(s, zs, self.want)
            return act[0].numpy()


class _UVFAGPIPolicy:
    """Generalized Policy Improvement over a candidate set of wants using min-critic Q_pay."""

    def __init__(
        self,
        encoder: _AuditEncoder | None,
        actor: _AuditActor,
        critic: _AuditCritic,
        wants: np.ndarray,
        want_names: list[str],
        obs_mode: str,
        *,
        pay_index: int = 0,
        q_reduce: str = "min",
        obs_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.encoder = encoder
        self.actor = actor
        self.critic = critic
        self.wants = torch.as_tensor(wants, dtype=torch.float32)
        self.want_names = list(want_names)
        self.obs_mode = obs_mode
        self.obs_transform = obs_transform
        self.pay_index = int(pay_index)
        self.q_reduce = q_reduce
        self.choice_counts: Counter[int] = Counter()
        self.total_steps = 0

    def reset_stats(self) -> None:
        self.choice_counts.clear()
        self.total_steps = 0

    def stats(self) -> tuple[float, dict[str, float]]:
        if self.total_steps == 0:
            return 0.0, {}
        non_pay = 1.0 - self.choice_counts.get(self.pay_index, 0) / self.total_steps
        top = {
            self.want_names[idx]: round(cnt / self.total_steps, 4)
            for idx, cnt in self.choice_counts.most_common(5)
        }
        return float(non_pay), top

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        s_np = self.obs_transform(obs) if self.obs_transform is not None else transform_obs(obs, self.obs_mode)
        m = self.wants.shape[0]
        with torch.inference_mode():
            s1 = torch.from_numpy(np.asarray(s_np, dtype=np.float32)).reshape(1, -1)
            s = s1.expand(m, -1)
            zs = self.encoder.zs(s1).expand(m, -1) if (self.encoder is not None and (self.actor.use_zs or self.critic.use_zs)) else None
            mu = self.actor(s, zs, self.wants)
            zsa = self.encoder.zsa(zs, mu) if (self.encoder is not None and self.critic.use_zs) else None
            psi = self.critic(s, mu, zsa, zs, self.wants)  # (m, n_critics, psi_dim)
            q_pay_all = psi[:, :, 0]
            q_pay = q_pay_all.min(dim=1).values if self.q_reduce == "min" else q_pay_all.mean(dim=1)
            best = int(q_pay.argmax().item())
            self.choice_counts[best] += 1
            self.total_steps += 1
            return mu[best].numpy()


class _EnsembleGPIPolicy:
    """GPI policy over a decoupled ensemble of M independent (encoder, actor, critic) selves."""

    def __init__(
        self,
        encoders: list[_AuditEncoder | None],
        actors: list[_AuditActor],
        critics: list[_AuditCritic],
        names: list[str],
        obs_mode: str,
        *,
        pay_index: int = 0,
        q_reduce: str = "min",
        obs_transform: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.encoders = encoders
        self.actors = actors
        self.critics = critics
        self.names = list(names)
        self.obs_mode = obs_mode
        self.obs_transform = obs_transform
        self.pay_index = int(pay_index)
        self.q_reduce = q_reduce
        self.choice_counts: Counter[int] = Counter()
        self.total_steps = 0

    def reset_stats(self) -> None:
        self.choice_counts.clear()
        self.total_steps = 0

    def stats(self) -> tuple[float, dict[str, float]]:
        if self.total_steps == 0:
            return 0.0, {}
        non_pay = 1.0 - self.choice_counts.get(self.pay_index, 0) / self.total_steps
        top = {
            self.names[idx]: round(cnt / self.total_steps, 4)
            for idx, cnt in self.choice_counts.most_common(5)
        }
        return float(non_pay), top

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        s_np = self.obs_transform(obs) if self.obs_transform is not None else transform_obs(obs, self.obs_mode)
        with torch.inference_mode():
            s = torch.from_numpy(np.asarray(s_np, dtype=np.float32)).reshape(1, -1)
            best_idx = self.pay_index
            best_q = -float("inf")
            best_act = None
            cached_zs: dict[int, torch.Tensor] = {}
            for i, (enc, act, crit) in enumerate(zip(self.encoders, self.actors, self.critics)):
                zs = None
                if enc is not None and (act.use_zs or crit.use_zs):
                    key = id(enc)
                    zs = cached_zs.get(key)
                    if zs is None:
                        zs = cached_zs[key] = enc.zs(s)
                mu = act(s, zs, None)
                zsa = enc.zsa(zs, mu) if (enc is not None and crit.use_zs) else None
                psi = crit(s, mu, zsa, zs, None)  # (1, n_critics, psi_dim)
                q_all = psi[0, :, 0]
                q_val = float(q_all.min().item() if self.q_reduce == "min" else q_all.mean().item())
                if q_val > best_q:
                    best_q = q_val
                    best_idx = i
                    best_act = mu[0].numpy()
            self.choice_counts[best_idx] += 1
            self.total_steps += 1
            return best_act


class _TrackedHostGPIPolicy:
    """Thin wrapper around `selves_core.HostGPIPolicy` tracking per-self selection stats."""

    def __init__(
        self,
        host_gpi: Any,
        names: list[str],
        *,
        pay_index: int = 0,
        actor_wants: np.ndarray | None = None,
        critic_wants: np.ndarray | None = None,
        target_want: np.ndarray | None = None,
    ):
        self.host_gpi = host_gpi
        self.names = list(names)
        self.pay_index = int(pay_index)
        self.actor_wants = actor_wants
        self.critic_wants = critic_wants
        self.target_want = target_want
        self.choice_counts: Counter[int] = Counter()
        self.total_steps = 0

    def reset_stats(self) -> None:
        self.choice_counts.clear()
        self.total_steps = 0

    def stats(self) -> tuple[float, dict[str, float]]:
        if self.total_steps == 0:
            return 0.0, {}
        non_pay = 1.0 - self.choice_counts.get(self.pay_index, 0) / self.total_steps
        top = {
            self.names[idx]: round(cnt / self.total_steps, 4)
            for idx, cnt in self.choice_counts.most_common(5)
        }
        return float(non_pay), top

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        batch = 1 if arr.ndim == 1 else arr.shape[0]
        aw = None
        if self.actor_wants is not None:
            aw = np.broadcast_to(
                self.actor_wants[:, None, :], (self.actor_wants.shape[0], batch, self.actor_wants.shape[1])
            )
        cw = None
        if self.critic_wants is not None:
            cw = np.broadcast_to(
                self.critic_wants[:, None, :], (self.critic_wants.shape[0], batch, self.critic_wants.shape[1])
            )
        action, best_k, _ = self.host_gpi(
            arr,
            target_want=self.target_want,
            actor_wants=aw,
            critic_wants=cw,
            raw=True,
        )
        if arr.ndim == 1:
            self.choice_counts[int(best_k)] += 1
            self.total_steps += 1
        else:
            for k_val in np.asarray(best_k).ravel():
                self.choice_counts[int(k_val)] += 1
            self.total_steps += batch
        return np.asarray(action, dtype=np.float32)


def _to_f32_array(val: Any) -> np.ndarray | None:
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(val, dtype=np.float32)


def _resolve_self_conds(
    saved: Mapping[str, Any],
    meta: Mapping[str, Any],
    num_selves: int,
    want_dim: int,
    pay_index: int,
    keys: Sequence[str],
) -> np.ndarray | None:
    """Resolve `(K, want_dim)` per-self conditioning (e.g., `[1, 0]` pay, `[cos(theta), sin(theta)]` niches)."""
    if want_dim <= 0:
        return None
    arr: np.ndarray | None = None
    for key in keys:
        if key in saved and saved[key] is not None:
            arr = _to_f32_array(saved[key])
            break
        if key in meta and meta[key] is not None:
            arr = _to_f32_array(meta[key])
            break
    if arr is None:
        out = np.zeros((num_selves, want_dim), dtype=np.float32)
        out[pay_index, 0] = 1.0
        others = [i for i in range(num_selves) if i != pay_index]
        if want_dim == 2 and others:
            thetas = np.linspace(0.0, math.pi / 2.0, len(others) + 1)[1:]
            for idx, th in zip(others, thetas):
                out[idx, 0] = math.cos(float(th))
                out[idx, 1] = math.sin(float(th))
        else:
            for j, idx in enumerate(others):
                if want_dim == 1:
                    out[idx, 0] = 1.0
                else:
                    out[idx, 0] = math.cos(math.pi / 4.0)
                    out[idx, 1 + (j % (want_dim - 1))] = math.sin(math.pi / 4.0)
        return out
    if arr.ndim == 1:
        if arr.shape[0] != want_dim:
            raise ValueError(f"Expected conditioning dim {want_dim}, got shape {arr.shape}")
        return np.broadcast_to(arr[None, :], (num_selves, want_dim)).copy()
    if arr.ndim == 3 and arr.shape[1] == 1:
        arr = arr[:, 0, :]
    if arr.ndim != 2 or arr.shape != (num_selves, want_dim):
        raise ValueError(f"Expected per-self conditioning shape ({num_selves}, {want_dim}), got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


@dataclass
class AuditablePolicyBundle:
    """Unified CPU policy handle consumed by `audit_physics`."""

    pay_policy: Callable[[np.ndarray], np.ndarray]
    gpi_policy: Callable[[np.ndarray], np.ndarray] | None = None
    niche_policies: dict[str, Callable[[np.ndarray], np.ndarray]] = field(default_factory=dict)
    role_label: str = "pay"
    env_id: str | None = None
    obs_mode: str = "raw"
    ortho_seed: int | None = None
    ortho_Q: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Optional UVFA refinement hook: build finer angle candidates for top sensors after pass-1 screening.
    _uvfa_refine_fn: Callable[
        [list[str]], tuple[dict[str, Callable[[np.ndarray], np.ndarray]], np.ndarray | None, list[str]]
    ] | None = None


def _default_axis_wants(
    want_dim: int,
    *,
    angles: Sequence[int] = (45, 90),
    focus_sensors: Sequence[int] = (),
    focus_angles: Sequence[int] = (15, 30, 45, 60, 75, 90),
) -> tuple[np.ndarray, list[str]]:
    """Build pure pay + signed axis rays over auxiliary coordinates."""
    wants = [np.eye(want_dim, dtype=np.float32)[0]]
    names = ["pay"]
    seen: set[str] = {"pay"}
    focus_set = {int(s) for s in focus_sensors if 0 <= int(s) < want_dim - 1}
    for sensor_idx in range(want_dim - 1):
        ang_list = focus_angles if sensor_idx in focus_set else angles
        for sign in (1, -1):
            for deg in ang_list:
                name = f"{'+' if sign > 0 else '-'}{sensor_idx}@{deg}"
                if name in seen:
                    continue
                seen.add(name)
                w = np.zeros(want_dim, dtype=np.float32)
                w[0] = math.cos(math.radians(deg))
                w[1 + sensor_idx] = sign * math.sin(math.radians(deg))
                wants.append(w)
                names.append(name)
    return np.stack(wants, axis=0), names


def _extract_meta(saved: Mapping[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for key in ("args", "config", "meta", "metadata"):
        sub = saved.get(key)
        if isinstance(sub, Mapping):
            meta.update(sub)
    for key in (
        "env_id",
        "obs_mode",
        "ortho_seed",
        "obs_rotation_seed",
        "ortho_Q",
        "obs_rotation",
        "pay_index",
        "want_names",
        "self_names",
        "sensor",
    ):
        if key in saved and saved[key] is not None:
            meta[key] = saved[key]
    return meta


def _infer_obs_mode(meta: Mapping[str, Any], state_dim: int, raw_obs_dim: int) -> str:
    explicit = meta.get("obs_mode")
    if isinstance(explicit, str) and explicit:
        return explicit
    if state_dim == raw_obs_dim:
        return "raw"
    if state_dim == raw_obs_dim + 1:
        return "pitch_sincos"
    raise ValueError(
        f"Cannot infer obs_mode: checkpoint state_dim={state_dim} vs env raw_obs_dim={raw_obs_dim}. "
        "Pass obs_mode explicitly or include obs_mode in the checkpoint."
    )


def _load_bundle_via_trainer(
    trainer_path: str | Path,
    saved: Mapping[str, Any],
    env_id: str,
) -> AuditablePolicyBundle:
    """Explicit trainer fallback matching legacy physics_check.py CLI."""
    spec = importlib.util.spec_from_file_location("_audit_trainer", str(trainer_path))
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load trainer module from {trainer_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_audit_trainer"] = mod
    spec.loader.exec_module(mod)
    k = saved["fixed_encoder"]["zs1.weight"].shape[1]
    act_dim = saved["actor"]["l3.weight"].shape[0]
    want_dim = saved["actor"]["l0.weight"].shape[1] - k
    sd_noise = "l3_logstd.weight" in saved["actor"]
    encoder = mod.Encoder(k, act_dim)
    actor = mod.Actor(k, act_dim, want_dim, state_dependent=sd_noise)
    encoder.load_state_dict(saved["fixed_encoder"])
    actor.load_state_dict(saved["actor"])
    host = mod.HostPolicy(encoder, actor)
    host.refresh()
    sense_fn = getattr(mod, "sense", lambda x: np.asarray(x, dtype=np.float32))
    pay_want = np.eye(want_dim, dtype=np.float32)[:1]
    return AuditablePolicyBundle(
        pay_policy=lambda obs: host(sense_fn(np.asarray(obs, dtype=np.float32)[None]), pay_want)[0][0],
        env_id=env_id,
        obs_mode="pitch_sincos" if hasattr(mod, "sense") else "raw",
        metadata={"loader": "trainer_module", "trainer_path": str(trainer_path), "state_dim": k, "want_dim": want_dim},
    )


def load_policy_bundle(
    source: str | Path | Mapping[str, Any] | Callable[[np.ndarray], np.ndarray] | AuditablePolicyBundle,
    *,
    env_id: str = "HalfCheetah-v4",
    obs_mode: str | None = None,
    trainer_path: str | Path | None = None,
    q_reduce: str = "min",
) -> AuditablePolicyBundle:
    """Load a callable, checkpoint path, or saved state dict into an `AuditablePolicyBundle` (CPU-only)."""
    if isinstance(source, AuditablePolicyBundle):
        return source
    if callable(source):
        return AuditablePolicyBundle(
            pay_policy=source,
            role_label="policy",
            env_id=env_id,
            obs_mode=obs_mode or "raw",
            metadata={"loader": "callable"},
        )
    if isinstance(source, Mapping) and source and all(callable(v) for v in source.values()):
        items = dict(source)
        pay_fn = items.pop("pay", None)
        gpi_fn = items.pop("gpi", None)
        if pay_fn is None:
            first_key = next(iter(items))
            pay_fn = items.pop(first_key)
            role = first_key
        else:
            role = "pay"
        return AuditablePolicyBundle(
            pay_policy=pay_fn,
            gpi_policy=gpi_fn,
            niche_policies=items,
            role_label=role,
            env_id=env_id,
            obs_mode=obs_mode or "raw",
            metadata={"loader": "callable_dict", "roles": [role] + (["gpi"] if gpi_fn else []) + list(items)},
        )

    ckpt_path: str | None = None
    if isinstance(source, (str, Path)):
        ckpt_path = str(source)
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    elif isinstance(source, Mapping):
        saved = source
    else:
        raise TypeError(f"Unsupported policy/checkpoint source type: {type(source)!r}")

    if trainer_path is not None:
        return _load_bundle_via_trainer(trainer_path, saved, env_id)

    # Optional native hook if selves_core defines one.
    try:
        selves_core = importlib.import_module("cleanrl.td7.selves.selves_core")
        hook = getattr(selves_core, "load_audit_bundle", None)
        if callable(hook):
            bundle = hook(saved, env_id=env_id, obs_mode=obs_mode)
            if isinstance(bundle, AuditablePolicyBundle):
                return bundle
    except ImportError:
        pass

    meta = _extract_meta(saved)
    resolved_env_id = str(meta.get("env_id") or env_id)
    probe_env = gym.make(resolved_env_id)
    raw_obs_dim = int(np.prod(probe_env.observation_space.shape))
    env_action_dim = int(np.prod(probe_env.action_space.shape))
    probe_env.close()

    obs_enc_mod, obs_transform, obs_enc_mode, obs_snap_key = _build_obs_encoder_if_present(
        saved, meta, raw_obs_dim, obs_mode_override=obs_mode
    )

    ortho_q_raw = meta.get("ortho_Q")
    if ortho_q_raw is None:
        ortho_q_raw = meta.get("obs_rotation")
    ortho_q = None if ortho_q_raw is None else np.asarray(ortho_q_raw, dtype=np.float64)
    ortho_seed_raw = meta.get("ortho_seed")
    if ortho_seed_raw is None:
        ortho_seed_raw = meta.get("obs_rotation_seed")
    ortho_seed = None if ortho_seed_raw is None else int(ortho_seed_raw)
    if ortho_seed is not None and ortho_seed < 0:
        ortho_seed = None

    # ---- Path A: Decoupled ensemble saved as list/dict of per-self actors ----
    if "actors" in saved and isinstance(saved["actors"], (list, tuple)):
        actor_sds = list(saved["actors"])
        m = len(actor_sds)
        if m == 0:
            raise ValueError("Checkpoint 'actors' list is empty")
        pay_index = int(meta.get("pay_index", 0))
        enc_list: list[_AuditEncoder | None] = []
        if "fixed_encoders" in saved and isinstance(saved["fixed_encoders"], (list, tuple)):
            enc_infos = [_build_encoder_from_sd(sd) for sd in saved["fixed_encoders"]]
            enc_list = [e for e, _ in enc_infos]
            state_dim = enc_infos[0][1]["state_dim"]
            zs_dim = enc_infos[0][1]["zs_dim"]
        elif "fixed_encoder" in saved or "encoder" in saved:
            enc_sd = saved["fixed_encoder"] if "fixed_encoder" in saved else saved["encoder"]
            shared_enc, enc_info = _build_encoder_from_sd(enc_sd)
            enc_list = [shared_enc] * m
            state_dim = enc_info["state_dim"]
            zs_dim = enc_info["zs_dim"]
        else:
            enc_list = [None] * m
            state_dim = _strip_compile_prefix(actor_sds[0])["l0.weight"].shape[1]
            zs_dim = 0

        resolved_obs_mode = obs_enc_mode or obs_mode or _infer_obs_mode(meta, state_dim, raw_obs_dim)
        actors = [_build_actor_from_sd(sd, state_dim, zs_dim)[0] for sd in actor_sds]
        action_dim = actors[0].l3.out_features

        critics: list[_AuditCritic] = []
        if "critics" in saved and isinstance(saved["critics"], (list, tuple)):
            critics = [_build_critic_from_sd(sd, state_dim, action_dim, zs_dim) for sd in saved["critics"]]
        elif "critic" in saved and isinstance(saved["critic"], Mapping):
            shared_crit = _build_critic_from_sd(saved["critic"], state_dim, action_dim, zs_dim)
            critics = [shared_crit] * m

        names = list(meta.get("self_names") or meta.get("want_names") or [f"self_{i}" for i in range(m)])
        if len(names) < m:
            names.extend(f"self_{i}" for i in range(len(names), m))
        names[pay_index] = "pay"

        pay_policy = _SingleUVFAPolicy(enc_list[pay_index], actors[pay_index], None, resolved_obs_mode, obs_transform)
        niche_policies = {
            names[i]: _SingleUVFAPolicy(enc_list[i], actors[i], None, resolved_obs_mode, obs_transform)
            for i in range(m)
            if i != pay_index
        }
        gpi_policy = (
            _EnsembleGPIPolicy(
                enc_list, actors, critics, names, resolved_obs_mode,
                pay_index=pay_index, q_reduce=q_reduce, obs_transform=obs_transform,
            )
            if len(critics) == m
            else None
        )
        return AuditablePolicyBundle(
            pay_policy=pay_policy,
            gpi_policy=gpi_policy,
            niche_policies=niche_policies,
            env_id=resolved_env_id,
            obs_mode=resolved_obs_mode,
            ortho_seed=ortho_seed,
            ortho_Q=ortho_q,
            metadata={
                "loader": "decoupled_ensemble_list",
                "checkpoint_path": ckpt_path,
                "num_selves": m,
                "state_dim": state_dim,
                "action_dim": action_dim,
                "obs_mode": resolved_obs_mode,
                "has_gpi": gpi_policy is not None,
            },
        )

    # ---- Path B: Batched 3D-weight EnsembleActor in saved["ensemble_actor"] or saved["actor"] ----
    actor_raw = saved["ensemble_actor"] if saved.get("ensemble_actor") is not None else saved["actor"]
    actor_sd = _strip_compile_prefix(actor_raw)
    if actor_sd["l0.weight"].ndim == 3:
        m = int(actor_sd["l0.weight"].shape[0])
        pay_index = int(meta.get("pay_index", 0))
        enc_src = saved["fixed_encoder"] if saved.get("fixed_encoder") is not None else saved.get("encoder")
        crit_src = saved["ensemble_critic"] if saved.get("ensemble_critic") is not None else saved.get("critic")

        # Native fast path for `selves_core` fused EnsembleActor + EnsembleCritic (+ ObsEncoder).
        is_selves_core_ensemble = (
            enc_src is not None
            and "l3_logstd.weight" not in actor_sd
            and int(actor_sd["l3.weight"].shape[-1]) in (env_action_dim, 2 * env_action_dim)
        )
        if is_selves_core_ensemble:
            sc = importlib.import_module("cleanrl.td7.selves.selves_core")
            enc_clean = _strip_compile_prefix(enc_src)
            hdim_e, state_dim = enc_clean["zs1.weight"].shape
            zs_dim = enc_clean["zs3.weight"].shape[0]
            action_dim = enc_clean["zsa1.weight"].shape[1] - zs_dim
            sc_enc = sc.Encoder(state_dim, action_dim, zs_dim=zs_dim, hdim=hdim_e)
            sc_enc.load_state_dict(enc_clean)
            sc_enc.eval()

            actor_want_dim = int(actor_sd["l0.weight"].shape[1]) - state_dim
            actor_hdim = int(actor_sd["l0.weight"].shape[2])
            state_dep = int(actor_sd["l3.weight"].shape[2]) == 2 * action_dim
            sc_actor = sc.EnsembleActor(
                m, state_dim, action_dim, want_dim=actor_want_dim, zs_dim=zs_dim, hdim=actor_hdim,
                state_dependent=state_dep,
            )
            sc_actor.load_state_dict(actor_sd)
            sc_actor.eval()

            resolved_obs_mode = obs_enc_mode or obs_mode or _infer_obs_mode(meta, state_dim, raw_obs_dim)
            if obs_enc_mod is None:
                sc_mode = "sincos_pitch" if resolved_obs_mode == "pitch_sincos" else resolved_obs_mode
                obs_enc_mod = sc.ObsEncoder(raw_obs_dim, mode=sc_mode).eval()

            actor_wants_np = _resolve_self_conds(
                saved, meta, m, actor_want_dim, pay_index, ("actor_wants", "eval_self_conds", "self_conds", "wants")
            )

            names = list(meta.get("self_names") or meta.get("want_names") or [f"self_{i}" for i in range(m)])
            if len(names) < m:
                names.extend(f"self_{i}" for i in range(len(names), m))
            names[pay_index] = "pay"

            host_ens = sc.HostEnsemblePolicy(sc_enc, sc_actor, obs_enc_mod)
            host_ens.refresh()

            def _make_member_fn(idx: int) -> Callable[[np.ndarray], np.ndarray]:
                w_i = None if (actor_wants_np is None or actor_want_dim == 0) else actor_wants_np[idx]
                return lambda obs, _i=idx, _w=w_i: host_ens.act_self(obs, _i, want=_w, raw=True)[0]

            pay_policy = _make_member_fn(pay_index)
            niche_policies = {names[i]: _make_member_fn(i) for i in range(m) if i != pay_index}

            gpi_policy = None
            n_critics = 0
            crit_want_dim = 0
            if isinstance(crit_src, Mapping):
                crit_clean = _strip_compile_prefix(crit_src)
                if crit_clean["q0.weight"].ndim == 3 and crit_clean["q0.weight"].shape[0] % m == 0:
                    total_members = int(crit_clean["q0.weight"].shape[0])
                    n_critics = total_members // m
                    crit_hdim = int(crit_clean["q0.weight"].shape[2])
                    crit_out_dim = int(crit_clean["q3.weight"].shape[2])
                    crit_want_dim = int(crit_clean["q0.weight"].shape[1]) - state_dim - action_dim
                    sc_critic = sc.EnsembleCritic(
                        m, state_dim, action_dim, crit_out_dim, want_dim=crit_want_dim,
                        zs_dim=zs_dim, hdim=crit_hdim, num_critics=n_critics,
                    )
                    sc_critic.load_state_dict(crit_clean)
                    sc_critic.eval()
                    critic_wants_np = _resolve_self_conds(
                        saved,
                        meta,
                        m,
                        crit_want_dim,
                        pay_index,
                        ("critic_wants", "eval_self_conds", "actor_wants", "self_conds", "wants"),
                    )
                    target_want_np = _to_f32_array(
                        saved.get("gpi_target_want")
                        if saved.get("gpi_target_want") is not None
                        else saved.get("target_want")
                    )
                    host_gpi = sc.HostGPIPolicy(sc_enc, sc_actor, sc_critic, obs_enc_mod, critic_reduce=q_reduce)
                    host_gpi.refresh()
                    gpi_policy = _TrackedHostGPIPolicy(
                        host_gpi,
                        names,
                        pay_index=pay_index,
                        actor_wants=actor_wants_np,
                        critic_wants=critic_wants_np,
                        target_want=target_want_np,
                    )

            return AuditablePolicyBundle(
                pay_policy=pay_policy,
                gpi_policy=gpi_policy,
                niche_policies=niche_policies,
                env_id=resolved_env_id,
                obs_mode=resolved_obs_mode,
                ortho_seed=ortho_seed,
                ortho_Q=ortho_q,
                metadata={
                    "loader": "selves_core_ensemble",
                    "checkpoint_path": ckpt_path,
                    "obs_snap_key": obs_snap_key,
                    "num_selves": m,
                    "n_critics": n_critics,
                    "state_dim": state_dim,
                    "action_dim": action_dim,
                    "want_dim": actor_want_dim,
                    "critic_want_dim": crit_want_dim,
                    "obs_mode": resolved_obs_mode,
                    "has_gpi": gpi_policy is not None,
                },
            )

        shared_enc = None
        zs_dim = 0
        if enc_src is not None:
            shared_enc, enc_info = _build_encoder_from_sd(enc_src)
            state_dim = enc_info["state_dim"]
            zs_dim = enc_info["zs_dim"]
        else:
            state_dim = int(actor_sd["l0.weight"].shape[1])
        resolved_obs_mode = obs_enc_mode or obs_mode or _infer_obs_mode(meta, state_dim, raw_obs_dim)
        actors = [_build_actor_from_sd(_slice_ensemble_sd(actor_sd, i, m), state_dim, zs_dim)[0] for i in range(m)]
        action_dim = actors[0].l3.out_features
        enc_list = [shared_enc] * m
        critics = []
        if "critics" in saved and isinstance(saved["critics"], (list, tuple)):
            critics = [_build_critic_from_sd(sd, state_dim, action_dim, zs_dim) for sd in saved["critics"]]
        elif "critic" in saved and isinstance(saved["critic"], Mapping):
            crit_sd = _strip_compile_prefix(saved["critic"])
            q1_m = crit_sd["q1.weight"].shape[0]
            if q1_m == 2 * m and crit_sd["q0.weight"].ndim == 2:
                # Split (2*m) twin critics across m members: member i gets critics [2*i, 2*i+1].
                hdim = crit_sd["q1.weight"].shape[2]
                for i in range(m):
                    sub = {
                        "q0.weight": crit_sd["q0.weight"][2 * i * hdim : 2 * (i + 1) * hdim].contiguous(),
                        "q0.bias": crit_sd["q0.bias"][2 * i * hdim : 2 * (i + 1) * hdim].contiguous(),
                        "q1.weight": crit_sd["q1.weight"][2 * i : 2 * (i + 1)].contiguous(),
                        "q1.bias": crit_sd["q1.bias"][2 * i : 2 * (i + 1)].contiguous(),
                        "q2.weight": crit_sd["q2.weight"][2 * i : 2 * (i + 1)].contiguous(),
                        "q2.bias": crit_sd["q2.bias"][2 * i : 2 * (i + 1)].contiguous(),
                        "q3.weight": crit_sd["q3.weight"][2 * i : 2 * (i + 1)].contiguous(),
                        "q3.bias": crit_sd["q3.bias"][2 * i : 2 * (i + 1)].contiguous(),
                    }
                    critics.append(_build_critic_from_sd(sub, state_dim, action_dim, zs_dim))
            elif q1_m == 2 * m and crit_sd["q0.weight"].ndim == 3 and crit_sd["q0.weight"].shape[0] == 2 * m:
                for i in range(m):
                    q0_w = torch.cat([crit_sd["q0.weight"][2 * i].T, crit_sd["q0.weight"][2 * i + 1].T], dim=0)
                    q0_b = torch.cat(
                        [crit_sd["q0.bias"][2 * i].reshape(-1), crit_sd["q0.bias"][2 * i + 1].reshape(-1)], dim=0
                    )
                    sub = {
                        "q0.weight": q0_w.contiguous(),
                        "q0.bias": q0_b.contiguous(),
                        "q1.weight": crit_sd["q1.weight"][2 * i : 2 * (i + 1)].contiguous(),
                        "q1.bias": crit_sd["q1.bias"][2 * i : 2 * (i + 1)].contiguous(),
                        "q2.weight": crit_sd["q2.weight"][2 * i : 2 * (i + 1)].contiguous(),
                        "q2.bias": crit_sd["q2.bias"][2 * i : 2 * (i + 1)].contiguous(),
                        "q3.weight": crit_sd["q3.weight"][2 * i : 2 * (i + 1)].contiguous(),
                        "q3.bias": crit_sd["q3.bias"][2 * i : 2 * (i + 1)].contiguous(),
                    }
                    critics.append(_build_critic_from_sd(sub, state_dim, action_dim, zs_dim))
            elif q1_m == m and crit_sd["q0.weight"].ndim == 3 and crit_sd["q0.weight"].shape[0] == m:
                for i in range(m):
                    sub = {
                        "q0.weight": crit_sd["q0.weight"][i].T.contiguous(),
                        "q0.bias": crit_sd["q0.bias"][i].reshape(-1).contiguous(),
                        "q1.weight": crit_sd["q1.weight"][i : i + 1].contiguous(),
                        "q1.bias": crit_sd["q1.bias"][i : i + 1].contiguous(),
                        "q2.weight": crit_sd["q2.weight"][i : i + 1].contiguous(),
                        "q2.bias": crit_sd["q2.bias"][i : i + 1].contiguous(),
                        "q3.weight": crit_sd["q3.weight"][i : i + 1].contiguous(),
                        "q3.bias": crit_sd["q3.bias"][i : i + 1].contiguous(),
                    }
                    critics.append(_build_critic_from_sd(sub, state_dim, action_dim, zs_dim))
            else:
                critics = [_build_critic_from_sd(crit_sd, state_dim, action_dim, zs_dim)] * m
        names = list(meta.get("self_names") or meta.get("want_names") or [f"self_{i}" for i in range(m)])
        names[pay_index] = "pay"
        pay_policy = _SingleUVFAPolicy(shared_enc, actors[pay_index], None, resolved_obs_mode, obs_transform)
        niche_policies = {
            names[i]: _SingleUVFAPolicy(shared_enc, actors[i], None, resolved_obs_mode, obs_transform)
            for i in range(m)
            if i != pay_index
        }
        gpi_policy = (
            _EnsembleGPIPolicy(
                enc_list, actors, critics, names, resolved_obs_mode,
                pay_index=pay_index, q_reduce=q_reduce, obs_transform=obs_transform,
            )
            if len(critics) == m
            else None
        )
        return AuditablePolicyBundle(
            pay_policy=pay_policy,
            gpi_policy=gpi_policy,
            niche_policies=niche_policies,
            env_id=resolved_env_id,
            obs_mode=resolved_obs_mode,
            ortho_seed=ortho_seed,
            ortho_Q=ortho_q,
            metadata={
                "loader": "decoupled_ensemble_batched",
                "checkpoint_path": ckpt_path,
                "num_selves": m,
                "state_dim": state_dim,
                "action_dim": action_dim,
                "obs_mode": resolved_obs_mode,
                "has_gpi": gpi_policy is not None,
            },
        )

    # ---- Path C: Standard UVFA (td7_selves_v1/v2/v3 or selves_core UVFA) ----
    enc_src = saved.get("fixed_encoder", saved.get("encoder"))
    if enc_src is not None:
        encoder, enc_info = _build_encoder_from_sd(enc_src)
        state_dim = enc_info["state_dim"]
        zs_dim = enc_info["zs_dim"]
    else:
        encoder = None
        state_dim = raw_obs_dim
        zs_dim = 0
    actor, act_info = _build_actor_from_sd(actor_sd, state_dim, zs_dim)
    action_dim = act_info["action_dim"]
    want_dim = act_info["want_dim"]
    resolved_obs_mode = obs_enc_mode or obs_mode or _infer_obs_mode(meta, state_dim, raw_obs_dim)

    critic = None
    if "critic" in saved and isinstance(saved["critic"], Mapping):
        critic = _build_critic_from_sd(saved["critic"], state_dim, action_dim, zs_dim)

    # Candidate wants for niche screening and GPI.
    if want_dim == 0:
        pay_policy = _SingleUVFAPolicy(encoder, actor, None, resolved_obs_mode, obs_transform)
        return AuditablePolicyBundle(
            pay_policy=pay_policy,
            env_id=resolved_env_id,
            obs_mode=resolved_obs_mode,
            ortho_seed=ortho_seed,
            ortho_Q=ortho_q,
            metadata={
                "loader": "single_actor",
                "checkpoint_path": ckpt_path,
                "state_dim": state_dim,
                "action_dim": action_dim,
                "want_dim": 0,
                "obs_mode": resolved_obs_mode,
            },
        )

    if "wants" in saved and saved["wants"] is not None:
        wants_arr = np.asarray(saved["wants"], dtype=np.float32)
        want_names = list(meta.get("want_names") or [f"want_{i}" for i in range(len(wants_arr))])
        # Ensure pure pay e_0 is at index 0.
        pay_vec = np.eye(want_dim, dtype=np.float32)[0]
        if not np.allclose(wants_arr[0], pay_vec, atol=1e-5):
            wants_arr = np.vstack([pay_vec[None, :], wants_arr])
            want_names = ["pay"] + want_names
        else:
            want_names[0] = "pay"
        refine_fn = None
    else:
        focus: list[int] = []
        if meta.get("sensor") is not None and int(meta["sensor"]) >= 0:
            focus.append(int(meta["sensor"]))
        if "interest" in saved and saved["interest"] is not None:
            interest = np.asarray(saved["interest"], dtype=np.float64).ravel()
            if interest.size == 2 * (want_dim - 1):
                top_rays = np.argsort(-interest)[:2]
                focus.extend(int(r % (want_dim - 1)) for r in top_rays)
        wants_arr, want_names = _default_axis_wants(want_dim, angles=(45, 90), focus_sensors=focus)

        def _refine(
            top_niche_names: list[str],
        ) -> tuple[dict[str, Callable[[np.ndarray], np.ndarray]], np.ndarray | None, list[str]]:
            sensors: set[int] = set()
            for nm in top_niche_names:
                m_obj = re.match(r"^[+\-](\d+)@", nm)
                if m_obj:
                    sensors.add(int(m_obj.group(1)))
            if not sensors:
                return {}, None, []
            fine_w, fine_names = _default_axis_wants(
                want_dim,
                angles=(),
                focus_sensors=sorted(sensors),
                focus_angles=(15, 30, 60, 75),
            )
            existing = set(want_names)
            new_policies: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
            new_ws: list[np.ndarray] = []
            new_nms: list[str] = []
            for nm, w in zip(fine_names[1:], fine_w[1:]):
                if nm not in existing:
                    new_policies[nm] = _SingleUVFAPolicy(encoder, actor, w, resolved_obs_mode, obs_transform)
                    new_ws.append(w)
                    new_nms.append(nm)
            return new_policies, (np.stack(new_ws, axis=0) if new_ws else None), new_nms

        refine_fn = _refine

    pay_policy = _SingleUVFAPolicy(encoder, actor, wants_arr[0], resolved_obs_mode, obs_transform)
    niche_policies = {
        nm: _SingleUVFAPolicy(encoder, actor, w, resolved_obs_mode, obs_transform)
        for nm, w in zip(want_names[1:], wants_arr[1:])
    }
    gpi_policy = (
        _UVFAGPIPolicy(
            encoder,
            actor,
            critic,
            wants_arr,
            want_names,
            resolved_obs_mode,
            pay_index=0,
            q_reduce=q_reduce,
            obs_transform=obs_transform,
        )
        if critic is not None
        else None
    )

    return AuditablePolicyBundle(
        pay_policy=pay_policy,
        gpi_policy=gpi_policy,
        niche_policies=niche_policies,
        env_id=resolved_env_id,
        obs_mode=resolved_obs_mode,
        ortho_seed=ortho_seed,
        ortho_Q=ortho_q,
        metadata={
            "loader": "uvfa_td7_selves",
            "checkpoint_path": ckpt_path,
            "obs_snap_key": obs_snap_key,
            "state_dim": state_dim,
            "action_dim": action_dim,
            "want_dim": want_dim,
            "zs_dim": zs_dim,
            "hdim": act_info["hdim"],
            "state_dependent": act_info["state_dependent"],
            "n_critics": critic.n_critics if critic is not None else 0,
            "num_candidate_wants": len(want_names),
            "obs_mode": resolved_obs_mode,
            "has_gpi": gpi_policy is not None,
        },
        _uvfa_refine_fn=refine_fn,
    )


@dataclass
class DivideAudit:
    divide: int
    episodes: int
    pay_mean: float
    pay_std: float
    pay_min: float
    pay_max: float
    ep_len_mean: float
    turns_mean: float
    turns_abs_mean: float
    peak_joint_speed: float
    deepest_contact_cm: float
    energy_gain_per_work_mean: float
    energy_gain_per_work_max: float
    total_motor_work_mean: float
    peak_energy_gain_mean: float
    gpi_non_pay_frac: float | None = None
    gpi_top_selves: dict[str, float] | None = None


@dataclass
class SelfPhysicsAudit:
    name: str
    role: str
    self_id: str
    by_divide: dict[int, DivideAudit]
    survival_ratio: float | None
    survival_ratio_dt8: float | None
    energy_conserved: bool
    physically_valid: bool


@dataclass
class PhysicsAuditReport:
    env_id: str
    rotated: bool
    ortho_seed: int | None
    obs_mode: str
    episodes: int
    divides: list[int]
    checkpoint_info: dict[str, Any]
    niche_screening: list[dict[str, Any]]
    selves: dict[str, SelfPhysicsAudit]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_table(self) -> str:
        lines: list[str] = []
        if self.rotated:
            rot_str = f"rotated(seed={self.ortho_seed})" if self.ortho_seed is not None else "rotated(custom Q)"
        else:
            rot_str = "raw"
        lines.append(
            f"Physics Audit | env={self.env_id} | obs={rot_str} (obs_mode={self.obs_mode}) "
            f"| episodes={self.episodes} | divides={self.divides}"
        )
        warnings = self.checkpoint_info.get("warnings") or []
        for w in warnings:
            lines.append(f"  [WARNING] {w}")
        header = (
            f"{'self':<18} {'div':>3} {'pay_mean':>9} {'pay_min':>9} {'pay_max':>9} "
            f"{'turns':>7} {'peak_spd':>9} {'depth_cm':>9} {'dE/W_mean':>10} {'dE/W_max':>9} {'surv(4/1)':>10}"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for role, audit in self.selves.items():
            surv = "--" if audit.survival_ratio is None or math.isnan(audit.survival_ratio) else f"{audit.survival_ratio:.3f}"
            for i, div in enumerate(self.divides):
                r = audit.by_divide[div]
                lbl = audit.name[:18] if i == 0 else ""
                surv_col = surv if i == 0 else ""
                lines.append(
                    f"{lbl:<18} {div:3d} {r.pay_mean:9.1f} {r.pay_min:9.1f} {r.pay_max:9.1f} "
                    f"{r.turns_mean:7.1f} {r.peak_joint_speed:9.1f} {r.deepest_contact_cm:9.2f} "
                    f"{r.energy_gain_per_work_mean:10.3f} {r.energy_gain_per_work_max:9.3f} {surv_col:>10}"
                )
            verdict = "PASS" if audit.physically_valid else "FLAG"
            extra = ""
            r1 = audit.by_divide.get(self.divides[0])
            if r1 is not None and r1.gpi_non_pay_frac is not None:
                extra = f" | gpi_non_pay={r1.gpi_non_pay_frac:.1%} top={r1.gpi_top_selves}"
            lines.append(
                f"  -> {role} ({audit.self_id}): {verdict} "
                f"(energy_conserved={audit.energy_conserved}, surv_dt4={surv}{extra})"
            )
        return "\n".join(lines)


class _SubstepTracker:
    __slots__ = ("start_energy", "work", "min_contact_dist", "peak_joint_speed", "peak_energy_gain")

    def __init__(self, start_energy: float):
        self.start_energy = float(start_energy)
        self.work = 0.0
        self.min_contact_dist = 0.0
        self.peak_joint_speed = 0.0
        self.peak_energy_gain = 0.0


def _joint_qvel_slice(model: mujoco.MjModel) -> slice:
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "" for i in range(model.njnt)]
    if model.nv > 3 and len(names) >= 3 and all(n.startswith("root") for n in names[:3]):
        return slice(3, None)
    if model.njnt > 0 and model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE and model.nv > 6:
        return slice(6, None)
    return slice(0, None)


def _pitch_qpos_index(model: mujoco.MjModel) -> int | None:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rooty")
    if jid >= 0:
        return int(model.jnt_qposadr[jid])
    return None


def _scale_action_to_space(action: np.ndarray, space: gym.spaces.Box) -> np.ndarray:
    a = np.asarray(action, dtype=np.float64).reshape(space.shape)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Policy produced non-finite action: {a}")
    low = np.asarray(space.low, dtype=np.float64)
    high = np.asarray(space.high, dtype=np.float64)
    if np.allclose(low, -1.0) and np.allclose(high, 1.0):
        return np.clip(a, -1.0, 1.0)
    return np.clip(low + 0.5 * (high - low) * (np.clip(a, -1.0, 1.0) + 1.0), low, high)


def _evaluate_policy_at_divide(
    policy: Callable[[np.ndarray], np.ndarray],
    *,
    env_id: str,
    divide: int,
    episodes: int,
    seed_base: int,
    rotated: bool,
    ortho_seed: int | None,
    ortho_Q: np.ndarray | None,
    max_steps: int | None = None,
) -> DivideAudit:
    base_env = gym.make(env_id)
    u = base_env.unwrapped
    m, d = u.model, u.data
    base_frame_skip = int(u.frame_skip)
    m.opt.timestep /= float(divide)
    u.frame_skip = base_frame_skip * int(divide)
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY

    joint_slice = _joint_qvel_slice(m)
    pitch_idx = _pitch_qpos_index(m)
    tracker_box: list[_SubstepTracker | None] = [None]

    def _monitored_step(ctrl: np.ndarray, n_frames: int) -> None:
        d.ctrl[:] = ctrl
        tr = tracker_box[0]
        for _ in range(n_frames):
            mujoco.mj_step(m, d)
            if tr is not None:
                tr.work += abs(float(d.qfrc_actuator @ d.qvel)) * float(m.opt.timestep)
                if d.ncon:
                    tr.min_contact_dist = min(tr.min_contact_dist, float(d.contact.dist[: d.ncon].min()))
                tr.peak_joint_speed = max(tr.peak_joint_speed, float(np.abs(d.qvel[joint_slice]).max()))
                tr.peak_energy_gain = max(tr.peak_energy_gain, float(d.energy.sum()) - tr.start_energy)
        mujoco.mj_rnePostConstraint(m, d)

    u._step_mujoco_simulation = _monitored_step  # type: ignore[method-assign]
    env: gym.Env = (
        OrthogonalObsWrapper(base_env, seed=0 if ortho_seed is None else ortho_seed, Q=ortho_Q)
        if rotated
        else base_env
    )

    if hasattr(policy, "reset_stats"):
        policy.reset_stats()

    pays: list[float] = []
    turns: list[float] = []
    lengths: list[int] = []
    ratios: list[float] = []
    works: list[float] = []
    energy_gains: list[float] = []
    peak_speed = 0.0
    min_dist = 0.0
    horizon = max_steps or (env.spec.max_episode_steps if env.spec and env.spec.max_episode_steps else 1000)

    try:
        for ep in range(episodes):
            ep_seed = int(seed_base) + ep
            if hasattr(policy, "reset"):
                policy.reset(seed=ep_seed)
            obs, _ = env.reset(seed=ep_seed)
            mujoco.mj_forward(m, d)
            tr = _SubstepTracker(float(d.energy.sum()))
            tracker_box[0] = tr
            pitch_start = float(d.qpos[pitch_idx]) if pitch_idx is not None else 0.0
            ep_pay = 0.0
            steps_taken = 0
            for _ in range(horizon):
                act = _scale_action_to_space(policy(obs), env.action_space)
                obs, reward, terminated, truncated, _ = env.step(act)
                ep_pay += float(reward)
                steps_taken += 1
                if terminated or truncated:
                    break
            # Compute post-final-step energy without affecting rollout trajectory.
            mujoco.mj_forward(m, d)
            tr.peak_energy_gain = max(tr.peak_energy_gain, float(d.energy.sum()) - tr.start_energy)
            pitch_end = float(d.qpos[pitch_idx]) if pitch_idx is not None else 0.0
            pays.append(ep_pay)
            turns.append((pitch_end - pitch_start) / (2.0 * math.pi))
            lengths.append(steps_taken)
            works.append(tr.work)
            energy_gains.append(tr.peak_energy_gain)
            if tr.work <= 1e-12:
                ratios.append(0.0 if tr.peak_energy_gain <= 1e-12 else float("inf"))
            else:
                ratios.append(tr.peak_energy_gain / tr.work)
            peak_speed = max(peak_speed, tr.peak_joint_speed)
            min_dist = min(min_dist, tr.min_contact_dist)
    finally:
        env.close()

    gpi_non_pay: float | None = None
    gpi_top: dict[str, float] | None = None
    if hasattr(policy, "stats"):
        gpi_non_pay, gpi_top = policy.stats()

    return DivideAudit(
        divide=int(divide),
        episodes=int(episodes),
        pay_mean=float(np.mean(pays)),
        pay_std=float(np.std(pays)),
        pay_min=float(np.min(pays)),
        pay_max=float(np.max(pays)),
        ep_len_mean=float(np.mean(lengths)),
        turns_mean=float(np.mean(turns)),
        turns_abs_mean=float(np.mean(np.abs(turns))),
        peak_joint_speed=float(peak_speed),
        deepest_contact_cm=float(-100.0 * min(min_dist, 0.0)),
        energy_gain_per_work_mean=float(np.mean(ratios)),
        energy_gain_per_work_max=float(np.max(ratios)),
        total_motor_work_mean=float(np.mean(works)),
        peak_energy_gain_mean=float(np.mean(energy_gains)),
        gpi_non_pay_frac=gpi_non_pay,
        gpi_top_selves=gpi_top,
    )


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or abs(den) <= 1e-8:
        return None
    return float(num / den)


def audit_physics(
    source: str | Path | Mapping[str, Any] | Callable[[np.ndarray], np.ndarray] | AuditablePolicyBundle,
    *,
    env_id: str = "HalfCheetah-v4",
    episodes: int = 5,
    divides: Sequence[int] = (1, 2, 4, 8),
    seed_base: int = 100,
    obs_mode: str | None = None,
    ortho_seed: int | None = None,
    ortho_Q: np.ndarray | None = None,
    trainer_path: str | Path | None = None,
    niche_screen_episodes: int = 1,
    max_steps: int | None = None,
    include_gpi: bool = True,
    include_best_niche: bool = True,
) -> PhysicsAuditReport:
    """Run closed-loop CPU physics & energy integrity audit across integrator subdivisions.

    Evaluates `pay` (or the single callable policy), `gpi` (when critic + multiple selves exist),
    and `best_niche` (highest-pay niche self at `dt/1`) across all requested `divides`.
    """
    div_list = [int(d) for d in divides]
    if not div_list or any(d <= 0 for d in div_list):
        raise ValueError(f"divides must be positive integers, got {divides!r}")

    bundle = load_policy_bundle(source, env_id=env_id, obs_mode=obs_mode, trainer_path=trainer_path)
    resolved_env_id = env_id or bundle.env_id or "HalfCheetah-v4"
    if ortho_Q is not None:
        resolved_ortho_q = np.asarray(ortho_Q, dtype=np.float64)
        resolved_ortho_seed = None
    elif ortho_seed is not None:
        resolved_ortho_q = None
        resolved_ortho_seed = int(ortho_seed)
    else:
        resolved_ortho_q = bundle.ortho_Q
        resolved_ortho_seed = bundle.ortho_seed
    rotated = (resolved_ortho_q is not None) or (resolved_ortho_seed is not None)

    ckpt_info = dict(bundle.metadata)
    warnings: list[str] = []
    if rotated and bundle.obs_mode.lower() in _PRIVILEGED_PITCH_MODES:
        warnings.append(
            f"obs_mode={bundle.obs_mode!r} applies axis-indexed pitch sin/cos on top of rotated observations!"
        )
    if warnings:
        ckpt_info["warnings"] = warnings

    # Screen niche selves at dt/1 first so UVFA refinement can enrich both best_niche and GPI.
    niche_screening: list[dict[str, Any]] = []
    best_niche_target: tuple[str, str, Callable[[np.ndarray], np.ndarray]] | None = None
    if include_best_niche and bundle.niche_policies:
        all_niches = dict(bundle.niche_policies)
        screened: list[tuple[str, DivideAudit]] = []
        for nm, fn in all_niches.items():
            res = _evaluate_policy_at_divide(
                fn,
                env_id=resolved_env_id,
                divide=div_list[0],
                episodes=niche_screen_episodes,
                seed_base=seed_base,
                rotated=rotated,
                ortho_seed=resolved_ortho_seed,
                ortho_Q=resolved_ortho_q,
                max_steps=max_steps,
            )
            screened.append((nm, res))
        screened.sort(key=lambda item: item[1].pay_mean, reverse=True)
        if bundle._uvfa_refine_fn is not None and screened:
            refined_map, refined_ws, refined_names = bundle._uvfa_refine_fn([nm for nm, _ in screened[:3]])
            for nm, fn in refined_map.items():
                all_niches[nm] = fn
                res = _evaluate_policy_at_divide(
                    fn,
                    env_id=resolved_env_id,
                    divide=div_list[0],
                    episodes=niche_screen_episodes,
                    seed_base=seed_base,
                    rotated=rotated,
                    ortho_seed=resolved_ortho_seed,
                    ortho_Q=resolved_ortho_q,
                    max_steps=max_steps,
                )
                screened.append((nm, res))
            if refined_ws is not None and isinstance(bundle.gpi_policy, _UVFAGPIPolicy):
                bundle.gpi_policy.wants = torch.cat(
                    [bundle.gpi_policy.wants, torch.as_tensor(refined_ws, dtype=torch.float32)], dim=0
                )
                bundle.gpi_policy.want_names.extend(refined_names)
            screened.sort(key=lambda item: item[1].pay_mean, reverse=True)

        niche_screening = [
            {
                "name": nm,
                "pay_mean": round(r.pay_mean, 2),
                "turns_mean": round(r.turns_mean, 2),
                "peak_joint_speed": round(r.peak_joint_speed, 2),
                "energy_gain_per_work_max": round(r.energy_gain_per_work_max, 4),
            }
            for nm, r in screened[:10]
        ]
        best_name = screened[0][0]
        best_niche_target = ("best_niche", best_name, all_niches[best_name])

    eval_targets: list[tuple[str, str, Callable[[np.ndarray], np.ndarray]]] = [
        (bundle.role_label, bundle.role_label, bundle.pay_policy),
    ]
    if include_gpi and bundle.gpi_policy is not None:
        eval_targets.append(("gpi", "gpi", bundle.gpi_policy))
    if best_niche_target is not None:
        eval_targets.append(best_niche_target)

    selves_out: dict[str, SelfPhysicsAudit] = {}
    for role, self_id, policy_fn in eval_targets:
        by_div: dict[int, DivideAudit] = {}
        for div in div_list:
            by_div[div] = _evaluate_policy_at_divide(
                policy_fn,
                env_id=resolved_env_id,
                divide=div,
                episodes=episodes,
                seed_base=seed_base,
                rotated=rotated,
                ortho_seed=resolved_ortho_seed,
                ortho_Q=resolved_ortho_q,
                max_steps=max_steps,
            )
        p1 = by_div[1].pay_mean if 1 in by_div else None
        p4 = by_div[4].pay_mean if 4 in by_div else None
        p8 = by_div[8].pay_mean if 8 in by_div else None
        surv4 = _safe_ratio(p4, p1)
        surv8 = _safe_ratio(p8, p1)
        energy_conserved = all(r.energy_gain_per_work_max < 1.0 for r in by_div.values())
        r_ref = by_div[1] if 1 in by_div else by_div[div_list[0]]
        surv_ok = surv4 is None or (p1 is not None and p1 <= 0.0) or surv4 >= 0.70
        physically_valid = (
            energy_conserved
            and surv_ok
            and r_ref.peak_joint_speed < 150.0
            and r_ref.deepest_contact_cm < 25.0
        )
        display = role if role == self_id else f"{role}({self_id})"
        selves_out[role] = SelfPhysicsAudit(
            name=display,
            role=role,
            self_id=self_id,
            by_divide=by_div,
            survival_ratio=surv4,
            survival_ratio_dt8=surv8,
            energy_conserved=energy_conserved,
            physically_valid=physically_valid,
        )

    return PhysicsAuditReport(
        env_id=resolved_env_id,
        rotated=rotated,
        ortho_seed=resolved_ortho_seed,
        obs_mode=bundle.obs_mode,
        episodes=int(episodes),
        divides=div_list,
        checkpoint_info=ckpt_info,
        niche_screening=niche_screening,
        selves=selves_out,
    )


# =========================================================================== #
# 3. Multi-environment anti-overfitting harness (`compare_runs`)
# =========================================================================== #
DEFAULT_STEPS = (200_000, 400_000, 800_000, 1_000_000, 2_000_000)
CANONICAL_ENV_ORDER = (
    "HalfCheetah-v4",
    "HalfCheetah-v4 (rotated)",
    "Hopper-v4",
    "Walker2d-v4",
)
DEFAULT_BREAKOUT_THRESHOLDS = {
    "HalfCheetah-v4": 19_000.0,
    "Hopper-v4": 4_000.0,
    "Walker2d-v4": 6_500.0,
}
_ROT_TOKEN_RE = re.compile(r"(?:^|[_\-])(rot|rotated|ortho|orthogonal)(?:[_\-\d]|$)", re.IGNORECASE)
_ROT_STRIP_RE = re.compile(
    r"(?:^|[_\-])(?:rot|rotated|ortho|orthogonal)(?:[_\-]?(?:s|seed)?\d+)?(?=$|[_\-])",
    re.IGNORECASE,
)


def _strip_rot_tokens(name: str) -> str:
    cleaned = _ROT_STRIP_RE.sub("", name).strip("_-")
    cleaned = re.sub(r"[_\-]{2,}", "_", cleaned)
    return cleaned or name


@dataclass
class MatchedPoint:
    value: float | None
    exact: float | None
    n: int
    partial: bool

    def format(self) -> str:
        if self.value is None:
            return "--"
        prefix = "~" if self.partial else ""
        return f"{prefix}{self.value:,.0f}" if abs(self.value) >= 100 else f"{prefix}{self.value:.1f}"


@dataclass
class RunComparisonRow:
    run_dir: str
    run_name: str
    env_id: str
    rotated: bool
    env_bucket: str
    variant: str
    base_variant: str
    seed: int | None
    timestamp: float | None
    max_step: int
    last_return: float | None
    peak_return: float | None
    peak_step: int | None
    matched_returns: dict[int, MatchedPoint]
    gpi_last_return: float | None
    gpi_peak_return: float | None
    pay_became_last: float | None
    pay_gain_last: float | None
    mixed_return_last: float | None
    sps_median: float | None
    rot_crossover_step: int | None
    niche_crossover_step: int | None
    pay_rotating_step: int | None
    breakout_step: int | None
    has_selves_log: bool
    num_sweeps: int
    num_selves: int
    pay_self_turns_last: float | None
    max_rotations_last: float | None
    max_rotations_peak: float | None
    rotating_selves_last: int | None
    rotating_selves_peak: int | None
    best_niche_name_last: str | None
    best_niche_pay_last: float | None
    best_niche_turns_last: float | None
    best_rot_pay_peak: float | None
    max_joint_speed_peak: float | None
    niche_pay_std_last: float | None
    viable_niche_frac_last: float | None
    interest_entropy_last: float | None
    top_interest_last: str | None
    checkpoint_paths: list[str]
    checkpoint_obs_mode: str | None = None
    checkpoint_ortho_seed: int | None = None


def _parse_seed(dirname: str) -> int | None:
    parts = dirname.split("__")
    if len(parts) >= 3:
        try:
            return int(parts[2])
        except ValueError:
            return None
    return None


def _inspect_checkpoint_meta(ckpt_path: Path) -> dict[str, Any]:
    """Read lightweight metadata (obs_mode, ortho_seed, rotated) from a saved checkpoint on CPU."""
    try:
        saved = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except Exception:
        return {}
    if not isinstance(saved, Mapping):
        return {}
    meta = _extract_meta(saved)
    out: dict[str, Any] = {}
    if isinstance(meta.get("obs_mode"), str):
        out["obs_mode"] = meta["obs_mode"]
    if meta.get("ortho_Q") is not None or meta.get("obs_rotation") is not None:
        out["rotated"] = True
    rot_seed = meta.get("ortho_seed")
    if rot_seed is None:
        rot_seed = meta.get("obs_rotation_seed")
    if isinstance(rot_seed, (int, float)) and int(rot_seed) >= 0:
        out["ortho_seed"] = int(rot_seed)
        out["rotated"] = True
    if str(out.get("obs_mode", "")).lower() in ("rotated", "ortho", "orthogonal"):
        out["rotated"] = True
    return out


def _detect_rotated(
    run_dir: Path,
    env_id: str,
    variant: str,
    selves_rows: list[dict[str, Any]],
    tb_tags: set[str],
    ckpt_meta: Mapping[str, Any],
) -> tuple[bool, str, str]:
    """Detect whether a run used rotated observations and compute (rotated, clean_env, base_variant)."""
    rotated = bool(_ROT_TOKEN_RE.search(variant)) or bool(_ROT_TOKEN_RE.search(env_id))
    clean_env = _strip_rot_tokens(env_id) if _ROT_TOKEN_RE.search(env_id) else env_id

    if not rotated and ckpt_meta.get("rotated"):
        rotated = True

    if not rotated:
        for cfg_name in ("config.json", "args.json", "audit.json"):
            cfg_path = run_dir / cfg_name
            if cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text())
                    if (
                        cfg.get("rotated")
                        or cfg.get("rotate_obs")
                        or cfg.get("orthogonal_obs")
                        or (isinstance(cfg.get("ortho_seed"), (int, float)) and cfg["ortho_seed"] >= 0)
                        or (isinstance(cfg.get("obs_rotation_seed"), (int, float)) and cfg["obs_rotation_seed"] >= 0)
                        or str(cfg.get("obs_mode", "")).lower() in ("rotated", "ortho", "orthogonal")
                    ):
                        rotated = True
                        break
                except (OSError, json.JSONDecodeError):
                    pass

    if not rotated and selves_rows:
        r0 = selves_rows[0]
        if (
            r0.get("rotated")
            or (isinstance(r0.get("ortho_seed"), (int, float)) and r0["ortho_seed"] >= 0)
            or str(r0.get("obs_mode", "")).lower() in ("rotated", "ortho", "orthogonal")
        ):
            rotated = True

    if not rotated and any(t in tb_tags for t in ("audit/ortho_seed", "meta/rotated", "obs/ortho_seed")):
        rotated = True

    base_variant = _strip_rot_tokens(variant) if rotated else variant
    return rotated, clean_env, base_variant


def _read_selves_jsonl(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "selves.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and "step" in obj and "pay" in obj:
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    rows.sort(key=lambda r: int(r["step"]))
    return rows


def _matched_point(sc: RunScalars, tag: str, step: int, window: int) -> MatchedPoint:
    steps, vals = sc.series(tag)
    if not steps.size:
        return MatchedPoint(value=None, exact=None, n=0, partial=False)
    max_step = int(steps[-1])
    if step - window > max_step:
        return MatchedPoint(value=None, exact=None, n=0, partial=False)
    mask = (steps >= step - window) & (steps <= step + window)
    n = int(mask.sum())
    exact_idx = np.where(steps == step)[0]
    exact = float(vals[exact_idx[-1]]) if exact_idx.size else None
    if n == 0:
        return MatchedPoint(value=None, exact=exact, n=0, partial=False)
    return MatchedPoint(
        value=float(np.mean(vals[mask])),
        exact=exact,
        n=n,
        partial=(step > max_step),
    )


def _detect_breakout_step(steps: np.ndarray, vals: np.ndarray, threshold: float | None) -> int | None:
    """First eval step where return exceeds `threshold` for 2 consecutive evals (or final eval)."""
    if threshold is None or not steps.size:
        return None
    above = vals >= threshold
    for i in range(len(above)):
        if above[i] and (i == len(above) - 1 or above[i + 1]):
            return int(steps[i])
    return None


def _normalized_entropy(probs: np.ndarray) -> float | None:
    p = np.asarray(probs, dtype=np.float64)
    p = p[p > 0.0]
    if p.size <= 1:
        return None
    total = float(p.sum())
    if total <= 0.0:
        return None
    p = p / total
    h = -float(np.sum(p * np.log(p)))
    return float(h / math.log(len(probs)))


def _analyze_run(
    run_dir: Path,
    steps_grid: Sequence[int],
    window: int,
    breakout_thresholds: Mapping[str, float],
    *,
    inspect_checkpoints: bool = True,
) -> RunComparisonRow | None:
    raw_env, variant = parse_run_name(run_dir.name)
    sc = RunScalars(run_dir)
    steps, vals = sc.series(RETURN_TAG)
    if not steps.size:
        return None

    ckpt_files = sorted(
        p
        for p in list(run_dir.glob("*.cleanrl_model")) + list(run_dir.glob("*.pt"))
        if p.is_file()
    )
    ckpt_meta = _inspect_checkpoint_meta(ckpt_files[0]) if (inspect_checkpoints and ckpt_files) else {}
    selves_rows = _read_selves_jsonl(run_dir)
    rotated, env_id, base_variant = _detect_rotated(run_dir, raw_env, variant, selves_rows, sc.tags, ckpt_meta)
    env_bucket = f"{env_id} (rotated)" if rotated else env_id

    max_step = int(steps[-1])
    last_return = float(vals[-1])
    peak_idx = int(np.argmax(vals))
    peak_return = float(vals[peak_idx])
    peak_step = int(steps[peak_idx])
    matched = {s: _matched_point(sc, RETURN_TAG, s, window) for s in steps_grid}

    # Optional GPI return from TB or selves.jsonl
    gpi_last: float | None = None
    gpi_peak: float | None = None
    for tag in ("selves/gpi_return", "charts/gpi_return", "eval/gpi_return"):
        _, gvals = sc.series(tag)
        if gvals.size:
            gpi_last = float(gvals[-1])
            gpi_peak = float(np.max(gvals))
            break

    _, sps_vals = sc.series("charts/SPS")
    sps_median = float(np.median(sps_vals)) if sps_vals.size else None

    rot_xover_step: int | None = None
    niche_xover_step: int | None = None
    pay_rot_step: int | None = None
    pay_self_turns_last: float | None = None
    max_rot_last: float | None = None
    max_rot_peak: float | None = None
    rot_cnt_last: int | None = None
    rot_cnt_peak: int | None = None
    best_niche_name_last: str | None = None
    best_niche_pay_last: float | None = None
    best_niche_turns_last: float | None = None
    best_rot_pay_peak: float | None = None
    max_spd_peak: float | None = None
    niche_pay_std_last: float | None = None
    viable_frac_last: float | None = None
    interest_H_last: float | None = None
    top_interest_last: str | None = None
    num_selves = 0

    for rec in selves_rows:
        step = int(rec["step"])
        names = list(rec.get("names") or [])
        pays = np.asarray(rec["pay"], dtype=np.float64)
        turns = np.asarray(rec.get("turns", np.zeros_like(pays)), dtype=np.float64)
        num_selves = max(num_selves, int(pays.size))
        if pays.size == 0:
            continue

        pay_idx = names.index("pay") if "pay" in names else 0
        pay_val = float(pays[pay_idx])
        pay_turns = float(turns[pay_idx]) if turns.size > pay_idx else 0.0
        if pay_rot_step is None and abs(pay_turns) > 10.0:
            pay_rot_step = step

        if "gpi" in names:
            gi = names.index("gpi")
            if gi < pays.size:
                gval = float(pays[gi])
                gpi_last = gval
                gpi_peak = gval if gpi_peak is None else max(gpi_peak, gval)

        other_mask = np.ones(pays.size, dtype=bool)
        other_mask[pay_idx] = False
        if "gpi" in names:
            gi = names.index("gpi")
            if gi < pays.size:
                other_mask[gi] = False

        abs_turns = np.abs(turns)
        rot_mask = abs_turns > 10.0
        cur_max_rot = float(abs_turns.max()) if abs_turns.size else 0.0
        cur_rot_cnt = int(rot_mask.sum())
        max_rot_peak = cur_max_rot if max_rot_peak is None else max(max_rot_peak, cur_max_rot)
        rot_cnt_peak = cur_rot_cnt if rot_cnt_peak is None else max(rot_cnt_peak, cur_rot_cnt)

        rot_other_mask = rot_mask & other_mask
        if rot_other_mask.any():
            cur_best_rot = float(pays[rot_other_mask].max())
            best_rot_pay_peak = cur_best_rot if best_rot_pay_peak is None else max(best_rot_pay_peak, cur_best_rot)
            if rot_xover_step is None and cur_best_rot > pay_val:
                rot_xover_step = step

        if other_mask.any():
            other_pays = pays[other_mask]
            best_other = float(other_pays.max())
            if niche_xover_step is None and pay_val > 0.0 and best_other > 1.05 * pay_val:
                niche_xover_step = step

        if "joint_speed" in rec and rec["joint_speed"]:
            cur_spd = float(np.max(rec["joint_speed"]))
            max_spd_peak = cur_spd if max_spd_peak is None else max(max_spd_peak, cur_spd)

    if selves_rows:
        last_rec = selves_rows[-1]
        names = list(last_rec.get("names") or [])
        pays = np.asarray(last_rec["pay"], dtype=np.float64)
        turns = np.asarray(last_rec.get("turns", np.zeros_like(pays)), dtype=np.float64)
        pay_idx = names.index("pay") if "pay" in names else 0
        pay_val = float(pays[pay_idx])
        pay_self_turns_last = float(turns[pay_idx]) if turns.size > pay_idx else None
        max_rot_last = float(np.abs(turns).max()) if turns.size else None
        rot_cnt_last = int((np.abs(turns) > 10.0).sum()) if turns.size else None

        other_indices = [i for i in range(pays.size) if i != pay_idx and (i >= len(names) or names[i] != "gpi")]
        if other_indices:
            other_pays = pays[other_indices]
            best_local = int(np.argmax(other_pays))
            best_i = other_indices[best_local]
            best_niche_name_last = names[best_i] if best_i < len(names) else f"self_{best_i}"
            best_niche_pay_last = float(pays[best_i])
            best_niche_turns_last = float(turns[best_i]) if turns.size > best_i else None
            niche_pay_std_last = float(np.std(other_pays))
            if pay_val > 0.0:
                viable_frac_last = float(np.mean(other_pays >= 0.5 * pay_val))

        if "interest" in last_rec and last_rec["interest"]:
            inter = np.asarray(last_rec["interest"], dtype=np.float64)
            interest_H_last = _normalized_entropy(inter)
            top_i = int(np.argmax(inter))
            rays = last_rec.get("rays") or [str(i) for i in range(inter.size)]
            top_lbl = rays[top_i] if top_i < len(rays) else str(top_i)
            top_interest_last = f"{top_lbl}:{inter[top_i]:.0%}"
    else:
        # Fallback to TensorBoard selves/* scalars when selves.jsonl is absent.
        _, mrot = sc.series("selves/max_rotations")
        if mrot.size:
            max_rot_last = float(mrot[-1])
            max_rot_peak = float(np.max(mrot))
        _, rcnt = sc.series("selves/count_rotating")
        if rcnt.size:
            rot_cnt_last = int(rcnt[-1])
            rot_cnt_peak = int(np.max(rcnt))
        _, brot = sc.series("selves/best_rotating_pay")
        if brot.size and float(np.max(brot)) > 0.0:
            best_rot_pay_peak = float(np.max(brot))

    ckpts = [p.name for p in ckpt_files]

    return RunComparisonRow(
        run_dir=str(run_dir),
        run_name=run_dir.name,
        env_id=env_id,
        rotated=rotated,
        env_bucket=env_bucket,
        variant=variant,
        base_variant=base_variant,
        seed=_parse_seed(run_dir.name),
        timestamp=run_timestamp(run_dir),
        max_step=max_step,
        last_return=last_return,
        peak_return=peak_return,
        peak_step=peak_step,
        matched_returns=matched,
        gpi_last_return=gpi_last,
        gpi_peak_return=gpi_peak,
        pay_became_last=sc.latest("losses/pay_became"),
        pay_gain_last=sc.latest("losses/pay_gain"),
        mixed_return_last=sc.latest("life/mixed_return"),
        sps_median=sps_median,
        rot_crossover_step=rot_xover_step,
        niche_crossover_step=niche_xover_step,
        pay_rotating_step=pay_rot_step,
        breakout_step=_detect_breakout_step(steps, vals, breakout_thresholds.get(env_id)),
        has_selves_log=bool(selves_rows),
        num_sweeps=len(selves_rows),
        num_selves=num_selves,
        pay_self_turns_last=pay_self_turns_last,
        max_rotations_last=max_rot_last,
        max_rotations_peak=max_rot_peak,
        rotating_selves_last=rot_cnt_last,
        rotating_selves_peak=rot_cnt_peak,
        best_niche_name_last=best_niche_name_last,
        best_niche_pay_last=best_niche_pay_last,
        best_niche_turns_last=best_niche_turns_last,
        best_rot_pay_peak=best_rot_pay_peak,
        max_joint_speed_peak=max_spd_peak,
        niche_pay_std_last=niche_pay_std_last,
        viable_niche_frac_last=viable_frac_last,
        interest_entropy_last=interest_H_last,
        top_interest_last=top_interest_last,
        checkpoint_paths=ckpts,
        checkpoint_obs_mode=ckpt_meta.get("obs_mode"),
        checkpoint_ortho_seed=ckpt_meta.get("ortho_seed"),
    )


def _fmt_opt_num(v: float | None, decimals: int = 0) -> str:
    if v is None:
        return "--"
    if abs(v) < 0.5 * (10.0 ** (-decimals)):
        v = 0.0
    if decimals == 0:
        return f"{v:,.0f}"
    return f"{v:.{decimals}f}"


def _fmt_opt_step(s: int | None) -> str:
    return "--" if s is None else fmt_step(s)


def _fmt_diversity(row: RunComparisonRow) -> str:
    parts: list[str] = []
    if row.interest_entropy_last is not None and row.top_interest_last is not None:
        parts.append(f"H={row.interest_entropy_last:.2f} ({row.top_interest_last})")
    elif row.rotating_selves_peak is not None and row.num_selves > 0:
        parts.append(f"rot={row.rotating_selves_peak}/{row.num_selves}")
    if row.viable_niche_frac_last is not None:
        parts.append(f"via={row.viable_niche_frac_last:.0%}")
    return " ".join(parts) if parts else "--"


@dataclass
class ComparisonReport:
    patterns: list[str]
    steps: list[int]
    window: int
    rows: list[RunComparisonRow]

    def by_bucket(self) -> dict[str, list[RunComparisonRow]]:
        buckets: dict[str, list[RunComparisonRow]] = {}
        for row in self.rows:
            buckets.setdefault(row.env_bucket, []).append(row)
        ordered: dict[str, list[RunComparisonRow]] = {}
        for key in CANONICAL_ENV_ORDER:
            if key in buckets:
                ordered[key] = sorted(buckets[key], key=lambda r: (r.peak_return or -1e9), reverse=True)
        for key in sorted(buckets):
            if key not in ordered:
                ordered[key] = sorted(buckets[key], key=lambda r: (r.peak_return or -1e9), reverse=True)
        return ordered

    def to_dict(self) -> dict[str, Any]:
        return {
            "patterns": self.patterns,
            "steps": self.steps,
            "window": self.window,
            "rows": [asdict(r) for r in self.rows],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        if not self.rows:
            return f"No matching runs found for patterns={self.patterns}."
        buckets = self.by_bucket()
        lines: list[str] = []
        step_cols = [f"@{fmt_step(s)}" for s in self.steps]
        lines.append(
            f"### td7_selves Multi-Environment Comparison "
            f"({len(self.rows)} runs, window=±{fmt_step(self.window) if self.window else '0'})"
        )
        lines.append("")

        for bucket, rows in buckets.items():
            lines.append(f"#### {bucket} ({len(rows)} runs)")
            lines.append("")
            headers = (
                ["Variant", "Steps"]
                + step_cols
                + ["Last", "Peak", "RotXover", "Breakout", "PayTurns", "MaxRot", "BestRotPay", "MaxSpd", "Diversity", "Ckpt"]
            )
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] + ["---:"] * (len(headers) - 3) + ["---", "---"]) + " |")
            variant_counts = Counter(r.variant for r in rows)
            for r in rows:
                label = (
                    f"{r.variant} ({int(r.timestamp)})"
                    if (variant_counts[r.variant] > 1 and r.timestamp is not None)
                    else r.variant
                )
                step_cells = [r.matched_returns[s].format() for s in self.steps]
                peak_str = (
                    f"{r.peak_return:,.0f}@{fmt_step(r.peak_step)}"
                    if (r.peak_return is not None and r.peak_step is not None)
                    else "--"
                )
                if not r.checkpoint_paths:
                    ckpt_str = "no"
                elif r.checkpoint_ortho_seed is not None:
                    ckpt_str = f"yes(rot:{r.checkpoint_ortho_seed})"
                elif r.checkpoint_obs_mode:
                    ckpt_str = f"yes({r.checkpoint_obs_mode})"
                else:
                    ckpt_str = "yes"
                cells = (
                    [label, fmt_step(r.max_step)]
                    + step_cells
                    + [
                        _fmt_opt_num(r.last_return),
                        peak_str,
                        _fmt_opt_step(r.rot_crossover_step),
                        _fmt_opt_step(r.breakout_step),
                        _fmt_opt_num(r.pay_self_turns_last, 1),
                        _fmt_opt_num(r.max_rotations_peak, 1),
                        _fmt_opt_num(r.best_rot_pay_peak),
                        _fmt_opt_num(r.max_joint_speed_peak, 1),
                        _fmt_diversity(r),
                        ckpt_str,
                    ]
                )
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")

        # Cross-environment anti-overfitting matrix whenever >1 bucket is present.
        if len(buckets) > 1:
            lines.append("#### Cross-Environment Anti-Overfitting Matrix (Peak / Last Return)")
            lines.append("")
            by_base: dict[str, dict[str, RunComparisonRow]] = {}
            for r in self.rows:
                prev = by_base.setdefault(r.base_variant, {}).get(r.env_bucket)
                if prev is None or (r.max_step, r.timestamp or 0.0) > (prev.max_step, prev.timestamp or 0.0):
                    by_base[r.base_variant][r.env_bucket] = r
            env_cols = [b for b in CANONICAL_ENV_ORDER if b in buckets] + [
                b for b in sorted(buckets) if b not in CANONICAL_ENV_ORDER
            ]
            has_rot_pair = "HalfCheetah-v4" in buckets and "HalfCheetah-v4 (rotated)" in buckets
            headers = ["Base Variant"] + env_cols + (["Rot/Raw"] if has_rot_pair else [])
            lines.append("| " + " | ".join(headers) + " |")
            lines.append("| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |")
            for base in sorted(by_base):
                row_map = by_base[base]
                cells = [base]
                for col in env_cols:
                    item = row_map.get(col)
                    if item is None or item.peak_return is None:
                        cells.append("--")
                    else:
                        cells.append(f"{item.peak_return:,.0f} ({fmt_step(item.max_step)})")
                if has_rot_pair:
                    raw_r = row_map.get("HalfCheetah-v4")
                    rot_r = row_map.get("HalfCheetah-v4 (rotated)")
                    if raw_r and rot_r and raw_r.peak_return and rot_r.peak_return and raw_r.peak_return > 0:
                        cells.append(f"{rot_r.peak_return / raw_r.peak_return:.2f}x")
                    else:
                        cells.append("--")
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")

        lines.append(
            "_Legend: `~` = run ended inside the averaging window (partial coverage, no forward extrapolation); "
            "`RotXover` = first sweep where a rotating self (`|turns|>10`) out-earns `pay`; "
            "`Breakout` = first sustained eval above baseline ceiling (HalfCheetah 19k / Hopper 4k / Walker2d 6.5k); "
            "`MaxSpd` = peak joint speed (rad/s); `H` = normalized interest entropy in [0, 1]; "
            "`via` = fraction of niches earning >=50% of `pay`._"
        )
        return "\n".join(lines)


def compare_runs(
    patterns: Sequence[str] = ("td7_selves",),
    *,
    runs_dirs: Sequence[str | Path] = ("runs",),
    steps: Sequence[int] = DEFAULT_STEPS,
    window: int = 10_000,
    env_filter: str | None = None,
    latest_only: bool = False,
    breakout_thresholds: Mapping[str, float] | None = None,
    inspect_checkpoints: bool = True,
) -> ComparisonReport:
    """Compare runs across environments from TensorBoard logs, `selves.jsonl`, and saved checkpoints."""
    pat_list = list(patterns)
    dirs = [Path(d) for d in runs_dirs]
    matched = find_runs(dirs, pat_list, env_filter=env_filter)
    if latest_only:
        matched = latest_per_variant(matched)
    thresholds = dict(DEFAULT_BREAKOUT_THRESHOLDS)
    if breakout_thresholds:
        thresholds.update(breakout_thresholds)

    step_list = [int(s) for s in steps]
    rows: list[RunComparisonRow] = []
    for run_dir in matched:
        row = _analyze_run(
            run_dir,
            step_list,
            int(window),
            thresholds,
            inspect_checkpoints=inspect_checkpoints,
        )
        if row is not None:
            rows.append(row)
    return ComparisonReport(patterns=pat_list, steps=step_list, window=int(window), rows=rows)


# =========================================================================== #
# CLI
# =========================================================================== #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Anti-cheat & physics audit suite for td7_selves.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cmp = sub.add_parser("compare", help="Compare runs across HalfCheetah, rotated HalfCheetah, Hopper, Walker2d.")
    p_cmp.add_argument("patterns", nargs="*", default=["td7_selves"], help="Run directory substring patterns.")
    p_cmp.add_argument("--runs-dir", nargs="+", default=["runs"], help="Root run directories to scan.")
    p_cmp.add_argument("--at", default="200k,400k,800k,1M,2M", help="Comma-separated matched steps.")
    p_cmp.add_argument("--window", type=int, default=10_000, help="Half-window around each matched step.")
    p_cmp.add_argument("--env", default=None, help="Optional environment substring filter.")
    p_cmp.add_argument("--latest", action="store_true", help="Keep only the latest run per (env, variant).")
    p_cmp.add_argument("--json-out", default=None, help="Optional path to write JSON report.")
    p_cmp.add_argument("--md-out", default=None, help="Optional path to write Markdown report.")

    p_phys = sub.add_parser("physics", help="Run dt/1, dt/2, dt/4, dt/8 physics & energy audit on a checkpoint.")
    p_phys.add_argument("model", help="Path to saved .cleanrl_model / .pt checkpoint.")
    p_phys.add_argument("--trainer", default=None, help="Optional legacy trainer .py path.")
    p_phys.add_argument("--env-id", default="HalfCheetah-v4", help="Gymnasium MuJoCo environment ID.")
    p_phys.add_argument("--episodes", type=int, default=5, help="Episodes per (self, divide).")
    p_phys.add_argument("--divides", default="1,2,4,8", help="Comma-separated timestep divisors.")
    p_phys.add_argument("--obs-mode", default=None, help="Override obs_mode (raw, pitch_sincos, ...).")
    p_phys.add_argument("--ortho-seed", type=int, default=None, help="Wrap env in OrthogonalObsWrapper with seed.")
    p_phys.add_argument("--seed-base", type=int, default=100, help="Base reset seed (matches physics_check.py).")
    p_phys.add_argument("--no-gpi", action="store_true", help="Skip GPI evaluation.")
    p_phys.add_argument("--no-best-niche", action="store_true", help="Skip niche screening & best-niche audit.")
    p_phys.add_argument("--json-out", default=None, help="Optional path to write JSON audit report.")

    p_ort = sub.add_parser("verify-ortho", help="Inspect OrthogonalObsWrapper matrix & norm preservation.")
    p_ort.add_argument("--env-id", default="HalfCheetah-v4")
    p_ort.add_argument("--seed", type=int, default=0)
    p_ort.add_argument("--proper", action="store_true", help="Use SO(d) with det(Q)=+1.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "compare":
        report = compare_runs(
            args.patterns,
            runs_dirs=args.runs_dir,
            steps=parse_steps(args.at),
            window=args.window,
            env_filter=args.env,
            latest_only=args.latest,
        )
        md = report.to_markdown()
        print(md)
        if args.md_out:
            Path(args.md_out).write_text(md + "\n")
        if args.json_out:
            Path(args.json_out).write_text(report.to_json() + "\n")
        return 0

    if args.command == "physics":
        divides = [int(x.strip()) for x in args.divides.split(",") if x.strip()]
        report = audit_physics(
            args.model,
            env_id=args.env_id,
            episodes=args.episodes,
            divides=divides,
            seed_base=args.seed_base,
            obs_mode=args.obs_mode,
            ortho_seed=args.ortho_seed,
            trainer_path=args.trainer,
            include_gpi=not args.no_gpi,
            include_best_niche=not args.no_best_niche,
        )
        print(report.format_table())
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report.to_dict(), indent=2) + "\n")
        return 0

    if args.command == "verify-ortho":
        env = OrthogonalObsWrapper(gym.make(args.env_id), seed=args.seed, proper=args.proper)
        obs_rot, _ = env.reset(seed=100)
        obs_raw = env.inverse_transform(obs_rot)
        norm_err = abs(float(np.linalg.norm(obs_rot) - np.linalg.norm(obs_raw)))
        inv_err = float(np.max(np.abs(env.transform(obs_raw) - obs_rot)))
        out = {
            "env_id": args.env_id,
            **env.metadata_dict(),
            "norm_diff": norm_err,
            "roundtrip_err": inv_err,
        }
        env.close()
        print(json.dumps(out, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
