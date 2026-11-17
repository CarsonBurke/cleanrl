"""Weight-space programming toolkit for the SepClip control (HalfCheetah-v4).

Load an exact checkpoint, rebuild its Agent, normalize observations with the
checkpoint's frozen per-env statistics, trace every intermediate activation,
and evaluate any number of weight variants under common random numbers.

Conventions
- An *arm* is a named actor state dict. All arms in one ``evaluate`` call see the
  same reset seeds, the same normalization row per env slot, and the same CUDA
  RNG stream. With deterministic actions (mean/mode) pairing removes most
  initial-state variance; with sampled actions trajectories decorrelate quickly
  (chaotic dynamics, Gamma rejection draws), so size sampled runs on unpaired variance.
- The policy runs on CUDA through the training ``Agent`` (fp32, highest matmul
  precision). The trainer's rollout uses the numerically equivalent host mirror;
  ``host_parity`` checks that an edited state still matches it.
- Observation normalization is frozen at the checkpoint's 16 per-env rows; env
  slot ``i`` uses row ``i % 16``. ``live_norm=True`` keeps updating a private
  copy exactly as training would, to show the freeze is immaterial.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl import ppo_continuous_action_sepclip_transition_microscopy_v12 as control
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.vector_norm import VectorObsNorm

REPO = Path(__file__).resolve().parents[2]
CONTROL_RUN = REPO / "runs/HalfCheetah-v4__sepclip_microscopy_v12_adam_control__1__1791260590"
CONTROL_FINAL = CONTROL_RUN / "sepclip_microscopy_v12_adam_control.pt"
CONTROL_FINAL_SHA256 = "f91420102cc6c83fca877b1ccea0dc26d77b6046cc970cec0d61057b24429e4a"
DEVICE = torch.device("cuda")
JOINTS = ("bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot")
OBS_NAMES = ("rootz", "rooty", *(f"{j}_ang" for j in JOINTS),
             "vx", "vz", "vrooty", *(f"{j}_vel" for j in JOINTS))
OBS_CLIP, OBS_EPS = 10.0, 1e-8
CTRL_COST = 0.1


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def state_sha256(state: dict) -> str:
    """Content hash of a state dict, independent of pickling."""
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode())
        digest.update(state[key].detach().to("cpu", torch.float64).contiguous().numpy().tobytes())
    return digest.hexdigest()


@dataclass
class Checkpoint:
    path: Path
    file_sha256: str
    model: dict
    obs_means: np.ndarray      # (16, 17) float64
    obs_variances: np.ndarray  # (16, 17) float64
    obs_counts: np.ndarray     # (16,)
    args: dict
    global_step: int


def load_checkpoint(path=CONTROL_FINAL, expect_sha256=None) -> Checkpoint:
    path = Path(path)
    digest = sha256(path)
    if expect_sha256 is not None and digest != expect_sha256:
        raise ValueError(f"{path} sha256 {digest} != expected {expect_sha256}")
    raw = torch.load(path, map_location="cpu", weights_only=False)
    # The step-0 checkpoint predates any observation: VectorObsNorm's initial stats.
    norm = raw.get("obs_norm") or {"means": np.zeros((16, 17)), "variances": np.ones((16, 17)),
                                   "counts": np.full(16, 1e-4)}
    return Checkpoint(path, digest, raw["model"], np.array(norm["means"], dtype=np.float64),
                      np.array(norm["variances"], dtype=np.float64), np.array(norm["counts"]),
                      raw["args"], int(raw["global_step"]))


def load_control() -> Checkpoint:
    return load_checkpoint(CONTROL_FINAL, CONTROL_FINAL_SHA256)


def fake_envs(obs_dim=17, act_dim=6):
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float64),
        single_action_space=gym.spaces.Box(-1.0, 1.0, (act_dim,), np.float32))


def build_agent(model_state: dict) -> control.Agent:
    agent = control.Agent(fake_envs()).to(DEVICE)
    agent.load_state_dict(model_state)
    return agent.eval()


def configure():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# --------------------------------------------------------------------------- trace

def trace_trunk(trunk, x):
    """Every intermediate of ResidualMLP.forward, in execution order."""
    out = {}
    stage_in = x
    for name, stage in (("first", trunk.first[0]), ("second", trunk.second[0])):
        gate, up = stage.gate(stage_in), stage.up(stage_in)
        product = situ_glu(gate, up)
        raw = stage.down(product)
        unit = F.normalize(raw, p=2, dim=-1)
        out.update({f"{name}.gate": gate, f"{name}.up": up, f"{name}.product": product,
                    f"{name}.raw": raw, f"{name}.norm": raw.norm(dim=-1), f"{name}.unit": unit})
        if name == "first":
            stage_in = 8.0 * unit
    residual = out["first.unit"] + out["second.unit"]
    out["residual.norm"] = residual.norm(dim=-1)
    out["features"] = 8.0 * F.normalize(residual, p=2, dim=-1)
    out["head"] = trunk.head(out["features"])
    out["output"] = trunk.readout_gain * out["head"]
    return out


def policy_params(agent, x):
    alpha, beta = (F.softplus(agent.actor(x)) + 1.0).chunk(2, dim=-1)
    return alpha, beta


def beta_mean(alpha, beta):
    return alpha / (alpha + beta)


def beta_mode(alpha, beta):
    # alpha, beta >= 1 by construction; the mode is interior unless one equals 1.
    return ((alpha - 1.0) / (alpha + beta - 2.0).clamp_min(1e-12)).clamp(0.0, 1.0)


# --------------------------------------------------------------------------- norm

class FrozenObsNorm:
    """Checkpoint obs statistics; slot i reads row i % rows. Optional live updates."""

    def __init__(self, ckpt: Checkpoint, num_envs: int, live: bool = False, rows=None):
        rows = np.arange(num_envs) % ckpt.obs_means.shape[0] if rows is None else np.asarray(rows)
        self.live = live
        if live:
            self.norm = VectorObsNorm(num_envs, ckpt.obs_means.shape[1:], epsilon=OBS_EPS, clip=OBS_CLIP)
            self.norm.means[...] = ckpt.obs_means[rows]
            self.norm.variances[...] = ckpt.obs_variances[rows]
            self.norm.counts[...] = ckpt.obs_counts[rows]
        else:
            self.mean = ckpt.obs_means[rows]
            self.scale = np.sqrt(ckpt.obs_variances[rows] + OBS_EPS)

    def __call__(self, raw_obs):
        if self.live:
            return self.norm.normalize(raw_obs)
        return np.clip((np.asarray(raw_obs, np.float64) - self.mean) / self.scale,
                       -OBS_CLIP, OBS_CLIP).astype(np.float32)


# --------------------------------------------------------------------------- evaluate

ACTION_MODES = ("sample", "mean", "mode")


def capture_states(envs, indices):
    """Complete MuJoCo integration states for the given env slots."""
    return np.stack([control.integration_state(envs.envs[i].unwrapped) for i in indices])


def restore_states(envs, states):
    """Bit-exact restore (pattern pinned by tests/test_sepclip_transition_microscopy.py)."""
    import mujoco
    observations = []
    for i, state in enumerate(states):
        base = envs.envs[i].unwrapped
        control.set_integration_state(base, state)
        mujoco.mj_forward(base.model, base.data)
        control.set_integration_state(base, state)
        envs._episode_lengths[i] = 0
        envs._limits[i]._elapsed_steps = 0
        envs._episode_returns[i] = 0
        envs.observations[i] = base._get_obs()
        observations.append(envs.observations[i].copy())
    return np.stack(observations)


@torch.no_grad()
def branch_rollout(agent, ckpt: Checkpoint, states, rows, *, steps, mode="sample", seed=0,
                   forced=None, env_threads=2, env_id="HalfCheetah-v4"):
    """Roll out from saved states. ``forced`` (B, k, 6) overrides the first k actions
    with NaN meaning "use the policy" for that joint. Returns pitch (B, steps+1) and return."""
    envs = make_mujoco_vector_env(env_id, len(states), backend="native", num_threads=env_threads)
    try:
        envs.reset(seed=seed)
        raw_obs = restore_states(envs, states)
        norm = FrozenObsNorm(ckpt, len(states), rows=rows)
        torch.manual_seed(seed)
        pitch = [raw_obs[:, 1].copy()]
        ret = np.zeros(len(states))
        for t in range(steps):
            alpha, beta = policy_params(agent, torch.as_tensor(norm(raw_obs), device=DEVICE))
            native = (Beta(alpha, beta, validate_args=False).sample().clamp(control.SAMPLE_EPS, 1 - control.SAMPLE_EPS)
                      if mode == "sample" else beta_mean(alpha, beta) if mode == "mean" else beta_mode(alpha, beta))
            action = (agent.action_low + agent.action_scale * native).cpu().numpy()
            if forced is not None and t < forced.shape[1]:
                override = ~np.isnan(forced[:, t])
                action[override] = forced[:, t][override]
            raw_obs, reward, terms, truncs, _ = envs.step(action)
            if terms.any() or truncs.any():
                raise RuntimeError("branch hit an episode boundary")
            ret += reward
            pitch.append(raw_obs[:, 1].copy())
    finally:
        envs.close()
    return {"pitch": np.stack(pitch, axis=1), "return": ret}


@torch.no_grad()
def rollout(agent, ckpt: Checkpoint, *, episodes: int, mode: str = "sample", seed: int = 10_000,
            live_norm: bool = False, record: bool = False, env_threads: int = 2,
            env_id: str = "HalfCheetah-v4", steps: int = 1000, on_step=None, env_kwargs=None):
    """Run ``episodes`` parallel full-length episodes; returns per-episode arrays.

    HalfCheetah never terminates, so every episode is exactly ``steps`` long and
    all envs stay in lockstep; no autoreset is ever consumed.
    """
    if mode not in ACTION_MODES:
        raise ValueError(mode)
    envs = make_mujoco_vector_env(env_id, episodes, backend="native", num_threads=env_threads,
                                  **(env_kwargs or {}))
    try:
        norm = FrozenObsNorm(ckpt, episodes, live=live_norm)
        raw_obs, _ = envs.reset(seed=seed)
        torch.manual_seed(seed)
        ret = np.zeros(episodes)
        run = np.zeros(episodes)
        ctrl = np.zeros(episodes)
        log = {"obs": [], "raw_obs": [], "action": [], "alpha": [], "beta": []} if record else None
        for t in range(steps):
            if on_step is not None:
                on_step(t, envs)
            obs = torch.as_tensor(norm(raw_obs), device=DEVICE)
            alpha, beta = policy_params(agent, obs)
            if mode == "sample":
                native = Beta(alpha, beta, validate_args=False).sample().clamp(control.SAMPLE_EPS,
                                                                                1 - control.SAMPLE_EPS)
            elif mode == "mean":
                native = beta_mean(alpha, beta)
            else:
                native = beta_mode(alpha, beta)
            action = (agent.action_low + agent.action_scale * native).cpu().numpy()
            if record:
                log["obs"].append(obs.cpu().numpy())
                log["raw_obs"].append(np.asarray(raw_obs, np.float32))
                log["action"].append(action)
                log["alpha"].append(alpha.cpu().numpy())
                log["beta"].append(beta.cpu().numpy())
            raw_obs, reward, terms, truncs, _ = envs.step(action)
            # HalfCheetah-v4: reward = forward_reward - 0.1 |clip(a)|^2. Recomputed
            # here because the autoreset step's info holds the reset, not the step.
            step_ctrl = -CTRL_COST * np.square(np.clip(action, -1.0, 1.0)).sum(-1)
            ret += reward
            ctrl += step_ctrl
            run += reward - step_ctrl
            if terms.any():
                raise RuntimeError("HalfCheetah terminated; lockstep assumption broken")
        if not truncs.all():
            raise RuntimeError("episodes did not all end at the time limit together")
    finally:
        envs.close()
    result = {"return": ret, "run": run, "ctrl": ctrl}
    if record:
        result["log"] = {key: np.stack(value, axis=1) for key, value in log.items()}  # (E, T, ...)
    return result


def summarize(values: np.ndarray) -> dict:
    values = np.asarray(values, np.float64)
    return {"mean": float(values.mean()), "sem": float(values.std(ddof=1) / np.sqrt(len(values))),
            "median": float(np.median(values)), "min": float(values.min()), "n": int(len(values))}


def paired(edit: np.ndarray, base: np.ndarray) -> dict:
    """Paired difference on matched seeds, with a bootstrap 95% interval."""
    diff = np.asarray(edit, np.float64) - np.asarray(base, np.float64)
    rng = np.random.default_rng(0)
    boots = rng.choice(diff, size=(10_000, len(diff)), replace=True).mean(1)
    return {"mean": float(diff.mean()), "sem": float(diff.std(ddof=1) / np.sqrt(len(diff))),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "win_rate": float((diff > 0).mean())}


# --------------------------------------------------------------------------- edits

@dataclass
class Edit:
    """A reproducible, reversible weight edit: ``state' = recipe(state)``."""
    name: str
    model: dict
    prediction: str
    manifest: dict


def diff_manifest(before: dict, after: dict) -> dict:
    changed = {}
    for key, value in before.items():
        delta = (after[key].double() - value.double())
        count = int((delta != 0).sum())
        if count:
            changed[key] = {"changed": count, "of": int(value.numel()),
                            "max_abs_delta": float(delta.abs().max()),
                            "rel_fro_delta": float(delta.norm() / value.double().norm().clamp_min(1e-30))}
    total = sum(int(v.numel()) for k, v in before.items() if k.startswith("actor."))
    return {"tensors": changed, "changed_scalars": sum(v["changed"] for v in changed.values()),
            "actor_scalars": total, "shapes_preserved": all(
                before[k].shape == after[k].shape for k in before) and before.keys() == after.keys(),
            "base_sha256": state_sha256(before), "edit_sha256": state_sha256(after)}


def make_edit(name, base: dict, mutate, prediction: str) -> Edit:
    model = {key: value.clone() for key, value in base.items()}
    info = mutate(model)
    manifest = diff_manifest(base, model)
    if info:
        manifest["fit"] = info
    return Edit(name, model, prediction, manifest)


def save_edit(edit: Edit, ckpt: Checkpoint, directory: Path) -> Path:
    """Write the edited checkpoint in the trainer's format, unchanged norm stats."""
    directory.mkdir(parents=True, exist_ok=True)
    raw = torch.load(ckpt.path, map_location="cpu", weights_only=False)
    raw["model"] = edit.model
    raw["weight_edit"] = {"name": edit.name, "prediction": edit.prediction,
                          "base_file_sha256": ckpt.file_sha256, **edit.manifest}
    path = directory / f"{edit.name}.pt"
    torch.save(raw, path)
    return path


@torch.no_grad()
def host_parity(model_state: dict, obs: np.ndarray) -> float:
    """Max |logit| gap between the CUDA actor and the trainer's host mirror."""
    agent = build_agent(model_state)
    mirror = control.ResidualHostMirror(agent.actor, obs.shape[0])
    host = mirror(np.ascontiguousarray(obs, dtype=np.float32)).copy()
    device = agent.actor(torch.as_tensor(obs, device=DEVICE, dtype=torch.float32)).cpu().numpy()
    return float(np.abs(host - device).max())


def code_version() -> dict:
    """Git HEAD plus content hashes of this toolkit, for result provenance."""
    import subprocess
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    here = Path(__file__).parent
    return {"git_head": head, "files": {p.name: sha256(p) for p in sorted(here.glob("*.py"))}}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float) + "\n")
