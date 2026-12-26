"""Whole episodes of want-conditioned TD7 policies on HalfCheetah-v4, Hopper-v4 and Walker2d-v4 in C (``body_lives.c``), as ``hc_lives`` has them for HalfCheetah alone.

An episode ends when the body falls, as in Gymnasium; ``Life.fell`` says so. ``tests/test_body_lives.py`` pins this against Gymnasium's own steps: rewards, rows, falls bit for bit
when the actions are given; HalfCheetah against ``hc_lives``.
"""

import copy
import ctypes
import functools
import hashlib
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from cleanrl.shared import hc_lives


@dataclass(frozen=True)
class Kind:
    """The numbers of a body's own Gymnasium class at its defaults (-v4)."""

    obs: int
    act: int
    cost: float
    alive: float = 0.0
    speed_limit: float = 0.0
    low: float = -math.inf
    high: float = math.inf
    lean: float = math.inf
    bound: float = 0.0
    falls: bool = False
    energy: bool = False
    """does a jump of the energy count as a break? Not on the bodies that fall: a start pose with the foot in the floor is one (once in some hundred Hopper episodes, at the first act)"""

    @property
    def positions(self):
        """All coordinates but x, the first of an observation."""
        return self.obs // 2


KINDS = {
    "HalfCheetah-v4": Kind(obs=17, act=6, cost=0.1, energy=True),
    "Hopper-v4": Kind(obs=11, act=3, cost=1e-3, alive=1.0, speed_limit=10.0, low=0.7, lean=0.2, bound=100.0, falls=True),
    "Walker2d-v4": Kind(obs=17, act=6, cost=1e-3, alive=1.0, speed_limit=10.0, low=0.8, high=2.0, lean=1.0, falls=True),
}


class Life(ctypes.Structure):
    _anonymous_ = ("life",)
    _fields_ = [("life", hc_lives.Life)]
    _fields_ += [(name, ctypes.c_double) for name in ("cost", "alive", "speed_limit", "low", "high", "lean", "bound")]
    _fields_ += [(name, ctypes.c_int) for name in ("energy", "falls", "fell")]


@functools.lru_cache(None)
def _library():
    package = Path(mujoco.__file__).resolve().parent
    (library,) = package.glob("libmujoco.so.*")
    source = Path(__file__).with_suffix(".c")
    flags = ["-O3", "-std=gnu11", "-march=native", "-fopenmp-simd", "-fno-math-errno", "-ffp-contract=off", "-fPIC", "-shared", "-pthread"]
    sources = source.read_bytes() + source.with_name("hc_lives.c").read_bytes()
    key = hashlib.sha256(sources + repr((flags, str(library), mujoco.__version__)).encode()).hexdigest()[:20]
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cleanrl" / "body-lives"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{key}.so"
    if not output.exists():  # concurrent processes build separate files and publish atomically
        fd, temporary = tempfile.mkstemp(suffix=".so", dir=folder)
        os.close(fd)
        try:
            subprocess.run(["cc", *flags, "-I", str(package / "include"), str(source), str(library), f"-Wl,-rpath,{package}", "-lm", "-o", temporary],
                           check=True, capture_output=True, text=True)
            os.replace(temporary, output)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"cannot build body_lives: {error.stderr}") from error
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    lib = ctypes.CDLL(str(output))
    assert lib.cleanrl_body_size() == ctypes.sizeof(Life)
    return lib


class Bodies:
    """Environments of one kind whose episodes are lived in C. ``divide`` and ``seeded_start`` as in ``hc_lives.Bodies``."""

    def __init__(self, env_id, seeds, divide, seeded_start=False):
        self.kind = KINDS[env_id]
        self.first_seed = dict(enumerate(seeds)) if seeded_start else {}
        self.envs, self.energy_models, self.scratch = [], [], []
        for seed, parts in zip(seeds, divide):
            env = gym.make(env_id)
            body, lasts = env.unwrapped, env.unwrapped.dt
            assert body.observation_space.shape == (self.kind.obs,) and body.action_space.shape == (self.kind.act,) and body.model.nq == 1 + self.kind.positions
            body.model.opt.timestep /= parts
            body.frame_skip *= parts
            assert math.isclose(body.dt, lasts)  # the pay divides the distance covered by this
            env.reset(seed=seed)
            model = copy.deepcopy(body.model)
            model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
            self.envs.append(env), self.energy_models.append(model), self.scratch.append(mujoco.MjData(model))

    def live(self, which, *, policy, wants, threads, steps=1000, noise=None, actions=None, rows=None, raw=None, rewards=None, stop_when_broken=False):
        """Reset bodies ``which`` and live one episode each; arguments and results as in ``hc_lives.Bodies.live``. ``steps``: one number, or one per body."""
        n, kind = len(which), self.kind
        lives, kept = (Life * n)(), []
        first, final = np.empty((n, kind.obs)), np.empty((n, kind.obs))

        def pointer(x, dtype):
            if x is None:
                return None
            assert x.dtype == dtype and x.flags.c_contiguous
            kept.append(x)
            return x.ctypes.data

        pick = lambda x, i: None if x is None else x[i]
        for i, b in enumerate(which):
            env = self.envs[b]
            env.reset(seed=self.first_seed.pop(b, None))
            body, life = env.unwrapped, lives[i]
            life.model, life.data = body.model._address, body.data._address
            life.energy_model, life.scratch = self.energy_models[b]._address, self.scratch[b]._address
            life.policy, life.noise = pointer(pick(policy, i), np.float32), pointer(pick(noise, i), np.float32)
            life.actions, life.wants = pointer(pick(actions, i), np.float32), pointer(wants[i], np.float32)
            life.rows, life.raw, life.rewards = pointer(pick(rows, i), np.float32), pointer(pick(raw, i), np.float64), pointer(pick(rewards, i), np.float64)
            life.first, life.final = first[i].ctypes.data, final[i].ctypes.data
            life.want_stride = 0 if wants[i].ndim == 1 else wants[i].shape[1]
            life.steps, life.frame_skip, life.stop_when_broken = steps if np.isscalar(steps) else steps[i], body.frame_skip, stop_when_broken
            life.obs, life.positions, life.act, life.want, life.zs, life.hidden = kind.obs, kind.positions, kind.act, wants[i].shape[-1], 256, 256
            for name in ("cost", "alive", "speed_limit", "low", "high", "lean", "bound", "falls", "energy"):
                setattr(life, name, getattr(kind, name))
        _library().cleanrl_live_bodies(lives, n, threads)
        return lives, first, final

    def close(self):
        for env in self.envs:
            env.close()
