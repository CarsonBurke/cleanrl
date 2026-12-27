"""Whole HalfCheetah-v4 episodes of want-conditioned TD7 policies in C (``hc_lives.c``): one thread per episode, the GIL released.

``Bodies`` holds Gymnasium environments; they reset themselves in Python with their own generators, and C steps their mjData. Weights come as the
flat rows of ``StackedTD7.policy_np``, so an episode of every arm is one call. ``tests/test_hc_lives.py`` pins this against the single trainer's
own loop: rewards, rows and breaks bit for bit when the actions are given, the policy to float32 rounding.
"""

import copy
import ctypes
import functools
import hashlib
import math
import os
import subprocess
import tempfile
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


class Life(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("model", "data", "energy_model", "scratch", "policy", "noise", "actions", "wants", "rows", "raw", "rewards",
                                                     "first", "final", "habit_in", "habits", "habit_of")]
    _fields_ += [(name, ctypes.c_double) for name in ("pay", "speed")]
    _fields_ += [(name, ctypes.c_int) for name in ("want_stride", "steps", "frame_skip", "stop_when_broken", "obs", "positions", "act", "want", "zs", "hidden", "features", "lived", "broke")]


@functools.lru_cache(None)
def _library():
    package = Path(mujoco.__file__).resolve().parent
    (library,) = package.glob("libmujoco.so.*")
    source = Path(__file__).with_suffix(".c")
    flags = ["-O3", "-std=gnu11", "-march=native", "-fopenmp-simd", "-fno-math-errno", "-ffp-contract=off", "-fPIC", "-shared", "-pthread"]
    key = hashlib.sha256(source.read_bytes() + repr((flags, str(library), mujoco.__version__)).encode()).hexdigest()[:20]
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cleanrl" / "hc-lives"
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
            raise RuntimeError(f"cannot build hc_lives: {error.stderr}") from error
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    lib = ctypes.CDLL(str(output))
    assert lib.cleanrl_life_size() == ctypes.sizeof(Life)
    return lib


class Bodies:
    """HalfCheetah-v4 environments whose episodes are lived in C. ``divide``: per body, the physics step is divided by it and frame_skip multiplied.
    ``seeded_start``: the first episode starts from the seeded reset itself, as a trainer's life does; otherwise from the one after, as its evaluations do."""

    def __init__(self, seeds, divide, seeded_start=False):
        self.first_seed = dict(enumerate(seeds)) if seeded_start else {}
        self.envs, self.energy_models, self.scratch = [], [], []
        for seed, parts in zip(seeds, divide):
            env = gym.make("HalfCheetah-v4")
            body, lasts = env.unwrapped, env.unwrapped.dt
            body.model.opt.timestep /= parts
            body.frame_skip *= parts
            assert math.isclose(body.dt, lasts)  # the pay divides the distance covered by this
            env.reset(seed=seed)
            model = copy.deepcopy(body.model)
            model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
            self.envs.append(env), self.energy_models.append(model), self.scratch.append(mujoco.MjData(model))

    def live(self, which, *, policy, wants, threads, steps=1000, noise=None, actions=None, rows=None, raw=None, rewards=None, habits=None, stop_when_broken=False, positions=8):
        """Reset bodies ``which`` and live one episode each. Per body, in the order of ``which``: ``policy`` a flat float32 row, ``wants`` (want,) or
        (steps, want), ``noise``/``actions`` (steps, act), ``rows``/``raw``/``rewards`` buffers to fill. ``habits``: None, or per body None or
        (first layer, last layers (n, (features + 1) * act), which (steps,) int32), a deviation added to the policy's mean (see hc_lives.c).
        ``positions``: how many of the first observations are felt as sine and cosine; 0 gives Gymnasium's own 17 numbers. Returns the filled ``Life`` records and the
        first and last raw observations."""
        n = len(which)
        lives, kept = (Life * n)(), []
        first, final = np.empty((n, 17)), np.empty((n, 17))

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
            life.steps, life.frame_skip, life.stop_when_broken = steps, body.frame_skip, stop_when_broken
            if pick(habits, i) is not None:
                first_layer, last_layers, which_habit = habits[i]
                assert len(which_habit) >= steps and which_habit[:steps].max() < len(last_layers)
                life.habit_in, life.habits, life.habit_of = pointer(first_layer, np.float32), pointer(last_layers, np.float32), pointer(which_habit, np.int32)
                life.features = last_layers.shape[1] // 6 - 1
                assert first_layer.size == 26 * life.features and life.features <= 1024
            life.obs, life.positions, life.act, life.want, life.zs, life.hidden = 17, positions, 6, wants[i].shape[-1], 256, 256
        _library().cleanrl_live(lives, n, threads)
        return lives, first, final

    def close(self):
        for env in self.envs:
            env.close()
