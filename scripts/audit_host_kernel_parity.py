"""Hash the host actor kernel's outputs under one compiled library, to compare two revisions.

Runs the production SiTU mirror and Beta sampler on saved control and variant actors, with real
rollout observations and a fixed seed. Weights live on CUDA as the mirror requires; the kernel runs on the host. Equal digests
from two builds mean bitwise-identical logits and actions on these inputs.

    python scripts/audit_host_kernel_parity.py LIBRARY.so
"""

import ctypes
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control
from cleanrl.shared import host_graph
from cleanrl.shared.sampling import make_beta_sampler

SNAPSHOTS = (
    ("runs/HalfCheetah-v4__sepclip_microscopy_v12_adam_control__1__1791260590/diagnostic_snapshot_4013696.pt", "model", "obs"),
    ("runs/HalfCheetah-v4__sepclip_microscopy_v12_adam_control__1__1791260590/diagnostic_snapshot_7995008.pt", "model", "obs"),
    ("runs/HalfCheetah-v4__sepclip_persistent_scale_v1__1__1793583215/checkpoints/step_1015424.pt", "agent", "observations"),
    ("runs/HalfCheetah-v4__sepclip_persistent_scale_v1__1__1793583215/checkpoints/step_7995008.pt", "agent", "observations"),
)
NUM_ENVS = 16


def main():
    library = ctypes.CDLL(sys.argv[1])
    library.cleanrl_host_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    library.cleanrl_host_forward.restype = None
    host_graph._LIBRARY = library
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32),
    )
    digest = hashlib.sha256()
    rows = 0
    for path, model_key, obs_key in SNAPSHOTS:
        snapshot = torch.load(path, map_location="cuda", weights_only=False)
        agent = control.Agent(envs).to("cuda")
        agent.load_state_dict(snapshot[model_key])
        mirror = control.ResidualHostMirror(agent.actor, NUM_ENVS)
        sample = make_beta_sampler(NUM_ENVS, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
        sampler = np.random.default_rng(1)
        observations = snapshot["batch"][obs_key].float().cpu().numpy()
        for start in range(0, len(observations) - NUM_ENVS + 1, NUM_ENVS):
            logits = mirror(observations[start:start + NUM_ENVS])
            digest.update(logits.tobytes())
            native, action = sample(logits, sampler)
            digest.update(native.tobytes())
            digest.update(action.tobytes())
            rows += NUM_ENVS
    print(rows, digest.hexdigest())


if __name__ == "__main__":
    main()
