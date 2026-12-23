"""Is a trained self's gait physical? Same policy, closed loop, with the integrator step divided by 1, 2, 4 and 8.

Pay that survives a finer step is mechanics; pay that vanishes comes from integration error. Also logs how much the body's
energy grows beyond what its motors put in, contact depth and joint speed. CPU only (policy is a NumPy mirror).
usage: python benchmarks/td7_selves/physics_check.py TRAINER.py MODEL.cleanrl_model [episodes]
"""
import importlib.util
import sys

import gymnasium as gym
import mujoco
import numpy as np
import torch

sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("trainer", sys.argv[1])
T = importlib.util.module_from_spec(spec)
sys.modules["trainer"] = T
spec.loader.exec_module(T)
episodes = int(sys.argv[3]) if len(sys.argv) > 3 else 5

saved = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
if hasattr(T, "load_checkpoint_policy"):
    policy_fn = T.load_checkpoint_policy(saved)
else:
    k = saved["fixed_encoder"]["zs1.weight"].shape[1]
    encoder, actor = T.Encoder(k, 6), T.Actor(k, 6, 1 + k, state_dependent=True)
    encoder.load_state_dict(saved["fixed_encoder"])
    actor.load_state_dict(saved["actor"])
    policy = T.HostPolicy(encoder, actor)
    policy.refresh()
    want = np.eye(1 + k, dtype=np.float32)[:1]
    policy_fn = lambda obs: policy(T.sense(obs), want)[0]

print("divide  pay_mean  pay_min  pay_max  turns  peak_joint_speed  deepest_contact_cm  energy_gain/motor_work")
for divide in (1, 2, 4, 8):
    env = gym.make("HalfCheetah-v4").unwrapped
    m, d = env.model, env.data
    m.opt.timestep /= divide
    m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    pays, turns, speed, depth, ratio = [], [], 0.0, 0.0, []
    for e in range(episodes):
        env.reset(seed=100 + e)
        mujoco.mj_forward(m, d)
        start, x_start, pay, work, peak = d.energy.sum(), d.qpos[2], 0.0, 0.0, 0.0
        for _ in range(1000):
            obs = np.concatenate([d.qpos[1:], d.qvel])[None]
            a = policy_fn(obs)[0]
            x = d.qpos[0]
            d.ctrl[:] = a
            for _ in range(5 * divide):
                mujoco.mj_step(m, d)
                work += abs(float(d.qfrc_actuator @ d.qvel)) * m.opt.timestep
                if d.ncon:
                    depth = min(depth, d.contact.dist[: d.ncon].min())
            speed = max(speed, np.abs(d.qvel[3:]).max())
            peak = max(peak, d.energy.sum() - start)
            pay += (d.qpos[0] - x) / 0.05 - 0.1 * float(a @ a)
        pays.append(pay), turns.append((d.qpos[2] - x_start) / (2 * np.pi)), ratio.append(peak / work)
    print(f"{divide:6d} {np.mean(pays):9.0f} {min(pays):8.0f} {max(pays):8.0f} {np.mean(turns):6.0f} {speed:17.0f} {-100 * depth:19.1f} {np.mean(ratio):22.3f}", flush=True)
