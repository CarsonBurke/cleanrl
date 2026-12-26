"""Is the pay of the fine-physics lives real? HalfCheetah, the pay self saved at 500k, its mean act, fresh starts.
1. Pay at physics step / 1 ... / 64, and with RK4 in place of Euler: pay that uses the integrator's error falls as the step shrinks.
2. The same acts replayed in plain Gymnasium: does the C engine book the same pay?
3. Energy over those replays: what body and floor end up with against what the motors supplied. Contact, damping and friction can only take, so a share above 1 is made by the integrator.
usage: python benchmarks/whole_life_v1/fine_step_check.py [--threads N]"""

import argparse
import glob
import sys

import gymnasium as gym
import mujoco
import numpy as np
import torch

sys.path.insert(0, ".")
from cleanrl.shared.body_lives import Bodies  # noqa: E402

ENV = "HalfCheetah-v4"
NAMES = ["v8_beyond_fine_14", "v8_beyond_fine_16", "v8_beyond_fine_21", "v8_beyond_fine_22", "v7_plain_22"]
parser = argparse.ArgumentParser()
parser.add_argument("--threads", type=int, default=12)
parser.add_argument("--episodes", type=int, default=50)
args = parser.parse_args()


def flat(saved):
    encoder, actor = saved["fixed_encoder"], saved["actor"]
    turn = lambda x: x.T if x.ndim == 2 else x
    parts = [turn(encoder[f"zs{i}.{p}"]) for i in (1, 2, 3) for p in ("weight", "bias")] + [turn(actor[f"l{i}.{p}"]) for i in (0, 1, 2) for p in ("weight", "bias")]
    parts += [turn(torch.cat([actor[f"l3.{p}"], actor[f"l3_logstd.{p}"]])) for p in ("weight", "bias")]
    return torch.cat([x.reshape(-1) for x in parts]).numpy().astype(np.float32)


def live(saved, divide, n, rk4=False, rows=None):
    bodies = Bodies(ENV, [90000 + i for i in range(n)], [divide] * n, seeded_start=True)
    if rk4:
        for env in bodies.envs:
            env.unwrapped.model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    lives, *_ = bodies.live(range(n), policy=[flat(saved)] * n, wants=[np.asarray(saved["want"], np.float32)] * n, threads=args.threads, rows=rows)
    pay, broke = np.array([x.pay for x in lives]), sum(x.broke for x in lives)
    for env in bodies.envs:
        env.close()
    return pay, broke


def replay(actions, seed, divide):
    """Pay, motor work, largest rise of the energy over what the motors gave in one act, turns; all in plain Gymnasium."""
    env = gym.make(ENV)
    body = env.unwrapped
    body.model.opt.timestep /= divide
    body.frame_skip *= divide
    body.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    env.reset(seed=seed)
    model, data = body.model, body.data
    energy = lambda: (mujoco.mj_energyPos(model, data), mujoco.mj_energyVel(model, data), data.energy.sum())[-1]
    gear, joints = model.actuator_gear[:, 0], model.actuator_trnid[:, 0]
    at = model.jnt_qposadr[joints]
    pay, gave, made, pitch = 0.0, 0.0, [], data.qpos[2]
    before = energy()
    for a in actions:
        q = data.qpos[at].copy()
        pay += env.step(a)[1]
        work, after = float((gear * a * (data.qpos[at] - q)).sum()), energy()
        gave += work
        made.append(after - before - work)
        before = after
    turns = (data.qpos[2] - pitch) / (2 * np.pi)
    env.close()
    made = np.array(made)
    return pay, gave, made[made > 0].sum(), made.sum(), turns


for name in NAMES:
    folder = sorted(glob.glob(f"runs/{ENV}__td7_practice_stack_{name}__1__*"))[-1]
    saved = torch.load(f"{folder}/pay_500000.cleanrl_model", map_location="cpu", weights_only=False)
    print(name)
    for label, divide, rk4 in [(f"Euler /{d}", d, False) for d in (1, 2, 4, 8, 16, 32, 64)] + [("RK4 /8", 8, True), ("RK4 /32", 32, True)]:
        pay, broke = live(saved, divide, args.episodes, rk4)
        print(f"  {label:10} mean {pay.mean():8,.0f}  sd {pay.std():6,.0f}  min {pay.min():8,.0f}  max {pay.max():8,.0f}  broke {broke}", flush=True)
    for divide in (1, 8, 32):
        rows = np.zeros((3, 1000, 2 * 25 + 6 + 17 + 2), np.float32)
        pay, _ = live(saved, divide, 3, rows=rows)
        for i in range(3):
            gym_pay, gave, rises, net, turns = replay(rows[i, :, 25:31], 90000 + i, divide)
            print(f"  replay /{divide:<2} engine {pay[i]:9,.1f}  gym {gym_pay:9,.1f}  motors gave {gave:9,.0f} J  unexplained rises {rises:9,.0f} J  net {net:9,.0f} J  turns {turns:5.0f}", flush=True)
