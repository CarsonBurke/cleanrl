"""Steps of three recorded lives and of 20 random phases in one layout. usage (repo root): python benchmarks/practice_memory/streams.py OUT.pkl

A stream: state (17 raw), action (6), change (17 raw), pay, bad (the simulator broke), reach and free as the learner has them after its random phase. Episodes are 1000 steps."""

import multiprocessing as mp
import pickle
import sys

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, ".")
from cleanrl.td7.selves.td7_practice_value_v8 import PracticeBelief  # noqa: E402

TAPE = "runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/life.f32"
PASTS = {"past 1": "/var/tmp/infogain/own/fork.pt", "past 2": "/var/tmp/infogain/own_p2/fork.pt"}
STEPS = 100000


def yardstick(s, random_steps):
    belief = PracticeBelief(17, 1)
    then = s["state"] + s["change"]
    for t in range(random_steps):
        belief.random_step(then[t], float(s["pay"][t]))
        if t % 1000 == 999:
            belief.random_episode_end()
    return s | dict(reach=belief.reach, free=belief.free[:17], random=random_steps)


def unwrapped(s):
    """Pitch is stored as sine and cosine: the changes add up to the angle, episode by episode."""
    pitch, turn = s["state"][:, 1].reshape(-1, 1000), s["change"][:, 1].reshape(-1, 1000)
    s["state"][:, 1] = (pitch[:, :1] + np.c_[np.zeros(len(turn)), turn.cumsum(1)[:, :-1]]).ravel()
    return s


def tape():
    rows = np.fromfile(TAPE, np.float32, count=44 * STEPS).reshape(-1, 44).astype(float)
    raw = lambda x: np.insert(x[:, :16], 1, np.arctan2(x[:, 16], x[:, 17]), axis=1)  # noqa: E731
    state, change = raw(rows[:, :18]), raw(rows[:, 24:42]) - raw(rows[:, :18])
    change[:, 1] = (change[:, 1] + np.pi) % (2 * np.pi) - np.pi
    return yardstick(unwrapped(dict(state=state, action=rows[:, 18:24], change=change, pay=rows[:, 42], bad=np.zeros(STEPS, bool))), 25000)


def past(path):
    rows = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["storage"].numpy().astype(float)
    state = np.c_[np.arctan2(rows[:, :8], rows[:, 8:16]), rows[:, 16:25]]
    return yardstick(unwrapped(dict(state=state, action=rows[:, 25:31], change=rows[:, 56:73], pay=rows[:, 73], bad=rows[:, 74] == 0)), 26000)


def random_phase(seed):
    env, rows = gym.make("HalfCheetah-v4"), []
    env.action_space.seed(seed)
    now, _ = env.reset(seed=seed)
    for _ in range(26):
        for _ in range(1000):
            action = env.action_space.sample()
            then, pay, *_ = env.step(action)
            rows.append(np.r_[now, action, then - now, pay])
            now = then
        now, _ = env.reset()
    a = np.array(rows)
    return yardstick(dict(state=a[:, :17], action=a[:, 17:23], change=a[:, 23:40], pay=a[:, 40], bad=np.zeros(len(a), bool)), 26000)


if __name__ == "__main__":
    out = {"tape": tape()} | {n: past(p) for n, p in PASTS.items()}
    with mp.get_context("spawn").Pool(4) as pool:
        out |= {f"random {i + 1}": s for i, s in enumerate(pool.map(random_phase, range(1, 21)))}
    for n, s in out.items():
        print(n, len(s["pay"]), "broke", s["bad"].sum(), "free pitch, height", s["free"][[1, 0]].round(3), "pay", s["pay"][: s["random"]].mean().round(3), s["pay"][s["random"] :].mean().round(3), "reach", s["reach"][:2].round(2))
    pickle.dump(out, open(sys.argv[1], "wb"))
