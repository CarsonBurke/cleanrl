"""Remove front support to initiate positive winding before spring pumping.

The controller has one oscillator state and six equilibrium-angle waves.
Damping overcompensation supplies motor work. A common hip reaction requests
positive torso angular momentum, with no upright posture target.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import numpy as np


class WindingProgram:
    def __init__(self, model, dt, target_omega=10.0):
        self.stiffness = model.jnt_stiffness[3:].copy()
        self.damping = model.dof_damping[3:].copy()
        self.gears = model.actuator_gear[:, 0].copy()
        self.phase = 0.0
        self.dt = dt
        self.target_omega = target_omega
        self.launching = True
        self.amplitude = np.array([0.40, 0.40, 0.35, 0.45, 0.40, 0.35])
        self.offset = np.array([0, np.pi / 2, np.pi, np.pi, 3 * np.pi / 2, 2 * np.pi])

    def act(self, raw):
        if self.launching and raw[1] < 0.5:
            desired = np.array([0.0, 0.0, 0.0, -0.50, -0.50, -0.48])
            torque = self.stiffness * desired + 30 * (desired - raw[2:8]) - 3 * raw[11:17]
            return (torque / self.gears).clip(-1, 1)
        if self.launching:
            self.phase = raw[1]
            self.launching = False
        discrepancy = (raw[1] - self.phase + np.pi) % (2 * np.pi) - np.pi
        rate = np.clip(self.target_omega + 2 * discrepancy, 4.0, 18.0)
        angles = self.phase + self.offset
        desired = self.amplitude * np.sin(angles)
        desired_velocity = rate * self.amplitude * np.cos(angles)
        torque = (self.stiffness * desired + 2 * self.damping * desired_velocity
                  + 20 * (desired - raw[2:8]) + (desired_velocity - raw[11:17]))
        drive = np.clip(1.5 * (self.target_omega - raw[10]), -30, 30)
        torque[[0, 3]] -= drive
        self.phase = (self.phase + self.dt * rate) % (2 * np.pi)
        return (torque / self.gears).clip(-1, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    env = gymnasium.make("HalfCheetah-v4")
    controller = WindingProgram(env.unwrapped.model, env.unwrapped.dt)
    raw, _ = env.reset(seed=616832)
    initial_angle = raw[1]
    trace = []
    start = time.perf_counter()
    try:
        for tick in range(240):
            action = controller.act(raw)
            raw, reward, term, trunc, _ = env.step(action)
            trace.append(dict(step=tick, reward=float(reward), raw=raw.tolist(), action=action.tolist()))
            if term or trunc:
                raise RuntimeError("Unexpected winding diagnostic boundary")
    finally:
        env.close()
    report = dict(seed=616832, protocol="ordinary reset, first 240 decisions",
                  native_ms=(time.perf_counter() - start) * 1000, turns=float((raw[1] - initial_angle) / (2 * np.pi)),
                  displacement_reward_sum=float(sum(row["reward"] for row in trace)), trace=trace)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
