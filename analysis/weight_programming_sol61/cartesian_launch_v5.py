"""Contact-driven launch with floating-base inverse dynamics during support.

This controller consumes only the 17 policy observations and public model
constants. A separate scratch model computes geometry and Jacobians, without
reading the rollout simulator's contacts, forces, or integration state.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np



class Launch:
    def __init__(self, count):
        env = gymnasium.make("HalfCheetah-v4")
        self.model = env.unwrapped.model
        self.data = mujoco.MjData(self.model)
        env.close()
        self.gears = self.model.actuator_gear[:, 0].copy()
        self.stance = np.zeros((count, 2), dtype=bool)
        self.age = np.zeros((count, 2), dtype=int)
        self.swing_age = np.full((count, 2), 4, dtype=int)
        self.mass = self.model.body_mass.sum()
        self.names = ("bfoot", "ffoot")
        self.hips = ("bthigh", "fthigh")
        self.jac = np.zeros((3, self.model.nv))
        self.bias = np.zeros(self.model.nv)
        self.inertia = np.zeros((self.model.nv, self.model.nv))

    def act(self, observations):
        actions = np.zeros((len(observations), 6))
        features = []
        for row, raw in enumerate(observations):
            data, model = self.data, self.model
            data.qpos[0] = 0.0
            data.qpos[1:] = raw[:8]
            data.qvel[:] = raw[8:]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            mujoco.mj_passive(model, data)
            mujoco.mj_rne(model, data, 0, self.bias)
            toes, velocities, jacobians, relative = [], [], [], []
            for name, hip in zip(self.names, self.hips):
                geom, pos = model.geom(name), data.geom(name)
                axis = pos.xmat.reshape(3, 3)[:, 2]
                radius, half_length = geom.size[:2]
                point = pos.xpos - np.copysign(half_length, axis[2]) * axis - [0, 0, radius]
                mujoco.mj_jac(model, data, self.jac, None, point, int(geom.bodyid[0]))
                toes.append(point.copy())
                jacobians.append(self.jac.copy())
                velocities.append(self.jac @ data.qvel)
                relative.append(point[0] - data.body(hip).xpos[0])
            toes, velocities, relative = np.asarray(toes), np.asarray(velocities), np.asarray(relative)
            predicted = toes[:, 2] + np.minimum(velocities[:, 2], 0) * 0.035
            touching = (predicted < 0.015) & (velocities[:, 2] < 0.7)
            landing_ready = (self.swing_age[row] >= 3) & ((relative > 0.04) | (self.swing_age[row] >= 8))
            self.stance[row] |= touching & landing_ready
            self.age[row] = np.where(self.stance[row], self.age[row] + 1, 0)
            release = self.stance[row] & (self.age[row] >= 2) & ((relative < -0.22) | (toes[:, 2] > 0.11))
            if release.all():
                release[relative.argmax()] = False
            self.stance[row, release] = False
            self.age[row, release] = 0
            self.swing_age[row] = np.where(self.stance[row], 0, self.swing_age[row] + 1)
            self.swing_age[row, release] = 0
            com = data.subtree_com[1].copy()
            desired_vx = 9.0
            fx = self.mass * np.clip(1.2 * (desired_vx - raw[8]), -2.0, 3.0)
            fz = self.mass * np.clip(9.81 + 40 * (0.53 - com[2]) - 6 * raw[9], 0, 25)
            moment = self.mass * (-5 * raw[1] - 1.8 * raw[10])
            active = np.flatnonzero(self.stance[row])
            forces = np.zeros((2, 2))
            if len(active):
                wrench = np.zeros((3, 2 * len(active)))
                for slot, leg in enumerate(active):
                    arm = toes[leg] - com
                    wrench[:, 2 * slot] = [1, 0, arm[2]]
                    wrench[:, 2 * slot + 1] = [0, 1, -arm[0]]
                weights = np.diag([1.0, 1.0, 1.6])
                request = np.array([fx, fz, moment])
                solution = np.linalg.solve(wrench.T @ weights @ wrench + 0.01 * np.eye(wrench.shape[1]),
                                           wrench.T @ weights @ request)
                for slot, leg in enumerate(active):
                    horizontal, vertical = solution[2 * slot:2 * slot + 2]
                    vertical = np.clip(vertical, 0, 2 * self.mass * 9.81)
                    horizontal = np.clip(horizontal, -0.38 * vertical, 0.38 * vertical)
                    forces[leg] = horizontal, vertical
            torque = self.bias[3:].copy() - data.qfrc_passive[3:]
            inverse_torque = None
            if len(active) == 2:
                mujoco.mj_crb(model, data)
                mujoco.mj_fullM(model, self.inertia, data.qM)
                jacobian = np.concatenate([jacobians[leg][[0, 2]] for leg in active], axis=0)
                acceleration = np.array([np.clip(1.2 * (9 - raw[8]), -2, 3),
                                         30 * (0.53 - com[2]) - 5 * raw[9],
                                         -8 * raw[1] - 3 * raw[10]])
                matrix = np.zeros((7, 10))
                matrix[:3, :6] = self.inertia[:3, 3:]
                matrix[:3, 6:] = -jacobian[:, :3].T
                matrix[3:, :6] = jacobian[:, 3:]
                request = np.r_[-self.bias[:3] - self.inertia[:3, :3] @ acceleration,
                                -jacobian[:, :3] @ acceleration
                                - 10 * np.concatenate([velocities[leg][[0, 2]] for leg in active])
                                - np.array([0, 100 * toes[0, 2], 0, 100 * toes[1, 2]])]
                row_weight = np.r_[np.full(3, 1 / self.mass), np.ones(4)]
                variable_scale = np.r_[np.full(6, 30.0), np.full(4, self.mass * 9.81)]
                design = row_weight[:, None] * matrix * variable_scale[None, :]
                solution = variable_scale * (design.T @ np.linalg.solve(
                    design @ design.T + 0.0001 * np.eye(7), row_weight * request))
                loads = solution[6:].reshape(2, 2)
                loads[:, 1] = np.clip(loads[:, 1], 0, 2 * self.mass * 9.81)
                loads[:, 0] = np.clip(loads[:, 0], -0.38 * loads[:, 1], 0.38 * loads[:, 1])
                all_acceleration = np.r_[acceleration, solution[:6]]
                inverse_torque = (self.inertia @ all_acceleration + self.bias - data.qfrc_passive
                                  - jacobian.T @ loads.ravel())[3:]
            for leg, (point, velocity, jacobian) in enumerate(zip(toes, velocities, jacobians)):
                columns = slice(3 * leg, 3 * leg + 3)
                local = jacobian[np.array([0, 2]), 3:][:, columns]
                if self.stance[row, leg]:
                    # The ground force acts on the foot, so the actuator must
                    # oppose its joint moment while the body is supported.
                    torque[columns] -= local.T @ forces[leg]
                    torque[columns] -= 0.5 * raw[11 + 3 * leg:14 + 3 * leg]
                else:
                    hip = data.body(self.hips[leg]).xpos
                    ahead = 0.16
                    height = 0.085 if relative[leg] < ahead - 0.025 else -0.015
                    target = np.array([hip[0] + ahead, height])
                    error = target - point[np.array([0, 2])]
                    foot_velocity = velocity[np.array([0, 2])]
                    target_velocity = np.array([raw[8], 0.0])
                    virtual = 220 * error + 10 * (target_velocity - foot_velocity)
                    torque[columns] += local.T @ virtual
            if inverse_torque is not None:
                torque = inverse_torque
            command = np.clip(torque / self.gears, -1, 1)
            actions[row] = command
            features.append([float(com[2]), int(self.stance[row, 0]), int(self.stance[row, 1]),
                             float(toes[0, 2]), float(toes[1, 2]), float(relative[0]), float(relative[1]),
                             int(self.swing_age[row, 0]), int(self.swing_age[row, 1])])
        return actions.astype(np.float32), np.asarray(features)


def main():
    from analysis.weight_programming_sol61.events import log_evaluation
    from analysis.weight_space import core

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    core.configure()
    n, seed = 16, 616384
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    controller = Launch(n)
    trace, returns, speeds, pitch, contact = [], np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    before = time.perf_counter()
    actor_seconds = 0.0
    try:
        raw, _ = envs.reset(seed=seed)
        for tick in range(1000):
            start = time.perf_counter()
            action, details = controller.act(raw)
            actor_seconds += time.perf_counter() - start
            raw, reward, term, trunc, _ = envs.step(action)
            if term.any() or (trunc.any() and tick != 999):
                raise RuntimeError("Unexpected launch evaluation boundary")
            returns += reward
            speeds += raw[:, 8]
            pitch += abs(raw[:, 1])
            contact += details[:, 1:3].any(1)
            if tick < 120:
                trace.append(dict(step=tick, raw=raw.tolist(), action=action.tolist(), features=details.tolist()))
    finally:
        envs.close()
    entry = dict(return_=core.summarize(returns), returns=returns.tolist(),
                 seconds=time.perf_counter() - before, fails=int((returns < 5000).sum()),
                 mean_velocity=(speeds / 1000).tolist(), mean_abs_pitch=(pitch / 1000).tolist(),
                 support_fraction=(contact / 1000).tolist(), actor_batch16_us=actor_seconds * 1000)
    entry["return"] = entry.pop("return_")
    report = dict(seed=seed, episodes=n, code_sha256=core.sha256(__file__), trace=trace,
                  arms={"cartesian_launch": {"manifest": {"actor_scalars": 20}, "modes": {"mean": entry}}})
    core.write_json(args.output, report)
    log_evaluation(args.output, report, "cartesian_launch", "mean", entry)
    print(entry["return"], "actor batch16 us", entry["actor_batch16_us"], flush=True)


if __name__ == "__main__":
    main()
