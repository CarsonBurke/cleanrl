"""Search for substantially faster periodic motions with free per-tick states.

Multiple shooting exposes each contact transition instead of differentiating
through the entire unstable cycle. Solve physical continuity and raise the
target return only while the previous target remains feasible.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.periodic_lqr_v1 import (
    DIM, MOTORS, STATE_COLUMNS, linearize, periodic_gains, perturbations, shoot,
)
from analysis.weight_space import core

WIDTH = DIM + MOTORS
TARGETS = (11.3, 13.0, 15.0, 17.5, 20.0)
LOW_RAW = np.array([-0.58, -1.1, -0.95, -1.10, -0.75, -1.35, -1.55, -0.85,
                    1.0, -32.0, -40.0, *([-82.0] * 6)])
HIGH_RAW = np.array([0.75, 1.1, 1.40, 1.10, 1.15, 1.05, 1.22, 0.85,
                     29.0, 32.0, 40.0, *([82.0] * 6)])


def resample(base, ticks):
    raw, commands, states = (np.asarray(base[k]) for k in ("path", "tape", "physics"))
    position = np.arange(ticks) * len(raw) / ticks
    index = position.astype(int)
    alpha = (position - index)[:, None]
    next_index = (index + 1) % len(raw)
    seed = raw[index] + alpha * (raw[next_index] - raw[index])
    seed[:, 9:] *= len(raw) / ticks
    seed_actions = commands[index] + alpha * (commands[next_index] - commands[index])
    physical = states[index].copy()
    return seed, seed_actions, physical


def stagger_front(seed, actions):
    """Choose the one-tick front-leg shift with less simultaneous contact."""
    import gymnasium
    import mujoco

    env = gymnasium.make("HalfCheetah-v4")
    base = env.unwrapped

    def feet(raw):
        height = np.empty((len(raw), 2))
        for i, pose in enumerate(raw):
            base.data.qpos[1:] = pose[:8]
            base.data.qvel[:] = pose[8:]
            mujoco.mj_forward(base.model, base.data)
            for j, name in enumerate(("bfoot", "ffoot")):
                geom = base.data.geom(name)
                radius, half_length = base.model.geom(name).size[:2]
                height[i, j] = geom.xpos[2] - abs(geom.xmat.reshape(3, 3)[2, 2]) * half_length - radius
        return height

    try:
        original = feet(seed)
        proposals = []
        for direction in (-1, 1):
            pose = seed.copy()
            tape = actions.copy()
            pose[:, 5:8] = np.roll(seed[:, 5:8], direction, axis=0)
            pose[:, 14:17] = np.roll(seed[:, 14:17], direction, axis=0)
            tape[:, 3:] = np.roll(actions[:, 3:], direction, axis=0)
            clearance = feet(pose)
            # Keep the seeded penetration within the corresponding original
            # phase envelope. The solve is free to change height afterward.
            rise = max(0.0, float(original.min() - clearance.min()))
            pose[:, 0] += rise
            overlap = int(((clearance + rise) < 0.025).all(1).sum())
            proposals.append((overlap, rise, direction, pose, tape))
    finally:
        env.close()
    overlap, rise, direction, pose, tape = min(proposals, key=lambda entry: entry[:2])
    return pose, tape, {"front_shift": direction, "root_height_raise": rise,
                        "seeded_double_contact_ticks": overlap}


class Shooting:
    def __init__(self, orbit, ticks, stagger=False):
        self.seed, self.actions, self.physical = resample(orbit, ticks)
        self.seed_info = {}
        if stagger:
            self.seed, self.actions, self.seed_info = stagger_front(self.seed, self.actions)
        self.scale = np.asarray(orbit["scale"])
        self.n = ticks
        self.tiny = core.make_mujoco_vector_env("HalfCheetah-v4", ticks, backend="native", num_threads=2)
        self.local = core.make_mujoco_vector_env("HalfCheetah-v4", 4 * WIDTH, backend="native", num_threads=2)
        for envs in (self.tiny, self.local):
            envs.reset(seed=614720)
        self.initial = np.column_stack((np.zeros((ticks, DIM)), self.actions))
        self.lower = np.column_stack(((LOW_RAW - self.seed) / self.scale, -np.ones_like(self.actions)))
        self.upper = np.column_stack(((HIGH_RAW - self.seed) / self.scale, np.ones_like(self.actions)))
        self.initial = self.initial.clip(self.lower, self.upper)
        self.control_prior = 0.021
        self.shape_prior = 0.010
        self.speed_weight = 0.72

    def close(self):
        self.tiny.close()
        self.local.close()

    def advance(self, envs, points, phases):
        states = self.physical[phases].copy()
        raw = self.seed[phases] + self.scale * points[:, :DIM]
        states[:, STATE_COLUMNS] = raw
        restored = core.restore_states(envs, states)
        if not np.array_equal(restored, raw):
            raise RuntimeError("Integration layout changed")
        following, reward, term, trunc, _ = envs.step(points[:, DIM:])
        if term.any() or trunc.any():
            raise RuntimeError("Unexpected single-transition boundary")
        return following, reward

    def metrics(self, points):
        following, reward = self.advance(self.tiny, points, np.arange(self.n))
        raw = self.seed + points[:, :DIM] * self.scale
        defect = (following - np.roll(raw, -1, axis=0)) / self.scale
        return defect, reward

    def fun(self, vector, target):
        p = vector.reshape(self.n, WIDTH)
        defect, reward = self.metrics(p)
        state_bias = p[:, :DIM].copy()
        state_bias[:, 8] *= 0.08  # leave translation speed free
        return np.r_[defect.ravel(), self.speed_weight * (reward.mean() - target),
                     self.shape_prior * state_bias.ravel(),
                     self.control_prior * (p[:, DIM:] - self.actions).ravel()]

    def jac(self, vector, target):
        point = vector.reshape(self.n, WIDTH)
        rows = self.n * DIM
        cols = self.n * WIDTH
        out = np.zeros((rows + 1 + cols, cols))
        identity = np.eye(DIM)
        for start in range(0, self.n, 2):
            phases = (start, min(start + 1, self.n - 1))
            points, widths = zip(*(perturbations(point[i], self.lower[i], self.upper[i]) for i in phases))
            sample = np.concatenate(points)
            expanded = np.repeat(phases, 2 * WIDTH)
            obs, reward = self.advance(self.local, sample, expanded)
            for slot, i in enumerate(phases):
                if slot == 1 and i == phases[0]:
                    continue
                block = slice(slot * 2 * WIDTH, (slot + 1) * 2 * WIDTH)
                plus, minus = np.split(obs[block] / self.scale, 2)
                ret_plus, ret_minus = np.split(reward[block], 2)
                deriv = ((plus - minus) / widths[slot][:, None]).T
                k = slice(i * WIDTH, (i + 1) * WIDTH)
                target_rows = slice(i * DIM, (i + 1) * DIM)
                next_i = ((i + 1) % self.n) * WIDTH
                out[target_rows, k] = deriv
                out[target_rows, next_i:next_i + DIM] -= identity
                out[rows, k] = self.speed_weight / self.n * ((ret_plus - ret_minus) / widths[slot])
        for i in range(self.n):
            base = i * WIDTH
            state_rows = rows + 1 + i * DIM + np.arange(DIM)
            state_columns = base + np.arange(DIM)
            out[state_rows, state_columns] = self.shape_prior
            out[state_rows[8], state_columns[8]] *= 0.08
            action_rows = rows + 1 + rows + i * MOTORS + np.arange(MOTORS)
            out[action_rows, base + DIM + np.arange(MOTORS)] = self.control_prior
        return csr_matrix(out)

    def solve(self, point, target):
        return least_squares(self.fun, point, self.jac, bounds=(self.lower.ravel(), self.upper.ravel()),
                             args=(target,), max_nfev=40, tr_solver="lsmr",
                             ftol=2e-5, xtol=2e-5, gtol=2e-5)

    def orbit(self, point):
        p = point.reshape(self.n, WIDTH)
        q = self.seed + p[:, :DIM] * self.scale
        phys = self.physical.copy()
        phys[:, STATE_COLUMNS] = q
        return phys, q, p[:, DIM:]


class Tracker(torch.nn.Module):
    def __init__(self, path, action, gain, scale, n):
        super().__init__()
        for name, value in (("path", path), ("action", action), ("gain", gain), ("scale", scale)):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32, device=core.DEVICE))
        self.register_buffer("phase", torch.zeros(n, dtype=torch.long, device=core.DEVICE))

    def forward(self, raw):
        k = self.phase
        e = ((raw - self.path[k]) / self.scale)[..., None]
        action = (self.action[k] - (self.gain[k] @ e).squeeze(-1).clamp(-0.45, 0.45)).clamp(-1, 1)
        self.phase.copy_((k + 1) % len(self.path))
        return action


@torch.no_grad()
def replay(physics, path, action, scale):
    a, b = linearize(physics, action, scale)
    gain = periodic_gains(a, b, 0.7)
    n = 8
    phase = np.arange(n) % len(path)
    noise = np.random.default_rng(61).normal(size=(n, DIM))
    noise *= np.r_[np.zeros(4), np.full(4, 0.015)][:, None]
    states = physics[phase].copy()
    states[:, STATE_COLUMNS] += noise * scale
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    try:
        envs.reset(seed=614752)
        raw = core.restore_states(envs, states)
        actor = Tracker(path, action, gain, scale, n)
        x = torch.as_tensor(raw, device=core.DEVICE, dtype=torch.float32)
        graph = CapturedActor(actor, x)
        actor.phase.copy_(torch.as_tensor(phase, device=core.DEVICE))
        returns = np.zeros(n)
        late = np.zeros(n)
        for t in range(180):
            command = graph(torch.as_tensor(raw, device=core.DEVICE, dtype=torch.float32)).cpu().numpy()
            raw, reward, term, trunc, _ = envs.step(command)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected tracker branch boundary")
            returns += reward
            if t >= 120:
                late += reward
    finally:
        envs.close()
    return {"return_per_step": (returns / 180).tolist(), "late_return_per_step": (late / 60).tolist(),
            "gain": gain.tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reserve", type=Path)
    p.add_argument("--periods", type=int, nargs="+", default=(5, 6, 8))
    p.add_argument("--stagger-front", action="store_true")
    args = p.parse_args()
    if any(period < 2 for period in args.periods):
        p.error("A gait requires at least two phases")
    core.configure()
    torch.set_num_threads(1)
    saved = json.loads(args.reserve.read_text())
    base = saved["programs"]["0.85"]["orbit"]
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_free_shoot__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "reserve_sha256": core.sha256(args.reserve),
              "tensorboard_run": str(run), "targets": TARGETS, "periods": {}, "seed_geometry": {}}
    index = 0
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Each point is one synthesized periodic-motion target. This is a branch diagnostic.", 0)
        for ticks in args.periods:
            shooting = Shooting(base, ticks, args.stagger_front)
            report["seed_geometry"][ticks] = shooting.seed_info
            history = report["periods"][ticks] = []
            try:
                point = shooting.initial.ravel()
                for target in TARGETS:
                    solve = shooting.solve(point, target)
                    point = solve.x
                    defects, reward = shooting.metrics(point.reshape(ticks, WIDTH))
                    physics, path, commands = shooting.orbit(point)
                    rms = float(np.sqrt(np.square(defects).mean()))
                    entry = {"target": target, "one_cycle_reward": float(reward.mean()), "defect": rms,
                             "defect_rms_by_phase": np.sqrt(np.square(defects).mean(1)).tolist(),
                             "nfev": solve.nfev, "status": solve.status, "path": path.tolist(),
                             "physics": physics.tolist(), "commands": commands.tolist(),
                             "scale": shooting.scale.tolist()}
                    if rms <= 0.08:
                        envs = core.make_mujoco_vector_env("HalfCheetah-v4", 1, backend="native", num_threads=2)
                        try:
                            envs.reset(seed=614752)
                            terminal, mean_reward, _, _ = shoot(
                                envs, physics[0], np.zeros((1, DIM)), shooting.scale, commands[None])
                            entry["continuous_cycle_rms"] = float(np.sqrt(np.square(terminal[0]).mean()))
                            entry["continuous_cycle_reward"] = float(mean_reward[0])
                        finally:
                            envs.close()
                        entry["feedback"] = replay(physics, path, commands, shooting.scale)
                        writer.add_scalar("diagnostics/late_feedback_return",
                                          np.mean(entry["feedback"]["late_return_per_step"]), index)
                    history.append(entry)
                    core.write_json(args.output, report)
                    writer.add_scalar("diagnostics/nominal_return", reward.mean(), index)
                    writer.add_scalar("diagnostics/continuity_rms", rms, index)
                    writer.flush()
                    index += 1
                    print(ticks, target, "nominal", reward.mean(), "defect", rms,
                          "late", entry.get("feedback", {}).get("late_return_per_step"), flush=True)
                    if rms > 0.10 or reward.mean() < target - 0.65:
                        break
            finally:
                shooting.close()


if __name__ == "__main__":
    main()
