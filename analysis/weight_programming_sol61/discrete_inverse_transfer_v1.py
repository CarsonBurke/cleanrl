"""Find an acquisition bridge using verified discrete inverse dynamics."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.discrete_inverse_cycle_v1 import DiscreteCycle
from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_space import core


class Transfer(DiscreteCycle):
    def __init__(self, orbit, goal):
        super().__init__(orbit)
        final_q, final_v = self.data.qpos.copy(), self.data.qvel.copy()
        offset = self.physics[0, 1]
        q = self.pose.copy()
        q[:, 0] += self.speed * self.times
        v = self.velocity.copy()
        v[:, 0] += self.speed
        final_q[0] -= offset
        self.pose = np.vstack((q, final_q))
        self.velocity = np.vstack((v, final_v))
        point = np.ones((self.n + 1) * 18 + self.steps * 6)
        self.source_inverse_error = float(abs(self.residual(point)).max())
        self.pose[-1, 1:] = goal[:8]
        self.velocity[-1] = goal[8:]

    def unpack_transfer(self, point):
        boundary = (self.n + 1) * 18
        changes = point[:boundary].reshape(self.n + 1, 18) - 1
        q = self.pose + changes[:, :9] * self.pose_scale
        v = self.velocity + changes[:, 9:] * self.velocity_scale
        action = self.commands + point[boundary:].reshape(self.steps, 6) - 1
        return q, v, action

    def residual(self, point):
        q, v, action = self.unpack_transfer(point)
        kinematic = (q[1:] - q[:-1] - self.dt * v[1:]) / self.pose_scale
        force = self.force_errors(q[:-1], v[:-1], v[1:], action)
        return np.r_[kinematic.ravel(), force.ravel(), 0.0001 * (point - 1)]

    def bounds(self):
        boundary = (self.n + 1) * 18
        size = boundary + self.steps * 6
        low, high = np.full(size, -1.5), np.full(size, 3.5)
        low[:18], high[:18] = 1 - 1e-8, 1 + 1e-8
        low[self.n * 18 + 1:boundary], high[self.n * 18 + 1:boundary] = 1 - 1e-8, 1 + 1e-8
        low[boundary:] = -self.commands.ravel()
        high[boundary:] = 2 - self.commands.ravel()
        return low, high

    def sparsity(self):
        columns = (self.n + 1) * 18 + self.steps * 6
        out = lil_matrix((18 * self.n + columns, columns), dtype=int)
        for i in range(self.n):
            rows = np.r_[np.arange(i * 9, (i + 1) * 9),
                         np.arange(self.n * 9 + i * 9, self.n * 9 + (i + 1) * 9)]
            indices = np.arange(i * 18, (i + 2) * 18)
            out[np.ix_(rows, indices)] = 1
            motor = (self.n + 1) * 18 + (i // self.base.frame_skip) * 6
            out[np.ix_(rows[9:], np.arange(motor, motor + 6))] = 1
        for i in range(columns):
            out[self.n * 18 + i, i] = 1
        return out.tocsr()


@torch.no_grad()
def source_tape(ckpt, initial, row, steps):
    env = gymnasium.make("HalfCheetah-v4")
    base = env.unwrapped
    actor = Reference(ConcentrationReference(core.build_agent(ckpt.model).actor, 8), core.beta_mean)
    norm = core.FrozenObsNorm(ckpt, 1, rows=np.array([row]))
    try:
        core.control.set_integration_state(base, initial)
        mujoco.mj_forward(base.model, base.data)
        core.control.set_integration_state(base, initial)
        actions = []
        for _ in range(steps):
            raw = base._get_obs()[None]
            x = torch.as_tensor(np.column_stack((norm(raw), raw.astype(np.float32))), device=core.DEVICE)
            action = actor(x)[0, :6].cpu().numpy()
            actions.append(action)
            base.data.ctrl[:] = action
            mujoco.mj_step(base.model, base.data, nstep=base.frame_skip)
        return np.asarray(actions), base._get_obs().copy()
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("entries", type=Path)
    args = p.parse_args()
    entries = json.loads(args.entries.read_text())
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    if entries["source_sha256"] != ckpt.file_sha256:
        raise ValueError("Source lineage mismatch")
    row = int(np.argmin(entries["initial_rms"]))
    start = np.asarray(entries["states"][row])
    bank = entries["bank"]
    scale, path = np.asarray(bank["scale"]), np.asarray(bank["path"][0])
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_discrete_transfer__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), entries_sha256=core.sha256(args.entries),
                  tensorboard_run=str(run), row=row, trials=[])
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Finite acquisition horizon candidate. Not full-reset return.", 0)
        for i, steps in enumerate((12, 24)):
            commands, final = source_tape(ckpt, start, row, steps)
            phases = np.array([3, 9])
            phase = int(phases[np.square((path[phases] - final) / scale).mean(1).argmin()])
            goal = path[phase]
            seed = dict(physics=[start], tape=commands, scale=scale)
            transfer = Transfer(seed, goal)
            try:
                if transfer.source_inverse_error > 1e-5:
                    raise ValueError(f"Source inverse reconstruction failed: {transfer.source_inverse_error}")
                point = np.ones((transfer.n + 1) * 18 + steps * 6)
                before = time.perf_counter()
                fit = least_squares(transfer.residual, point, jac_sparsity=transfer.sparsity(),
                                    bounds=transfer.bounds(), max_nfev=64, diff_step=2e-6,
                                    ftol=1e-8, xtol=1e-8, gtol=1e-7)
                q, v, commands = transfer.unpack_transfer(fit.x)
                physics, samples, _, pace = transfer.native_cycle(q, v, commands)
                terminal = core.control.integration_state(transfer.base)
                actual = transfer.base._get_obs()
                rms = float(np.sqrt(np.square((actual - goal) / scale).mean()))
                record = dict(steps=steps, phase=phase, fit_rms=float(np.sqrt(np.square(fit.fun[:transfer.n * 18]).mean())),
                              source_inverse_error=transfer.source_inverse_error, terminal_rms=rms,
                              solve_seconds=time.perf_counter() - before, evaluations=fit.nfev,
                              terminal=terminal.tolist(), tape=commands.tolist(), physics=physics.tolist(),
                              path=samples.tolist(), bridge_pace=pace)
            finally:
                transfer.close()
            fixed = {key: value if key == "scale" else [value[0], value[0]] for key, value in bank.items()}
            record["hold"] = branch(fixed, terminal[None], np.array([phase]), 0.0)
            report["trials"].append(record)
            core.write_json(args.output, report)
            late = record["hold"]["late_return_per_step"][0]
            writer.add_scalar("diagnostics/terminal_rms", rms, i)
            writer.add_scalar("diagnostics/native_hold_pace_1000", late * 1000, i)
            writer.flush()
            print(steps, "inverse", record["source_inverse_error"], "fit", record["fit_rms"],
                  "terminal", rms, "late", late, "seconds", record["solve_seconds"], flush=True)
            if late > 8.5 and rms < 0.02:
                break


if __name__ == "__main__":
    main()
