"""Program a box-constrained orbit controller with contact-smoothed derivatives.

Small antithetic perturbations fit phase-local transition slopes over a
neighborhood. A periodic Riccati sweep then supplies a six-motor quadratic.
Projected iterations redistribute effort when one motor runs out of authority.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.periodic_lqr_v1 import DIM, MOTORS, STATE_COLUMNS, TICKS, linearize, shoot
from analysis.weight_space import core


def neighborhood_slopes(physics, commands, scale, radius):
    half = 64
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 2 * half, backend="native", num_threads=2)
    rng = np.random.default_rng(61)
    a, b = [], []
    try:
        envs.reset(seed=610928)
        for state, command in zip(physics, commands):
            delta = rng.normal(0, radius, (half, DIM + MOTORS))
            pairs = np.concatenate((delta, -delta))
            offsets = pairs[:, :DIM]
            action = (command + pairs[:, DIM:]).clip(-1, 1)
            defect, _, _, _ = shoot(envs, state, offsets, scale, action[:, None])
            inputs = np.column_stack((offsets, action - command))
            outputs = defect + offsets
            x = inputs[:half] - inputs[half:]
            y = outputs[:half] - outputs[half:]
            ridge = np.eye(DIM + MOTORS) * (0.04 * half * radius**2)
            model = np.linalg.solve(x.T @ x + ridge, x.T @ y).T
            a.append(model[:, :DIM])
            b.append(model[:, DIM:])
    finally:
        envs.close()
    return np.asarray(a), np.asarray(b)


def feedback(a, b, cost):
    q = np.eye(DIM)
    r = np.eye(MOTORS) * cost
    p = q.copy()
    gains, projected, gradients = (np.empty((len(a), *shape))
                                    for shape in ((MOTORS, DIM), (MOTORS, MOTORS), (MOTORS, DIM)))
    for _ in range(60):
        for phase in reversed(range(len(a))):
            ap, bp = a[phase], b[phase]
            h = r + bp.T @ p @ bp
            gradient = bp.T @ p @ ap
            gain = np.linalg.solve(h, gradient)
            closed = ap - bp @ gain
            p = q + gain.T @ r @ gain + closed.T @ p @ closed
            gains[phase] = gain
            curvature = np.linalg.eigvalsh(h)[-1]
            projected[phase] = np.eye(MOTORS) - h / curvature
            gradients[phase] = gradient / curvature
    return gains, projected, gradients


class BoxFeedback(torch.nn.Module):
    def __init__(self, orbit, controllers, phases, projected):
        super().__init__()
        self.projected = projected
        device = core.DEVICE
        for key in ("path", "tape", "scale"):
            self.register_buffer(key, torch.tensor(orbit[key], device=device, dtype=torch.float32))
        for key, values in zip(("gain", "transition", "gradient"), zip(*controllers)):
            self.register_buffer(key, torch.tensor(np.asarray(values), device=device, dtype=torch.float32))
        self.register_buffer("phase", torch.as_tensor(phases.copy(), device=device))
        self.register_buffer("row", torch.arange(len(phases), device=device))

    def forward(self, obs):
        phase = self.phase
        tape = self.tape[phase]
        e = ((obs - self.path[phase]) / self.scale)[..., None]
        du = -torch.bmm(self.gain[self.row, phase], e).squeeze(-1)
        lower = (-1 - tape).clamp_min(-0.45)
        upper = (1 - tape).clamp_max(0.45)
        du = du.clamp(lower, upper)
        if self.projected:
            matrix = self.transition[self.row, phase]
            g = torch.bmm(self.gradient[self.row, phase], e).squeeze(-1)
            for _ in range(5):
                du = (torch.bmm(matrix, du[..., None]).squeeze(-1) - g).clamp(lower, upper)
        self.phase.copy_((phase + 1) % TICKS)
        return tape + du


@torch.no_grad()
def validate(orbit, controllers, names, states, phases, projected, horizon=240):
    count = len(states)
    n = count * len(names)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    try:
        envs.reset(seed=610928)
        raw = core.restore_states(envs, np.tile(states, (len(names), 1)))
        initial_phase = np.tile(phases, len(names))
        by_row = [ctrl for ctrl in controllers for _ in range(count)]
        actor = BoxFeedback(orbit, by_row, initial_phase, projected)
        obs = torch.as_tensor(raw, device=core.DEVICE, dtype=torch.float32)
        graph = CapturedActor(actor, obs)
        actor.phase.copy_(torch.as_tensor(initial_phase, device=core.DEVICE))
        ret = np.zeros(n)
        for _ in range(horizon):
            obs = torch.as_tensor(raw, device=core.DEVICE, dtype=torch.float32)
            action = graph(obs).cpu().numpy()
            raw, reward, term, trunc, _ = envs.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected feedback branch boundary")
            ret += reward
    finally:
        envs.close()
    return {name: (ret[i * count:(i + 1) * count] / horizon).tolist() for i, name in enumerate(names)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("bridge", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    capture = json.loads(args.capture.read_text())
    bridge = json.loads(args.bridge.read_text())
    if bridge["capture_sha256"] != core.sha256(args.capture):
        raise ValueError("Bridge and orbit reports have different lineage")
    orbit = capture["orbits"]["12.4"]
    physics, commands, scale = (np.asarray(orbit[key]) for key in ("physics", "tape", "scale"))
    ab = {"exact": linearize(physics, commands, scale)}
    for radius in (0.035, 0.08, 0.15):
        ab[f"radius{radius:g}"] = neighborhood_slopes(physics, commands, scale, radius)
    controllers = {f"{name}_r{cost:g}": feedback(a, b, cost)
                   for name, (a, b) in ab.items() for cost in (0.08, 0.5)}
    count = 24
    phases = np.arange(count) % TICKS
    noise = np.random.default_rng(162).normal(size=(count, DIM)) * np.repeat([0, 0.02, 0.05, 0.10], TICKS)[:, None]
    starts = physics[phases].copy()
    starts[:, STATE_COLUMNS] += noise * scale
    natural = np.asarray([item["state"] for item in bridge["branches"]])
    states = np.concatenate((starts, natural))
    phases = np.r_[phases, bridge["phases"]]
    results = {}
    items = list(controllers.items())
    for first in range(0, len(items), 3):
        names, parameters = map(list, zip(*items[first:first + 3]))
        for projected in (False, True):
            suffix = "_box" if projected else "_clip"
            result = validate(orbit, parameters, names, states, phases, projected)
            results.update({name + suffix: values for name, values in result.items()})
            for name, values in result.items():
                print(name + suffix, "perturbed", np.mean(values[:count]),
                      "natural", np.mean(values[count:]), flush=True)
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_box_feedback_diagnostic__1__{int(time.time())}"
    report = {"code_sha256": core.sha256(__file__), "capture_sha256": core.sha256(args.capture),
              "bridge_sha256": core.sha256(args.bridge), "tensorboard_run": str(run),
              "perturbation_seed": 162, "perturbed_branches": count,
              "source_natural_return_per_step": bridge["source_branch_return_per_step"],
              "controllers": {key: [v.tolist() for v in values] for key, values in controllers.items()},
              "return_per_step": results}
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Each point is one phase-local feedback controller evaluated on matched branches.", 0)
        for i, (name, values) in enumerate(results.items()):
            writer.add_text("diagnostics/controller", name, i)
            writer.add_scalar("diagnostics/perturbed_mean", np.mean(values[:count]), i)
            writer.add_scalar("diagnostics/natural_mean", np.mean(values[count:]), i)


if __name__ == "__main__":
    main()
