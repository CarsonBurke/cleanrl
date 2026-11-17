"""Find faster periodic motions of a source-plus-phase-bias controller.

The source observes every simulated perturbation. Shooting optimizes only a
six-phase additive motor bias and orbit state. Bias regularization prefers
solutions with the source's existing closed-loop contact behavior.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import least_squares

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.periodic_lqr_v1 import DIM, MOTORS, STATE_COLUMNS, TICKS, perturbations
from analysis.weight_space import core

VARS = DIM + TICKS * MOTORS


class Mode(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, x):
        a, b = (F.softplus(self.actor(x)) + 1).chunk(2, -1)
        return 2 * core.beta_mode(a, b) - 1


class Cycle:
    def __init__(self, source, ckpt, row, state, n):
        self.envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
        self.envs.reset(seed=611120)
        self.norm = core.FrozenObsNorm(ckpt, n, rows=np.full(n, row))
        self.scale = self.norm.scale[0]
        self.state = state
        self.graph = CapturedActor(Mode(source), torch.zeros(n, DIM, device=core.DEVICE))

    def rollout(self, points, cycles=1):
        states = np.repeat(self.state[None], len(points), axis=0)
        states[:, STATE_COLUMNS] += points[:, :DIM] * self.scale
        raw = initial = core.restore_states(self.envs, states)
        biases = points[:, DIM:].reshape(-1, TICKS, MOTORS).astype(np.float32)
        ret = np.zeros(len(points))
        path = []
        for t in range(TICKS * cycles):
            if t < TICKS:
                path.append(raw[0].copy())
            action = self.graph(torch.as_tensor(self.norm(raw), device=core.DEVICE)).cpu().numpy()
            action = (action + biases[:, t % TICKS]).clip(-1, 1)
            raw, reward, term, trunc, _ = self.envs.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected cycle boundary")
            ret += reward
        return (raw - initial) / self.scale, ret / (TICKS * cycles), np.asarray(path)

    def close(self):
        self.envs.close()


def continuation(cycle, target_list):
    n = 2 * VARS
    point = np.zeros(VARS)
    limits = np.r_[np.full(DIM, 0.80), np.full(TICKS * MOTORS, 0.60)]
    results = []
    for target in target_list:
        def residual(points):
            defect, ret, _ = cycle.rollout(points)
            return np.column_stack((defect, 0.42 * (ret - target),
                                    0.04 * points[:, :DIM], 0.25 * points[:, DIM:]))

        def fun(candidate):
            return residual(np.repeat(candidate[None], n, axis=0))[0]

        def jac(candidate):
            candidates, delta = perturbations(candidate, -limits, limits)
            plus, minus = np.split(residual(candidates), 2)
            return ((plus - minus) / delta[:, None]).T

        result = least_squares(fun, point, jac=jac, bounds=(-limits, limits), max_nfev=30)
        point = result.x
        copies = np.repeat(point[None], n, axis=0)
        defect, ret, path = cycle.rollout(copies)
        jitter = np.random.default_rng(61).normal(0, 0.025, (n, DIM))
        jitter[0] = 0
        copies[:, :DIM] += jitter
        long_defect, long_ret, _ = cycle.rollout(copies, cycles=14)
        entry = {"target": target, "return_per_step": float(ret[0]), "rms": float(np.linalg.norm(defect[0]) / np.sqrt(DIM)),
                 "bias_rms": float(np.sqrt(np.mean(point[DIM:]**2))), "path": path.tolist(),
                 "point": point.tolist(), "bias": point[DIM:].reshape(TICKS, MOTORS).tolist(),
                 "branch_return_per_step": long_ret.tolist(), "branch_defect": np.sqrt(np.mean(long_defect**2, 1)).tolist(),
                 "evaluations": result.nfev}
        results.append(entry)
        print("shoot", target, entry["return_per_step"], entry["rms"], entry["bias_rms"],
              float(long_ret.mean()), flush=True)
    return results


class BiasTube(torch.nn.Module):
    def __init__(self, source, orbit, scale, radius, strength=1.0):
        super().__init__()
        self.source = Mode(source)
        self.radius = radius
        self.strength = strength
        for name, values in (("path", orbit["path"]), ("bias", orbit["bias"]), ("scale", scale)):
            self.register_buffer(name, torch.tensor(values, device=core.DEVICE, dtype=torch.float32))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        distance, phase = (((raw[:, None] - self.path) / self.scale).square().mean(-1)).min(-1)
        # Full bias in the inner half, cosine-like taper at the boundary.
        gate = ((self.radius**2 - distance) / (0.75 * self.radius**2)).clamp(0, 1)
        gate = gate.square() * (3 - 2 * gate)
        action = (base + (self.strength * gate)[:, None] * self.bias[phase]).clamp(-1, 1)
        return torch.cat((action, (distance < 0.12**2)[:, None],
                          torch.zeros_like(gate[:, None]), distance.sqrt()[:, None]), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("bridge", type=Path)
    p.add_argument("--seed", type=int, default=611152)
    p.add_argument("--episodes", type=int, default=32)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8).eval()
    saved = json.loads(args.bridge.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Bridge checkpoint mismatch")
    row = int(np.argmin(saved["source_orbit_rms"]))
    cycle = Cycle(source, ckpt, row, np.asarray(saved["branches"][row]["state"]), 2 * VARS)
    try:
        solutions = continuation(cycle, (10.0, 10.7, 11.4))
        scale = cycle.scale
    finally:
        cycle.close()
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "bridge_sha256": core.sha256(args.bridge), "row": row, "scale": scale.tolist(),
              "solutions": solutions, "arms": {}}
    core.write_json(args.output, report)
    arms = [("source_c8_mode", Reference(source, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(source, core.beta_mean), "mean", None)]
    for solution in solutions:
        for radius in (0.36, 0.60):
            name = f"bias_{solution['target']:g}_r{radius:g}"
            config = {"target": solution["target"], "radius": radius}
            arms.append((name, BiasTube(source, solution, scale, radius), "mode", config))
    for name, actor, mode, config in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if config:
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        report["arms"][name] = {"manifest": {"actor_scalars": 13420 if config else 13263},
                                "config": config, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry["orbit_fraction"]["mean"],
              entry.get("paired_vs_source_c8_mode"), flush=True)


if __name__ == "__main__":
    main()
