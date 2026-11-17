"""Find useful stance/swing torque scales using sustained physics branches.

The correction scales the source's existing leg torque vector, preserving its
sign and coordination. Branch calibration applies the field continuously, so
it measures the repeated controller rather than extrapolating a single pulse.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import gymnasium
import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.contact_residual_v1 import ContactResidual, model_geometry
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_phase_authority_v1 import collect
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_space import core

DIM, MOTORS = 17, 6
HORIZON = 72


class Radial(torch.nn.Module):
    def __init__(self, source, geometry, ckpt, scales):
        super().__init__()
        self.source = source
        self.geometry = ContactResidual(torch.nn.Identity(), ckpt, ((0, 0), (0, 0)), geometry)
        self.register_buffer("scales", torch.as_tensor(scales, dtype=torch.float32, device=core.DEVICE))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        clearance, _, _ = self.geometry.kinematics(raw)
        stance = ((0.018 - clearance) / 0.022).sigmoid()
        speed = ((raw[:, 8] - 7) / 2).clamp(0, 1)[:, None]
        gains = 1 + speed * (self.scales[..., 0] * stance + self.scales[..., 1] * (1 - stance))
        action = (base * gains.repeat_interleave(3, dim=1)).clamp(-1, 1)
        return torch.cat((action, torch.zeros_like(action[:, :3])), -1)


@torch.no_grad()
def calibration_batch(source, geometry, ckpt, rows, states, candidates):
    count = len(rows)
    n = count * len(candidates)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, n, rows=np.tile(rows, len(candidates)))
    try:
        envs.reset(seed=612384)
        raw = core.restore_states(envs, np.tile(states, (len(candidates), 1)))
        scales = np.repeat(np.asarray(candidates).reshape(-1, 2, 2), count, axis=0)
        actor = Radial(source, geometry, ckpt, scales)
        graph = CapturedActor(actor, torch.zeros(n, 2 * DIM, device=core.DEVICE))
        full, late = np.zeros(n), np.zeros(n)
        for tick in range(HORIZON):
            x = np.column_stack((norm(raw), raw.astype(np.float32)))
            action = graph(torch.as_tensor(x, device=core.DEVICE)).cpu().numpy()[:, :MOTORS]
            raw, reward, term, trunc, _ = envs.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected calibration boundary")
            full += reward
            if tick >= HORIZON // 2:
                late += reward
    finally:
        envs.close()
    return full.reshape(-1, count), late.reshape(-1, count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("--seed", type=int, default=612448)
    p.add_argument("--episodes", type=int, default=48)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.capture.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Orbit checkpoint mismatch")
    env = gymnasium.make("HalfCheetah-v4")
    try:
        geometry = model_geometry(env.unwrapped.model)
    finally:
        env.close()
    orbit = saved["orbits"]["11.0"]
    path, scale = np.asarray(orbit["path"]), np.asarray(orbit["scale"])
    agent = core.build_agent(ckpt.model)
    ref = ConcentrationReference(agent.actor, 8).eval()
    source = SourceRule(ref, core.beta_mean)
    rows, phases, states, _ = collect(SimpleNamespace(actor=ref, action_low=agent.action_low,
                                                       action_scale=agent.action_scale),
                                      ckpt, path, scale, seed=612352)
    indices = np.flatnonzero(phases % 2 == 0)
    rows, states = rows[indices], states[indices]
    candidates, diagnostics = [], []
    for axis, basis in enumerate(np.eye(4)):
        settings = np.asarray([np.zeros(4), -0.15 * basis, 0.15 * basis])
        total, late = calibration_batch(source, geometry, ckpt, rows, states, settings)
        paired = total[1:] - total[0]
        paired_late = late[1:] - late[0]
        for i, value in enumerate(settings[1:]):
            centered = paired[i].mean() - 0.5 * paired[i].std(ddof=1) / np.sqrt(len(rows))
            score = float(centered + 0.5 * paired_late[i].mean())
            candidates.append((score, axis, value))
            diagnostics.append({"axis": axis, "scales": value.tolist(), "score": score,
                                "paired": paired[i].tolist(), "paired_late": paired_late[i].tolist()})
    candidates.sort(key=lambda item: item[0], reverse=True)
    first = candidates[0]
    second = next(item for item in candidates if item[1] != first[1])
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "capture_sha256": core.sha256(args.capture), "calibration_seed": 612352,
              "calibration_count": len(rows), "calibration_horizon": HORIZON,
              "geometry": {key: value.tolist() for key, value in geometry.items()},
              "diagnostics": diagnostics, "arms": {}}
    print("calibration", [(score, axis, value.tolist()) for score, axis, value in candidates], flush=True)
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for name, vector in (("radial_best", first[2]), ("radial_other", second[2]),
                         ("radial_combined", 0.75 * (first[2] + second[2]))):
        config = vector.reshape(2, 2)
        arms.append((name, Radial(source, geometry, ckpt, config), "mean", config.tolist()))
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
        scalars = 13263 + (sum(value.size for value in geometry.values()) + 4 if config else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()
