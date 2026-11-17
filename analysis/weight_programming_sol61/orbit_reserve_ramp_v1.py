"""Continue an acquired actuator-reserve orbit toward higher speed."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_box_feedback_v1 import feedback
from analysis.weight_programming_sol61.periodic_lqr_v1 import DIM, MOTORS, TICKS, linearize, optimize, shoot
from analysis.weight_space import core


def build(ckpt, reserve, row, targets=(11.7, 12.2)):
    base = reserve["orbit"]
    states = np.asarray(base["physics"])
    commands = np.asarray(base["tape"])
    _, _, _, scale, history = optimize(ckpt, states[0], row, commands, targets, action_limit=0.95)
    stages = [base]
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 1, backend="native", num_threads=2)
    try:
        envs.reset(seed=613632)
        for item in history:
            point = np.asarray(item["point"])
            tape = point[DIM:].reshape(TICKS, MOTORS)
            _, _, path, physical = shoot(envs, states[0], point[None, :DIM], scale, tape[None])
            stages.append({"path": path[:, 0].tolist(), "physics": physical.tolist(),
                           "tape": tape.tolist(), "scale": scale.tolist()})
    finally:
        envs.close()
    controllers = [reserve["controllers"]["local_exact"]]
    for orbit in stages[1:]:
        a, b = linearize(*(np.asarray(orbit[key]) for key in ("physics", "tape", "scale")))
        controllers.append([x.tolist() for x in feedback(a, b, 0.7)])
    bank = {name: [orbit[name] for orbit in stages] for name in ("path", "tape")}
    for i, name in enumerate(("gain", "transition", "gradient")):
        bank[name] = [controller[i] for controller in controllers]
    bank["scale"] = base["scale"]
    return bank, stages, history


class Ramp(torch.nn.Module):
    def __init__(self, bank, phases, rate, cap=None):
        super().__init__()
        for name, values in bank.items():
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32, device=core.DEVICE))
        self.register_buffer("phase", torch.as_tensor(phases.copy(), device=core.DEVICE))
        self.register_buffer("stage", torch.zeros(len(phases), device=core.DEVICE))
        self.register_buffer("ticks", torch.zeros((), dtype=torch.long, device=core.DEVICE))
        self.rate = rate
        self.cap = len(bank["path"]) - 1 if cap is None else cap

    def interpolate(self, bank, phase, low, frac):
        a, b = bank[low, phase], bank[low + 1, phase]
        return torch.lerp(a, b, frac.reshape(-1, *([1] * (a.ndim - 1))))

    def forward(self, raw):
        phase = self.phase
        low = self.stage.floor().long().clamp_max(self.path.shape[0] - 2)
        fraction = self.stage - low
        desired = self.interpolate(self.path, phase, low, fraction)
        tape = self.interpolate(self.tape, phase, low, fraction)
        gain = self.interpolate(self.gain, phase, low, fraction)
        matrix = self.interpolate(self.transition, phase, low, fraction)
        gradient = self.interpolate(self.gradient, phase, low, fraction)
        e = ((raw - desired) / self.scale)[..., None]
        delta = -(gain @ e).squeeze(-1)
        lower, upper = (-1 - tape).clamp_min(-0.45), (1 - tape).clamp_max(0.45)
        delta = delta.clamp(lower, upper)
        grad = (gradient @ e).squeeze(-1)
        for _ in range(5):
            delta = ((matrix @ delta[..., None]).squeeze(-1) - grad).clamp(lower, upper)
        rms = e.square().mean(1).sqrt().squeeze(-1)
        # Resume acceleration only after the previous stage is tracking well.
        progress = (self.ticks >= 30) & (rms < 0.085)
        self.stage.copy_((self.stage + self.rate * progress).clamp_max(self.cap))
        self.ticks.add_(1)
        self.phase.copy_((phase + 1) % self.path.shape[1])
        return torch.cat((tape + delta, self.stage[:, None], rms[:, None]), -1)


@torch.no_grad()
def branch(bank, states, phases, rate, cap=None, *, horizon=420, actor_type=Ramp):
    n = len(states)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    try:
        envs.reset(seed=613648)
        raw = core.restore_states(envs, states)
        actor = actor_type(bank, phases, rate, cap)
        x = torch.as_tensor(raw, dtype=torch.float32, device=core.DEVICE)
        graph = CapturedActor(actor, x)
        actor.phase.copy_(torch.as_tensor(phases, device=core.DEVICE))
        actor.stage.zero_()
        actor.ticks.zero_()
        ret, late = np.zeros(n), np.zeros(n)
        stages = []
        for tick in range(horizon):
            x = torch.as_tensor(raw, dtype=torch.float32, device=core.DEVICE)
            output = graph(x).cpu().numpy()
            raw, reward, term, trunc, _ = envs.step(output[:, :MOTORS])
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected continuation boundary")
            ret += reward
            if tick >= horizon - 120:
                late += reward
            if tick in (59, 119, 239, horizon - 1):
                stages.append(output[:, MOTORS].tolist())
    finally:
        envs.close()
    return {"return_per_step": (ret / horizon).tolist(), "late_return_per_step": (late / 120).tolist(),
            "stage_at_checkpoints": stages}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("reserve", type=Path)
    p.add_argument("bridge", type=Path)
    p.add_argument("--extra-target", type=float)
    p.add_argument("--cap", type=float)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    reserve = json.loads(args.reserve.read_text())
    bridge = json.loads(args.bridge.read_text())
    if reserve["bridge_sha256"] != core.sha256(args.bridge) or reserve["sha256"] != ckpt.file_sha256:
        raise ValueError("Orbit lineage mismatch")
    orbit = reserve["programs"]["0.85"]
    targets = (11.7, 12.2) if args.extra_target is None else (11.7, 12.2, args.extra_target)
    bank, stages, history = build(ckpt, orbit, reserve["source_row"], targets)
    # Replay the two actual running states that acquired the reserve orbit.
    natural = np.asarray([entry["state"] for entry in bridge["branches"]])
    near_count = orbit["synthetic_count"]
    successful = np.flatnonzero(np.asarray(orbit["return_per_step"]["local_exact"][near_count:]) > 11)
    states = np.concatenate((np.asarray(stages[0]["physics"]), natural[successful]))
    phases = np.r_[np.arange(TICKS), np.asarray(bridge["phases"])[successful]]
    report = {"code_sha256": core.sha256(__file__), "reserve_sha256": core.sha256(args.reserve),
              "bridge_sha256": core.sha256(args.bridge), "optimization": history, "program": bank,
              "targets": targets,
              "natural_rows": successful.tolist(), "arms": {}}
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_orbit_ramp_diagnostic__1__{int(time.time())}"
    report["tensorboard_run"] = str(run)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Each index is a captured-state orbit continuation arm.", 0)
        settings = [(0.0, None), (0.012, None), (0.028, None)]
        if args.cap is not None:
            settings = [(0.028, 2.0), (0.028, args.cap)]
        for i, (rate, cap) in enumerate(settings):
            result = branch(bank, states, phases, rate, cap)
            label = str(rate) if cap is None else f"rate{rate:g}_cap{cap:g}"
            report["arms"][label] = result
            core.write_json(args.output, report)
            writer.add_scalar("diagnostics/late_return_per_step", np.mean(result["late_return_per_step"]), i)
            writer.add_scalar("diagnostics/final_stage", np.mean(result["stage_at_checkpoints"][-1]), i)
            print(label, result, flush=True)


if __name__ == "__main__":
    main()
