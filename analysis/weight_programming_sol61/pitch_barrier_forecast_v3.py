"""Forecast pitch two decisions ahead and test earlier bounded intervention."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.launch_endpoint_v1 import load_policy
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_programming_sol61.pitch_barrier_fused_v2 import _solve
from analysis.weight_programming_sol61.pitch_barrier_v2 import Barrier, features, risk
from analysis.weight_programming_sol61.pitch_recovery_witness_v1 import replay
from analysis.weight_space import core

DIM, MOTORS, SLOTS = 17, 6, 16


def collect(source, ckpt):
    states, raw, rows = [], [], []
    previous = {}
    last = np.full(SLOTS, -100)
    count = np.zeros(SLOTS, int)

    def inspect(tick, envs):
        nonlocal previous
        if not 70 <= tick < 900:
            return
        obs = envs.observations
        angle = risk(obs)
        for slot, (old, captured) in previous.items():
            if angle[slot] >= 0.68 and angle[slot] > risk(old[None])[0]:
                states.append(captured)
                raw.append(old)
                rows.append(slot)
                count[slot] += 1
                last[slot] = tick
        eligible = (angle > 0.36) & (obs[:, 1] > 0.10) & (obs[:, 10] > 0)
        slots = np.flatnonzero(eligible & (tick - last >= 24) & (count < 5))
        previous = {slot: (obs[slot].copy(), state)
                    for slot, state in zip(slots, core.capture_states(envs, slots))} if len(slots) else {}

    evaluate(Reference(source, core.beta_mean), ckpt, SLOTS, 613344, on_state=inspect)
    return np.asarray(states), np.asarray(raw), np.asarray(rows)


@torch.no_grad()
def identify(source, ckpt, rows, states):
    n = len(rows)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 2 * n, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, 2 * n, rows=np.tile(rows, 2))
    repeated = np.tile(states, (2, 1))
    derivatives = []
    try:
        envs.reset(seed=613376)
        raw = core.restore_states(envs, repeated)
        graph = CapturedActor(source, torch.zeros((2 * n, DIM), device=core.DEVICE))
        action = graph(torch.as_tensor(norm(raw), device=core.DEVICE)).cpu().numpy()
        initial = risk(raw[:n])

        def follow(first):
            core.restore_states(envs, repeated)
            next_raw, _, _, _, _ = envs.step(first)
            second = graph(torch.as_tensor(norm(next_raw), device=core.DEVICE)).cpu().numpy()
            end, _, _, _, _ = envs.step(second)
            return risk(end)

        delta = follow(action)[:n] - initial
        for joint in range(MOTORS):
            pulse = action.copy()
            pulse[:n, joint] -= 0.16
            pulse[n:, joint] += 0.16
            pulse = pulse.clip(-1, 1)
            end = follow(pulse)
            derivatives.append((end[n:] - end[:n]) / (pulse[n:, joint] - pulse[:n, joint]))
    finally:
        envs.close()
    return np.column_stack((delta, *derivatives))


class Forecast(Barrier):
    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        estimate = features(raw) @ self.weights
        current = risk(raw)
        forecast = current + estimate[:, 0]
        needed = (forecast - self.threshold).clamp(0, 0.40)
        active = ((current > 0.44) & (forecast > self.threshold) & (estimate[:, 0] > 0.07)
                  & (raw[:, 1] > 0.12) & (raw[:, 1] < 1.6) & (raw[:, 10] > 0) & (raw[:, 8] > 4))
        output = torch.empty((len(raw), 9), dtype=torch.float32, device=core.DEVICE)
        _solve[(len(raw),)](base, estimate, needed, active, output, self.authority,
                            num_warps=1, enable_fp_fusion=False)
        return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("launch_endpoint", type=Path)
    p.add_argument("barrier_v2", type=Path)
    p.add_argument("--seed", type=int, default=613408)
    p.add_argument("--episodes", type=int, default=96)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    launch = json.loads(args.launch_endpoint.read_text())
    v2 = json.loads(args.barrier_v2.read_text())
    if any(item["sha256"] != ckpt.file_sha256 for item in (launch, v2)):
        raise ValueError("Source checkpoint mismatch")
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8).eval()
    source = SourceRule(ref, core.beta_mean)
    states, raw, rows = collect(ref, ckpt)
    target = identify(source, ckpt, rows, states)
    x = features(torch.as_tensor(raw, device=core.DEVICE, dtype=torch.float32)).cpu().numpy()
    reg = np.eye(x.shape[1]) * (0.035 * len(x))
    reg[0, 0] = 0.01
    w = np.linalg.solve(x.T @ x + reg, x.T @ target)
    artifact, _ = load_policy(launch["artifact"])
    returns = np.asarray(launch["arms"]["launch_c8_mean"]["modes"]["mean"]["returns"])
    row = int(returns.argmin())
    ticks = (148, 149, 150, 151, 152)
    snapshots = []

    def capture(tick, envs):
        if tick in ticks:
            snapshots.extend(core.capture_states(envs, [row]))

    result = evaluate(artifact.actor, artifact, launch["episodes"], launch["seed"], on_state=capture)
    if not np.array_equal(result["return"], returns):
        raise RuntimeError("Launch witness changed")
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "v2_sha256": core.sha256(args.barrier_v2), "launch_endpoint_sha256": core.sha256(args.launch_endpoint),
              "calibration_seed": 613344, "calibration_count": len(rows), "witness_ticks": ticks,
              "weights": w.tolist(), "witness": {}, "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None),
            ("barrier_v2", Barrier(source, v2["weights"], 1.0, 0.70), "mean", {"version": 2})]
    for threshold, authority in ((0.76, 0.55), (0.82, 1.0)):
        name = f"forecast_{threshold:g}_u{authority:g}"
        arms.append((name, Forecast(source, report["weights"], authority, threshold), "mean",
                     {"version": 3, "threshold": threshold, "authority": authority}))
    for name, actor, mode, cfg in arms:
        if name != "source_c8_mode":
            witness = replay(actor, ckpt, np.asarray(snapshots), row % len(ckpt.obs_means),
                             launch["episodes"], launch["seed"])
            report["witness"][name] = witness
            print(name, "pre-flip", witness["return_per_step"], flush=True)
        start = time.perf_counter()
        outcome = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = outcome["return"]
        entry = {key: core.summarize(value) for key, value in outcome.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if cfg:
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        report["arms"][name] = {"manifest": {"actor_scalars": 13328 if cfg else 13263},
                                "config": cfg, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()
