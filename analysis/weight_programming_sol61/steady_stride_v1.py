"""Screen steady-stride torque directions with paired, batched full episodes.

Single-pulse responses propose directions, with each leg separated and both
signs tested. A speed gate leaves takeoff/recovery with the incumbent. Selection
uses complete closed-loop returns rather than extrapolating a local secant.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from analysis.weight_programming_sol61.compiled import scale_concentration
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.phase_response_v1 import phase_features
from analysis.weight_space import core


class SteadyStride(torch.nn.Module):
    def __init__(self, actor, coefficients, amplitude, speed_mean, speed_scale):
        super().__init__()
        self.actor = actor
        self.register_buffer("coefficients", coefficients)
        self.register_buffer("amplitude", amplitude)
        self.register_buffer("speed_mean", speed_mean)
        self.register_buffer("speed_scale", speed_scale)

    def forward(self, obs):
        alpha, beta = (F.softplus(scale_concentration(self.actor(obs), 8)) + 1).chunk(2, -1)
        native = core.beta_mode(alpha, beta)
        speed = obs[:, 8:9] * self.speed_scale + self.speed_mean
        gate = ((speed - 6.0) / 2.0).clamp(0, 1)
        gate = gate.square() * (3 - 2 * gate)
        correction = torch.einsum("bi,bia->ba", phase_features(obs), self.coefficients).tanh()
        return (2 * native - 1 + gate * self.amplitude * correction).clamp(-1, 1)


@torch.no_grad()
def evaluate_batch(source, ckpt, candidates, episodes, seed):
    n = episodes * len(candidates)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    rows = np.tile(np.arange(episodes) % len(ckpt.obs_means), len(candidates))
    norm = core.FrozenObsNorm(ckpt, n, rows=rows)
    device = core.DEVICE
    try:
        raw, _ = envs.reset(seed=list(range(seed, seed + episodes)) * len(candidates))
        obs = torch.as_tensor(norm(raw), device=device)
        coeff = torch.as_tensor(np.stack([c[1] for c in candidates]), dtype=obs.dtype, device=device)
        amp = torch.as_tensor([c[2] for c in candidates], dtype=obs.dtype, device=device)
        mean = torch.as_tensor(norm.mean[:, 8:9], dtype=obs.dtype, device=device)
        scale = torch.as_tensor(norm.scale[:, 8:9], dtype=obs.dtype, device=device)
        actor = SteadyStride(source, coeff.repeat_interleave(episodes, 0),
                             amp.repeat_interleave(episodes)[:, None], mean, scale)
        graph = CapturedActor(actor, obs)
        ret = np.zeros(n)
        ctrl = np.zeros(n)
        for _ in range(1000):
            action = graph(obs).cpu().numpy()
            raw, reward, terms, truncs, _ = envs.step(action)
            obs = torch.as_tensor(norm(raw), device=device)
            ret += reward
            ctrl -= core.CTRL_COST * np.square(action).sum(-1)
            if terms.any():
                raise RuntimeError("Unexpected termination")
        if not truncs.all():
            raise RuntimeError("Unexpected episode horizon")
    finally:
        envs.close()
    return {key: values.reshape(len(candidates), episodes)
            for key, values in {"return": ret, "ctrl": ctrl, "run": ret - ctrl}.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=610336)
    args = parser.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    calibration = json.loads(args.calibration.read_text())
    if calibration["sha256"] != ckpt.file_sha256:
        raise ValueError("Calibration checkpoint mismatch")
    source = core.build_agent(ckpt.model).actor
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "calibration_sha256": core.sha256(args.calibration),
              "code_sha256": core.sha256(__file__), "arms": {}}
    for h in (4, 12, 32):
        coeff = np.asarray(calibration["diagnostics"][str(h)]["coefficients"])
        batch = [(f"h{h}_source_c8", np.zeros_like(coeff), 0.0)]
        for name, side in (("rear", slice(0, 3)), ("front", slice(3, 6)), ("both", slice(0, 6))):
            masked = np.zeros_like(coeff)
            masked[:, side] = coeff[:, side]
            batch.extend((f"h{h}_{name}_{amp:+g}", masked, amp) for amp in (-0.18, 0.18))
        start = time.perf_counter()
        results = evaluate_batch(source, ckpt, batch, args.episodes, args.seed)
        elapsed = time.perf_counter() - start
        for i, (spec, coefficients, amp) in enumerate(batch):
            entry = {key: core.summarize(value[i]) for key, value in results.items()}
            ret = results["return"][i]
            entry.update(seconds=elapsed, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                         paired_vs_source_c8=core.paired(ret, results["return"][0]))
            report["arms"][spec] = {"manifest": {"actor_scalars": 13263 + (31 if amp else 0)},
                                    "coefficients": coefficients.tolist(), "amplitude": amp,
                                    "modes": {"mode": entry}}
            core.write_json(args.output, report)
            log_evaluation(args.output, report, spec, "mode", entry)
            print(spec, entry["return"], entry["paired_vs_source_c8"], flush=True)


if __name__ == "__main__":
    main()
