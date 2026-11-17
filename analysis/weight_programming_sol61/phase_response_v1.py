"""Compile a bounded phase-dependent torque correction from paired physics branches.

Each branch changes one motor command for one control interval. Subsequent
commands come from the frozen actor, exposing delayed effects on its gait.
A low-order phase basis pools the signs and magnitudes of those responses.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_space import core

PHASE = [2, 11]
HORIZONS = (4, 12, 32)


def phase_features(obs):
    phase = F.normalize(torch.stack((obs[..., PHASE[0]], obs[..., PHASE[1]]), -1), dim=-1)
    x, y = phase.unbind(-1)
    return torch.stack((torch.ones_like(x), x, y, x.square() - y.square(), 2*x*y), -1)


class PhaseResponse(torch.nn.Module):
    def __init__(self, actor, coefficients, amplitude):
        super().__init__()
        self.actor = actor
        self.register_buffer("coefficients", coefficients)
        self.amplitude = amplitude

    def forward(self, obs):
        excess = F.softplus(self.actor(obs))
        a, b = excess.chunk(2, -1)
        fraction = a / (a + b).clamp_min(1e-12)
        delta = self.amplitude * (phase_features(obs) @ self.coefficients).tanh()
        fraction = (fraction + delta / 2).clamp(1e-6, 1 - 1e-6)
        excess = 8 * torch.cat(((a + b) * fraction, (a + b) * (1 - fraction)), -1)
        return excess + torch.log(-torch.expm1(-excess))


@torch.no_grad()
def calibrate(agent, ckpt, seed):
    states = []
    rows = []
    observations = []
    # Consecutive times are intentionally avoided to cover the oscillation.
    times = set(range(101, 485, 17))
    norm = core.FrozenObsNorm(ckpt, 8)

    def capture(t, envs):
        if t in times:
            slots = (t + np.arange(4)) % 8
            states.extend(core.capture_states(envs, slots))
            rows.extend(slots)
            observations.extend(norm(envs.observations)[slots])

    core.rollout(agent, ckpt, episodes=8, seed=seed, mode="mode", on_step=capture)
    states, rows = np.asarray(states), np.asarray(rows)
    obs = torch.as_tensor(np.asarray(observations), device=core.DEVICE)
    alpha, beta = core.policy_params(agent, obs)
    base = (agent.action_low + agent.action_scale * core.beta_mode(alpha, beta)).cpu().numpy()
    features = phase_features(obs)
    delta = 0.18
    coefficients, diagnostics = {}, {}
    for horizon in HORIZONS:
        sensitivities = []
        for joint in range(6):
            branch_returns, controls = [], []
            for sign in (-1, 1):
                control = np.clip(base[:, joint] + sign * delta, -1, 1)
                forced = np.full((len(states), 1, 6), np.nan, dtype=np.float32)
                forced[:, 0, joint] = control
                branch = core.branch_rollout(agent, ckpt, states, rows, steps=horizon, mode="mode",
                                             forced=forced, seed=seed)
                branch_returns.append(branch["return"])
                controls.append(control)
            sensitivities.append((branch_returns[1] - branch_returns[0]) / (controls[1] - controls[0]))
        response = torch.tensor(np.stack(sensitivities, axis=1), dtype=obs.dtype, device=obs.device)
        # A robust scale prevents isolated contact switches from owning the fit.
        scale = response.abs().quantile(0.8, dim=0).clamp_min(1e-5)
        target = (response / scale).clamp(-2, 2)
        gram = features.T @ features
        coefficients[horizon] = torch.linalg.solve(
            gram + torch.eye(gram.shape[0], device=obs.device) * (0.05 * len(obs)), features.T @ target
        )
        diagnostics[horizon] = {"median_gradient": response.median(0).values.tolist(),
                                "gradient_abs_p80": scale.tolist(),
                                "coefficients": coefficients[horizon].tolist()}
    return coefficients, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--calibration", type=Path, help="Reuse the coefficients from an earlier report")
    parser.add_argument("--seed", type=int, default=610256)
    args = parser.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    source = core.build_agent(ckpt.model)
    reference = SimpleNamespace(actor=ConcentrationReference(source.actor, 8),
                                action_low=source.action_low, action_scale=source.action_scale)
    if args.calibration:
        saved = json.loads(args.calibration.read_text())
        if saved["sha256"] != ckpt.file_sha256:
            raise ValueError("Calibration checkpoint mismatch")
        diagnostics = saved["diagnostics"]
        weights = {int(h): torch.tensor(value["coefficients"], device=core.DEVICE)
                   for h, value in diagnostics.items()}
    else:
        weights, diagnostics = calibrate(reference, ckpt, 610160)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "calibration_seed": 610160, "episodes": args.episodes, "diagnostics": diagnostics,
              "code_sha256": core.sha256(__file__), "arms": {}}
    arms = [("source_c8", reference.actor, 1)]
    arms.extend((f"h{horizon}_a{amp:g}", PhaseResponse(source.actor, coefficients, amp), 32)
                for horizon, coefficients in weights.items() for amp in (0.06, 0.18))
    for spec, actor, additional in arms:
        agent = SimpleNamespace(actor=actor, action_low=source.action_low, action_scale=source.action_scale)
        start = time.perf_counter()
        result = core.rollout(agent, ckpt, episodes=args.episodes, seed=args.seed, mode="mode")
        entry = {key: core.summarize(value) for key, value in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=result["return"].tolist(),
                     fails=int((result["return"] < 5000).sum()))
        if spec != "source_c8":
            entry["paired_vs_source_c8"] = core.paired(result["return"], report["arms"]["source_c8"]["modes"]["mode"]["returns"])
        report["arms"][spec] = {"manifest": {"actor_scalars": 13262 + additional}, "modes": {"mode": entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, spec, "mode", entry)
        print(spec, entry["return"], entry.get("paired_vs_source_c8"), flush=True)


if __name__ == "__main__":
    main()
