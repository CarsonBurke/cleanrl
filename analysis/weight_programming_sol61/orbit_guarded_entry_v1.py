"""Compile phase-five action authority into a gated affine handoff."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_landing_gate_v1 import LandingGate, load_landing
from analysis.weight_space import core

RADIUS = 0.17


def fit(probe, path, scale):
    error = (np.asarray(probe["observations"]) - path[5]) / scale
    x = np.column_stack((np.ones(len(error)), error))
    target = np.column_stack((probe["new_rms"], probe["delta"]))
    rows = np.asarray(probe["rows"])
    eligible = np.asarray(probe["old_rms"]) >= RADIUS
    reg = np.diag([0.002] + [0.08] * 17)

    def ridge(mask):
        return np.linalg.solve(x[mask].T @ x[mask] + reg, x[mask].T @ target[mask])

    prediction = np.empty_like(target)
    for row in np.unique(rows):
        selection = rows == row
        prediction[selection] = x[selection] @ ridge(eligible & ~selection)
    admitted = eligible & (prediction[:, 0] < RADIUS)
    diagnostics = {"held_row_rms_mae": float(np.abs(prediction[eligible, 0] - target[eligible, 0]).mean()),
                   "held_row_delta_mae": float(np.abs(prediction[eligible, 1:] - target[eligible, 1:]).mean()),
                   "admitted": int(admitted.sum()),
                   "admitted_original_survived": int((admitted & (np.asarray(probe["arms"]["original"]["streak"]) == 180)).sum()),
                   "admitted_oracle_survived": int((admitted & (np.asarray(probe["arms"]["corrected"]["streak"]) == 180)).sum())}
    return ridge(eligible), diagnostics


class GuardedLanding(LandingGate):
    def allow_entry(self, entry, nearest, reserve_distance, reserve_error, effort):
        e = reserve_error[:, 5]
        old_prediction = (e @ self.landing_matrix + self.landing_bias).square().mean(1)
        original = super().allow_entry(entry, nearest, reserve_distance, reserve_error, effort)
        prediction = e @ self.authority + self.authority_bias
        correction = (~original & (nearest == 5) & (reserve_distance[:, 5] < 0.30**2)
                      & (effort < 0.28) & (old_prediction >= RADIUS**2)
                      & (prediction[:, 0] < RADIUS))
        self.adjustment.copy_(correction[:, None] * prediction[:, 1:].clamp(-0.22, 0.22))
        return original | correction

    def forward(self, inputs):
        result = super().forward(inputs)
        entry = result[:, 7:8]
        action = (result[:, :6] + entry * self.adjustment).clamp(-1, 1)
        self.corrected_count.add_((entry[:, 0] > 0) & self.adjustment.ne(0).any(1))
        return torch.cat((action, result[:, 6:]), dim=1)

    def reset(self):
        super().reset()
        self.adjustment.zero_()
        self.corrected_count.zero_()


def load_guarded(path, n, weights=None):
    policy, saved = load_landing(path, n, track_metrics=True, actor_type=GuardedLanding)
    if weights is None:
        weights = saved["entry_authority"]
    actor = policy.actor
    weights = torch.as_tensor(weights, device=core.DEVICE, dtype=torch.float32)
    actor.register_buffer("authority", weights[1:])
    actor.register_buffer("authority_bias", weights[0])
    actor.register_buffer("adjustment", torch.zeros((n, 6), device=core.DEVICE))
    actor.register_buffer("corrected_count", torch.zeros(n, device=core.DEVICE))
    return policy, saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    p.add_argument("probe", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("--seed", type=int, default=616000)
    p.add_argument("--episodes", type=int, default=128)
    args = p.parse_args()
    base = json.loads(args.endpoint.read_text())
    probe = json.loads(args.probe.read_text())
    if not base["artifact_sha256"] == probe["artifact_sha256"] == core.sha256(base["artifact"]):
        raise ValueError("Entry correction lineage mismatch")
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    n = args.episodes
    baseline, payload = load_landing(base["artifact"], n, track_metrics=True)
    weights, fit_metrics = fit(probe, baseline.actor.path.cpu().numpy(), baseline.actor.scale.cpu().numpy())
    print(fit_metrics, flush=True)
    payload["entry_authority"] = torch.as_tensor(weights, dtype=torch.float32)
    payload["lineage"]["entry_authority_sha256"] = core.sha256(args.probe)
    torch.save(payload, args.artifact)
    candidate, _ = load_guarded(args.artifact, n)
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    report = dict(seed=args.seed, episodes=n, code_sha256=core.sha256(__file__),
                  artifact=str(args.artifact), artifact_sha256=core.sha256(args.artifact),
                  probe_sha256=core.sha256(args.probe), fit=fit_metrics, arms={})
    arms = [(f"source_c8_{mode}", mode, Reference(source, rule), ckpt)
            for mode, rule in (("mean", core.beta_mean), ("mode", core.beta_mode))]
    arms += [("ladder", "mean", baseline.actor, baseline), ("guarded_entry", "mean", candidate.actor, candidate)]
    for name, mode, actor, norm in arms:
        start = time.perf_counter()
        result = evaluate(actor, norm, n, args.seed)
        returns = result["return"]
        entry = {key: core.summarize(v) for key, v in result.items()}
        entry.update(returns=returns.tolist(), seconds=time.perf_counter() - start,
                     fails=int((returns < 5000).sum()))
        if hasattr(actor, "top_max"):
            top = actor.top_max.cpu().numpy()
            entry.update(top400=int((top >= 400).sum()), longest_top=top.tolist())
        if name == "guarded_entry":
            entry["corrected_entries"] = actor.corrected_count.cpu().tolist()
            for reference, arm in report["arms"].items():
                entry[f"paired_vs_{reference}"] = core.paired(returns, next(iter(arm["modes"].values()))["returns"])
        added = {"entry_authority": 126} if name == "guarded_entry" else {}
        report["arms"][name] = {"manifest": {"actor_scalars": 13263, "added_parameters": added},
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"]["mean"], entry.get("paired_vs_ladder"), flush=True)


if __name__ == "__main__":
    main()
