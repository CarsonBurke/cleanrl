"""Accept frontier handoffs with small predicted error after landing."""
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
from analysis.weight_programming_sol61.orbit_ramp_packed_v1 import PackedRamp, load_packed
from analysis.weight_space import core


class LandingGate(PackedRamp):
    def allow_entry(self, entry, nearest, reserve_distance, reserve_error, effort):
        successor = reserve_error[:, 5] @ self.landing_matrix + self.landing_bias
        predicted = successor.square().mean(1)
        extra = (~entry & (nearest == 5) & (reserve_distance[:, 5] < 0.30**2)
                 & (effort < 0.28) & (predicted < 0.17**2))
        self.extra_candidates.add_(extra & (self.phase < 0) & (self.cooldown == 0))
        return entry | extra

    def reset(self):
        super().reset()
        self.extra_candidates.zero_()


def fit_landing(data):
    rows = np.array([r["row"] for r in data])
    x = np.array([r["error"] for r in data])
    x = np.column_stack((np.ones(len(x)), x))
    y = np.array([r["next_error"] for r in data])
    regularizer = np.diag([0.001] + [0.08] * 17)

    def fit(mask):
        return np.linalg.solve(x[mask].T @ x[mask] + regularizer, x[mask].T @ y[mask])

    crossval = np.empty_like(y)
    for row in np.unique(rows):
        held = rows == row
        crossval[held] = x[held] @ fit(~held)
    estimate = np.square(crossval).mean(1)**0.5
    actual = np.square(y).mean(1)**0.5
    frontier = np.array([r["group"] == 1 for r in data])
    success = np.array([r["streak"] >= 100 for r in data])
    admitted = frontier & (estimate < 0.17)
    diagnostics = {"held_row_mean_abs_rms_error": float(np.abs(estimate - actual).mean()),
                   "frontier_admitted": int(admitted.sum()), "frontier_success": int((admitted & success).sum()),
                   "frontier_count": int(frontier.sum()), "frontier_total_success": int((frontier & success).sum())}
    return fit(np.ones(len(rows), bool)), diagnostics


def load_landing(path, episodes, weights=None, *, track_metrics=False, actor_type=LandingGate):
    policy, meta = load_packed(path, episodes, track_metrics=track_metrics, actor_type=actor_type)
    if weights is None:
        weights = meta["landing_weights"]
    actor = policy.actor
    actor.register_buffer("landing_bias", torch.as_tensor(weights[0], device=core.DEVICE, dtype=torch.float32))
    actor.register_buffer("landing_matrix", torch.as_tensor(weights[1:], device=core.DEVICE, dtype=torch.float32))
    actor.register_buffer("extra_candidates", torch.zeros(episodes, device=core.DEVICE))
    return policy, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    p.add_argument("frontier", type=Path)
    p.add_argument("--seed", type=int, default=614528)
    p.add_argument("--episodes", type=int, default=128)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    endpoint = json.loads(args.endpoint.read_text())
    frontier = json.loads(args.frontier.read_text())
    if (endpoint["artifact_sha256"] != core.sha256(endpoint["artifact"])
            or frontier["endpoint_sha256"] != core.sha256(args.endpoint)):
        raise ValueError("Landing lineage mismatch")
    w, diagnostics = fit_landing(frontier["states"])
    print("landing cross-validation", diagnostics, flush=True)
    ckpt = core.load_control()
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    base, _ = load_packed(endpoint["artifact"], args.episodes, track_metrics=True)
    new, _ = load_landing(endpoint["artifact"], args.episodes, w, track_metrics=True)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "endpoint_sha256": core.sha256(args.endpoint), "frontier_sha256": core.sha256(args.frontier),
              "weights": w.tolist(), "diagnostics": diagnostics, "arms": {}}
    arms = [(f"source_c8_{mode}", Reference(source, rule), ckpt, mode)
            for mode, rule in (("mode", core.beta_mode), ("mean", core.beta_mean))]
    arms += [("two_phase", base.actor, base, "mean"), ("landing", new.actor, new, "mean")]
    for name, actor, norm, mode in arms:
        start = time.perf_counter()
        result = evaluate(actor, norm, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(value) for key, value in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if hasattr(actor, "top_max"):
            top = actor.top_max.cpu().numpy()
            entry.update(top400=int((top >= 400).sum()), longest_top=top.tolist(),
                         top_decisions=actor.top_count.cpu().tolist())
            for reference, rule in (("source_c8_mode", "mode"), ("source_c8_mean", "mean"), ("two_phase", "mean")):
                if reference != name:
                    entry[f"paired_vs_{reference}"] = core.paired(ret, report["arms"][reference]["modes"][rule]["returns"])
        if name == "landing":
            entry["extra_candidates"] = actor.extra_candidates.cpu().tolist()
        count = (19592 if hasattr(actor, "top_max") else 13263) + (w.size if name == "landing" else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": count}, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"]["mean"], entry.get("top400"), entry.get("paired_vs_two_phase"), flush=True)


if __name__ == "__main__":
    main()
