"""Archive and evaluate the frozen +0.20 takeoff program on fresh resets."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import gymnasium
import mujoco
import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference, source_snapshot
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.launch_feedback_v1 import Launch
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_space import core

FORMAT = "halfcheetah_launch_feedback_v1"


def save_policy(path, ckpt, source, weights, selection):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": FORMAT,
        "source_actor": {k: v.detach().cpu() for k, v in source.actor.state_dict().items()},
        "launch_weights": torch.as_tensor(weights, dtype=torch.float32),
        "amplitude": 0.20,
        "concentration": 8.0,
        "norm": {"means": torch.from_numpy(ckpt.obs_means.copy()),
                 "variances": torch.from_numpy(ckpt.obs_variances.copy()),
                 "counts": torch.from_numpy(ckpt.obs_counts.copy())},
        "action_low": source.action_low.detach().cpu(),
        "action_scale": source.action_scale.detach().cpu(),
        "lineage": {"source_checkpoint": str(ckpt.path), "source_sha256": ckpt.file_sha256,
                    "source_step": ckpt.global_step, "selection_sha256": core.sha256(selection),
                    "method": "Finite-time MuJoCo motor responses program a launch-only torque field",
                    "versions": {"torch": str(torch.__version__), "numpy": np.__version__,
                                 "gymnasium": gymnasium.__version__, "mujoco": mujoco.__version__},
                    "sources": source_snapshot()},
    }, path)


def load_policy(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT:
        raise ValueError(f"Unexpected artifact format: {saved['format']}")
    actor = core.control.ResidualMLP(17, 12, output_std=0.01)
    actor.load_state_dict(saved["source_actor"])
    actor = actor.to(core.DEVICE).eval()
    ref = ConcentrationReference(actor, saved["concentration"])
    controller = Launch(SourceRule(ref, core.beta_mean), saved["launch_weights"].numpy(),
                        saved["amplitude"]).eval()
    norm = saved["norm"]
    policy = SimpleNamespace(actor=controller, obs_means=norm["means"].numpy(),
                             obs_variances=norm["variances"].numpy(), obs_counts=norm["counts"].numpy(),
                             action_low=saved["action_low"].to(core.DEVICE),
                             action_scale=saved["action_scale"].to(core.DEVICE))
    return policy, saved["lineage"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("--seed", type=int, default=740000)
    p.add_argument("--episodes", type=int, default=128)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    selection = json.loads(args.selection.read_text())
    if selection["sha256"] != ckpt.file_sha256:
        raise ValueError("Selection checkpoint mismatch")
    base = core.build_agent(ckpt.model)
    ref = ConcentrationReference(base.actor, 8)
    save_policy(args.artifact, ckpt, base, selection["weights"], args.selection)
    candidate, lineage = load_policy(args.artifact)
    if lineage["source_sha256"] != ckpt.file_sha256:
        raise AssertionError("Artifact lineage changed")
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "artifact": str(args.artifact), "artifact_sha256": core.sha256(args.artifact),
              "artifact_bytes": args.artifact.stat().st_size,
              "selection_sha256": core.sha256(args.selection), "arms": {}}
    refs = {"mode": core.beta_mode, "mean": core.beta_mean}
    arms = [(f"source_c8_{rule}", Reference(ref, fn), rule) for rule, fn in refs.items()]
    arms.append(("launch_c8_mean", candidate.actor, "mean"))
    for name, actor, mode in arms:
        start = time.perf_counter()
        is_launch = name.startswith("launch")
        result = evaluate(actor, candidate if is_launch else ckpt, args.episodes, args.seed,
                          startup_metrics=True)
        entry = {key: core.summarize(value) for key, value in result.items()}
        ret = result["return"]
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                     first_8_mps_by_episode=result["first_8_mps"].tolist(),
                     return_first_100_by_episode=result["return_first_100"].tolist())
        if is_launch:
            for rule in refs:
                baseline = report["arms"][f"source_c8_{rule}"]["modes"][rule]
                early = np.asarray(baseline["return_first_100_by_episode"])
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(ret, baseline["returns"])
                entry[f"paired_early_vs_source_c8_{rule}"] = core.paired(result["return_first_100"], early)
                entry[f"paired_late_vs_source_c8_{rule}"] = core.paired(
                    ret - result["return_first_100"], np.asarray(baseline["returns"]) - early)
                entry[f"paired_first_8_mps_vs_source_c8_{rule}"] = core.paired(
                    result["first_8_mps"], baseline["first_8_mps_by_episode"])
        report["arms"][name] = {"manifest": {"actor_scalars": 13306 if is_launch else 13263},
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry["first_8_mps"]["mean"],
              entry.get("paired_vs_source_c8_mean"), flush=True)
    sampled = SimpleNamespace(actor=ref, action_low=base.action_low, action_scale=base.action_scale)
    for name, agent, parameters in (("source_original_sample", base, 13262),
                                     ("source_c8_sample", sampled, 13263)):
        start = time.perf_counter()
        result = core.rollout(agent, ckpt, episodes=args.episodes, seed=args.seed, mode="sample")
        ret = result["return"]
        entry = {key: core.summarize(value) for key, value in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        report["arms"][name] = {"manifest": {"actor_scalars": parameters}, "modes": {"sample": entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, "sample", entry)
        print(name, entry["return"], flush=True)


if __name__ == "__main__":
    main()
