"""Archive and test the frozen sparse pitch barrier on independent resets."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference, actor_latency, source_snapshot
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_programming_sol61.pitch_barrier_v2 import Barrier
from analysis.weight_space import core

FORMAT = "halfcheetah_pitch_barrier_v2"


def load_policy(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT:
        raise ValueError(f"Unexpected pitch barrier format: {saved['format']}")
    actor = core.control.ResidualMLP(17, 12, output_std=0.01)
    actor.load_state_dict(saved["source_actor"])
    ref = ConcentrationReference(actor.to(core.DEVICE).eval(), saved["concentration"])
    controller = Barrier(SourceRule(ref, core.beta_mean), saved["weights"].numpy(),
                         saved["authority"], saved["threshold"]).eval()
    norm = saved["norm"]
    return SimpleNamespace(actor=controller, obs_means=norm["means"].numpy(),
                           obs_variances=norm["variances"].numpy(), obs_counts=norm["counts"].numpy()), saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("--seed", type=int, default=750000)
    p.add_argument("--episodes", type=int, default=160)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    selected = json.loads(args.selection.read_text())
    if selected["sha256"] != ckpt.file_sha256:
        raise ValueError("Selection checkpoint mismatch")
    base = core.build_agent(ckpt.model)
    ref = ConcentrationReference(base.actor, 8)
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": FORMAT, "source_actor": {k: v.detach().cpu() for k, v in base.actor.state_dict().items()},
                "concentration": 8.0, "weights": torch.as_tensor(selected["weights"], dtype=torch.float32),
                "threshold": 0.70, "authority": 1.0,
                "norm": {"means": torch.from_numpy(ckpt.obs_means.copy()),
                         "variances": torch.from_numpy(ckpt.obs_variances.copy()),
                         "counts": torch.from_numpy(ckpt.obs_counts.copy())},
                "bounds": [-1.0, 1.0],
                "lineage": {"checkpoint": str(ckpt.path), "source_sha256": ckpt.file_sha256,
                            "source_step": ckpt.global_step, "selection_sha256": core.sha256(args.selection),
                            "torch": str(torch.__version__), "sources": source_snapshot()}}, args.artifact)
    policy, saved = load_policy(args.artifact)
    if saved["lineage"]["source_sha256"] != ckpt.file_sha256:
        raise AssertionError("Artifact lineage changed")
    source_mean = Reference(ref, core.beta_mean)
    sample = torch.zeros((16, 34), device=core.DEVICE)
    latency = {name: actor_latency(CapturedActor(actor, sample), sample)
               for name, actor in (("source_c8_mean", source_mean), ("pitch_barrier", policy.actor))}
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "artifact": str(args.artifact), "artifact_sha256": core.sha256(args.artifact),
              "artifact_bytes": args.artifact.stat().st_size, "batch16_graph_latency": latency,
              "selection_sha256": core.sha256(args.selection), "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode"),
            ("source_c8_mean", source_mean, "mean"), ("pitch_barrier", policy.actor, "mean")]
    for name, actor, mode in arms:
        start = time.perf_counter()
        guarded = name == "pitch_barrier"
        result = evaluate(actor, policy if guarded else ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if guarded:
            entry["activation_fraction"] = entry.pop("orbit_fraction")
            for rule in ("mode", "mean"):
                reference = np.asarray(report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(ret, reference)
                if rule == "mean":
                    entry["changed_episodes"] = [
                        {"seed": args.seed + int(i), "source": float(reference[i]), "guard": float(ret[i])}
                        for i in np.flatnonzero(ret != reference)]
        report["arms"][name] = {"manifest": {"actor_scalars": 13328 if guarded else 13263},
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], "fails", entry["fails"], entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()
