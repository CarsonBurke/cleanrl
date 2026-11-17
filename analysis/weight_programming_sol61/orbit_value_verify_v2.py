"""Check predicted value directions against real post-pulse stride return.

Select phases only from signed MuJoCo interventions. Compare the unchanged
field and selected field on independent full-reset episodes.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_differential_value_v1 import ValueField
from analysis.weight_programming_sol61.orbit_phase_authority_v1 import collect
from analysis.weight_programming_sol61.orbit_section_feedback_v1 import crossing
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_space import core

DIM = 17


@torch.no_grad()
def response(source, ckpt, rows, states, program):
    copies = 3
    count = len(rows)
    n = count * copies
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, n, rows=np.tile(rows, copies))
    try:
        envs.reset(seed=612016)
        raw = core.restore_states(envs, np.tile(states, (copies, 1)))
        graph = CapturedActor(source, torch.zeros(n, DIM, device=core.DEVICE))
        actors = [ValueField(source, **program, amplitude=amp) for amp in (0.0, 0.12, -0.12)]
        visited, ret, elapsed = np.zeros(n, int), np.zeros(n), np.zeros(n, int)
        for tick in range(40):
            x = torch.as_tensor(norm(raw), device=core.DEVICE)
            if tick == 0:
                data = torch.cat((x, torch.as_tensor(raw, device=core.DEVICE, dtype=x.dtype)), -1)
                action = torch.cat([actor(data[i * count:(i + 1) * count])[:, :6]
                                    for i, actor in enumerate(actors)]).cpu().numpy()
            else:
                action = graph(x).cpu().numpy()
            previous = raw.copy()
            raw, reward, term, trunc, _ = envs.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected validation branch boundary")
            live = visited < 4
            ret += reward * live
            elapsed += live
            visited += crossing(previous, raw) & live
            if (visited == 4).all():
                break
    finally:
        envs.close()
    ret = ret.reshape(copies, count)
    elapsed = elapsed.reshape(copies, count)
    paired = ret[1:] - ret[0] / elapsed[0] * elapsed[1:]
    return paired, visited.reshape(copies, count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("field", type=Path)
    p.add_argument("--seed", type=int, default=612048)
    p.add_argument("--episodes", type=int, default=48)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.field.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Value field checkpoint mismatch")
    agent = core.build_agent(ckpt.model)
    ref = ConcentrationReference(agent.actor, 8).eval()
    source = SourceRule(ref, core.beta_mean)
    program = saved["program"]
    path, scale = (np.asarray(program[key]) for key in ("path", "scale"))
    # Collect against the mode to reuse the same capture geometry. Branches
    # and deployment then use the same mean rule as their primary comparator.
    rows, phases, states, _ = collect(SimpleNamespace(actor=ref, action_low=agent.action_low,
                                                       action_scale=agent.action_scale),
                                      ckpt, path, scale, seed=612000)
    paired, visited = response(source, ckpt, rows, states, program)
    means = np.stack([paired[:, phases == k].mean(1) for k in range(len(path))])
    sign = np.where(means[:, 0] > means[:, 1], 1.0, -1.0)
    favored = np.max(means, axis=1)
    # Use the two most consistently favorable phases and keep the measured
    # best direction only where the signed pulse improved the center.
    order = np.argsort(favored)[::-1]
    selected = np.zeros(len(path))
    selected[order[:2]] = sign[order[:2]] * (favored[order[:2]] > 0)
    verified = {**program, "bias": (np.asarray(program["bias"]) * selected[:, None]).tolist(),
                "gain": (np.asarray(program["gain"]) * selected[:, None, None]).tolist()}
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "field_sha256": core.sha256(args.field), "calibration_seed": 612000,
              "response_by_phase_plus_minus": means.tolist(), "selected": selected.tolist(),
              "paired_advantages": paired.tolist(), "phase_indices": phases.tolist(),
              "completed_crossings": visited.tolist(), "program": verified, "arms": {}}
    print("verified phase responses", means.tolist(), selected.tolist(), flush=True)
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for label, field, amp in (("field", program, 0.03), ("verified", verified, 0.03),
                              ("verified", verified, 0.10)):
        cfg = {"field": label, "amplitude": amp}
        arms.append((f"{label}_a{amp:g}", ValueField(source, **field, amplitude=amp), "mean", cfg))
    for name, actor, mode, cfg in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if cfg:
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        scalars = 13263 + (sum(v.numel() for v in actor.buffers()) + 1 if cfg else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "config": cfg, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()
