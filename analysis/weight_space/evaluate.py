"""Paired closed-loop evaluation of weight edits against the exact control.

Each arm is a recipe from ``edits.RECIPES``; ``control`` is the unedited
checkpoint. Every arm runs on the same reset seeds, normalization rows and RNG
stream (see ``core.rollout``). ``--split dev`` and ``--split heldout`` use
disjoint seed ranges: choose on dev, report on held-out.

Usage: python -m analysis.weight_space.evaluate OUT.json --arms a,b --modes sample,mean
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_space import core, edits

SPLIT_SEEDS = {"dev": 10_000, "heldout": 50_000, "confirm": 200_000}
FAIL_RETURN = 5000.0
BLOCK_STRIDE = 1000


@torch.no_grad()
def open_loop(model, base_model, obs):
    """Distribution change on cached visited states (physical action units)."""
    def dist(state):
        alpha, beta = core.policy_params(core.build_agent(state), obs)
        kappa = alpha + beta
        return (2 * core.beta_mean(alpha, beta) - 1, 2 * core.beta_mode(alpha, beta) - 1,
                2 * (alpha * beta / (kappa ** 2 * (kappa + 1))).sqrt())
    (m0, o0, s0), (m1, o1, s1) = dist(base_model), dist(model)
    rms = lambda x: float(x.pow(2).mean().sqrt())
    return {"mean_shift_rms": rms(m1 - m0), "mode_shift_rms": rms(o1 - o0),
            "mode_outward": float((o1.abs() - o0.abs()).mean()),
            "std_ratio_median": float((s1 / s0).median()), "std_median": float(s1.median())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--arms", required=True)
    parser.add_argument("--modes", default="sample,mean")
    parser.add_argument("--split", choices=tuple(SPLIT_SEEDS), default="dev")
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--batches", type=int, default=1, help="independent seed blocks of --episodes")
    parser.add_argument("--save-edits", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=core.CONTROL_FINAL)
    parser.add_argument("--fit-snapshot", default=edits.FIT_SNAPSHOT,
                        help="rollout batch whose visited states drive fits and open-loop metrics")
    args = parser.parse_args()
    # gym gives env i the seed base + i: blocks must not overlap each other or the next split.
    if args.episodes > BLOCK_STRIDE:
        raise ValueError("episodes per block exceeds the seed stride")
    if SPLIT_SEEDS[args.split] + BLOCK_STRIDE * args.batches > min(
            v for v in (*SPLIT_SEEDS.values(), float("inf")) if v > SPLIT_SEEDS[args.split]):
        raise ValueError("seed blocks would run into the next split")
    core.configure()
    edits.FIT_SNAPSHOT = args.fit_snapshot
    ckpt = (core.load_control() if args.checkpoint == core.CONTROL_FINAL
            else core.load_checkpoint(args.checkpoint))
    arms = ["control"] + [a for a in args.arms.split(",") if a != "control"]
    built = {name: edits.build(name, ckpt.model) for name in arms}
    report = {"checkpoint": str(ckpt.path), "file_sha256": ckpt.file_sha256, "split": args.split,
              "episodes": args.episodes * args.batches, "code": core.code_version(), "arms": {}}
    parity_obs = np.random.default_rng(0).standard_normal((16, 17)).astype(np.float32)
    cached = edits.fit_states(core.DEVICE)
    for name, edit in built.items():
        report["arms"][name] = {"prediction": edit.prediction, "manifest": edit.manifest,
                                "host_parity_max_abs": core.host_parity(edit.model, parity_obs),
                                "open_loop": open_loop(edit.model, ckpt.model, cached),
                                "modes": {}}
        if args.save_edits and name != "control":
            report["arms"][name]["saved"] = str(core.save_edit(edit, ckpt, args.save_edits))
    for mode in args.modes.split(","):
        results = {}
        for name, edit in built.items():
            agent = core.build_agent(edit.model)
            start = time.time()
            blocks = [core.rollout(agent, ckpt, episodes=args.episodes, mode=mode,
                                   seed=SPLIT_SEEDS[args.split] + BLOCK_STRIDE * block)
                      for block in range(args.batches)]
            results[name] = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
            entry = {k: core.summarize(v) for k, v in results[name].items()}
            entry["seconds"] = time.time() - start
            entry["fail_count"] = int((results[name]["return"] < FAIL_RETURN).sum())
            entry["quantiles"] = np.percentile(results[name]["return"], [1, 5, 25, 50, 75]).tolist()
            entry["returns"] = results[name]["return"].tolist()  # for paired cross-rule tests
            if name != "control":
                entry["paired_return"] = core.paired(results[name]["return"], results["control"]["return"])
                entry["paired_run"] = core.paired(results[name]["run"], results["control"]["run"])
                entry["paired_ctrl"] = core.paired(results[name]["ctrl"], results["control"]["ctrl"])
            report["arms"][name]["modes"][mode] = entry
            delta = entry.get("paired_return", {}).get("mean", 0.0)
            print(f"{mode:6s} {name:32s} {entry['return']['mean']:8.1f} ±{entry['return']['sem']:5.1f}"
                  f"  Δ {delta:+7.1f}  fails {entry['fail_count']}", flush=True)
    core.write_json(args.out, report)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
