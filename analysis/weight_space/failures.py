"""Rate and anatomy of catastrophic episodes under sampled actions.

A flip is the torso pitch |rooty| passing pi/2 (on its back); we record when it
happens, whether it recovers, and the states leading into it, for the control
and any recipes on the same seeds.

Usage: python -m analysis.weight_space.failures OUT_DIR --arms zscale:2 --episodes 512 --blocks 2
"""
import argparse
from pathlib import Path

import numpy as np

from analysis.weight_space import core, edits

FLIP = np.pi / 2


def anatomy(result, threshold):
    log = result["log"]
    pitch = log["raw_obs"][..., 1]
    flipped = np.abs(pitch) > FLIP
    first = np.where(flipped.any(1), flipped.argmax(1), -1)
    bad = np.flatnonzero(result["return"] < threshold)
    cases = []
    for e in bad:
        t = first[e]
        window = slice(max(t - 40, 0), t + 1) if t >= 0 else slice(0, 0)
        cases.append({
            "episode": int(e), "return": float(result["return"][e]), "first_flip_step": int(t),
            "final_pitch": float(pitch[e, -1]), "frac_steps_flipped": float(flipped[e].mean()),
            "pre_flip_pitch": pitch[e, window].tolist(),
            "pre_flip_vpitch": log["raw_obs"][e, window, 10].tolist(),
            "pre_flip_action": log["action"][e, window].tolist(),
            "pre_flip_std": (2 * np.sqrt(log["alpha"][e, window] * log["beta"][e, window] / (
                (log["alpha"][e, window] + log["beta"][e, window]) ** 2
                * (log["alpha"][e, window] + log["beta"][e, window] + 1)))).tolist(),
        })
    return {"n": int(len(result["return"])), "flip_episodes": int((first >= 0).sum()),
            "ended_flipped": int((np.abs(pitch[:, -1]) > FLIP).sum()),
            "below_threshold": int(len(bad)), "cases": cases,
            "return": core.summarize(result["return"]),
            "max_abs_pitch_pct": np.percentile(np.abs(pitch).max(1), [50, 90, 99, 100]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--arms", default="")
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--seed", type=int, default=90_000)
    parser.add_argument("--threshold", type=float, default=5000.0)
    args = parser.parse_args()
    core.configure()
    ckpt = core.load_control()
    names = ["control"] + [a for a in args.arms.split(",") if a]
    report = {"file_sha256": ckpt.file_sha256, "arms": {}}
    for name in names:
        agent = core.build_agent(edits.build(name, ckpt.model).model)
        blocks = []
        for block in range(args.blocks):
            result = core.rollout(agent, ckpt, episodes=args.episodes, mode="sample",
                                  seed=args.seed + 1000 * block, record=True)
            blocks.append(anatomy(result, args.threshold))
            del result
        report["arms"][name] = blocks
        print(name, [(b["flip_episodes"], b["ended_flipped"], b["below_threshold"], round(b["return"]["mean"]))
                     for b in blocks], flush=True)
    core.write_json(args.out / "failures.json", report)


if __name__ == "__main__":
    main()
