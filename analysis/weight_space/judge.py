"""Held-out judge for constructed programs and trained comparators.

Scenarios never used by practice passes (practice seeds are 300000+):
- ``standard``: HalfCheetah-v4 as benchmarked, reset seeds 50000+ (the held-out split).
- ``noisy_reset``: reset_noise_scale 0.5 (5x the default), seeds 53000+: starts
  far from any state a hand-tuned program was watched in.
Every arm runs on the same seeds. Sampled actions are the benchmark rule; the
Beta mean is reported separately as the deterministic rule.

Usage: python -m analysis.weight_space.judge OUT.json --arm v0=path.pt --arm ppo8M=path.pt
"""
import argparse
import time
from pathlib import Path

import numpy as np

from analysis.weight_space import core

SCENARIOS = {"standard": (50_000, {}), "noisy_reset": (53_000, {"reset_noise_scale": 0.5})}
BLOCK = 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", action="append", required=True, help="label=checkpoint.pt")
    parser.add_argument("--scenarios", default="standard,noisy_reset")
    parser.add_argument("--modes", default="sample,mean")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--blocks", type=int, default=1)
    args = parser.parse_args()
    if args.episodes > BLOCK or args.blocks > 3:
        raise ValueError("seed blocks would overlap another scenario")
    core.configure()
    arms = dict(a.split("=", 1) for a in args.arm)
    report = {"code": core.code_version(), "episodes": args.episodes * args.blocks, "arms": {}}
    for label, path in arms.items():
        ckpt = core.load_checkpoint(path)
        agent = core.build_agent(ckpt.model)
        arm = {"path": path, "file_sha256": ckpt.file_sha256, "constructed": bool(ckpt.args.get("constructed")),
               "global_step": ckpt.global_step, "results": {}}
        for scenario in args.scenarios.split(","):
            seed0, kwargs = SCENARIOS[scenario]
            for mode in args.modes.split(","):
                start, cpu = time.perf_counter(), time.process_time()
                blocks = [core.rollout(agent, ckpt, episodes=args.episodes, mode=mode, seed=seed0 + BLOCK * b,
                                       env_kwargs=kwargs) for b in range(args.blocks)]
                ret = np.concatenate([b["return"] for b in blocks])
                run = np.concatenate([b["run"] for b in blocks])
                entry = {"return": core.summarize(ret), "run": core.summarize(run),
                         "quantiles_p01_p05_p25_p50_p75": np.percentile(ret, [1, 5, 25, 50, 75]).tolist(),
                         "fail_count_below_1000": int((ret < 1000).sum()),
                         "wall_s": time.perf_counter() - start, "cpu_s": time.process_time() - cpu,
                         "returns": ret.tolist()}
                arm["results"][f"{scenario}/{mode}"] = entry
                print(f"{label:20s} {scenario:12s} {mode:6s} {entry['return']['mean']:8.1f}"
                      f" ±{entry['return']['sem']:5.1f}  p05 {entry['quantiles_p01_p05_p25_p50_p75'][1]:8.1f}"
                      f"  {entry['wall_s']:.0f}s", flush=True)
        report["arms"][label] = arm
        core.write_json(args.out, report)  # partial results survive a time limit
    print("wrote", args.out)


if __name__ == "__main__":
    main()
