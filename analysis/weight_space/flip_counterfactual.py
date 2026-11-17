"""Is a flip decided before it happens, and could any action have prevented it?

1. Roll out ``--episodes`` sampled episodes for an arm and find flips (|pitch| > pi/2).
2. Replay the same seeds bit-exactly, capturing MuJoCo states of flipping episodes.
3. From the state k steps before each flip, branch: the policy (sampled, many draws;
   and its deterministic mode), and the policy after a short forced action on each
   joint. A flip is |pitch| > pi/2 within the horizon.

If sampled branches flip far less often than 100% at k, the flip is a noise event
the policy could survive; if forced actions prevent it where the policy does not,
the state holds enough information and the policy lacks the response.

Usage: python -m analysis.weight_space.flip_counterfactual OUT.json --arm zscale:2
"""
import argparse
from pathlib import Path

import numpy as np

from analysis.weight_space import core, edits

FLIP = np.pi / 2


def forced_bank(steps):
    """Each joint pinned to -1 or +1 for ``steps`` steps (NaN = policy decides)."""
    bank = {}
    for joint, name in enumerate(core.JOINTS):
        for sign in (-1.0, 1.0):
            forced = np.full((steps, 6), np.nan)
            forced[:, joint] = sign
            bank[f"{name}{'+' if sign > 0 else '-'}"] = forced
    bank["all_zero"] = np.zeros((steps, 6))
    return bank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", default="zscale:2")
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=70_000)
    parser.add_argument("--max-cases", type=int, default=24)
    parser.add_argument("--leads", default="5,10,20,40")
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--forced-draws", type=int, default=16)
    parser.add_argument("--forced-steps", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=120)
    args = parser.parse_args()
    core.configure()
    ckpt = core.load_control()
    agent = core.build_agent(edits.build(args.arm, ckpt.model).model)
    leads = [int(k) for k in args.leads.split(",")]

    first = core.rollout(agent, ckpt, episodes=args.episodes, mode="sample", seed=args.seed, record=True)
    pitch = first["log"]["raw_obs"][..., 1]
    flips = np.abs(pitch) > FLIP
    flip_step = np.where(flips.any(1), flips.argmax(1), -1)
    cases = [int(e) for e in np.flatnonzero(flip_step > max(leads))][: args.max_cases]
    returns = first["return"]
    del first
    print(f"{args.arm}: {int((flip_step >= 0).sum())} flips in {args.episodes}; studying {len(cases)}", flush=True)

    captured = {e: [] for e in cases}

    def on_step(t, envs):
        for e, state in zip(cases, core.capture_states(envs, cases)):
            captured[e].append(state)
    replay = core.rollout(agent, ckpt, episodes=args.episodes, mode="sample", seed=args.seed, on_step=on_step)
    replay_error = float(np.abs(replay["return"][cases] - returns[cases]).max()) if cases else 0.0
    print("replay max |return error|", replay_error, flush=True)

    bank = forced_bank(args.forced_steps)
    labels = ["policy_sample"] * args.draws + ["policy_mode"] + [
        name for name in bank for _ in range(args.forced_draws)]
    forced = np.stack([np.full((args.forced_steps, 6), np.nan)] * (args.draws + 1) + [
        bank[name] for name in bank for _ in range(args.forced_draws)])
    report = {"arm": args.arm, "file_sha256": ckpt.file_sha256, "episodes": args.episodes,
              "flip_count": int((flip_step >= 0).sum()), "replay_max_return_error": replay_error,
              "cases": []}
    for case_index, e in enumerate(cases):
        entry = {"episode": e, "flip_step": int(flip_step[e]), "return": float(returns[e]), "leads": {}}
        for k in leads:
            state = captured[e][flip_step[e] - k]
            states = np.repeat(state[None], len(labels), axis=0)
            rows = np.full(len(labels), e % ckpt.obs_means.shape[0])
            sampled = core.branch_rollout(agent, ckpt, states, rows, steps=args.horizon, mode="sample",
                                          seed=args.seed + 7 * case_index + k, forced=forced)
            moded = core.branch_rollout(agent, ckpt, states[:1], rows[:1], steps=args.horizon, mode="mode")
            flipped = (np.abs(sampled["pitch"]) > FLIP).any(1)
            labels_arr = np.array(labels)
            entry["leads"][str(k)] = {
                "start_pitch": float(pitch[e, flip_step[e] - k]),
                "policy_sample_flip_rate": float(flipped[labels_arr == "policy_sample"].mean()),
                "policy_mode_flips": bool((np.abs(moded["pitch"]) > FLIP).any()),
                "forced_flip_rate": {name: float(flipped[labels_arr == name].mean()) for name in bank},
            }
        report["cases"].append(entry)
        summary = {k: (round(v["policy_sample_flip_rate"], 2), v["policy_mode_flips"],
                       min(v["forced_flip_rate"].items(), key=lambda kv: kv[1]))
                   for k, v in entry["leads"].items()}
        print(e, entry["flip_step"], summary, flush=True)
    core.write_json(args.out, report)


if __name__ == "__main__":
    main()
