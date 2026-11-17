"""One budgeted forward pass: a constructed program plays practice episodes.

A forward pass (Experiment 6's unit) is one batch of <= 128 HalfCheetah episodes
of <= 1000 steps on practice seeds (300000+, disjoint from every judge split).
Each pass is appended to a per-track ledger with its full cost. The track's
budget is pinned by its first pass; a pass is recorded as ``started`` before
any simulation (a crash still spends it) and the ledger is locked for the whole
pass, so the budget cannot be stretched by flags, crashes or concurrency.
The judge (``judge.py``) is not a feedback channel: it runs once per frozen
snapshot (after 0/5/10/20 passes) and its results never inform an edit. Diagnostics are what
a coach watching the games would see: speed, flips, per-joint gait statistics
and a few raw traces. They inform hand edits; nothing here fits weights.

Usage: python -m analysis.weight_space.practice PROGRAM.pt --track fb10 --budget 10
"""
import argparse
import fcntl
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from analysis.weight_space import core

LEDGER_DIR = core.REPO / "benchmarks/weight_space_programming_v1/construction"
PRACTICE_SEED, PASS_STRIDE = 300_000, 1_000
MAX_EPISODES, MAX_STEPS = 128, 1000
FLIP = np.pi / 2
DT = 0.05


def read_ledger(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class ActorTimer:
    """CUDA-event time of every actor forward inside the rollout."""

    def __init__(self, module):
        self.pairs, self.calls = [], 0
        module.register_forward_pre_hook(self._pre)
        module.register_forward_hook(self._post)

    def _pre(self, module, args):
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        self.pairs.append([start, None])

    def _post(self, module, args, output):
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.pairs[-1][1] = end
        self.calls += 1

    def milliseconds(self):
        torch.cuda.synchronize()
        return float(sum(s.elapsed_time(e) for s, e in self.pairs))


def gait_diagnostics(log, returns):
    raw, action = log["raw_obs"], log["action"]          # (E, T, 17), (E, T, 6)
    pitch = raw[..., 1]
    flipped = np.abs(pitch) > FLIP
    flip_step = np.where(flipped.any(1), flipped.argmax(1), -1)
    vx = raw[..., 8]
    joints = {}
    for j, name in enumerate(core.JOINTS):
        a = action[..., j]
        q = raw[..., 2 + j]
        sign = np.sign(a)
        sign_changes = (np.diff(sign, axis=1) != 0).sum(1) / (a.shape[1] * DT)  # 2x cycle Hz
        joints[name] = {
            "action_mean": float(a.mean()), "action_abs_mean": float(np.abs(a).mean()),
            "sign_changes_per_s_median": float(np.median(sign_changes)),
            "angle_p05_p50_p95": np.percentile(q, [5, 50, 95]).round(3).tolist(),
            "corr_with_bthigh_action": float(np.corrcoef(a.ravel(), action[..., 0].ravel())[0, 1])
            if a.std() > 0 and action[..., 0].std() > 0 else None}
    return {
        "flip_fraction": float((flip_step >= 0).mean()),
        "flip_step_median": float(np.median(flip_step[flip_step >= 0])) if (flip_step >= 0).any() else None,
        "pitch_p05_p50_p95": np.percentile(pitch, [5, 50, 95]).round(3).tolist(),
        "final_pitch_abs_median": float(np.median(np.abs(pitch[:, -1]))),
        "vx_mean": float(vx.mean()), "vx_last_half_mean": float(vx[:, vx.shape[1] // 2:].mean()),
        "vx_by_100_steps": vx.reshape(vx.shape[0], -1, 100).mean((0, 2)).round(2).tolist(),
        "rootz_p05_p50_p95": np.percentile(raw[..., 0], [5, 50, 95]).round(3).tolist(),
        "joints": joints,
        "returns_flipped_vs_not": [float(returns[flip_step >= 0].mean()) if (flip_step >= 0).any() else None,
                                   float(returns[flip_step < 0].mean()) if (flip_step < 0).any() else None],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("program", type=Path)
    parser.add_argument("--track", required=True, help="budget track, e.g. fb10")
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=MAX_EPISODES)
    parser.add_argument("--mode", choices=core.ACTION_MODES, default="sample")
    parser.add_argument("--note", default="", help="why this pass: the hypothesis it tests")
    args = parser.parse_args()
    if not 0 < args.episodes <= MAX_EPISODES:
        raise ValueError("a forward pass is at most 128 episodes (of exactly 1000 steps)")
    args.steps = MAX_STEPS  # rollout requires full-length lockstep episodes
    LEDGER_DIR.mkdir(parents=True, exist_ok=True)
    ledger_path = LEDGER_DIR / f"ledger_{args.track}.jsonl"
    lock = (LEDGER_DIR / f"ledger_{args.track}.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one pass at a time per track
    ledger = read_ledger(ledger_path)
    if ledger and ledger[0]["budget"] != args.budget:
        raise SystemExit(f"track {args.track} is pinned to budget {ledger[0]['budget']}")
    if len(ledger) >= args.budget:
        raise SystemExit(f"track {args.track} has used {len(ledger)}/{args.budget} passes")
    index = len(ledger)
    started = {"pass": index + 1, "track": args.track, "budget": args.budget, "status": "started",
               "program": str(args.program), "note": args.note, "time": time.time()}
    with ledger_path.open("a") as f:
        f.write(json.dumps(started) + "\n")
    seed = PRACTICE_SEED + PASS_STRIDE * index

    core.configure()
    wall0, cpu0 = time.perf_counter(), time.process_time()
    ckpt = core.load_checkpoint(args.program)
    if not ckpt.args.get("constructed"):
        raise ValueError("practice passes are for constructed programs only")
    agent = core.build_agent(ckpt.model)
    timer = ActorTimer(agent.actor)
    result = core.rollout(agent, ckpt, episodes=args.episodes, mode=args.mode, seed=seed,
                          record=True, steps=args.steps)
    gpu_ms = timer.milliseconds()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    entry = {
        "pass": index + 1, "track": args.track, "budget": args.budget, "note": args.note,
        "program": str(args.program), "program_sha256": ckpt.file_sha256,
        "construction_name": torch.load(args.program, weights_only=False)["construction"]["program"]["name"],
        "seed": seed, "mode": args.mode, "episodes": args.episodes, "steps": args.steps,
        "env_steps": args.episodes * args.steps, "actor_forward_calls": timer.calls,
        "actor_rows": timer.calls * args.episodes,
        "wall_s": time.perf_counter() - wall0, "cpu_s": time.process_time() - cpu0,
        "max_rss_mib": usage.ru_maxrss / 1024, "gpu_actor_ms": gpu_ms,
        "return": core.summarize(result["return"]), "run": core.summarize(result["run"]),
        "ctrl": core.summarize(result["ctrl"]),
        "return_quantiles_p05_p25_p50_p75_p95": np.percentile(result["return"], [5, 25, 50, 75, 95]).round(1).tolist(),
        "diagnostics": gait_diagnostics(result["log"], result["return"]),
        "code": core.code_version(),
    }
    trace_path = LEDGER_DIR / f"trace_{args.track}_pass{index + 1:02d}.npz"
    np.savez_compressed(trace_path, raw_obs=result["log"]["raw_obs"][:4, :300],
                        action=result["log"]["action"][:4, :300], returns=result["return"])
    entry["trace"] = str(trace_path)
    entry["status"] = "done"
    lines = ledger_path.read_text().splitlines()
    lines[index] = json.dumps(entry, default=float)  # replace this pass's started record
    ledger_path.write_text("\n".join(lines) + "\n")
    d = entry["diagnostics"]
    print(f"pass {index + 1}/{args.budget} {entry['construction_name']}: return {entry['return']['mean']:.1f}"
          f" ±{entry['return']['sem']:.1f} run {entry['run']['mean']:.1f} ctrl {entry['ctrl']['mean']:.1f}"
          f" flips {d['flip_fraction']:.2f} vx {d['vx_mean']:.2f} wall {entry['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
