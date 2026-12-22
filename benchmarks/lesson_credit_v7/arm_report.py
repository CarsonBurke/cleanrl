"""Per-arm returns at matched steps and lesson diagnostics for one v7 process (all its replica dirs share a timestamp).

Usage: python benchmarks/lesson_credit_v7/arm_report.py [--exp sepclip_stream_lesson_credit_v7] [--at 2M,4M,8M] [--window 250k]
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts._runs import fmt_step, load_scalars, parse_step, parse_steps  # noqa: E402

DIAGNOSTICS = ("lesson/step_over_main_l2", "lesson/window_cos_delayed_main", "lesson/contrast_corr_delta",
               "lesson/contrast_corr_delta_hat", "lesson/contrast_pos_frac_given_delta_neg", "lesson/contrast_corr_score_norm",
               "lesson/contrast_corr_conc_score", "lesson/ratio_gated_frac", "lesson/log_ratio_abs_mean",
               "lesson/c_hat_abs_mean", "losses/entropy", "policy/alpha_p50")


def window_mean(steps, values, at, half):
    mask = (steps >= at - half) & (steps <= at + half)
    return float(values[mask].mean()) if mask.any() else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="sepclip_stream_lesson_credit_v7")
    parser.add_argument("--at", default="2M,4M,8M")
    parser.add_argument("--window", default="250k")
    cli = parser.parse_args()
    at, half = parse_steps(cli.at), parse_step(cli.window)
    dirs = sorted(Path("runs").glob(f"HalfCheetah-v4__{cli.exp}_*__*__*"))
    latest = max(d.name.rsplit("__", 1)[1] for d in dirs)
    arms = defaultdict(list)
    for d in dirs:
        if d.name.endswith(latest):
            _, variant, seed, _ = d.name.split("__")
            arms[variant[len(cli.exp) + 1:]].append((int(seed), load_scalars(d)))
    print(f"process timestamp {latest}; return = mean over +-{fmt_step(half)} of episodic_return")
    print(f"{'arm':<14}" + "".join(f"{fmt_step(s):>18}" for s in at) + "   (per seed)")
    for arm, runs in sorted(arms.items()):
        cells = []
        for step in at:
            per_seed = [window_mean(*s["charts/episodic_return"], step, half) for _, s in sorted(runs, key=lambda r: r[0])]
            cells.append(f"{np.mean(per_seed):7.0f} ({'/'.join(f'{v:.0f}' for v in per_seed)})")
        print(f"{arm:<14}" + "".join(f"{c:>18}" for c in cells))
    print("\ndiagnostics: mean over the last 1M logged steps, seeds averaged (per seed in brackets)")
    for tag in DIAGNOSTICS:
        row = []
        for arm, runs in sorted(arms.items()):
            vals = []
            for _, s in sorted(runs, key=lambda r: r[0]):
                if tag in s:
                    steps, values = s[tag]
                    vals.append(float(values[steps >= steps.max() - 1_000_000].mean()))
            row.append(f"{arm}={np.mean(vals):+.4g} [{' '.join(f'{v:+.3g}' for v in vals)}]" if vals else f"{arm}=--")
        print(f"  {tag:<44} " + "  ".join(row))


if __name__ == "__main__":
    main()
