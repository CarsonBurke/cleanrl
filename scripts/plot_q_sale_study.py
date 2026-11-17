"""Plot recorded learning and phase timings without model inference; run via mlq."""
import argparse
import json
from pathlib import Path

from _runs import RunScalars, find_runs, latest_per_variant

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


VARIANTS = (
    ("q_contrast_v1_ppo_ref", "PPO reference", "#636363", "-"),
    ("q_sale_v9_fresh_gae", "SALE, GAE actor", "#238b45", "-"),
    ("q_sale_v9_fresh_q", "Fresh Q, normalized", "#2171b5", "-"),
    ("q_sale_v9_replay_q", "Replay Q, normalized", "#984ea3", "-"),
    ("q_sale_v10_raw_fresh_q", "Fresh Q, raw units", "#2171b5", "--"),
    ("q_sale_v10_raw_replay_q", "Replay Q, raw units", "#984ea3", "--"),
)


def smooth(steps, values, width=100000):
    """Disjoint step bins; keep episode density from changing the time axis."""
    if not len(steps):
        return np.array([]), np.array([])
    bins = steps // width
    unique = np.unique(bins)
    return (np.array([steps[bins == index].mean() for index in unique]) / 1e6,
            np.array([values[bins == index].mean() for index in unique]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/q_sale_study"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tags = {"charts/episodic_return", "losses/entropy", "charts/interval_SPS",
            "timing/env_s", "timing/rollout_s", "timing/targets_s", "timing/critic_s", "timing/update_s"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    manifest = {"seed": 1, "smoothing": "disjoint 100k-step bins", "runs": {}}
    for variant, label, color, style in VARIANTS:
        paths = latest_per_variant(find_runs([args.runs_dir], [variant], "HalfCheetah-v4"))
        paths = [path for path in paths if path.name.split("__")[1] == variant]
        if not paths:
            manifest["runs"][variant] = {"available": False}
            continue
        run = RunScalars(paths[-1], tags)
        manifest["runs"][variant] = {"available": True, "path": str(paths[-1]), "series": {}}
        for ax, tag, scale in ((axes[0, 0], "charts/episodic_return", 1),
                               (axes[0, 1], "losses/entropy", 1),
                               (axes[1, 0], "charts/interval_SPS", 1000)):
            steps, values = run.series(tag)
            if tag.endswith("SPS"):
                selected = steps >= 1000000
                steps, values = steps[selected], values[selected]
            x, y = smooth(steps, values / scale)
            ax.plot(x, y, color=color, ls=style, lw=1.8, label=label)
            manifest["runs"][variant]["series"][tag] = {"step_millions": x.tolist(), "mean": y.tolist()}
    phase_names = ("env", "rollout", "targets", "critic", "update")
    phase_colors = ("#bdbdbd", "#80b1d3", "#fdb462", "#b3de69", "#bc80bd")
    costs = {}
    for index, variant in enumerate(("q_sale_v8_fresh_q", "q_sale_v9_fresh_q")):
        paths = latest_per_variant(find_runs([args.runs_dir], [variant], "HalfCheetah-v4"))
        if not paths:
            continue
        run, left = RunScalars(paths[-1], tags), 0.
        costs[variant] = {}
        for phase, color in zip(phase_names, phase_colors):
            steps, values = run.series(f"timing/{phase}_s")
            selection = (steps >= 1000000) & (steps <= 4000000)
            cost = float(np.median(values[selection])) if selection.any() else 0.
            axes[1, 1].barh(index, cost, left=left, color=color, label=phase if index == 0 else None)
            left += cost
            costs[variant][phase] = cost
    manifest["matched_1M_to_4M_phase_median_seconds_per_rollout"] = costs
    axes[0, 0].set(xlabel="Environment steps (millions)", ylabel="Episode return", title="HalfCheetah-v4, seed 1")
    axes[0, 1].set(xlabel="Environment steps (millions)", ylabel="Policy differential entropy", title="Policy dispersion")
    axes[1, 0].set(xlabel="Environment steps (millions)", ylabel="Interval throughput (k steps/s)", title="Per-run throughput after 1M")
    axes[1, 1].set(yticks=[0, 1], yticklabels=["v8 fresh Q", "v9 fresh Q"],
                   xlabel="Seconds per 16,384-step rollout", title="Matched 1M–4M median phase costs")
    axes[1, 1].legend(fontsize=9, loc="lower right")
    for ax in axes.flat:
        ax.grid(alpha=.2, axis="x")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.text(.5, .012, "Single seed. Episode smoothing is descriptive; no across-seed confidence claim. Queue waits excluded from trainer SPS.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .91))
    fig.savefig(args.output_dir / "sale_learning_and_speed.png", dpi=170)
    plt.close(fig)
    (args.output_dir / "sale_learning_and_speed.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
