"""Plot physical DCT curvature and learning curves from TensorBoard scalars only."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

# The shared reader limits BLAS threads before NumPy is imported.
from _runs import find_runs, load_scalars, run_timestamp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WINDOW = 250_000
RETURN = "charts/episodic_return"
KL = "losses/approx_kl"
CURVATURE = "dct/actor_second/gate_curvature_rms"
ENERGY = "dct/actor_second/energy_q11"
TAGS = (RETURN, KL, CURVATURE, ENERGY)
RETURN_HALF_WINDOW = 50_000
RUNS = (
    ("sepclip_enn_dct_v1_control", "SepClip control", "#364152"),
    ("sepclip_dct_glu_residual_v5_frozen", "DCT-GLU v5: frozen zero", "#3974b9"),
    ("sepclip_dct_glu_residual_v5_adaptive", "DCT-GLU v5: adaptive", "#cb761b"),
    ("sepclip_dct_curvature_scaled_v6", "DCT-GLU v6: curvature coordinates", "#16836a"),
)


def trailing_mean(steps, values, window=WINDOW):
    """A sample mean over the preceding step window, without filling missing data."""
    left = np.searchsorted(steps, steps - window, side="left")
    finite = np.isfinite(values)
    sums = np.r_[0.0, np.cumsum(np.where(finite, values, 0.0))]
    bad = np.r_[0, np.cumsum(~finite)]
    right = np.arange(1, len(values) + 1)
    means = (sums[right] - sums[left]) / (right - left)
    return np.where(bad[right] == bad[left], means, np.nan)


def window_summary(series, lower, upper):
    if series is None:
        return None
    steps, values = series
    selected = (steps >= lower) & (steps <= upper)
    steps, values = steps[selected], values[selected]
    if not len(values):
        return None
    nonfinite = int((~np.isfinite(values)).sum())
    return dict(
        mean=None if nonfinite else float(values.mean()),
        samples=len(values),
        first_sample_step=int(steps[0]),
        last_sample_step=int(steps[-1]),
        nonfinite_samples=nonfinite,
    )


def diagnostic_summary(scalars, target):
    return dict(
        window_start=max(0, target - WINDOW), window_end=target,
        metrics={tag: window_summary(scalars.get(tag), max(0, target - WINDOW), target)
                 for tag in (KL, CURVATURE, ENERGY)},
    )


def checkpoint_summary(scalars, target, observed_step):
    if observed_step < target:
        return dict(reached=False, requested_step=target, observed_step=observed_step,
                    return_window=None, diagnostics_trailing_250k=None)
    return dict(
        reached=True, requested_step=target,
        return_window=dict(
            window_start=target - RETURN_HALF_WINDOW, window_end=target + RETURN_HALF_WINDOW,
            fully_observed=observed_step >= target + RETURN_HALF_WINDOW,
            episodic_return=window_summary(scalars.get(RETURN), target - RETURN_HALF_WINDOW,
                                           target + RETURN_HALF_WINDOW),
        ),
        diagnostics_trailing_250k=diagnostic_summary(scalars, target),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "benchmarks/sepclip_dct_curvature_scaled_v6/comparison",
        help="output filename prefix for PNG, SVG and JSON",
    )
    args = parser.parse_args()
    report = dict(
        generated_at=datetime.now(timezone.utc).isoformat(),
        environment="HalfCheetah-v4",
        seed=1,
        return_half_window_steps=RETURN_HALF_WINDOW,
        diagnostic_trailing_window_steps=WINDOW,
        qualifications=[
            "One seed per arm; no across-training-seed uncertainty is estimated.",
            "The endpoint uses each run's observed final metric step; unequal endpoints are not matched-step comparisons.",
            "Matched returns use target ±50k steps, as in score_runs; incomplete right windows are flagged.",
            "Diagnostic means use a separate preceding 250k-step window; return and diagnostic windows differ.",
            "A requested checkpoint not reached by a run is null; histories are not extrapolated.",
            "Curvature and q11 energy are physical quantities, not raw optimizer-coordinate gradient shares.",
            "Curvature is sampled on each run's own rollout states, not a shared fixed observation batch.",
            "KL is the logged rollout-policy estimate measured before the last optimizer step, consistently across arms.",
            "KL curves use trailing 250k-step sample means, with shorter windows at the start.",
            "Observed metric endpoints do not establish queue or completion state.",
        ],
        missing_runs=[],
        runs=[],
    )
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 8.7), sharex=True)
    for variant, label, color in RUNS:
        candidates = find_runs([args.runs_dir], [f"__{variant}__1__"], env_filter="HalfCheetah-v4")
        if not candidates:
            report["missing_runs"].append(variant)
            continue
        run_dir = max(candidates, key=lambda path: run_timestamp(path) or 0)
        scalars = {tag: series for tag, series in load_scalars(run_dir, set(TAGS)).items() if len(series[0])}
        if not scalars:
            report["missing_runs"].append(variant)
            continue
        observed_step = max(int(series[0][-1]) for series in scalars.values())
        record = dict(
            variant=variant, label=label, run_dir=str(run_dir), observed_step=observed_step,
            checkpoints={str(step): checkpoint_summary(scalars, step, observed_step)
                         for step in (1_000_000, 2_000_000, 4_000_000, 6_000_000)},
            endpoint_diagnostics_trailing_250k=diagnostic_summary(scalars, observed_step),
            last_20_episodes=None,
        )
        if RETURN in scalars:
            steps, values = scalars[RETURN]
            last = values[-20:]
            record["last_20_episodes"] = dict(
                count=len(last), mean=float(last.mean()) if np.isfinite(last).all() else None,
                first_sample_step=int(steps[-len(last)]), last_sample_step=int(steps[-1]),
            )
            if len(values) >= 20:
                rolling = np.convolve(values, np.ones(20) / 20, mode="valid")
                axes[0, 0].plot(steps[19:] / 1e6, rolling, color=color, label=label, linewidth=1.6)
            else:
                axes[0, 0].scatter(steps[-1:] / 1e6, last.mean(), color=color,
                                   label=f"{label} ({len(last)} episodes)", s=15)
        if KL in scalars:
            steps, values = scalars[KL]
            averaged = trailing_mean(steps, values)
            axes[0, 1].plot(steps / 1e6, np.where(averaged > 0, averaged, np.nan),
                            color=color, linewidth=1.6, label=label)
        for tag, ax in ((CURVATURE, axes[1, 0]), (ENERGY, axes[1, 1])):
            if tag in scalars:
                steps, values = scalars[tag]
                ax.plot(steps / 1e6, values, color=color, linewidth=1.5, label=label)
        report["runs"].append(record)

    if not report["runs"]:
        plt.close(figure)
        raise SystemExit("No scalar data found for the selected variants.")
    axes[0, 0].set(title="Episode returns: rolling last 20", ylabel="Raw episodic return")
    axes[0, 1].set(title="Policy movement: trailing 250k mean", ylabel="Logged approximate KL", yscale="log")
    axes[1, 0].set(title="Actor second stage: physical gate curvature", ylabel="Gate curvature RMS")
    axes[1, 1].set(title="Actor second stage: physical q11 energy", ylabel="Mean squared physical coefficient")
    axes[1, 1].set_yscale("symlog", linthresh=1e-8)
    axes[1, 1].set_ylim(bottom=0)
    for ax in axes.flat:
        ax.grid(alpha=0.22)
        ax.set_xlim(left=0)
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, frameon=False)
        else:
            ax.text(0.5, 0.5, "No scalar data yet", ha="center", va="center", transform=ax.transAxes)
    for ax in axes[1]:
        ax.set_xlabel("Environment transitions (millions)")
    figure.suptitle("HalfCheetah-v4 · seed 1 · Physical DCT curvature coordinates", fontsize=15)
    footer = "Curves end at observed steps; compare returns at matched steps. KL is logged before the last optimizer step. Physical diagnostics retain zero-valued controls."
    if report["missing_runs"]:
        footer += "\nMissing data: " + ", ".join(report["missing_runs"])
    figure.text(0.5, 0.012, footer, ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.06 if report["missing_runs"] else 0.04, 1, 0.97))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        figure.savefig(args.output.with_suffix(suffix), dpi=180, bbox_inches="tight")
    plt.close(figure)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(output_prefix=str(args.output), runs=len(report["runs"]), missing=report["missing_runs"])))


if __name__ == "__main__":
    main()
