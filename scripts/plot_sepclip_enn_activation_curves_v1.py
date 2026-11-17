"""Plot saved GPU-generated activation curves; never evaluate a model on CPU."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_case(case, label, output):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    grid = np.asarray(case["grid"])
    colors = ("#3975b9", "#d57a24", "#8c55a5")
    for row, stage in enumerate(("first", "second")):
        neurons = case["stages"][stage]
        xmin = max(-4, min(n["visited_p01_p99"][0] for n in neurons) - .15)
        xmax = min(4, max(n["visited_p01_p99"][1] for n in neurons) + .15)
        for column, (key, ylabel) in enumerate((("value", "Activation f(z)"),
                                              ("first_derivative", "First derivative df/dz"),
                                              ("second_derivative", "Second derivative d²f/dz²"))):
            ax = axes[row, column]
            ax.axvspan(-1 + 1 / 512, 1 + 1 / 512, alpha=.07, color="#4e9361")
            ax.axhline(0, color="#999999", linewidth=.5)
            ax.plot(grid, case["initial_reference"][key], "--", color="black", linewidth=1.1, alpha=.65,
                    label="Author initializer")
            for color, neuron in zip(colors, neurons):
                quantile = int(100 * neuron["selection_derivative_rms_quantile"])
                ax.plot(grid, neuron[key], color=color, linewidth=1.2,
                        label=f"Neuron {neuron['neuron']} (slope RMS p{quantile})")
            ax.set_xlim(xmin, xmax)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Affine preactivation z = Wx + b")
            ax.set_title(f"{stage.capitalize()} actor stage")
            ax.grid(alpha=.18)
        density = axes[row, 0].twinx()
        for color, neuron in zip(colors, neurons):
            edges = np.asarray(neuron["occupancy_edges"])
            counts = np.asarray(neuron["occupancy_counts"], dtype=float)
            width = edges[1] - edges[0]
            values = counts / max(counts.sum() * width, 1)
            density.stairs(values, edges, fill=True, alpha=.07, color=color, linewidth=.5)
        density.set_ylabel("Visited z density", fontsize=9, color="#777777")
        density.tick_params(axis="y", colors="#777777", labelsize=8)
        axes[row, 2].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle(f"ENN v3 activation shapes — {label}", fontsize=14)
    fig.text(.5, .015,
             "Neurons selected at the 10th/50th/90th percentiles of observed slope RMS. Shading: principal interval; faint filled curves: visited inputs.\n"
             "Learned affine bias is already included in z. Curves use the actual learned coefficients, fixed odd frequencies and N=512 phase.",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, .065, 1, .95))
    fig.savefig(output.with_suffix(".png"), dpi=180)
    fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_case(data["initial"], "reconstructed initial-policy rollout", args.out_dir / "activation_curves_initial_v1")
    for case in data["checkpoints"]:
        plot_case(case, f"saved pre-update weights at {case['step'] / 1e6:.2f}M steps",
                  args.out_dir / f"activation_curves_{case['step']}_v1")


if __name__ == "__main__":
    main()
