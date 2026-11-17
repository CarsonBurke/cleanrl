"""Plot saved-batch replay metrics; this script never loads or evaluates a model."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.input.read_text())
    fig, axes = plt.subplots(2, len(report["snapshots"]), figsize=(12, 6), squeeze=False)
    cases = (("actual", "Recorded LR", "#ba3434"),
             ("lr_quarter", "LR × 0.25", "#1972b5"),
             ("lr_tenth", "LR × 0.1", "#34865b"))
    for column, checkpoint in enumerate(report["snapshots"]):
        for key, label, color in cases:
            rows = checkpoint["cases"][key]["steps"]
            x = [0] + [row["epoch"] for row in rows]
            for index, metric in enumerate(("exact_kl", "pg_gain")):
                axes[index, column].plot(x, [0] + [row[metric] for row in rows],
                                          label=label, color=color, linewidth=2)
        axes[0, column].set_title(f"Saved update near {checkpoint['step'] / 1e6:.1f}M steps")
        for index in range(2):
            axes[index, column].grid(alpha=.2)
            axes[index, column].set_xlabel("Optimizer step on the same saved batch")
        axes[0, column].set_ylabel("Exact KL from rollout policy ↓")
        axes[1, column].set_ylabel("Clipped PPO surrogate gain ↑")
        axes[0, column].legend(frameon=False, fontsize=8)
    fig.suptitle("ENN v3: update scale, policy movement and saved-batch surrogate gain", fontsize=13)
    fig.text(.5, .015, "Recorded-LR replay matches saved weights and Adam state exactly. Offline replay does not establish benchmark returns.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .045, 1, .95))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".png"), dpi=180)
    fig.savefig(args.output.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    main()
