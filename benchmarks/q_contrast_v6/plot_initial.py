"""Reproduce the initial control comparison from shared TensorBoard logs."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _runs import RunScalars, find_runs

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = {
    "q_contrast_v1_ppo_ref": "PPO reference",
    "q_contrast_v2_fresh_q": "Fresh Q, fixed penalty",
    "q_contrast_v2_fresh_uncertain": "Fresh Q + uncertainty, fixed penalty",
    "q_contrast_v2_fresh_cv": "Fresh Q + return correction",
}


def ema(steps, values, halflife=100_000):
    out = np.empty_like(values)
    out[0] = values[0]
    for i in range(1, len(values)):
        weight = 1 - np.exp2(-(steps[i] - steps[i - 1]) / halflife)
        out[i] = (1 - weight) * out[i - 1] + weight * values[i]
    return out


fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True)
panels = (
    ("charts/episodic_return", "Training return (EMA half-life 100k)"),
    ("losses/entropy", "Policy entropy"),
    ("losses/approx_kl", "Sampled approximate KL (before final update)"),
    ("uncertainty/supported_fraction", "Supported Q coefficient fraction"),
)
for (pattern, label), color in zip(ARMS.items(), ("#2563eb", "#ef4444", "#8b5cf6", "#059669")):
    runs = find_runs([ROOT / "runs"], [pattern])
    if not runs:
        continue
    scalars = RunScalars(runs[-1])
    for ax, (tag, title) in zip(axes.flat, panels):
        steps, values = scalars.series(tag)
        if not values.size:
            continue
        plotted = ema(steps, values) if tag == "charts/episodic_return" else values
        ax.plot(steps / 1e6, plotted, label=label, color=color, linewidth=1.7)
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(alpha=0.18)
axes[1, 0].set_yscale("log")
axes[1, 0].set_ylim(bottom=1e-7)
axes[1, 1].set_ylim(-0.02, 1.03)
for ax in axes[1]:
    ax.set_xlabel("Environment transitions (millions)")
axes[0, 0].legend(loc="upper left", fontsize=8)
fig.suptitle("Initial Q controls: fast execution, unsuccessful critic-guided control",
             x=0.06, ha="left", fontsize=15)
fig.text(0.06, 0.025,
         "HalfCheetah-v4, seed 1. Curves stop at measured steps. Interrupted runs are not completed 8M runs. Actor penalty was not scale-matched.",
         fontsize=9, color="#475569")
fig.tight_layout(rect=(0, 0.045, 1, 0.94))
fig.savefig(Path(__file__).with_name("initial_controls.png"), dpi=160)
