"""Stage-1 statistics of a hindsight_writer_v1 run: paired scores with circular block-bootstrap intervals.

Scores are divided by the lagged judge scale, so they read as the cosine-like alignment of a unit-KL step with g_real."""
import argparse
from pathlib import Path

import numpy as np


def interval(x, block, draws=10_000, seed=0):
    """Mean and 95% circular block-bootstrap interval over consecutive rollouts."""
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    starts = rng.integers(len(x), size=(draws, int(np.ceil(len(x) / block))))
    index = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, : len(x)] % len(x)
    low, high = np.quantile(x[index].mean(1), (0.025, 0.975))
    return x.mean(), low, high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--first", type=int, default=200)
    parser.add_argument("--last", type=int, default=974)
    parser.add_argument("--block", type=int, default=20)
    options = parser.parse_args()
    data = dict(np.load(options.run / "hw_records.npz"))
    keep = (data["iteration"] >= options.first) & (data["iteration"] <= options.last)
    data = {k: v[keep] for k, v in data.items()}
    scale = data["judge_scale"]
    print(f"rollouts {int(data['iteration'][0])}-{int(data['iteration'][-1])}, n={keep.sum()}, block={options.block}")

    def show(name, x):
        mean, low, high = interval(x, options.block)
        quarters = " ".join(f"{q.mean():+.4f}" for q in np.array_split(x[np.isfinite(x)], 4))
        print(f"{name:38s} {mean:+.5f} [{low:+.5f}, {high:+.5f}] z={mean / max((high - low) / 3.92, 1e-300):+5.1f}  quarters {quarters}")

    for judge in ("lam97", "lam1", "shuffle", "sign"):
        s = {k: data[f"score/{k}_{judge}"] / scale for k in ("ordinary", "writer", "planted_ordinary", "planted_writer", "small")}
        show(f"{judge}: ordinary", s["ordinary"])
        show(f"{judge}: writer - ordinary", s["writer"] - s["ordinary"])
        show(f"{judge}: planted writer - planted ordinary", s["planted_writer"] - s["planted_ordinary"])
        show(f"{judge}: clean ordinary - planted ordinary", s["ordinary"] - s["planted_ordinary"])
        show(f"{judge}: small critic", s["small"])
    show("lam97: gain - ordinary", (data["score/gain_lam97"] - data["score/ordinary_lam97"]) / scale)
    for judge in ("lam97", "lam1"):
        for lag in (1, 2, 4, 10):
            show(f"{judge}: critic +{lag} (leaks) - at the time", data[f"lag{lag}/main_{judge}"] / scale)
        for lag in (1, 2, 4, 10):
            show(f"{judge}: withheld +{lag} - at the time", data[f"lag{lag}/small_{judge}"] / scale)
    print()
    for key in sorted(k for k in data if k.split("/")[0] in {"survive", "cross_kl", "exact_kl", "solver", "timing", "actor"}
                      or k in {"m_var", "r_var", "m_mean", "r_mean", "gain", "change_power", "cosine", "charts/interval_SPS", "judge_scale"}):
        x = data[key]
        print(f"{key:28s} mean {np.nanmean(x):.4g}  quarters " + " ".join(f"{np.nanmean(q):.4g}" for q in np.array_split(x, 4)))


if __name__ == "__main__":
    main()
