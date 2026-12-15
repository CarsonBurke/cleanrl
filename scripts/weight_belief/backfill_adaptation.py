"""Reconstruct within-life changes for completed hidden-direction runs only."""
from pathlib import Path

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.writer_metrics import gains, lifetime_metrics
from scripts._runs import load_scalars


def main():
    for path in sorted(Path("runs").glob("HiddenDirectionFullHC__evolved_writer_hc_v*")):
        data = load_scalars(path)
        if not data or "adaptation/last_minus_first" in data:
            continue
        steps, generations = data["evolution/generation"]
        n = int(steps[0] // 5000)
        candidates = (n - 16)//2
        saved = path / "scores.npy"
        raw = np.load(saved) if saved.exists() else []
        changes = []
        with SummaryWriter(str(path), filename_suffix=".adaptation") as log:
            for i, step in enumerate(steps):
                if i < len(raw):
                    scores = raw[i]
                    metrics = lifetime_metrics(scores, candidates)
                    for key, block in zip(("forward", "backward"), np.split(scores[:, -16:], 2, axis=1)):
                        metrics[f"{key}/last_minus_first"] = gains(block)["last_minus_first"]
                else:
                    episodes = np.array([data[f"episode/{j}"][1][i] for j in range(1, 6)])
                    metrics = {"adaptation/" + k: v for k, v in gains(episodes[:, None]).items()
                               if k not in ("median_gain", "improved_fraction")}
                for k, v in metrics.items():
                    log.add_scalar(k, v, int(step))
                changes.append(metrics["adaptation/last_minus_first"])
        np.testing.assert_allclose(load_scalars(path)["adaptation/last_minus_first"][1], changes, atol=.001)
        print(path.name, "generations", len(generations), "last", round(changes[-1], 2),
              "last ten mean", round(np.mean(changes[-10:]), 2))


if __name__ == "__main__":
    main()
