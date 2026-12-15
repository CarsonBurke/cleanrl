"""Paired changes across consecutive episodes, by physical horizon."""
import numpy as np

from cleanrl.shared.writer_metrics import gains


def progress(values, *, native=False):
    """Use one column per monitoring lifetime, excluding all search lanes."""
    group = "native1000" if native else "short64"
    metrics = {f"{group}/episode_{i}": row.mean() for i, row in enumerate(values, 1)}
    for i, delta in enumerate(np.diff(values, axis=0), 2):
        tag = f"{group}/ep_{i}_minus_previous"
        metrics[tag] = delta.mean()
        metrics[tag + "_se"] = delta.std(ddof=1) / np.sqrt(len(delta))
    metrics[f"{group}/last_minus_first"] = (values[-1] - values[0]).mean()
    if not native:
        metrics.update({f"adaptation/{k}": v for k, v in gains(values).items()})
    return metrics


def log_progress(log, step, values, *, native=False, skip_existing=False):
    for tag, value in progress(values, native=native).items():
        if skip_existing and tag == "adaptation/last_minus_first":
            continue
        log.add_scalar(tag, value, step)
