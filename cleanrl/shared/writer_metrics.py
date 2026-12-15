"""Within-life improvement on the same inherited genomes, before selection."""
import numpy as np


def gains(episodes):
    """Each column is one lifetime, or a matched pair averaged over goals."""
    values = np.asarray(episodes, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 5:
        raise ValueError("Expected five episodes by lifetime")
    change = values - values[:1]
    last = change[-1]
    out = {"last_minus_first": last.mean(), "improved_fraction": (last > 0).mean(),
           "median_gain": np.median(last), "linear_slope": (np.arange(-2, 3) @ values).mean()/10}
    if len(last) > 1:
        out["paired_se"] = last.std(ddof=1)/np.sqrt(len(last))
    for i in range(1, len(change)):
        out[f"episode_{i+1}_minus_first"] = change[i].mean()
        out[f"episode_{i+1}_minus_previous"] = (values[i] - values[i-1]).mean()
    return out


def lifetime_metrics(scores, candidates):
    metrics = {}
    for prefix, data in (("adaptation", scores[:, 2*candidates:]), ("population", scores[:, :2*candidates])):
        repeats = data.reshape(5, 2, -1)
        metrics.update({f"{prefix}/{key}": v for key, v in gains(repeats.mean(1)).items()})
    return metrics
