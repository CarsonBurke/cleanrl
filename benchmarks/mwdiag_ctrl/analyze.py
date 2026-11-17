"""Per-arm lifetime outcomes of the frozen untrained v9 rule under one-at-a-time control offsets.

Per arm (4 independent agents): mean episodic return in the 100k window ending at each budget (mean and
min/max across agents), final-1M mean, collapse events per agent, population concentration, logged controls.
Collapse: on 100k-binned returns, a bin falling below 50% of the running peak (peak >= 1000) after having
been at >= 80% of it; depth = trough / peak until recovery to 80% of the peak.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _runs import find_runs, load_scalars  # noqa: E402

ARMS = ["center", "step005", "step02", "noise005", "noise02", "mom08", "mom095"]
BUDGETS = [250_000, 500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000]
BIN = 100_000
CONTROLS = ["meta/narrow_log_step", "meta/wide_log_step", "meta/narrow_log_sigma", "meta/momentum",
            "meta/meta_steps"]


def agent_dirs(arm):
    names = [f"HalfCheetah-v4__mwdiag_ctrl_{arm}__1__"] + [f"HalfCheetah-v4__mwdiag_ctrl_{arm}_a{k}__1__"
                                                          for k in (1, 2, 3)]
    dirs = []
    for name in names:
        found = find_runs([ROOT / "runs"], [name])
        if found:
            dirs.append(found[-1])
    return dirs


def window(steps, values, end, width=BIN):
    mask = (steps > end - width) & (steps <= end)
    return values[mask].mean() if mask.any() else np.nan


def collapses(steps, values):
    edges = np.arange(BIN, steps.max() + 1, BIN)
    binned = np.array([window(steps, values, e) for e in edges])
    events, peak, armed, low = [], -np.inf, False, None
    for e, r in zip(edges, binned):
        if np.isnan(r):
            continue
        if low is not None:
            low = min(low, r)
            if r >= 0.8 * peak:
                events[-1][2] = low / peak
                low = None
            continue
        if r > peak:
            peak = r
        if r >= 0.8 * peak:
            armed = True
        if armed and peak >= 1000 and r < 0.5 * peak:
            events.append([e, peak, r / peak])
            low, armed = r, False
    if low is not None:
        events[-1][2] = low / peak
    return events


def main():
    for arm in ARMS:
        dirs = agent_dirs(arm)
        if not dirs:
            print(f"{arm}: no runs")
            continue
        curves = [load_scalars(d, {"charts/episodic_return"}).get("charts/episodic_return") for d in dirs]
        curves = [c for c in curves if c is not None and len(c[0])]
        last = min(c[0].max() for c in curves) if curves else 0
        print(f"\n== {arm}  agents={len(curves)}  min_last_step={last / 1e6:.2f}M")
        row = []
        for b in BUDGETS + ["final1M"]:
            vals = [window(s, v, s.max(), 1_000_000) if b == "final1M" else
                    (window(s, v, b) if s.max() >= b - 2 * BIN else np.nan) for s, v in curves]
            vals = np.array(vals)
            label = b if b == "final1M" else f"{b / 1e6:g}M"
            row.append(f"{label}: {np.nanmean(vals):6.0f} [{np.nanmin(vals):5.0f},{np.nanmax(vals):5.0f}]"
                       if np.isfinite(vals).any() else f"{label}: -")
        print("  " + " | ".join(row))
        for k, (s, v) in enumerate(curves):
            ev = collapses(s, v)
            text = ", ".join(f"{e / 1e6:.1f}M(peak {p:.0f}, depth {d:.2f})" for e, p, d in ev) or "none"
            print(f"  agent{k}: peak100k={max(window(s, v, e) for e in np.arange(BIN, s.max() + 1, BIN)):.0f}"
                  f"  collapses: {text}")
        main_log = load_scalars(dirs[0], {"policy/concentration", *CONTROLS})
        conc = main_log.get("policy/concentration")
        if conc is not None and len(conc[0]):
            s, v = conc
            pts = [f"{b / 1e6:g}M:{v[np.searchsorted(s, b, side='right') - 1]:.1f}" for b in BUDGETS if s.max() >= b]
            print("  concentration: " + " ".join(pts))
        ctl = []
        for tag in CONTROLS:
            if tag in main_log and len(main_log[tag][0]):
                vals = main_log[tag][1]
                ctl.append(f"{tag.split('/')[1]}={vals[0]:.4f}..{vals[-1]:.4f}")
        print("  controls: " + " ".join(ctl))


if __name__ == "__main__":
    main()
