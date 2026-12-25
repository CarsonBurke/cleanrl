"""P3: in existing practice runs, does winding rate rise before return? Reads TensorBoard logs only."""
import glob, sys, numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for d in sorted(glob.glob("runs/HalfCheetah-v4__td7_selves_v2_pitch_*")) + sorted(glob.glob("runs/HalfCheetah-v4__td7_stream_v1_roll__*")):
    ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
    tags = ea.Tags()["scalars"]; print("\n" + d.split("/")[-1], len(tags))
    keep = [t for t in tags if any(k in t.lower() for k in ("pitch", "turn", "return", "roll", "spin"))][:14]
    for t in keep:
        e = ea.Scalars(t); s = np.array([x.step for x in e]); v = np.array([x.value for x in e])
        pts = [25e3, 50e3, 1e5, 1.5e5, 2e5, 3e5, 4e5, 6e5, 1e6, 2e6]
        out = [f"{v[np.abs(s-p) <= max(10e3, .05*p)].mean():.2f}" if (np.abs(s-p) <= max(10e3, .05*p)).any() else "-" for p in pts]
        print(f"  {t[:44]:44s} " + " ".join(f"{o:>8s}" for o in out))
