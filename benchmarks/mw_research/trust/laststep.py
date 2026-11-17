"""Print the latest logged step of charts/episodic_return for the newest run matching a pattern (0 if none)."""
import glob
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
dirs = sorted(glob.glob(f"runs/HalfCheetah-v4__{sys.argv[1]}__1__*"))
step = 0
if dirs:
    ea = EventAccumulator(dirs[-1], size_guidance={"scalars": 0}); ea.Reload()
    if "charts/episodic_return" in ea.Tags()["scalars"]:
        step = ea.Scalars("charts/episodic_return")[-1].step
print(step)
