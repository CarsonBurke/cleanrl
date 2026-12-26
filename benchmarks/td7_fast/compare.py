"""The stacked trainer's arms against the single trainers' recorded runs (seed 1) at matched steps. usage: python benchmarks/td7_fast/compare.py [exp name of the stack]"""
import glob, sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

NAME = sys.argv[1] if len(sys.argv) > 1 else "td7_practice_stack_v1"
OLD = dict(control="td7_practice_control_v2__1__1798212896", v11="td7_practice_value_v11__1__1798212871", control_fine="td7_practice_control_v2_fine__1__1798215152",
           v11_fine="td7_practice_value_v11_fine__1__1798215152", control_one_update="td7_practice_control_v1__1__1798206966")


def scalars(folder):
    e = EventAccumulator(folder, size_guidance={"scalars": 0})
    e.Reload()
    return {tag: ([x.step for x in e.Scalars(tag)], [x.value for x in e.Scalars(tag)]) for tag in e.Tags()["scalars"]}


def around(run, tag, step, width=20000):
    if tag not in run:
        return float("nan")
    at, x = map(np.array, run[tag])
    near = (at > step - width) & (at <= step + 1)
    return x[near].mean() if near.any() else float("nan")


def lived(run, step):
    """Pay of all episodes lived up to then; the oldest runs did not log the sum."""
    at, x = map(np.array, run["life/mixed_return"])
    return x[at < step].sum()


for arm in ("control", "v11", "control_fine", "v11_fine", "control_one_update", "uniform", "uniform_fine", "v11_stay", "v11_stay_fine", "control_one_update_fine"):
    folders = sorted(glob.glob(f"runs/*__{NAME}_{arm}__1__*"))
    runs = {"stack": scalars(folders[-1])} if folders else {}
    if arm in OLD:
        runs["old"] = scalars(glob.glob(f"runs/*__{OLD[arm]}")[0])
    for name, run in runs.items():
        pay = " ".join(f"{around(run, 'charts/episodic_return', s * 1000):7.0f}" for s in (50, 100, 200, 300, 400, 500))
        life = " ".join(f"{lived(run, s * 1000) / 1e6:5.2f}" for s in (100, 200, 300, 400, 500))
        more = " ".join(f"{around(run, tag, 500000, 100000):8.3g}" for tag in ("losses/critic_loss", "losses/encoder_loss", "losses/actor_loss", "charts/sigma_mean", "charts/max_target"))
        print(f"{arm:19s}{name:6s} pay {pay} | life pay (M) {life} | last 100k: {more}")
print("pay: mean of the evaluations in the 20k steps up to 50k, 100k, 200k, 300k, 400k, 500k; losses: critic, encoder, actor; sigma; highest target")
