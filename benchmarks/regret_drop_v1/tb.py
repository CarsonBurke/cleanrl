"""TensorBoard logging for the bandit runs; x axis is lives lived. `python tb.py JOB...` mirrors mlq logs of runs that only printed JSON."""
import json, re, subprocess, sys, time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

RUNS = Path(__file__).resolve().parents[2] / "runs"


def open_run(name, pulls=60, seed=1, stamp=None):
    return SummaryWriter(str(RUNS / f"Bandit2-H{pulls}__{name}__{seed}__{int(stamp or time.time())}"))


def log(writer, row, pulls=60, wall=None):
    step = row["lives"]
    writer.add_scalar("bandit/regret", row["regret"], step, walltime=wall)
    writer.add_scalar("charts/episodic_return", pulls * 2 / 3 - row["regret"], step, walltime=wall)
    for key in ("judge_corr", "var_ratio", "regret_sampled", "sigma"):
        if key in row:
            writer.add_scalar(f"bandit/{key}", row[key], step, walltime=wall)
    for key in ("spread", "b", "tau_t"):
        for i, value in enumerate(row.get(key, ())):
            writer.add_scalar(f"bandit/{key}_{('start', 'quarter', 'half', 'end')[i]}", value, step, walltime=wall)
    for key, value in row.get("push", {}).items():
        writer.add_scalar(f"bandit/push_{key}", value[0], step, walltime=wall)
    writer.flush()


def mirror(jobs):
    now, state = time.time(), {}
    while jobs:
        for job in list(jobs):
            head = subprocess.run(["mlq", "show", job], capture_output=True, text=True).stdout.splitlines()[0]
            text = subprocess.run(["mlq", "logs", job], capture_output=True, text=True).stdout
            rows = [json.loads(l) for l in text.splitlines() if l.startswith("{") and l.endswith("}")]
            if rows and job not in state:
                start = now - rows[-1]["seconds"]
                state[job] = [open_run(re.search(r"\[(.+?)\]", head)[1], stamp=start), 0, start]
            if rows:
                writer, done, start = state[job]
                for row in rows[done:]:
                    log(writer, row, wall=start + row["seconds"])
                state[job][1] = len(rows)
            if not re.search(r"— (running|queued|waiting)", head):
                if job in state:
                    state[job][0].close()
                jobs.remove(job)
        time.sleep(3 if jobs else 0)


if __name__ == "__main__":
    mirror(sys.argv[1:])
