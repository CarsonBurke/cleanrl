"""Fits the practice agent (v7's code) offline to the first N steps of a taped life without practice. No environment is touched.

usage (repo root): python benchmarks/practice_critic/refit.py OUT_DIR N [N ...]
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.td7.selves import td7_practice_value_v7 as trainer  # noqa: E402

TAPE = "runs/HalfCheetah-v4__td7_encoder_tape_v1__1__1798200259/life.f32"
UPDATES = 50000


class Silent:
    def add_scalar(self, *_):
        pass


def rows(n):
    """Tape rows [state 18 | action | next 18 | reward | not done] in the practice agent's layout. The tape has sin and cos of pitch last."""
    tape = np.fromfile(TAPE, np.float32, count=44 * n).reshape(n, 44).astype(np.float64)

    def raw(x):
        return np.insert(x[:, :16], 1, np.arctan2(x[:, 16], x[:, 17]), axis=1)

    now, then = raw(tape[:, :18]), raw(tape[:, 24:42])
    change = then - now
    change[:, 1] = (change[:, 1] + np.pi) % (2 * np.pi) - np.pi
    sense = trainer.make_sense(range(8))
    return np.concatenate([sense(now), tape[:, 18:24], sense(then), change, tape[:, 42:]], 1).astype(np.float32), now


def main():
    out = Path(sys.argv[1])
    configure_runtime()
    device = torch.device("cuda")
    for n in map(int, sys.argv[2:]):
        torch.manual_seed(1)
        agent = trainer.TD7Agent(25, 6, 17, 1000, trainer.Args(buffer_size=n), device, Silent())
        data, now = rows(n)
        for start in range(0, n, 1000):
            block = data[start : start + 1000]
            agent.staging_np[: len(block)] = block
            agent.staged = len(block)
            agent.flush()
        for _ in range(UPDATES):
            agent.train()
        torch.save({name: getattr(agent, name).state_dict() for name in ("actor", "encoder", "fixed_encoder", "critic")}
                   | {"change_scale": agent.change_scale, "positions": list(range(8))}, out / f"fit_{n}.pt")
        np.save(out / f"fit_{n}.states.npy", now[np.random.default_rng(1).permutation(n)[:2000]])
        print(n, dict(zip(agent.metric_names, agent.metrics.tolist())), flush=True)


if __name__ == "__main__":
    main()
