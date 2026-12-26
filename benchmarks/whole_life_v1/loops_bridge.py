"""Frozen data of the second relived life, in which the body never got from its back to its feet, plus a few recorded steps of the first life: those that get it there, or as many others. See LOOPS.md.

usage (repo root): python benchmarks/whole_life_v1/loops_bridge.py rows | bridge [SEED] | others [SEED] | second SEED      saves /var/tmp/practice_updates/{bridge,others}_1_{0 ... 100}.pt; then practice_updates/starts.py on them
"""

import sys

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/practice_critic", "benchmarks/practice_updates"]
FORK, SECOND = "/var/tmp/infogain/own/fork.pt", "/var/tmp/infogain/own_p2/fork.pt"


def bridges(rows):
    """Passages of the first life from the back to the feet, forwards, as event.py counts them: on the back (.4 to .6 of a turn), .4 of a turn further within 100 steps. One for each episode that has any: from the last such step on the back until half a
    turn is done, at most 20 steps more. As many others: a stretch of the same length in the same episode, never between .6 and .95 of a turn."""
    turned = np.cumsum(rows[:, 57].astype(float).reshape(-1, 1000), 1) / (2 * np.pi)
    rng, over, others = np.random.default_rng(1), [], []
    for e, turn in enumerate(turned):
        gone = lambda t: turn[t : t + 100] - np.floor(turn[t]) - 0.5  # noqa: E731
        starts = [t for t in np.flatnonzero(np.abs(turn % 1 - 0.5) < 0.1) if gone(t).max() > 0.4]
        if not starts:
            continue
        t = starts[-1]
        up = int(np.argmax(gone(t) > 0.4))
        feet = np.flatnonzero(turn[t + up : t + up + 20] - np.floor(turn[t]) > 1)
        piece = np.arange(t, min(t + up + (feet[0] if len(feet) else 20) + 1, 1000))
        between, n = ((turn % 1) > 0.6) & ((turn % 1) < 0.95), len(piece)
        between[piece] = True
        u = rng.choice([u for u in range(1000 - n) if not between[u : u + n].any()])
        over.append(1000 * e + piece), others.append(1000 * e + np.arange(u, u + n))
    return over, others


def main(arm, seed=1):
    rows = torch.load(FORK, map_location="cpu", weights_only=False)["storage"].numpy()
    over, others = bridges(rows)
    if arm == "rows":
        for name, pieces in (("bridge", over), ("others", others)):
            print(name, sum(map(len, pieces)), "steps:", [(int(p[0]), int(p[-1])) for p in pieces])
        return
    from learn import Probe, further, life, snapshot

    fork = torch.load(SECOND, map_location="cpu", weights_only=False)
    g = life.agent()
    probe = Probe(g, fork["storage"].numpy())
    life.load(g, fork)
    if arm == "second":  # the second life alone, as practice_updates/second.py, with another seed of the batches
        return further(g, fork, arm, seed, 100, probe)
    chosen = rows[np.concatenate(over if arm == "bridge" else others)]
    g.staging_np[: len(chosen)], g.staged = chosen, len(chosen)
    g.flush()
    assert g.size == 100000 + len(chosen)
    further(g, snapshot(g), arm, seed, 100, probe)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
