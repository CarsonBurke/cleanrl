"""What hope does on recorded lives: test 3 of LOOP_LEARNER.md. The graph and its solver are those of loops.py. usage (repo root): python benchmarks/whole_life_v1/loop_tape.py [dense]"""

import sys

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/whole_life_v1"]
from loops import Graph, life, raw_metric  # noqa: E402


def entries(name):
    """Visits to the back (within .1 of half a turn, after having been further than .25 from it), and what became of each within 100 steps."""
    x = life(name)
    n = len(x["s"]) // 1000 * 1000
    pitch = np.unwrap(np.c_[x["s"][:n, 1], x["z"][:n, 1]].reshape(-1, 2000), axis=1)[:, ::2] / (2 * np.pi)  # within an episode
    out = []
    for e, turn in enumerate(pitch):
        off, t = True, 0
        while t < 1000:
            d = turn[t] - np.floor(turn[t]) - 0.5
            if off and abs(d) < 0.1:
                off, path = False, turn[t : t + 100] - turn[t] + d
                out.append((1000 * e + t, path.max() > 0.4, path.min() < -0.4, turn[t] > (turn[t - 1] if t else 0)))
            elif abs(d) > 0.25:
                off = True
            t += 1
    on = np.abs(pitch % 1 - 0.5) < 0.25
    return np.array(out, dtype=float).reshape(-1, 4), on.ravel()


def dense():
    """Added after the first table: the graph of loops.py keeps 64 to 192 joins a step, so hope at a wide reach could be cut short. Here every join within reach, over the last 20k steps before t."""
    x = life("tape")
    n = len(x["pay"]) // 1000 * 1000
    print("best episode by 50k 100k 200k 500k 1M:", *[f"{x['pay'][:t].reshape(-1, 1000).mean(1).max():.1f}" for t in (50000, 100000, 200000, 500000, min(n, 1000000))])
    embed = raw_metric(x["s"])
    for t in (50000, 100000, 200000):
        i = slice(t - 20000, t)
        here, there, pay = embed(x["s"][i]), embed(x["z"][i]), torch.tensor(x["pay"][i], device="cuda").float()
        d = torch.cdist(there, here) / (there - here).norm(dim=1).median()
        own = torch.arange(20000, device="cuda")
        own = own[own % 1000 != 999]
        d[own, own + 1] = 0
        line = f"  last 20k before {t}: greatest pay of one step {pay.max():.1f}; best loop with free joins up to"
        for reach in (0.0, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0):
            shut, v, mark = d > reach, torch.zeros(20000, device="cuda"), None
            for k in range(1200):
                v = pay + v.expand(20000, -1).masked_fill(shut, -1e9).amax(1)
                if k == 599:
                    mark = v.max().item()
            line += f" {reach}: {(v.max().item() - mark) / 600:.1f}" if v.max() > -1e6 else f" {reach}: none"
        print(line, flush=True)


def main():
    print("b. visits to the back, and returns to the feet within 100 steps of coming there")
    for name in ("tape", "own", "p2"):
        v, on = entries(name)
        for way, col in (("forwards", 1), ("backwards", 2)):
            hit = np.flatnonzero(v[:, col])
            if len(hit):
                k = hit[0]
                print(f"  {name:5s} {way:9s} first at step {int(v[k, 0]):7d}, after {k} visits and {int(on[: int(v[k, 0])].sum())} steps upside down; in the next 100 visits {int(v[k + 1 : k + 101, col].sum())} more")
            else:
                print(f"  {name:5s} {way:9s} never in {len(on)} steps, {len(v)} visits, {int(on.sum())} steps upside down")

    print("a. best loop in the plain life's record; joins cost their width in time (priced) or nothing (hoped)")
    x = life("tape")
    embed = raw_metric(x["s"])
    for t in (50000, 100000, 200000):
        s, z, pay = x["s"][:t], x["z"][:t], x["pay"][:t]
        episodes = pay.reshape(-1, 1000).mean(1)
        best = np.isin(np.arange(t) // 1000, np.argsort(episodes)[-(len(episodes) // 10) :])
        run = np.convolve(pay, np.ones(30) / 30, "valid").max()
        g = Graph(embed(s), embed(z), pay)
        print(f"  first {t}: best episode {episodes.max():.1f} per step, best 30 steps in a row {run:.1f}")
        for reach in (0.3, 0.5, 1.0, 1.5):
            line = f"    reach {reach:.1f}: "
            for name, price in (("priced", 1.0), ("hoped", 0.0)):
                found = g.best(reach, price=price)
                if found["loop"] is None:
                    line += f"{name} none; "
                    continue
                i, k = found["loop"][:, 0], found["loop"][:, 1]
                far = g.far[torch.as_tensor(i).cuda(), torch.as_tensor(k).cuda()].cpu().numpy()
                joined, j = far > 0, np.roll(i, -1)
                line += f"{name} {found['rate']:.1f} (to {found['bound']:.1f}), {len(i)} steps, {joined.sum()} joins of {far[joined].mean() if joined.any() else 0:.2f}, both ends on running steps {np.mean(best[i[joined]] & best[j[joined]]) if joined.any() else 0:.2f}; "
            print(line, flush=True)
        del g
        torch.cuda.empty_cache()


if __name__ == "__main__":
    dense() if "dense" in sys.argv else main()
