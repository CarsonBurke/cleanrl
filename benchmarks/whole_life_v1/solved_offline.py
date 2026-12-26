"""Before the lives: TD7's claim and its last layer solved over the life so far, on recorded lives, read against the pay that then came.

    mlq submit --name solved_offline --max-parallel-runs 6 --cpus 2 --cwd $PWD -- .venv/bin/python -u benchmarks/whole_life_v1/solved_offline.py

At each moment the run's own saved networks; facts: all rows before it; read on the first 700 steps of the next episode, which those very weights lived.
"""

import glob
import time

import numpy as np
import torch

from cleanrl.shared.td7_solved import SolvedArm, SolvedTD7
from cleanrl.td7.fast.td7_practice_stack_v3 import initial_networks

T, GAMMA = 1000, 0.99
torch.manual_seed(1)
arms = 4
learner = SolvedTD7([SolvedArm(solve="today")] * arms, [initial_networks(1, 25, 6, 18)] * arms, 25, 6, 18, 201_000, T, compile=False)
runs = [sorted(glob.glob(f"runs/HalfCheetah-v4__whole_life_rec_v1_control_{n}__1__*"))[-1] for n in (301, 302, 303)]
forms = [("TD7's own", None)] + [((solve, form, ridge), 2) for solve in ("today", "lived") for form in ("instrument", "error") for ridge in (1.0, 100.0, 10000.0)]
forms += [(("today", "instrument", 1.0), 1), (("today", "instrument", 1.0), 6)]
table = {}


def rows_of(x):
    obs = x["obs"].astype(np.float64)
    see = lambda o: np.concatenate([np.sin(o[:, :8]), np.cos(o[:, :8]), o[:, 8:]], 1)
    after = obs + x["change"]
    goes = x["episode"][1:] == x["episode"][:-1]
    after[:-1][goes] = obs[1:][goes]  # as the learner holds them: the next row's own state, not rounded twice
    return torch.from_numpy(np.concatenate([see(obs), x["action"], see(after), x["change"], x["pay"][:, None], 1.0 - x["broke"][:, None]], 1).astype(np.float32)).cuda()


for run in runs:
    x = np.load(f"{run}/steps.npy", mmap_mode="r")[:206_000]
    rows = rows_of(x)
    learner.rows[0, :201_000] = rows[:201_000]
    for c in (50, 75, 100, 150, 200):
        saved = torch.load(f"{run}/pay_{c * T}.cleanrl_model", map_location="cpu", weights_only=False)
        for net in ("actor", "encoder", "fixed_encoder", "critic"):
            learner._write(net, 0, saved[net])
        learner.size[0] = c * T
        now = rows[c * T : (c + 1) * T][None]
        state, act = now[..., :25], now[..., 25:31]
        ahead = now[0, :, -2].double().clone()
        for t in range(T - 2, -1, -1):
            ahead[t] += GAMMA * ahead[t + 1]
        ahead = ahead[:700]
        mean = learner.policy([0], state)
        here = learner.keys([0], state, act)
        near = (mean[:, :, None] + 0.2 * (2 * torch.rand(1, T, 64, 6, device="cuda") - 1)).clamp(-1, 1).flatten(1, 2)
        near = learner.keys([0], state.repeat_interleave(64, 1), near)
        bare, wild = learner.keys([0], state, mean), learner.keys([0], state, 2 * torch.rand_like(mean) - 1)
        reads = {solve: learner.read([0], solve) for solve in ("today", "lived")}
        for f, rounds in forms:
            w = learner.own_last_layer([0]) if rounds is None else learner.solve([0], *f, rounds, reads[f[0]])[0]
            say = lambda keys: torch.einsum("ajnd,ajd->n", keys.double(), w) / 2  # noqa: E731
            claim = say(here)[:700]
            miss = claim - ahead
            table.setdefault((f, rounds), {}).setdefault(c, []).append(torch.stack([
                (miss - miss.mean()).square().mean() / ahead.var(), claim.mean() / ahead.mean(),
                (say(near).view(T, 64).amax(1) - say(bare)).mean() / ahead.std(), (say(bare) - say(wild)).mean() / ahead.std(), w.norm() / learner.own_last_layer([0]).norm()]).cpu())
print("over 3 lives, at", (50, 75, 100, 150, 200), "k acts. Unexplained share inside the episode | claim over what came | best of 64 acts within .2 of the policy's, over the policy's, in spreads of what came | the policy's act over a random one | size of the layer over TD7's")
for (f, rounds), at in table.items():
    print(f"{str(f):36} {rounds or '':1}", " | ".join(" ".join(f"{torch.stack(at[c])[:, i].mean():7.2f}" for c in at) for i in range(5)))
for k in range(arms):
    learner.rows[k] = learner.rows[0]
    for net in ("actor", "encoder", "fixed_encoder", "critic"):
        learner._write(net, k, saved[net])
for n in (26, 50, 100, 200):
    for ks in ([0], list(range(arms))):
        for k in ks:
            learner.size[k] = n * T
        for turn in range(4):
            torch.cuda.synchronize(), (began := time.perf_counter())
            learner.adopt(ks, learner.solve(ks)[0])
            torch.cuda.synchronize()
        print(f"solve over {n}k rows, {len(ks)} arms: {(time.perf_counter() - began) * 1e3:.1f} ms")
print(f"greatest memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")
