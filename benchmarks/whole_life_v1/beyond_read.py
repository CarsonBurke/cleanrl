"""Before any run: what a rule "practise what an own past episode did beyond what the pay self does now" would have said in the fine lives on file (v5, v6, v7).
S an unbroken episode's net change over its T acts, C one act's second moment (all acts so far), s the pay self's mean change an act, e.C^-1.f the measure.
  g = S - T s,  w = max(0, S.C^-1.g),  share left = sum w / sum S.C^-1.S.   A want: m = C^-1 g (as asked) or C^-1 S (the episode's own direction).
Every 50k acts to 500k.
1. s, as whole turns of the pitch per 1000 acts. ``true``: the saved pay self in its own physics, with its noise, 10 whole episodes, never told to the life. From records:
   pay   the pay stretches of the last 50k acts; ``late``: only acts 100 or more after pay took over; ``fresh``: only acts since a reset that fell under pay
   critic (1 - gamma) times the critic's totals of the changes under pay with pay's act, at the states of the last 5 episodes; ``c.pay``: those lived under pay; ``c.start``: first acts
2. The share left (1 when nothing is taken over) with each s; ``capped``: no episode counts for more than itself, w <= S.C^-1.S, with s = pay.
3. What would be wanted, with s = true: weight on forward pitch, squared part of the want that is pitch, directions (1 = all wants the same); for g and for S.
usage: python benchmarks/whole_life_v1/beyond_read.py [--threads N]"""

import argparse
import glob
import json
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from cleanrl.shared.hc_lives import Bodies  # noqa: E402
from cleanrl.td7.selves import td7_practice_value_v11 as single  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--threads", type=int, default=10)
threads = parser.parse_args().threads
torch.set_num_threads(threads)
NAMES = ["v5_apart_fine_1", "v5_apart_fine_2", "v5_apart_fine_3", "v6_drawn_fine_21", "v6_drawn_fine_22", "v6_lived_fine_14", "v6_lived_fine_15", "v6_lived_fine_16", "v6_lived_fine_21",
         "v6_lived_fine_22", "v7_forward_14", "v7_forward_16", "v7_forward_22", "v7_ended_14", "v7_ended_16", "v7_ended_21", "v7_ended_22"]
PAY, PITCH, GAMMA = np.eye(18, dtype=np.float32)[0], 1, 0.99
sense = single.make_sense(range(8))


def flat(saved):
    """The weights that act, as hc_lives.c reads them."""
    encoder, actor = saved["fixed_encoder"], saved["actor"]
    parts = [encoder[f"zs{i}.{p}"].T if p == "weight" else encoder[f"zs{i}.{p}"] for i in (1, 2, 3) for p in ("weight", "bias")]
    parts += [actor[f"l{i}.{p}"].T if p == "weight" else actor[f"l{i}.{p}"] for i in (0, 1, 2) for p in ("weight", "bias")]
    parts += [torch.cat([actor["l3.weight"], actor["l3_logstd.weight"]]).T, torch.cat([actor["l3.bias"], actor["l3_logstd.bias"]])]
    return torch.cat([x.reshape(-1) for x in parts]).numpy().astype(np.float32)


def true_rate(saved, n=10):
    noise = np.random.default_rng(0).standard_normal((n, 1000, 6), dtype=np.float32)
    bodies = Bodies([90000 + i for i in range(n)], [8] * n, seeded_start=True)
    _, first, final = bodies.live(range(n), policy=[flat(saved)] * n, wants=[PAY] * n, noise=list(noise), threads=threads)
    return (final - first).mean(0) / 1000


@torch.no_grad()
def critic_rates(saved, obs, groups):
    encoder, actor, critic = single.Encoder(25, 6), single.Actor(25, 6, 18, state_dependent=True), single.TwinCritic(25, 6, 18)
    encoder.load_state_dict(saved["fixed_encoder"]), actor.load_state_dict(saved["actor"]), critic.load_state_dict(saved["critic"])
    state, want = torch.from_numpy(sense(obs)), torch.from_numpy(PAY).expand(len(obs), -1)
    zs = encoder.zs(state)
    act = actor(state, zs, want)
    act = act[0] if isinstance(act, tuple) else act
    psi = critic(state, act, encoder.zsa(zs, act), zs, want).mean(1)[:, 1:] / saved["change_scale"]
    return [(1 - GAMMA) * psi[torch.from_numpy(g)].double().mean(0).numpy() if g.any() else np.full(17, np.nan) for g in groups]


def left(S, T, inverse, s, cap=False):
    whole = np.einsum("ei,ij,ej->e", S, inverse, S)
    w = np.maximum(0, whole - T * (S @ inverse @ s))
    return (np.minimum(w, whole) if cap else w), whole


ends = np.arange(50000, 500001, 50000)
for name in NAMES:
    run = glob.glob(f"runs/HalfCheetah-v4__td7_practice_stack_{name}__1__*")[0]
    x = np.load(f"{run}/steps.npy", mmap_mode="r")
    change, place, obs = np.asarray(x["change"], float), np.asarray(x["place"]), x["obs"]
    rows = [json.loads(line) for line in open(f"{run}/episodes.jsonl")]
    step, sums, acts = np.array([r["step"] for r in rows]), np.array([r["change"] for r in rows]), np.array([r["steps"] for r in rows], float)
    under, since = np.zeros(len(x), bool), np.zeros(len(x), int)  # pay lives this act; how long it has without a break
    for r in (json.loads(line) for line in open(f"{run}/stretches.jsonl")):
        a, b = r["step"] - r["steps"], r["step"]
        if r["ray"] == -1:
            under[a:b], since[a:b] = True, np.arange(b - a) + (since[a - 1] + 1 if a and under[a - 1] else 0)
    at, turns, shares, wants = np.arange(len(x)), [], [], []
    for e in ends:
        window, C = (at >= e - 50000) & (at < e) & under, change[:e].T @ change[:e] / e
        inverse = np.linalg.inv(C)
        saved = torch.load(f"{run}/pay_{e}.cleanrl_model", map_location="cpu", weights_only=False)
        last = slice(e - 5000, e)
        rate = lambda keep: change[keep].mean(0) if keep.sum() >= 500 else np.full(17, np.nan)
        estimates = [true_rate(saved), rate(window), rate(window & (since >= 100)), rate(window & (place <= since))]
        estimates += critic_rates(saved, np.asarray(obs[last]), [np.ones(5000, bool), under[last], place[last] < 10])
        turns.append([1000 * s[PITCH] / (2 * np.pi) for s in estimates])
        S, T = sums[step <= e], acts[step <= e]
        share = lambda s, cap=False: np.nan if np.isnan(s).any() else np.divide(*(v.sum() for v in left(S, T, inverse, s, cap)))
        shares.append([share(s) for s in estimates] + [share(estimates[1], True)])
        size, line = np.sqrt(np.diag(C)), []
        for beyond, cap in ((True, False), (False, True)):
            w, _ = left(S, T, inverse, estimates[0], cap)
            m = ((S - T[:, None] * estimates[0] if beyond else S) @ inverse) * size  # in the critic's units
            m /= np.linalg.norm(m, axis=1, keepdims=True)
            p = w / max(w.sum(), 1e-300)
            moment = (m * p[:, None]).T @ m
            line += [p @ (m[:, PITCH] > 0), moment[PITCH, PITCH], 1 / (moment**2).sum(), p @ (T * 0 + (step[step <= e] <= 25000))]
        wants.append(line)
    print(f"{name}   at {' '.join(f'{e // 1000:6d}k' for e in ends)}")
    for table, labels, f in ((turns, ("true", "pay", "pay late", "pay fresh", "critic", "c.pay", "c.start"), "7.1f"), (shares, ("true", "pay", "pay late", "pay fresh", "critic", "c.pay", "c.start", "pay capped"), "7.3f"),
                             (wants, ("g forward", "g pitch", "g dirs", "g random", "S forward", "S pitch", "S dirs", "S random"), "7.2f")):
        for i, label in enumerate(labels):
            print(f"   {'turns' if table is turns else 'left ' if table is shares else 'want '} {label:10} {' '.join(f'{row[i]:{f}}' for row in table)}")
    sys.stdout.flush()
