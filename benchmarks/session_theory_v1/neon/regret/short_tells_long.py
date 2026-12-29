"""On our own lives, how short a stretch already says whether a learnt change of the rule is good over a long one?

16 saved lives, rules saved after episodes 2, 5, 10, 15, 19, 29, 39, 49.  For each neighbouring pair (old, new), 24 places from
the last two episodes lived before the old one was saved; from each, both rules are held for 1,000 turns in the simulator
with their act noise of .1, the same draws for both (a measurement; nothing goes back).  D_h is new less old in summed
pay over h turns.  The places are split in two halves: D_h read on one half is set against D_1000 on the other, so
luck of the place is not shared; D_1000 against D_1000 across halves is the most that could be had.
Second pass, added after the first had been read: each length's own repeatability across halves, so that noise can be told from
a real difference; and pay and pitch in stretches of 100 turns, to see whether rollouts that end up on their back carry the
long difference.  Guess for that (lead): they carry over half of what 100 turns miss in the late pairs (40%).
It tests held rules only (44's premise), not a learner that goes on learning, and places the OLD rule met.

Guesses fixed before running (lead, 29 Dec): sign of D_h right on D_1000 at h = 10 in under 65% of pairs (60%); at h = 100
in over 80% (60%); the least h with .9 of the ceiling in correlation lies in 30 to 100 (50%); short reads do worse in the
late pairs than in the early (65%); the pooled increments do not fall steadily, new rules pay to get going (55%).
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import torch
from mujoco import rollout
from torch.func import functional_call, stack_module_state, vmap

sys.path[:0] = [os.getcwd()]
from cleanrl.one_life_neural_v5_lives import ActorNet  # noqa: E402

HOME, EPS, PLACES, TURNS, THREADS, SIG = "/var/tmp/oab/lead", (2, 5, 10, 15, 19, 29, 39, 49), 24, 1000, 10, .1
HS = (1, 3, 10, 20, 30, 50, 100, 200, 300, 500, 1000)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    began, rng = time.time(), np.random.default_rng(0)
    lives = torch.load(f"{HOME}/how_unsure/natural.pt", map_location="cpu", weights_only=False)["lives"]
    C = [[torch.load(f"{HOME}/{n}/ckpt_ep{e:02d}.pt", map_location="cpu", weights_only=False) for e in EPS] for n in lives]
    starts, who = [], []
    for i, n in enumerate(lives):
        S = torch.load(f"{HOME}/{n}/life_rows.pt", map_location="cpu", weights_only=False, mmap=True)["S"]
        for p in range(len(EPS) - 1):
            end = C[i][p]["step"]
            starts.append(S[torch.from_numpy(rng.integers(end - 2000, end, PLACES))].double().numpy())
            who.append((i * len(EPS) + p, i * len(EPS) + p + 1))
    W, flat = len(who), [c for row in C for c in row]
    heads = []
    for j in np.array(who).T.reshape(-1):                                   # all old rules, then all new
        a = ActorNet(17, 6, 128); a.load_state_dict(flat[j]["actor"]); heads.append(a.net)
    om, sd = (torch.stack([flat[j][k].float() for j in np.array(who).T.reshape(-1)])[:, None] for k in ("obs_mean", "obs_std"))
    Pr, hd = stack_module_state(heads)[0], heads[0]
    act = vmap(lambda p, x: functional_call(hd, p, (x,)))
    model = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(__import__("gymnasium").__file__), "envs/mujoco/assets/half_cheetah.xml"))
    datas, B = [mujoco.MjData(model) for _ in range(THREADS)], 2 * W * PLACES
    state = np.zeros((B, model.nq + model.nv)); state[:, 1:] = np.tile(np.stack(starts), (2, 1, 1)).reshape(B, 17)
    turn = lambda d, st, u: rollout.rollout(model, d, st, np.repeat(u[:, None], 5, 1))[0][:, -1]
    pay, up = np.empty((TURNS, B)), np.empty((TURNS, B), np.float32)
    with ThreadPoolExecutor(THREADS) as pool:
        for t in range(TURNS):
            o = torch.from_numpy(state[:, 1:].astype(np.float32)).view(2 * W, PLACES, 17)
            z = np.tile(rng.normal(size=(1, W, PLACES, 6)), (2, 1, 1, 1)).reshape(2 * W, PLACES, 6)
            u = np.clip(act(Pr, ((o - om) / sd).clamp(-10, 10)).clamp(-1, 1).double().numpy() + SIG * z, -1, 1).reshape(B, 6)
            x = state[:, 0].copy()
            state = np.concatenate(list(pool.map(turn, datas, np.array_split(state, THREADS), np.array_split(u, THREADS))))
            up[t] = np.cos(state[:, 2])
            pay[t] = (state[:, 0] - x) / (5 * model.opt.timestep) - .1 * (u ** 2).sum(1)
    pay = pay.reshape(TURNS, 2, W, PLACES)
    up = up.reshape(TURNS, 2, W, PLACES)
    D = np.cumsum(pay[:, 1] - pay[:, 0], 0)                                  # turns, pairs, places
    np.savez_compressed(f"{HOME}/short_tells_long.npz", D=D[[h - 1 for h in HS]], rate=pay.mean(-1).astype(np.float32), who=np.array(who),
                        blocks=pay[100:].reshape(30, 30, 2, W, PLACES).mean(1).astype(np.float32), up=up[100:].reshape(30, 30, 2, W, PLACES).mean(1).min(0) > 0)
    print(f"{W} pairs, {B} rollouts, {time.time() - began:.0f} s; pay per 1,000 turns, old {pay[:, 0].mean() * 1000:.0f}, new {pay[:, 1].mean() * 1000:.0f}")
    stage = np.array([p for _ in lives for p in range(len(EPS) - 1)]); life = np.repeat(np.arange(len(lives)), len(EPS) - 1)
    halves = [(slice(0, PLACES // 2), slice(PLACES // 2, None)), (slice(PLACES // 2, None), slice(0, PLACES // 2))]
    boot = [np.concatenate([np.flatnonzero(life == l) for l in rng.integers(0, len(lives), len(lives))]) for _ in range(500)]
    last = D[-1]
    for name, keep in (("all", stage >= 0), ("early: to ep 15", stage < 3), ("late: from ep 15", stage >= 3)):
        print(f"\n{name}, {keep.sum()} pairs; new better over 1,000 in {(last.mean(-1)[keep] > 0).mean():.2f}\n    h  sign right  corr (90% range over lives)   mean D_h/h")
        for h in HS:
            d = D[h - 1]
            sign = np.mean([(np.sign(d[:, a].mean(-1)) == np.sign(last[:, b].mean(-1)))[keep].mean() for a, b in halves])
            cor = lambda ix: np.mean([np.corrcoef(d[ix][:, a].mean(-1), last[ix][:, b].mean(-1))[0, 1] for a, b in halves])
            bs = [cor(ix[keep[ix]]) for ix in boot]
            print(f"{h:5d}  {sign:9.2f}   {cor(np.flatnonzero(keep)):5.2f} ({np.quantile(bs, .05):.2f} to {np.quantile(bs, .95):.2f})   {d.mean(-1)[keep].mean() / h:9.3f}")
    c = lambda a, b: np.corrcoef(a, b)[0, 1]
    block = lambda x: x.reshape(10, 100, 2, W, PLACES).mean(1)
    P, U = block(pay), block(up)
    down = U < 0                                                             # on its back for most of a stretch
    print("\non the back, share of rollouts in turns 1-100, 401-500, 901-1000 (old | new), and pay a turn upright / on the back in 501-1000")
    for name, keep in (("early", stage < 3), ("late", stage >= 3)):
        f = lambda w: " ".join(f"{down[b, w][keep].mean():.3f}" for b in (0, 4, 9))
        p, d = P[5:, :, keep], down[5:, :, keep]
        print(f"{name:6s} {f(0)} | {f(1)}   {p[~d].mean():.2f} / {p[d].mean() if d.any() else float('nan'):.2f}")
    ever = down.any((0, 1))                                                  # pairs of rollouts where either rule was ever down
    print("\nnoise taken out: how far D_h is the same thing as D_1000 (all places | only places where neither rule was ever down)")
    ok = (~ever).sum(-1) >= 8
    for name, keep in (("early", stage < 3), ("late", stage >= 3)):
        print(f"{name}: {keep.sum()} pairs, {(keep & ok).sum()} with 8 or more such places")
        for h in HS[2:]:
            out = []
            for mask, k in ((np.ones_like(ever), keep), (~ever, keep & ok)):
                v = []
                for _ in range(100):
                    s = rng.random((W, PLACES)).argsort(1).argsort(1)
                    half = [mask & (s % 2 == q) for q in (0, 1)]
                    m = lambda x, q: np.where(half[q], x, 0).sum(1)[k] / np.maximum(half[q].sum(1)[k], 1)
                    d, l = D[h - 1], last
                    v.append(((c(m(d, 0), m(l, 1)) + c(m(d, 1), m(l, 0))) / 2, c(m(d, 0), m(d, 1)), c(m(l, 0), m(l, 1))))
                a, b, e = np.mean(v, 0); out.append(f"{a / np.sqrt(b * e):.2f}")
            print(f"{h:5d}  {out[0]} | {out[1]}")


main()
