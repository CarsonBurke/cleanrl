"""Before a life is spent on it: does the undiscounted claim over the history hold together on recorded lives?

    python benchmarks/whole_life_v1/history_offline.py [updates]        (through mlq)

The learner of cleanrl/whole_life/history_claims_v1.py with the next act as lived and no policy, on the first 100k acts of recorded TD7 lives that are taken
to end at 200k. Read on the 20 episodes after: against the pay that then came, and how far two learners that differ in their first weights only agree on
which way the act should go."""

import glob
import sys
import time

import numpy as np
import torch

from cleanrl.whole_life.history_claims_v1 import STRETCH, Config, Learner

UPDATES = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
FIT, SEE, LIFE = 100_000, 120_000, 200_000
LIVES, ARMS, SEEDS = (301, 302), ("a", "b", "c"), (1, 2)
stack = [(life, arm, seed) for life in LIVES for arm in ARMS for seed in SEEDS]
L = Learner(Config(arms=tuple(x[1] for x in stack), seeds=tuple(x[2] for x in stack), life=LIFE, next_act="lived"))
pays = []
for e, (life, _, _) in enumerate(stack):
    x = np.load(sorted(glob.glob(f"runs/HalfCheetah-v4__whole_life_rec_v1_control_{life}__1__*"))[-1] + "/steps.npy", mmap_mode="r")[: LIFE + 1]
    o, seen = x["obs"], np.concatenate([x["change"], x["pay"][:, None]], 1)[:LIFE]
    L.s[e] = torch.from_numpy(np.concatenate([np.sin(o[:, :8]), np.cos(o[:, :8]), o[:, 8:]], 1)).cuda()
    size = seen[:25000].std(0)
    L.a[e], L.y[e] = torch.from_numpy(x["action"][:LIFE].copy()).cuda(), torch.from_numpy(seen / size).cuda()
    L.pay[e] = L.y[e, :, -1:]
    pays.append(size[-1])
pays = torch.tensor(np.array(pays), device="cuda", dtype=torch.float32)
went = L.pay[..., 0].double() * pays[:, None]
total = went.flip(1).cumsum(1).flip(1)


def slopes(i, at):
    s = L.s.gather(1, i[..., None].expand(-1, -1, 25))
    a = L.a.gather(1, i[..., None].expand(-1, -1, 6)).clone().requires_grad_()
    q = L.claim(s, a, i, at)[..., 0] * pays[:, None]
    return q.detach(), torch.autograd.grad(q.sum(), a)[0], s, a.detach()


def report(u):
    L.T = SEE
    L.rebuild(FIT)
    at = torch.arange(FIT // STRETCH, SEE // STRETCH, device="cuda")[None].expand(L.E, -1)
    i = (at[..., None] * STRETCH + torch.arange(STRETCH, device="cuda")).flatten(1)
    q, g, s, a = slopes(i, at)
    near = torch.stack([L.claim(s, (a + 0.2 * (2 * torch.rand_like(a) - 1)).clamp(-1, 1), i, at)[..., 0] * pays[:, None] for _ in range(8)]).std(0).mean(1)
    q, came = q.double().view(L.E, 20, 1000), went[:, FIT:SEE].view(L.E, 20, 1000)
    step = came.sum(2).mean(1)
    fell = (q[:, :-1, 0] - q[:, 1:, 0]) / 1000  # by an episode, the act
    togo, said = came.flip(2).cumsum(2).flip(2)[:, :, :700], q[:, :, :700] - q[:, :, -1:]
    off = lambda x: x - x.mean(2, keepdim=True)  # noqa: E731
    share = (off(said - togo).square().mean((1, 2)) / off(togo).square().mean((1, 2))).tolist()
    cos = lambda x, y: torch.nn.functional.cosine_similarity(g[x], g[y], dim=1).mean().item()  # noqa: E731
    print(f"-- {u} updates. claim over the pay that came to 200k | pay an episode came, claim fell by, and spread of that between episodes | unexplained inside episodes | spread of the claim over acts within .2", flush=True)
    for e, (life, arm, seed) in enumerate(stack):
        print(f"{life} {arm} {seed}: {q[e, 0, 0] / total[e, FIT]:8.2f} | {step[e]:7.0f} {fell[e].mean() * 1000:9.0f} {fell[e].std() * 1000:9.0f} | {share[e]:9.3f} | {near[e]:9.1f} | scales {[round(v, 1) for v in L.p['scale'][0][e].tolist()]}")
    of = {x: e for e, x in enumerate(stack)}
    for life in LIVES:
        print(life, "slopes along the act agree to (cosine): two first weights", *(f"{arm} {cos(of[life, arm, 1], of[life, arm, 2]):.2f}" for arm in ARMS),
              "| a and b", f"{np.mean([cos(of[life, 'a', s], of[life, 'b', s]) for s in SEEDS]):.2f}", "| b and c", f"{np.mean([cos(of[life, 'b', s], of[life, 'c', s]) for s in SEEDS]):.2f}", flush=True)
    L.T = FIT
    L.rebuild()


L.T = FIT
clock = lambda: (torch.cuda.synchronize(), time.perf_counter())[1]  # noqa: E731
t = clock()
L.rebuild()
print(f"rebuild of {L.E} lives of {FIT} acts: {1e3 * (clock() - t):.0f} ms")
t = clock()
L.rebuild()
print(f"again: {1e3 * (clock() - t):.0f} ms")
for u in range(UPDATES + 1):
    if u in (0, 500, 2000, 6000, 12000, 20000):
        t = clock() - t
        report(u)
        t = clock() - t
    elif u % 250 == 0:
        L.rebuild()
    loss = L.update(climb=False)
    if u == 100:
        began = clock()
    if u == 200:
        print(f"update without the policy, {L.E} lives, 16 stretches each: {10 * (clock() - began):.2f} ms", flush=True)
began = clock()
for _ in range(50):
    L.update()
print(f"update with the policy: {20 * (clock() - began):.2f} ms; most memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
