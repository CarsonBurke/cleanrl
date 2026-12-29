"""Do critics that look blind on single acts still steer the ACTOR'S WEIGHTS the right way? (item 137)

At random lived states of the four frozen actors, one act pair mean +- .1 z, then k-1 turns of common luck, in the real
simulator (ruler only). w = z/.1 * (G+ - G-)/2 is an unbiased reading of the true slope of the k-turn return in the
commanded mean; the same z through body + critic gives the critic's. Both are carried into the actor's weights (sum
over states of J' w), then compared:
  cos   <g, ghat> / (|g| |ghat|): share of the best first-order gain per unit of weight change that following the
        critic gets. 1 = right direction, 0 = useless.
  size  |ghat| / |g|
Squared norms come from products of independent halves of the states, so noise does not inflate them.
Critics: 'all' (50108: every row teaches h to 30), 'slope'/'plain' (50111), 'A avg' (50103, whole-life one-step critic).
  'body' = body model alone, value 0 after the first turn: what a critic knowing only the next pay would do.
Every arm holds the same body part h, so a high cos can hide a critic that makes things worse (Astra). With c = ghat - h:
  mends  (2<g-h,c> - |c|^2) / |g-h|^2: share of the body's squared slope error the critic takes away. 1 = all, 0 = none,
         below 0 = worse than no critic. Added before the run; it outranks cos. Lead's guess for 'all' at k=10: .3-.7.
  adds   <g,c> / <g,h>: first-order gain the critic adds at the same step size, over what the body alone gains.
Two questions each: 'first' = only the first of k acts shifts; 'all k' = every act shifts, per turn, which is what a
shared program does: at settled starts it is the mean of the first-act slopes for 1..k turns to go (Astra), read off
the same walks. The two can differ in sign. Starts here are lived rows, settled only up to about k/1000.
All in plain weight units (a Euclidean step); a natural-gradient step could rank the critics otherwise.
Guesses before the run: cos at k=10 for 'all' >= .7 (60%), 'body' <= .4 (60%); 'A avg' at k=100 .3-.6 (50%).
Reading: cos >= .7 and mends >= .5 while C/S ~ 1 means our single-act grade was the wrong ruler for this k.
"""
import os
import sys
import time

import mujoco
import numpy as np
import torch

import frozen_actor_abc_v1 as fa
import one_step_miss_v1 as miss
import short_horizon_td_v1 as sh

t0, L, M = time.time(), fa.L_N, 512
live, act = miss.live, miss.live["act_lay"]
S = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]["S"]
root = fa.SAVE_ROOT
bod = torch.load(f"{root}/frozen_actor_td_1M.pt", map_location=fa.DEV, weights_only=False)["body_fresh"].to(fa.DEV)
blay = fa.LAY_BODY.unpack(bod)
nv = sh.LAY_V.total
sho = torch.load(f"{root}/short_horizon_td_v1.pt", map_location=fa.DEV, weights_only=False)["avg"][:L, :nv].contiguous()
aavg = torch.load(f"{root}/scored_td_v1.pt", map_location=fa.DEV, weights_only=False)["avg"][:L, : fa.LAY_VA.total].contiguous()


def short(P):
    lay = sh.LAY_V.unpack(P)
    return lambda s, h: (h * fa.mlp_fwd_only(*lay, torch.cat((miss.norm(s), sh.feat(torch.full((*s.shape[:2], 1), float(h), device=fa.DEV))), -1))).squeeze(-1)


crit = {"body": lambda s, h: 0.0, "all": short(sho), "A avg": lambda s, h: miss.value("A", aavg, s, h)}
f = f"{root}/short_horizon_slope_v1.pt"
if os.path.exists(f):
    P = torch.load(f, map_location=fa.DEV, weights_only=False)
    crit |= {"plain": short(P[:L, :nv].contiguous()), "slope": short(P[L:, :nv].contiguous())}
if "--more" in sys.argv:  # the critics of 50113 and mix_rest_more_v1, on the same walks as before
    apart = lambda P, form: lambda s, h: (h if form else 1) * fa.mlp_fwd_only(*(sh.LAY_V if form else bi.LAY_VS).unpack(P[int(h) - 1]), torch.cat((miss.norm(s), sh.feat(torch.full((*s.shape[:2], 1), float(h), device=fa.DEV))), -1)[..., : None if form else fa.O_DIM]).squeeze(-1)
    load = lambda f: torch.load(f"{root}/{f}", map_location=fa.DEV, weights_only=False)
    import backward_induction_v1 as bi

    Vs, sd, ap = load("backward_induction_v1.pt")["Vs_avg"], load("mix_rest_more_shared_v1.pt"), load("mix_rest_more_apart_v1.pt")
    crit = {"body": crit["body"], "BI": apart(torch.stack([Vs[h].to(fa.DEV) for h in range(1, 11)]), False), "M": short(sd[:L].contiguous()), "R": short(sd[L:].contiguous()), "S": apart(ap.view(10, L, -1), True)}
R = 2 * M
env = fa.make_mujoco_vector_env("HalfCheetah-v4", L * R, num_threads=8)
env.reset(seed=list(range(L * R)))
gen, rng = torch.Generator(device=fa.DEV).manual_seed(137), np.random.default_rng(137)
theta = live["act_P"].detach().clone().requires_grad_(True)


def mean(P, s):
    return fa.mlp_fwd_only(*act.unpack(P), miss.norm(s)).clamp(-1, 1)


def batch(k, names):
    ep, t = rng.integers(0, 1000, (L, M)), rng.integers(0, 1000, (L, M))
    st = S[torch.arange(L)[:, None], torch.from_numpy(ep), torch.from_numpy(t)].numpy().astype(np.float64)
    full = np.concatenate((st, st), 1).reshape(L * R, -1)
    for i, b in enumerate(env._bases):
        b.data.qpos[0] = 0.0
        b.data.qpos[1:], b.data.qvel[:] = full[i, :8], full[i, 8:]
        mujoco.mj_forward(b.model, b.data)
    env._episode_lengths[:] = 0
    obs, G, Gm = full, np.zeros(L * R), np.zeros(L * R)
    for j in range(k):
        s = torch.from_numpy(obs.astype(np.float32)).to(fa.DEV).view(L, R, -1)
        z = torch.randn(L, M, 6, generator=gen, device=fa.DEV)
        with torch.no_grad():
            zz = torch.cat((z, -z if j == 0 else z), 1)
            a = (mean(theta, s) + fa.SIG * zz).clamp(-1, 1)
            if j == 0:
                s0, z0 = s, z
                y = fa.mlp_fwd_only(*blay, torch.cat((miss.norm(s), a), -1)) * live["ys"] + live["ym"]
                nxt, r1, q, qm = s + y[..., : fa.O_DIM], y[..., fa.O_DIM], [], []
                for n in names:
                    tot = last = torch.zeros_like(r1)
                    for h in range(1, k) if n != "body" else ():
                        last = crit[n](nxt, h)
                        tot = tot + last
                    q.append(r1 + last)
                    qm.append(r1 + tot / k)
        obs, r, *_ = env.step(a.reshape(L * R, 6).cpu().numpy())
        G += r
        Gm += G / k
    ruler = [torch.from_numpy(g).to(fa.DEV).view(L, R).float() for g in (G, Gm)]
    vals = [ruler[0], *q, ruler[1], *qm]
    mu, out = mean(theta, s0[:, :M]), []
    for v in vals:
        w = z0 / fa.SIG * ((v[:, :M] - v[:, M:]) / 2).unsqueeze(-1)
        out.append(torch.stack([torch.autograd.grad((mu[:, c] * w[:, c]).sum(), theta, retain_graph=True)[0] for c in (slice(0, M // 2), slice(M // 2, M))]))
    return torch.stack(out).double() / (M // 2)  # [2 questions x (1+names), half, life, weights]


for k, names, nb in ((3, [n for n in crit if n != "A avg"], 16), (10, list(crit), 24), (100, ["body", "A avg"], 6))[: 2 if "--more" in sys.argv else 3]:
    both = torch.stack([batch(k, names) for _ in range(nb)])
    for ask, b in zip(("first", "all k"), both.chunk(2, 1)):
        tot = b.sum(0)

        def stats(x):
            ip = lambda u, v: ((u[0] * v[1]).sum(-1) + (u[1] * v[0]).sum(-1)) / 2
            g2 = ip(x[0], x[0])
            return torch.stack([torch.stack((ip(x[0], q), g2, ip(q, q))) for q in x[1:]])  # [names, 3, life]

        def cos(st):
            p = st.sum(-1, keepdim=True)
            st = torch.cat((st, p), -1)
            return st[:, 0] / (st[:, 1].clamp_min(1e-12) * st[:, 2].clamp_min(1e-12)).sqrt(), (st[:, 2].clamp_min(0) / st[:, 1].clamp_min(1e-12)).sqrt()

        def gains(x):  # x[0] true, x[1] body alone; pooled over lives
            ip = lambda u, v: ((u[0] * v[1]).sum() + (u[1] * v[0]).sum()) / 2
            g, h = x[0], x[1]
            return torch.stack([torch.stack(((2 * ip(g - h, q - h) - ip(q - h, q - h)) / ip(g - h, g - h), ip(g, q - h) / ip(g, h))) for q in x[2:]])

        c, z = cos(stats(tot / nb))
        gn = gains(tot / nb)
        gj = torch.stack([gains((tot - b[i]) / (nb - 1)) for i in range(nb)])
        gs = ((nb - 1) / nb * (gj - gj.mean(0)).square().sum(0)).sqrt()
        jk = torch.stack([cos(stats((tot - b[i]) / (nb - 1)))[0] for i in range(nb)])
        se = ((nb - 1) / nb * (jk - jk.mean(0)).square().sum(0)).sqrt()
        print(f"k={k} {ask}, {nb * M} states a life ({time.time() - t0:.0f}s)   true |g|^2 " + " ".join(f"{v:.3g}" for v in stats(tot / nb)[0, 1].tolist()))
        for i, n in enumerate(names):
            print(f"   {n:6s} cos " + " ".join(f"{v:.2f}" for v in c[i, :L].tolist()) + f" | pooled {c[i, L]:.3f} +- {se[i, L]:.3f} | size {z[i, L]:.2f}"
                  + (f" | mends {gn[i - 1, 0]:.3f} +- {gs[i - 1, 0]:.3f} adds {gn[i - 1, 1]:.3f} +- {gs[i - 1, 1]:.3f}" if i else ""), flush=True)
env.close()
