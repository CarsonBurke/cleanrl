"""How well do short and whole-life critics steer the weights in MID-life, against 10, 30 and 100 turns of real pay?

write_grade_v1 asked the whole-life critic about the last ten turns of life, about 1% of what it was taught: unfair.
Here every critic makes one claim about an act at a random lived state, as an agent would use it, and that claim is held
against the true slope of the first act's effect on 10, 30 and 100 turns, all read off the same antithetic walks
(common luck, real simulator, ruler only). Whole-life critics are asked at 500 turns to go.
  body     next pay only          V9 / Vmc9   next pay + value of the 9 turns after (R of 50117; real-pay lessons of 50122)
  V29      ... 29 turns after (50108)         life    whole-life one-step critic (50103), 500 turns to go
Same measures as write_grade_v1: cos, size, mends (share of body-alone slope error taken away; 1 = all, <0 = harm).
Guesses, k=30 / 100, mends: V9 .5 / .2; V29 .3 / .15; life .1 / .05 (cos .3 / .2).
Reading: life mends >= .3 at 30 or 100: it does steer in mid-life and 142's 4% was an artefact of where it was asked.
V9 mends >= .5 at 100: ten turns of reach are most of what matters here.
"""
import time

import mujoco
import numpy as np
import torch

import frozen_actor_abc_v1 as fa
import one_step_miss_v1 as miss
import short_horizon_td_v1 as sh

t0, L, M, NB, KS = time.time(), fa.L_N, 512, 40, (10, 30, 100)
R = 2 * M
live, act, root = miss.live, miss.live["act_lay"], fa.SAVE_ROOT
S = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]["S"]
load = lambda f: torch.load(f"{root}/{f}", map_location=fa.DEV, weights_only=False)
blay = fa.LAY_BODY.unpack(load("frozen_actor_td_1M.pt")["body_fresh"].to(fa.DEV))
nv = sh.LAY_V.total


def short(P, h):
    lay = sh.LAY_V.unpack(P.contiguous())
    return lambda s: (h * fa.mlp_fwd_only(*lay, torch.cat((miss.norm(s), sh.feat(torch.full((*s.shape[:2], 1), float(h), device=fa.DEV))), -1))).squeeze(-1)


crit = {
    "body": lambda s: 0.0,
    "V9": short(load("mix_rest_more_shared_v1.pt")[L:], 9),
    "Vmc9": short(load("lam_td_shared_v1.pt")["avg"].to(fa.DEV)[3 * L : 4 * L], 9),  # arms M, R, M_lam, M_mc in this order
    "V29": short(load("short_horizon_td_v1.pt")["avg"][:L, :nv], 29),
    "life": (lambda P: lambda s: miss.value("A", P, s, 500))(load("scored_td_v1.pt")["avg"][:L, : fa.LAY_VA.total].contiguous()),
}
env = fa.make_mujoco_vector_env("HalfCheetah-v4", L * R, num_threads=8)
env.reset(seed=list(range(L * R)))
gen, rng = torch.Generator(device=fa.DEV).manual_seed(142), np.random.default_rng(142)
theta = live["act_P"].detach().clone().requires_grad_(True)


def mean(P, s):
    return fa.mlp_fwd_only(*act.unpack(P), miss.norm(s)).clamp(-1, 1)


def batch():
    ep, t = rng.integers(0, 1000, (L, M)), rng.integers(0, 900, (L, M))
    st = S[torch.arange(L)[:, None], torch.from_numpy(ep), torch.from_numpy(t)].numpy().astype(np.float64)
    obs = np.concatenate((st, st), 1).reshape(L * R, -1)
    for i, b in enumerate(env._bases):
        b.data.qpos[0] = 0.0
        b.data.qpos[1:], b.data.qvel[:] = obs[i, :8], obs[i, 8:]
        mujoco.mj_forward(b.model, b.data)
    env._episode_lengths[:] = 0
    G, vals = np.zeros(L * R), []
    for j in range(max(KS)):
        s = torch.from_numpy(obs.astype(np.float32)).to(fa.DEV).view(L, R, -1)
        z = torch.randn(L, M, 6, generator=gen, device=fa.DEV)
        with torch.no_grad():
            a = (mean(theta, s) + fa.SIG * torch.cat((z, -z if j == 0 else z), 1)).clamp(-1, 1)
            if j == 0:
                s0, z0 = s, z
                y = fa.mlp_fwd_only(*blay, torch.cat((miss.norm(s), a), -1)) * live["ys"] + live["ym"]
                claims = [y[..., fa.O_DIM] + c(s + y[..., : fa.O_DIM]) for c in crit.values()]
        obs, r, *_ = env.step(a.reshape(L * R, 6).cpu().numpy())
        G += r
        if j + 1 in KS:
            vals.append(torch.from_numpy(G.copy()).to(fa.DEV).view(L, R).float())
    mu, out = mean(theta, s0[:, :M]), []
    for v in vals + claims:
        w = z0 / fa.SIG * ((v[:, :M] - v[:, M:]) / 2).unsqueeze(-1)
        out.append(torch.stack([torch.autograd.grad((mu[:, c] * w[:, c]).sum(), theta, retain_graph=True)[0] for c in (slice(0, M // 2), slice(M // 2, M))]))
    return torch.stack(out).double() / (M // 2)  # [truths + critics, half, life, weights]


ip = lambda u, v: ((u[0] * v[1]).sum(-1) + (u[1] * v[0]).sum(-1)) / 2  # per life


def stats(x, k):
    g, h = x[k], x[len(KS)]
    out = []
    for q in x[len(KS) :]:
        gq, gg, qq = ip(g, q), ip(g, g), ip(q, q)
        c = lambda f: f(gq) / (f(gg).clamp(min=1e-9) * f(qq).clamp(min=1e-9)).sqrt()
        out.append(torch.cat((c(lambda v: v), c(lambda v: v.sum(0, keepdim=True)), (qq.sum() / gg.sum().clamp(min=1e-9)).clamp(min=0).sqrt()[None],
                              ((2 * ip(g - h, q - h) - ip(q - h, q - h)).sum() / ip(g - h, g - h).sum())[None])))
    return torch.stack(out)  # [critic, 4 lives cos | pooled cos | size | mends]


b = torch.stack([batch() for _ in range(NB)])
tot = b.sum(0)
for i, k in enumerate(KS):
    v = stats(tot / NB, i)
    jk = torch.stack([stats((tot - x) / (NB - 1), i) for x in b])
    se = ((NB - 1) / NB * (jk - jk.mean(0)).square().sum(0)).sqrt()
    g = tot[i] / NB
    print(f"true effect over {k} turns, {NB * M} states a life ({time.time() - t0:.0f}s), |g|^2 " + " ".join(f"{x:.3g}" for x in ip(g, g).tolist()))
    for n, x, e in zip(crit, v.tolist(), se.tolist()):
        print(f"   {n:5s} cos " + " ".join(f"{c:.2f}" for c in x[:4]) + f" | pooled {x[4]:.3f} +- {e[4]:.3f} | size {x[5]:.2f} | mends {x[6]:.3f} +- {e[6]:.3f}", flush=True)
env.close()
