"""Old rows are exactly valid for one turn, whoever acted: does a critic of (state, act) use them? (items 168, 172)

Same supplied course, ruler and repeats as told_actor_critic_v1.py. The body's answer to an act does not depend on the actor, so
Q_h(s, a) = pay + Q_{h-1}(s', today's act at s') holds on every old row with no correction. Arms, reach 1..30:
  untold, told_age, fresh   real pay over the reach, as before (all 50 old episodes; same, told the age; 50 of today's actor)
  v1_path    V_h(s) = pay + V_{h-1}(s') on old rows: one turn at a time but still mixing whose act was taken
  q1_path    Q as above on old rows, today's act drawn with its noise
  q1_fresh   the same on 50 episodes of today's actor
Own moving values are the lessons in the last three, which item 147 found harmful; that is the price being tested.
Rule fixed before running, across repeats 1-3: q1_path is the way to use old rows iff its equal-life mean cosine beats told_age
and untold by > 2 SE of the repeats, each positive in at least 3 of 4 lives.
Guesses: fresh .73, q1_fresh .62, q1_path .55, told_age .51, v1_path .48, untold .44. Rule passes: 30%.
"""
import math
import sys
import time

import torch

import mid_reach_critic_v1 as mr
import one_step_miss_v1 as miss

fa, sh, DEV, L = mr.fa, mr.sh, mr.DEV, mr.L
E, H, B, U, KH = 50, 30, 256, 30000, 30
ARMS = ("untold", "told_age", "fresh", "v1_path", "q1_path", "q1_fresh")
REP = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # repeats: new episodes, births and draws; same lives, same ruler
t0 = time.time()
fa.configure_runtime()
live, act = miss.live, miss.live["act_lay"]
P1 = live["act_P"].detach()
P0 = torch.load(f"{fa.CKPT_DIR}/ckpt_ep049.pt", map_location=DEV, weights_only=False)["act_P"][list(fa.LIVES_IDX)].to(DEV).float()
place = torch.arange(1, E + 1, device=DEV) / E

# --- live the episodes: lanes [life, 2E]: E path actors, E copies of today's
f = torch.cat((place, torch.ones(E, device=DEV)))
PA = (P0[:, None] + f[None, :, None] * (P1 - P0)[:, None]).reshape(L * 2 * E, -1).contiguous()
n_env = L * 2 * E
env = fa.make_mujoco_vector_env("HalfCheetah-v4", n_env, num_threads=8)
obs = env.reset(seed=[172000 + 1000 * REP + i for i in range(n_env)])[0]
gen = torch.Generator(device=DEV).manual_seed(172 + 1000 * REP)
A, S, MU, R = torch.empty(L, 2 * E, 1000, 6, device=DEV), torch.empty(L, 2 * E, 1000, 17, device=DEV), torch.empty(L, 2 * E, 1000, 6, device=DEV), torch.empty(L, 2 * E, 1000, device=DEV)
lay_pa = act.unpack(PA)
with torch.no_grad():
    for t in range(1000):
        s = torch.from_numpy(obs.astype("float32")).to(DEV).view(L, 2 * E, 17)
        mu = fa.mlp_fwd_only(*lay_pa, miss.norm(s).reshape(n_env, 1, 17)).clamp(-1, 1).view(L, 2 * E, 6)
        a = (mu + fa.SIG * torch.randn(mu.shape, generator=gen, device=DEV)).clamp(-1, 1)
        A[:, :, t], S[:, :, t], MU[:, :, t] = a, s, mu
        obs, r, *_ = env.step(a.view(n_env, 6).cpu().numpy())
        R[:, :, t] = torch.from_numpy(r.astype("float32")).to(DEV).view(L, 2 * E)
env.close()
ret = R.sum(-1)
print(f"lived {n_env} episodes in {time.time() - t0:.0f}s | return per life, first 10 of path / last 10 / today's:",
      [f"{a:.0f}/{b:.0f}/{c:.0f}" for a, b, c in zip(ret[:, :10].mean(1), ret[:, 40:50].mean(1), ret[:, 50:].mean(1))], flush=True)
NS = miss.norm(S.view(L, -1, 17)).clamp(-10, 10).view(L, 2 * E, 1000, 17)
PR = torch.zeros(L, 2 * E, 1001, device=DEV, dtype=torch.float64)
PR[:, :, 1:] = R.double().cumsum(-1)
with torch.no_grad():  # today's mean act at every lived state
    NOW = fa.mlp_fwd_only(*act.unpack(P1), NS.view(L, -1, 17)).clamp(-1, 1).view(L, 2 * E, 1000, 6)

# --- one graph, 6 arms x 4 lives
D = len(ARMS) * L
LAY, P = fa.make_flat_mlp_params(D, 17 + 3 + 1 + 6, (fa.W_DIM,) * 3, 1, [500300 + 100 * REP + i for i in range(L)] * len(ARMS))
P = P.detach().clone().requires_grad_(True)
per = lambda v: torch.tensor([x for x in v for _ in range(L)], device=DEV)[:, None]
lo, cnt = per((0, 0, 50, 0, 0, 50)), per((50,) * 6)
see_age, see_act = per((0., 1., 0., 0., 0., 0.))[..., None], per((0., 0., 0., 0., 1., 1.))[..., None]
li = torch.arange(L, device=DEV).repeat(len(ARMS))[:, None]
age = torch.cat((place, torch.ones(E, device=DEV)))
m1, m2, avg = (torch.zeros_like(P).detach() for _ in range(3))
pw, na, lr = torch.ones(2, device=DEV), torch.zeros((), device=DEV), torch.zeros((), device=DEV)


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def step(P, m1, m2, pw, avg, na, u_e, t, h, z, lr):
    e = lo + (u_e * cnt).long()
    hf = h.float().unsqueeze(-1)
    with torch.no_grad():
        k = 3 * L  # the last three arms learn from their own next value
        l_, e_, t_, h_ = li[k:], e[k:], t[k:] + 1, hf[k:] - 1
        a2 = see_act[k:] * (NOW[l_, e_, t_] + fa.SIG * z).clamp(-1, 1)
        x2 = torch.cat((NS[l_, e_, t_], mr.feat_h(h_, float(H)), torch.zeros_like(h_), a2), -1)
        y = torch.cat(((PR[li[:k], e[:k], t[:k] + h[:k]] - PR[li[:k], e[:k], t[:k]]).float(),
                       R[l_, e_, t[k:]] + (h_ * fa.mlp_fwd_only(*LAY.unpack(P[k:]), x2)).squeeze(-1)))
    x = torch.cat((NS[li, e, t], mr.feat_h(hf, float(H)), see_age * age[e].unsqueeze(-1), see_act * A[li, e, t]), -1)
    loss = 0.5 * ((hf * fa.mlp_fwd_only(*LAY.unpack(P), x)).squeeze(-1) - y).square().mean(1).sum()
    (g,) = torch.autograd.grad(loss, (P,))
    with torch.no_grad():
        g = g * (10.0 / (g.norm(dim=-1, keepdim=True) + 1e-8)).clamp(max=1.0)
        pw[0].mul_(0.9)
        pw[1].mul_(0.999)
        m1.lerp_(g, 0.1)
        m2.lerp_(g * g, 0.001)
        P.sub_(lr / (1 - pw[0]) * m1 / ((m2 / (1 - pw[1])).sqrt() + 1e-8))
        na.add_(1)
        avg.lerp_(P, 1.0 / na)


t1 = time.time()
tile = lambda x: x.repeat(len(ARMS), 1)
for i in range(1, U + 1):
    if i == 3 * U // 4 + 1:
        na.zero_()
    lr.fill_(3e-5 + 0.5 * (6e-4 - 3e-5) * (1 + math.cos(math.pi * i / U)))
    step(P, m1, m2, pw, avg, na, tile(torch.rand(L, B, generator=gen, device=DEV)), tile(torch.randint(0, 971, (L, B), generator=gen, device=DEV)),
         tile(torch.randint(1, H + 1, (L, B), generator=gen, device=DEV)),
         torch.randn(L, B, 6, generator=gen, device=DEV).repeat(3, 1, 1), lr)
torch.cuda.synchronize()
print(f"taught {D} critics in {time.time() - t1:.0f}s", flush=True)

# --- grade on today's saved episodes
theta = P1.clone().requires_grad_(True)
mean_act = lambda th, s: fa.mlp_fwd_only(*act.unpack(th), miss.norm(s)).clamp(-1, 1)
blay = fa.LAY_BODY.unpack(torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=DEV, weights_only=False)["body_fresh"].to(DEV))


def claim(i, s, act_in=None):
    n = s.shape[1]
    hf = torch.full((L, n, 1), H - 1.0, device=DEV)
    x = torch.cat((miss.norm(s).clamp(-10, 10), mr.feat_h(hf, float(H)), see_age[i * L : i * L + L] * torch.ones(L, n, 1, device=DEV),
                   see_act[i * L : i * L + L] * (mean_act(P1, s) if act_in is None else act_in)), -1)
    return (H - 1.0) * fa.mlp_fwd_only(*LAY.unpack(avg[i * L : i * L + L].detach().contiguous()), x).squeeze(-1)


data = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]
cl = torch.load(f"{fa.SAVE_ROOT}/frozen_c_level_inv_h2_1M.pt", map_location=DEV, weights_only=False)
va = [fa.LAY_VA.unpack(cl[k].to(DEV)) for k in ("vA_f0", "vA_f1")]
NB, EB, T = 20, 50, 900
blk = torch.zeros(NB, 2 + len(ARMS), 2, L, theta.shape[1], dtype=torch.float64)  # truth, body, arms
for b in range(NB):
    s_e, a_e, r_e = (data[k][:, b * EB : (b + 1) * EB].to(DEV) for k in "SAR")
    pr = torch.zeros(L, EB, 1001, device=DEV, dtype=torch.float64)
    pr[:, :, 1:] = r_e.double().cumsum(-1)
    s, a = s_e[:, :, :T].reshape(L, EB * T, 17), a_e[:, :, :T].reshape(L, EB * T, 6)
    with torch.no_grad():
        sc = mr.clipped_gauss_rb_score(a, mean_act(theta, s), fa.SIG)
        x = torch.cat((miss.norm(s), torch.full((L, EB * T, 1), KH / 1000.0, device=DEV)), -1)
        base = [KH * fa.mlp_fwd_only(*v, x).squeeze(-1) for v in va]
        b0 = base[1] if (b + 1) * EB <= 450 else base[0] if (b + 1) * EB <= 900 else (base[0] + base[1]) / 2
        body = fa.mlp_fwd_only(*blay, torch.cat((miss.norm(s), a), -1)) * live["ys"] + live["ym"]
        s2, rb = s + body[..., :17], body[..., 17]
        vals = [(pr[:, :, KH : T + KH] - pr[:, :, :T]).float().reshape(L, -1) - b0, rb] + [rb + claim(i, s2) - claim(i, s) for i in range(len(ARMS))]
        vals = [vals[0]] + [v - v.mean(1, keepdim=True) for v in vals[1:]]
    for hf, sl in enumerate((slice(0, EB * T // 2), slice(EB * T // 2, EB * T))):
        mu = mean_act(theta, s[:, sl])
        for j, v in enumerate(vals):
            w = sc[:, sl] * v[:, sl, None]
            blk[b, j, hf] = torch.autograd.grad((mu * w).sum(), theta, retain_graph=j + 1 < len(vals))[0].double().cpu() / (EB * T // 2)

ip = lambda u, v: ((u[0] * v[1]).sum(-1) + (u[1] * v[0]).sum(-1)) / 2


def stats(x):  # [body + arms, 5]: cos per life, their mean | [.., 5:10] mends per life, their mean
    g, h, out = x[0], x[1], []
    for q in x[1:]:
        c = ip(g, q) / (ip(g, g).clamp(min=1e-9) * ip(q, q).clamp(min=1e-9)).sqrt()
        m = (2 * ip(g - h, q - h) - ip(q - h, q - h)) / ip(g - h, g - h)
        out.append(torch.cat((c, c.mean()[None], m, m.mean()[None])))
    return torch.stack(out)


tot = blk.sum(0)
v, jk = stats(tot / NB), torch.stack([stats((tot - x) / (NB - 1)) for x in blk])
se = lambda j: ((NB - 1) / NB * (j - j.mean(0)).square().sum(0)).sqrt()
names, e = ("body",) + ARMS, se(jk)
print(f"\nSteering at {KH} turns, today's actor ({time.time() - t0:.0f}s)")
for i, n in enumerate(names):
    print(f"  {n:9s} cos [" + " ".join(f"{c:+.2f}" for c in v[i, :4]) + f"] mean {v[i, 4]:+.3f} ± {e[i, 4]:.3f} | mends ["
          + " ".join(f"{c:+.2f}" for c in v[i, 5:9]) + f"] mean {v[i, 9]:+.3f} ± {e[i, 9]:.3f}")
ix = names.index
for a in ("q1_path", "q1_fresh"):
    ok = True
    for b in ("untold", "told_age", "fresh"):
        d, dj = v[ix(a)] - v[ix(b)], jk[:, ix(a)] - jk[:, ix(b)]
        s = se(dj)
        print(f"  {a} - {b:8s}: cos [" + " ".join(f"{x:+.2f}" for x in d[:4]) + f"] mean {d[4]:+.3f} ± {s[4]:.3f} | mends mean {d[9]:+.3f} ± {s[9]:.3f}")
        if b != "fresh":
            ok &= bool(d[4] > 2 * s[4] and (d[:4] > 0).sum() >= 3)
    print(f"  rule for {a}: {'PASS' if ok else 'FAIL'}")
torch.save(dict(avg=avg.cpu(), blk=blk, v=v, se=e, names=names), f"/var/tmp/oab/lead/old_rows_q_v1_r{REP}.pt")
