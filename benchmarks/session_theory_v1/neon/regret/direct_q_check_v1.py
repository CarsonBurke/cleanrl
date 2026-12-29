"""Independent regrade of Neon's finished critics (item 175). Claims are read on 200 saved episodes of today's actor, the true
30-turn slope comes from 1,536 other fresh episodes (50136), so critic and ruler share no rows and no noise.
Three ways of asking: body = learnt body's landing then V/Q_29; real = the landing really lived; direct = Q_30(s, a).
Guess: Neon's order holds, direct old-row Q cosine .70-.80, direct fresh-row Q .85-.93."""
import torch

import mid_reach_critic_v1 as mr
import one_step_miss_v1 as miss
from cleanrl.one_life_sobolev_v2 import FlatLayout

fa, DEV, L, R0 = mr.fa, mr.DEV, mr.L, "/var/tmp/oab/neon/one_life_sobolev_v2"
fa.configure_runtime()
act, th = miss.live["act_lay"], miss.live["act_P"].detach().clone().requires_grad_(True)
mean = lambda s: fa.mlp_fwd_only(*act.unpack(th), miss.norm(s)).clamp(-1, 1)
LQ = FlatLayout(23, (fa.W_DIM,) * 3, 1)
q = lambda P, s, a: fa.mlp_fwd_only(*LQ.unpack(P), torch.cat((miss.norm(s), a), -1)).squeeze(-1)
blay = fa.LAY_BODY.unpack(torch.load(f"{R0}/frozen_actor_td_1M.pt", map_location=DEV, weights_only=False)["body_fresh"].to(DEV))
fr = torch.load(f"{R0}/fresh_k100_ruler_v1.pt", map_location="cpu", weights_only=False, mmap=True)
T = fr["blk_truth_va"][:, 1].double().mean(0)  # [half, life, weights]
data = torch.load(fa.CACHE_PT, map_location="cpu", weights_only=False, mmap=True)["data"]
W = [torch.load(f"{R0}/finished_q_old_rows_v1_r{r}.pt", map_location=DEV, weights_only=False) for r in (1, 2, 3)]
names = ["body"] + [f"{w}_{k}" for k in ("body", "real", "direct") for w in ("old", "fresh")]
G = torch.zeros(3, len(names), 2, L, th.shape[1], dtype=torch.float64)
for b in range(8):
    S, A, R = (data[k][:, 100 + 25 * b : 125 + 25 * b].to(DEV) for k in "SAR")
    s, s1, a, r = S[:, :, :900].reshape(L, -1, 17), S[:, :, 1:901].reshape(L, -1, 17), A[:, :, :900].reshape(L, -1, 6), R[:, :, :900].reshape(L, -1)
    mu = mean(s)
    with torch.no_grad():
        sc = mr.clipped_gauss_rb_score(a, mu, fa.SIG)
        y = fa.mlp_fwd_only(*blay, torch.cat((miss.norm(s), a), -1)) * miss.live["ys"] + miss.live["ym"]
        sb, rb, m1 = s + y[..., :17], y[..., 17], mean(s1)
        mb = mean(sb)
    for i, w in enumerate(W):
        with torch.no_grad():
            Q29, Q30 = ([w[k][j * L : (j + 1) * L].contiguous() for j in (0, 1)] for k in ("Q_29", "Q_30"))
            c = [rb] + [rb + q(P, sb, mb) - q(P, s, mu) for P in Q29] + [r + q(P, s1, m1) - q(P, s, mu) for P in Q29] + [q(P, s, a) - q(P, s, mu) for P in Q30]
            c = [v - v.mean(1, keepdim=True) for v in c]
        for j, v in enumerate(c):
            G[i, j, b % 2] += torch.autograd.grad((mu * sc * v[..., None]).sum(), th, retain_graph=True)[0].double().cpu() / (4 * s.shape[1])
ip = lambda u, v: ((u[0] * v[1]).sum(-1) + (u[1] * v[0]).sum(-1)) / 2
full = lambda u, v: (u.mean(0) * v.mean(0)).sum(-1)  # truth against claim: no shared rows, so all halves may be used
for j, n in enumerate(names):
    co, me = [], []
    for i in range(3):
        g, h, x = T, G[i, 0], G[i, j]
        co.append(full(g, x) / (ip(g, g) * ip(x, x)).sqrt())
        me.append((2 * (full(g, x) - full(g, h) - ip(h, x) + ip(h, h)) - ip(x - h, x - h)) / (ip(g, g) - 2 * full(g, h) + ip(h, h)))
    c, m = torch.stack(co), torch.stack(me)
    e = lambda v: float(v.mean(1).std() / 3**.5)
    print(f"{n:13s} cos {[round(float(v), 2) for v in c.mean(0)]} mean {float(c.mean()):.3f} ± {e(c):.3f} | mends {[round(float(v), 2) for v in m.mean(0)]} mean {float(m.mean()):+.3f} ± {e(m):.3f}")
