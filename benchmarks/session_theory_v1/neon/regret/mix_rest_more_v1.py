"""Why does backward induction (50113) see act effects at k=10 (C/S .63) when one shared critic does not (.98-1.0)?

It differs in three ways at once: own net per reach; lessons read off a FINISHED V_{h-1}; 16k updates per reach.
  shared run:  M one net for h 1..10, lessons from its own moving values      R same net, lessons from 50113's finished V_{h-1}
  apart run:   S ten nets, one per h, all learning at once, lessons from each other's moving values
Same rows, batch, Adam, step sizes and averaging as 50113; all V = h f. Shared nets get 160k updates (16k per reach),
graded on the way; S gets 16k updates of each net, so all end with equal rows per reach.
Reading (median C/S at k=10, end): M <= .70: it was only learning time. Else R <= .70: moving lessons are at fault.
Else S <= .70: sharing one net is. More than one can hold; none: it is a mix, the warm start,
or the h* form (50113 has V direct).
Guesses: M .80 (50% in .7-.9), R .72 (55% <= .75), S .70 (50% <= .70).
"""
import math
import sys
import time

import torch

import frozen_actor_abc_v1 as fa
import one_step_miss_v1 as miss
import short_horizon_td_v1 as sh

arm, t0, L, B, HM = sys.argv[1], time.time(), fa.L_N, 512, 10
lay = sh.LAY_V
D, U = (2 * L, 160000) if arm == "shared" else (HM * L, 16000)
NB = B


def main():
    data, _ = fa.load_cache(1000)
    n = 900 * fa.H_EP
    S, SN = (miss.norm(data[k][:, :900].reshape(L, n, -1)).clamp(-10, 10) for k in ("S", "SN"))
    R = data["R"][:, :900].reshape(L, n)
    pre_body = torch.load(f"{fa.SAVE_ROOT}/frozen_actor_td_1M.pt", map_location=fa.DEV, weights_only=False)["body_fresh"].to(fa.DEV)
    pre = fa.precompute_grade_body_landings(miss.live, pre_body, {k: miss.gb[k] for k in (1, 3, 10)})
    if arm == "shared":
        import backward_induction_v1 as bi

        Vs = torch.load(f"{fa.SAVE_ROOT}/backward_induction_v1.pt", map_location=fa.DEV, weights_only=False)["Vs_avg"]
        rest = torch.stack([torch.zeros_like(R)] + [bi.eval_vs_chunked(Vs[h].to(fa.DEV), SN) for h in range(1, HM)], -1)  # [life, row, h-1]
    life = torch.arange(D, device=fa.DEV)[:, None] % L
    own = (torch.arange(D, device=fa.DEV) // L + 1).float()[:, None, None]  # apart: net i is reach own[i]
    src = (torch.arange(D, device=fa.DEV) - L).clamp(min=0)  # apart: the net for h-1, same life

    def step(P, m1, m2, pw, avg, na, ix, h, lr):
        s, sn, r = S[life, ix], SN[life, ix], R[life, ix].unsqueeze(-1)
        with torch.no_grad():
            Q = P if arm == "shared" else P[src]
            vn = (h - 1) * fa.mlp_fwd_only(*lay.unpack(Q), torch.cat((sn, sh.feat(h - 1)), -1))
            if arm == "shared":
                vn = torch.cat((vn[:L], rest[life[L:], ix[L:]].gather(-1, h[L:].long() - 1)), 0)
        e = h * fa.mlp_fwd_only(*lay.unpack(P), torch.cat((s, sh.feat(h)), -1)) - r - vn
        (g,) = torch.autograd.grad(0.5 * e.square().mean((1, 2)).sum(), (P,))
        with torch.no_grad():
            g = g * (10.0 / (g.norm(dim=-1, keepdim=True) + 1e-8)).clamp(max=1.0)
            pw[0].mul_(0.9)
            pw[1].mul_(0.999)
            m1.lerp_(g, 0.1)
            m2.lerp_(g * g, 0.001)
            P.sub_(lr / (1 - pw[0]) * m1 / ((m2 / (1 - pw[1])).sqrt() + 1e-8))
            na.add_(1)
            avg.lerp_(P, 1 / na)
            return e.square().mean((1, 2))

    P = fa.make_flat_mlp_params(D, fa.O_DIM + 3, (fa.W_DIM,) * 3, 1, [500300 + i for i in range(D)])[1].detach().clone().requires_grad_(True)
    m1, m2, avg = (torch.zeros_like(P).detach() for _ in range(3))
    pw, na, lr = torch.ones(2, device=fa.DEV), torch.zeros((), device=fa.DEV), torch.zeros((), device=fa.DEV)
    fn = torch.compile(step, fullgraph=True)
    gen = torch.Generator(device=fa.DEV).manual_seed(1)
    marks = {U // 8, U // 4, U // 2, U}

    def grade(w):
        if arm == "shared":
            return {"M": sh.grade(w[:L], pre), "R": sh.grade(w[L:], pre)}
        out = []
        for k in (1, 3, 10):
            rh, ns = pre[k]
            q = rh.double().clone()
            for j in range(k - 1):
                h = k - 1 - j
                z = ns[:, :, :, j].reshape(L, -1, fa.O_DIM)
                f = sh.feat(torch.full((*z.shape[:2], 1), float(h), device=fa.DEV))
                q[:, :, :, j] += (h * fa.mlp_fwd_only(*lay.unpack(w[(h - 1) * L : h * L].contiguous()), torch.cat((z, f), -1))).reshape(q[:, :, :, j].shape)
            X = (q[..., 0] - q[..., 1:].mean(-1)).sum(-1)
            out.append(fa.grade_rollout_stats(miss.gb[k]["Z0"], X.cpu().numpy())["ratio"])
        return {"S": out}

    nxt = min(marks)
    for i in range(1, U + 1):
        if i == nxt * 3 // 4 + 1:
            na.zero_()  # the average restarts, covering the last quarter before each grade
        lr.fill_(3e-5 + 0.5 * (6e-4 - 3e-5) * (1 + math.cos(math.pi * i / U)))
        ix = torch.randint(0, n, (D, NB), generator=gen, device=fa.DEV)
        h = torch.randint(1, HM + 1, (D, NB, 1), generator=gen, device=fa.DEV).float() if arm == "shared" else own.expand(D, NB, 1)
        lo = fn(P, m1, m2, pw, avg, na, ix, h, lr)
        if i in marks:
            print(f"{i} ({time.time() - t0:.0f}s) level miss " + " ".join(f"{v:.3f}" for v in lo.tolist()[:: 1 if arm == "shared" else L]))
            with torch.no_grad():
                for nm, g in grade(avg).items():
                    print(f"   {nm} C/S " + " | ".join(f"k={k} {sorted(r)[1] / 2 + sorted(r)[2] / 2:.3f} [" + " ".join(f"{v:.2f}" for v in r) + "]" for k, r in zip((1, 3, 10), g)), flush=True)
            nxt = min((m for m in marks if m > i), default=0)
    torch.save(avg.cpu(), f"{fa.SAVE_ROOT}/mix_rest_more_{arm}_v1.pt")


if __name__ == "__main__":
    main()
